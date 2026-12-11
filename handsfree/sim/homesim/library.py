"""Realistic, photo-textured props for the home: fetched once, converted for MuJoCo.

Sources (all free to use without an account, see sim/assets/NOTICE.md):

* Poly Haven models and textures (CC0), through the public API at
  https://api.polyhaven.com. Models are taken as glTF at 1k; only the
  base-colour (``_diff_``) images are downloaded (plus the ``_alpha_`` mask
  for alpha-masked leaves); normal/rough/arm/ao/displacement maps never are.
  The "tv_picture" role is a crop of a Poly Haven HDRI's tonemapped photo.
* Google Scanned Objects (OBJ + PNG, CC-BY 4.0) from
  github.com/kevinzakka/mujoco_scanned_objects at a pinned commit.
* Appliances (WEB_MODELS): Sketchfab uploads under CC-BY 4.0, as mirrored in
  the Objaverse dataset on Hugging Face (allenai/objaverse, pinned revision);
  binary glTF, base-colour images only are kept.
* The LeKiwi mobile base (ROBOT_MODELS, Apache-2.0): MJCF + STL from GitHub.

Every model becomes ``assets/vendor/library/<key>/``::

    part_<n>.obj   one per material and moving group (door, leaf, screen, wheel...):
                   v/vt/vn/f triangles, Z-up, metres
    part_<n>.png   that material's base-colour texture (if it has one)
    info.json      key, source, license, parts [{obj, texture, rgba, group, ...}], bounds,
                   and for articulated models "joints" (hinge/slide axis, range, handle)

Poly Haven and GSO models keep their authored origin; web and robot models are centred
in x/y with the floor at z = 0 and their front towards -Y (doors, TV screen, appliance
fronts); LeKiwi keeps its own base frame (forward = +Y), only lowered onto z = 0.
Parts of a group move together: put them in one body with the joint from info.json.

and every texture role becomes ``assets/vendor/library/textures/<role>.png``
(plus ``<role>.json`` with the Poly Haven id and its real-world size).

Conversion: glTF node transforms are baked in, then the Y-up glTF frame is
turned Z-up (+Y -> +Z, +Z -> -Y: that is Blender's frame, so Poly Haven
furniture keeps its authored orientation, front towards -Y). Texture V is
written in the OBJ convention (origin bottom-left), which MuJoCo expects.
Raw downloads are deleted once a model converts; their SHA-256 stays in its
info.json and in library.lock.json, so a re-fetch is verified.

    python -m homesim.library                # fetch and convert what is missing
    python -m homesim.library --only sofa_02,floor_wood
    python -m homesim.library --check        # verify, download nothing
    python -m homesim.library --lock         # fetch missing, then rewrite library.lock.json

In MJCF give every library mesh ``inertia="shell"``: some parts are flat
panes (glass, screens, artwork) and fail with "mesh volume is too small"
otherwise. Glass parts have no texture and rgba alpha 0.15; alpha-masked
leaves have an RGBA PNG and explicit back faces (MuJoCo culls back faces).

Nothing here is needed to run the simulator: ``model()`` and ``texture()``
return None for anything not fetched, and the caller falls back to boxes.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import shutil
import struct
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT: Path = HERE.parent / "assets" / "vendor" / "library"
LOCK_PATH = HERE / "library.lock.json"

UA = "handsfree-homesim/0.1"
PH_API = "https://api.polyhaven.com"
GSO_COMMIT = "6ff8d275cebfd5b47e49685e3cfbe64b20e49a3c"  # kevinzakka/mujoco_scanned_objects, 2022-07-07
GSO_BASE = f"https://raw.githubusercontent.com/kevinzakka/mujoco_scanned_objects/{GSO_COMMIT}/models"

CC0 = "CC0-1.0"
CC_BY = "CC-BY-4.0"

POLYHAVEN_MODELS: tuple[str, ...] = (
    "sofa_02", "modern_coffee_table_01", "modern_wooden_cabinet", "Television_01",
    "ClassicConsole_01", "ArmChair_01", "potted_plant_01", "potted_plant_02",
    "wooden_table_02", "dining_chair_02", "wooden_bowl_01", "electric_stove",
    "vintage_electric_kettle", "GothicBed_01", "ClassicNightstand_01", "drawer_cabinet",
    "wicker_basket_02", "metal_office_desk", "wooden_bookshelf_worn", "desk_lamp_arm_01",
    "classic_laptop", "wall_clock", "hanging_picture_frame_01", "hanging_picture_frame_02",
    "food_apple_01", "lemon", "food_lime_01", "food_kiwi_01", "rubber_duck_toy",
    "digital_wrist_watch", "bleach_bottle", "book_encyclopedia_set_01", "throw_pillows_01",
    # lights and appliances
    "modern_ceiling_lamp_01", "industrial_pipe_lamp", "ceiling_fan", "security_camera_01",
    "mantel_clock_01", "television_02",
)

# Models whose named glTF nodes become parts of their own (so they can move): the
# fan blades are split from the motor housing although they share one material.
SPLIT_BY_NODE: dict[str, tuple[str, ...]] = {
    "ceiling_fan": ("ceiling_fan_blades",),
    "industrial_pipe_lamp": ("industrial_pipe_lamp_bulb",),
}

# Google Scanned Objects; Beta_Glucan is a 5.4 x 5.4 x 9.8 cm supplement pill bottle.
GSO_MODELS: tuple[str, ...] = (
    "Cole_Hardware_Mug_Classic_Blue", "Room_Essentials_Mug_White_Yellow",
    "Beta_Glucan", "Lovable_Huggable_Cuddly_Boutique_Teddy_Bear_Beige",
)

# Models from the wider web (Objaverse = Sketchfab uploads mirrored on Hugging Face, each
# with its own CC-BY 4.0 / CC0 licence, read from the Objaverse metadata). Each entry:
#   url      pinned download (a .glb)
#   page     the author's page;  name, author, license
#   keep     regex on node paths to keep (None = all);  drop  regex on node paths to drop
#   groups   [(label, node-path regex)]: matching nodes become parts of their own (doors...)
#   yaw      degrees about +Z applied after the Y-up -> Z-up turn, so the front faces -Y
#   height / width   uniform scale to this real size (metres); then x, y are centred and
#            the bottom put on z = 0
#   px       max texture size
#   screen   (group, texture role): that part is re-mapped flat (u along +x, v along +z)
#            and shows the role's picture instead of the author's image
#   joints   measured on the converted model (metres, model frame), copied to info.json:
#            pos = a point on the axis (its lower end), range in rad or m, 0 = closed/rest
#   screen_rect  the picture rectangle (centre, width, height, outward normal)
#   edits    [(op, material, box_lo, box_hi, *args)] on connected pieces of that material whose
#            bounding-box centre is inside the box (model frame, after scaling): "drop", or
#            "mirror_y", y0 (add a copy reflected in the plane y = y0)
# Licences were read from each object's Objaverse metadata ("by" = CC-BY 4.0).
OBJAVERSE_REV = "d77892b9b88fbd7967754d6f022fe8fe2bec15a9"  # allenai/objaverse on Hugging Face
OBJAVERSE = f"https://huggingface.co/datasets/allenai/objaverse/resolve/{OBJAVERSE_REV}/"
SKETCHFAB = "https://sketchfab.com/3d-models/"


def _objaverse(uid: str, shard: str, name: str, author: str, user: str, **spec) -> dict:
    return dict(url=f"{OBJAVERSE}glbs/{shard}/{uid}.glb", page=SKETCHFAB + uid, name=name,
                author=author, author_url=f"https://sketchfab.com/{user}", license=CC_BY, **spec)


WEB_MODELS: dict[str, dict] = {
    # A white single-door tall fridge; the real CCOLS 5142 is 1.43 m tall, scaled to 1.8 m.
    "fridge": _objaverse("8e1fddb38fa8400c9fcc784abe29aaaa", "000-130", "Candy CCOLS 5142 WH",
                         "InvrsionAdmin", "inVRsionAdmin", height=1.8, px=1024,
                         groups=[("door", r"SM_Fridge_Candy_001_02")],
                         joints={"door": {"type": "hinge", "pos": [0.341, -0.3216, 0.0285], "axis": [0, 0, 1],
                                          "range": [0.0, 1.92], "length": 1.729,
                                          "opens": "+ about +Z: the -X (handle) edge swings out to -Y",
                                          "handle": {"lo": [-0.3404, -0.3831, 1.1636], "hi": [-0.2662, -0.2832, 1.6022]}}}),
    "flat_tv": _objaverse("138bc44effa14a9aba42f365abf2b4fe", "000-090", "LED TV Flat Screen",
                          "Andrej Grave", "andrej.grave", width=1.2, yaw=-90.0, px=1024,
                          groups=[("screen", r"M_TV_screen")], screen=("screen", "tv_picture"),
                          screen_rect={"centre": [0.0, -0.0195, 0.4226], "width": 1.1672, "height": 0.64,
                                       "normal": [0, -1, 0]}),
    # The author's back-face handle sits at the hinge edge (mirrored left-right) and 1 cm off
    # the leaf; it is replaced by the front handle reflected through the leaf's mid-plane
    # (y = -0.00805), so both handles are at the free edge.
    "front_door": _objaverse("8082816a90904e76b45bc6751435412b", "000-075", "House Door",
                             "Mário Mendes", "mariomendesdeveloper", height=2.2416, px=1024,
                             groups=[("leaf", r"door_door|door_puller")],
                             joints={"leaf": {"type": "hinge", "pos": [0.3986, 0.0194, 0.0071], "axis": [0, 0, 1],
                                              "range": [-1.75, 0.0], "length": 2.1002,
                                              "opens": "- about +Z: the -X (handle) edge swings to +Y; for a door "
                                                       "opening to -Y use pos [0.3986, -0.0355, 0.0071], range [0, 1.75]",
                                              "handle": {"lo": [-0.3948, -0.0793, 0.8798], "hi": [-0.2925, 0.0632, 1.123]}}},
                             edits=[("drop", "puller", (0.0, 0.0, 0.8), (0.5, 0.1, 1.2)),
                                    ("mirror_y", "puller", (-0.5, -0.1, 0.8), (0.0, 0.0, 1.2), -0.00805)]),
    "microwave": _objaverse("cb6ddf30023c480fb0476fc96af00504", "000-074",
                            "Hamilton Beach 1.1 Stainless Steel Microwave", "Full Quest", "fullquest",
                            height=0.302, px=512,
                            groups=[("door", r"/Door Control"), ("turntable", r"/Plate rotate")],
                            joints={"door": {"type": "hinge", "pos": [-0.2586, -0.1372, 0.0217], "axis": [0, 0, 1],
                                             "range": [-1.75, 0.0], "length": 0.2803,
                                             "opens": "- about +Z: the +X (handle) edge swings out to -Y",
                                             "handle": {"lo": [0.1228, -0.1861, 0.0375], "hi": [0.1516, -0.1567, 0.2862]}},
                                    "turntable": {"type": "hinge", "pos": [-0.0435, 0.0131, 0.062], "axis": [0, 0, 1]}}),
    "washing_machine": _objaverse("8358b47f171d43e98f473083ce55b36e", "000-047", "Washer Dryer Machine",
                                  "rhcreations", "rhcreations", height=0.85, yaw=-90.0, px=512,
                                  groups=[("door", r"Washer Dryer 1 Door"), ("drum", r"Washer Dryer 1 Drum"),
                                          ("drawer", r"Washer Dryer 1 Drawer")],
                                  joints={"door": {"type": "hinge", "pos": [-0.2739, -0.3125, 0.1647], "axis": [0, 0, 1],
                                                   "range": [-1.92, 0.0], "length": 0.5479,
                                                   "opens": "- about +Z: the +X edge swings out to -Y (no hinge or "
                                                            "handle is modelled; hinge on the viewer's left as usual)"},
                                          "drum": {"type": "hinge", "pos": [0.0, 0.1625, 0.4387], "axis": [0, -1, 0]},
                                          "drawer": {"type": "slide", "pos": [-0.2064, -0.3136, 0.7769], "axis": [0, -1, 0],
                                                     "range": [0.0, 0.12]}}),
    "light_switch": _objaverse("808c3de4dd874fc1b67ff15cd2645555", "000-133", "Light Switch",
                               "Avot", "avot", height=0.1143, yaw=-90.0, px=512,
                               groups=[("rocker", r"Switch\.001")],
                               joints={"rocker": {"type": "hinge", "pos": [-0.0137, 0.0, 0.0572], "axis": [1, 0, 0],
                                                  "range": [-0.1, 0.1], "length": 0.0274}}),
    "robot_vacuum": _objaverse("7d904c05d4204d19a2940d9d6f21ef8d", "000-049", "Robot vacuum Cleaner Rob-vac",
                               "darkfrei", "darkfrei", width=0.34, px=512),
}

# Robot parts taken from a MuJoCo model (MJCF + STL) in a pinned GitHub commit: the
# subtree under `root` is placed at joint angle 0 in the root body's frame (then moved
# down so it stands on z = 0); the subtree of each body in `groups` becomes a part group
# of its own, with the hinge joint found in that body recorded in info.json. Meshes whose
# git blobs are identical (checked with the GitHub tree API) are fetched once (same_mesh).
ROBOT_MODELS: dict[str, dict] = {
    # LeKiwi, the 3-omni-wheel base the SO-100/101 arm mounts on, as modelled for MuJoCo in
    # XLeRobot (Apache-2.0); its plates, mounts, servos and 4" omni wheels are LeKiwi's. The
    # URDF in SIGRobotics-UIUC/LeKiwi places the back wheel ~2 cm outside the plate, so the
    # MJCF (wheels at 120 degrees) is used for geometry.
    "lekiwi_base": {
        "repo": "Vector-Wangel/XLeRobot",
        "commit": "7af6d56384391a04f5e9ec4978639eb59c0bf113",
        "file": "simulation/mujoco/xlerobot.xml",
        "root": "base_plate_layer1-v5-1",
        "license": "Apache-2.0",
        "name": "LeKiwi mobile base (from the XLeRobot MuJoCo model)",
        "author": "XLeRobot (Vector-Wangel) and LeKiwi (SIGRobotics-UIUC) contributors",
        "groups": {"wheel_back": "3_8-Hex-Bore-Plastic-VersaHub-217-5828-v2-2",
                   "wheel_right": "3_8-Hex-Bore-Plastic-VersaHub-217-5828-v2-1",
                   "wheel_left": "3_8-Hex-Bore-Plastic-VersaHub-217-5828-v2"},
        "same_mesh": {
            "simplify_4-Omni-Directional-Wheel_Single_Body-v1-1.stl": "simplify_4-Omni-Directional-Wheel_Single_Body-v1.stl",
            "simplify_4-Omni-Directional-Wheel_Single_Body-v1-2.stl": "simplify_4-Omni-Directional-Wheel_Single_Body-v1.stl",
            "3_8-Hex-Bore-Plastic-VersaHub-217-5828-v2-1.stl": "3_8-Hex-Bore-Plastic-VersaHub-217-5828-v2.stl",
            "3_8-Hex-Bore-Plastic-VersaHub-217-5828-v2-2.stl": "3_8-Hex-Bore-Plastic-VersaHub-217-5828-v2.stl",
            "ST3215_Servo_Motor-v1-1.stl": "ST3215_Servo_Motor-v1.stl",
            "ST3215_Servo_Motor-v1-2.stl": "ST3215_Servo_Motor-v1.stl",
            "drive_motor_mount-v4-1.stl": "drive_motor_mount-v4.stl",
            "drive_motor_mount-v4-2.stl": "drive_motor_mount-v4.stl",
            "drive_motor_mount-v4-3.stl": "drive_motor_mount-v4.stl",
            "base_plate_layer2-v1.stl": "base_plate_layer1-v5-1.stl",
        },
        "colors": [                               # (mesh-file regex, rgba); first match wins
            (r"Omni-Directional-Wheel", (0.12, 0.12, 0.12, 1.0)),   # rubber rollers
            (r"ST3215|Battery", (0.08, 0.08, 0.09, 1.0)),
            (r"Standoff|VersaHub", (0.75, 0.75, 0.78, 1.0)),        # aluminium standoff, hubs
            (r"", (0.92, 0.92, 0.9, 1.0)),                          # printed PLA plates and mounts
        ],
    },
}

MODELS: tuple[str, ...] = POLYHAVEN_MODELS + GSO_MODELS + tuple(WEB_MODELS) + tuple(ROBOT_MODELS)

# Large furniture keeps 1024 px textures; everything else is downscaled to 512 px.
LARGE: frozenset[str] = frozenset({
    "sofa_02", "modern_coffee_table_01", "modern_wooden_cabinet", "ClassicConsole_01",
    "ArmChair_01", "wooden_table_02", "dining_chair_02", "electric_stove", "GothicBed_01",
    "ClassicNightstand_01", "drawer_cabinet", "metal_office_desk", "wooden_bookshelf_worn",
    "ceiling_fan",
})

# Surface role -> Poly Haven texture id (diffuse map only, 1k, stored as PNG).
TEXTURES: dict[str, str] = {
    "floor_wood": "wood_floor",                    # warm brown planks (living room)
    "floor_tiles": "interior_tiles",               # light ceramic squares (kitchen)
    "floor_carpet": "polar_fleece",                # soft beige fleece (bedroom)
    "floor_study": "laminate_floor_02",            # light laminate (study)
    "wall": "white_stucco",                        # white matte plaster
    "counter_top": "granite_tile_03",              # dark speckled granite slab
    "cabinet_wood": "kitchen_wood",                # clean varnished pine boards
    "rug": "wool_boucle",                          # cream/black Glen-check wool plaid
    "metal": "blue_metal_plate",                   # painted steel panel (no clean brushed metal on Poly Haven)
    "outdoor": "leafy_grass",                      # green lawn
    "tv_picture": "kiara_1_dawn",                  # photo: mountains at dawn (crop of an HDRI, see PICTURES)
}

# Roles that are photographs rather than tiling materials: a 16:9 crop of a Poly Haven
# HDRI's tonemapped JPG (equirectangular). centre = (u, v) of the crop centre, width =
# fraction of the panorama width (0.22 ~ 80 degrees of view).
PICTURES: dict[str, dict] = {
    "tv_picture": {"centre": (0.50, 0.48), "width": 0.22, "size": (1024, 576)},
}

TEX_PX = 1024          # max texture size for large furniture and surface roles
SMALL_TEX_PX = 512     # max texture size for everything else
MAX_TRIS = 150_000     # models above this (leaf cards count twice) are decimated
MAX_OBJ_BYTES = 15_000_000
MIN_FREE_MB = 400      # stop downloading when the disk has less free space than this

# glTF (Y-up) -> Z-up: rotate +90 deg about X, so +Y -> +Z and +Z -> -Y.
_YUP_TO_ZUP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


@dataclass
class Part:
    obj: Path
    texture: Path | None
    rgba: tuple[float, float, float, float]
    group: str = ""            # "" = the fixed body; else a moving group named in Model.joints


@dataclass
class Model:
    key: str
    parts: list[Part]
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]]
    license: str
    source: str
    joints: dict = field(default_factory=dict)   # group -> {type, pos, axis, range, ...}
    screen: dict | None = None                   # flat_tv: {centre, width, height, normal}


# ---------------------------------------------------------------- public API


def model(key: str) -> Model | None:
    """The converted model, or None if it has not been fetched (never downloads)."""
    d = ROOT / key
    try:
        info = json.loads((d / "info.json").read_text())
    except (OSError, ValueError):
        return None
    parts = []
    for p in info["parts"]:
        obj = d / p["obj"]
        tex = d / p["texture"] if p.get("texture") else None
        if not obj.is_file() or (tex is not None and not tex.is_file()):
            return None
        parts.append(Part(obj, tex, tuple(float(c) for c in p["rgba"]), p.get("group", "")))
    lo, hi = info["bounds"]
    return Model(key, parts, (tuple(lo), tuple(hi)), info["license"], info["source"],
                 info.get("joints", {}), info.get("screen"))


def texture(role: str) -> Path | None:
    """The PNG for a surface role (see TEXTURES), or None if missing (never downloads)."""
    p = ROOT / "textures" / f"{role}.png"
    return p if p.is_file() else None


def ensure(keys: list[str] | None = None, lock: bool = False) -> list[str]:
    """Download and convert whatever is missing; return the keys that failed.

    Keys are model keys (MODELS) or texture roles (TEXTURES); None means all.
    A downloaded file whose SHA-256 differs from library.lock.json is refused,
    unless ``lock`` is set, in which case the lock file is rewritten afterwards.
    """
    keys = list(MODELS) + list(TEXTURES) if keys is None else list(keys)
    pins = _read_lock()
    failures: list[str] = []
    for key in keys:
        if key in MODELS:
            done = model(key) is not None
        elif key in TEXTURES:
            done = texture(key) is not None and _texture_id(key) == TEXTURES[key]
        else:
            print(f"{key}: unknown key", file=sys.stderr)
            failures.append(key)
            continue
        if done:
            continue
        free = _free_mb()
        if free < MIN_FREE_MB:
            print(f"{key}: skipped, only {free:.0f} MB free (< {MIN_FREE_MB} MB)", file=sys.stderr)
            failures.append(key)
            continue
        t0 = time.time()
        try:
            if key in TEXTURES:
                _fetch_texture(key, pins, lock)
            elif key in GSO_MODELS:
                _fetch_gso(key, pins, lock)
            elif key in WEB_MODELS:
                _fetch_web(key, pins, lock)
            elif key in ROBOT_MODELS:
                _fetch_mjcf(key, pins, lock)
            else:
                _fetch_polyhaven(key, pins, lock)
            print(f"{key}: ok ({time.time() - t0:.1f} s, {_du(ROOT / ('textures' if key in TEXTURES else key)) / 1e6:.1f} MB)", flush=True)
        except Exception as e:  # keep going; report at the end
            print(f"{key}: FAILED: {e}", file=sys.stderr, flush=True)
            failures.append(key)
        finally:
            shutil.rmtree(ROOT / "_raw" / key, ignore_errors=True)
            shutil.rmtree(ROOT / f".{key}.part", ignore_errors=True)
    raw = ROOT / "_raw"
    if raw.is_dir() and not any(raw.iterdir()):
        raw.rmdir()
    if lock:
        write_lock()
    return failures


def check() -> list[str]:
    """Problems with what is on disk (missing outputs, hashes that differ from the lock)."""
    pins = _read_lock()
    bad = []
    for key in MODELS:
        info_path = ROOT / key / "info.json"
        if model(key) is None:
            bad.append(f"missing {key}")
            continue
        for url, sha in json.loads(info_path.read_text()).get("raw", {}).items():
            if url in pins and pins[url] != sha:
                bad.append(f"{key}: {url} was {sha[:12]}, lock says {pins[url][:12]}")
            elif url not in pins:
                bad.append(f"{key}: {url} not in lock")
    for role in TEXTURES:
        meta = ROOT / "textures" / f"{role}.json"
        if texture(role) is None or not meta.is_file():
            bad.append(f"missing texture {role}")
            continue
        m = json.loads(meta.read_text())
        if m.get("id") != TEXTURES[role]:
            bad.append(f"texture {role} is {m.get('id')}, want {TEXTURES[role]}")
        for url, sha in m.get("raw", {}).items():
            if pins.get(url) != sha:
                bad.append(f"texture {role}: {url} differs from lock or is not in it")
    return bad


def write_lock() -> Path:
    """Rewrite library.lock.json from the raw hashes recorded at conversion time."""
    pins: dict[str, str] = {}
    for key in MODELS:
        p = ROOT / key / "info.json"
        if p.is_file():
            pins.update(json.loads(p.read_text()).get("raw", {}))
    for role in TEXTURES:
        p = ROOT / "textures" / f"{role}.json"
        if p.is_file():
            pins.update(json.loads(p.read_text()).get("raw", {}))
    body = {
        "comment": "SHA-256 of every raw file homesim.library downloads (url -> sha256). "
                   "Rewrite with: python -m homesim.library --lock",
        "gso_commit": GSO_COMMIT,
        "files": dict(sorted(pins.items())),
    }
    tmp = LOCK_PATH.with_suffix(".json.part")
    tmp.write_text(json.dumps(body, indent=1) + "\n")
    tmp.replace(LOCK_PATH)
    return LOCK_PATH


# ---------------------------------------------------------------- downloading


def _texture_id(role: str) -> str | None:
    try:
        return json.loads((ROOT / "textures" / f"{role}.json").read_text()).get("id")
    except (OSError, ValueError):
        return None


def _read_lock() -> dict[str, str]:
    try:
        return dict(json.loads(LOCK_PATH.read_text())["files"])
    except (OSError, ValueError, KeyError):
        return {}


def _free_mb() -> float:
    p = ROOT
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free / 2**20


def _du(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.is_dir() else 0


def _get(url: str, tries: int = 3) -> bytes:
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read()
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(2.0 * (i + 1))
    raise AssertionError


def _get_json(url: str) -> dict:
    return json.loads(_get(url))


def _download(url: str, dest: Path, pins: dict[str, str], lock: bool, raw: dict[str, str],
              md5: str | None = None) -> Path:
    """Fetch url to dest (temp file + rename), check md5/lock, record its sha256 in raw."""
    data = _get(url)
    if md5 and hashlib.md5(data).hexdigest() != md5:
        raise RuntimeError(f"{url}: md5 mismatch against the Poly Haven API")
    sha = hashlib.sha256(data).hexdigest()
    want = pins.get(url)
    if want and want != sha:
        if not lock:
            raise RuntimeError(f"{url}: sha256 {sha[:12]} differs from lock {want[:12]}; refusing it")
        print(f"  note: {url} changed upstream (lock {want[:12]} -> {sha[:12]})", file=sys.stderr)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    raw[url] = sha
    return dest


def _publish(stage: Path, final: Path) -> None:
    """Atomically replace final with the fully written stage directory."""
    if final.exists():
        old = final.with_name(final.name + ".old")
        shutil.rmtree(old, ignore_errors=True)
        final.replace(old)
        stage.replace(final)
        shutil.rmtree(old, ignore_errors=True)
    else:
        stage.replace(final)


def _stage(key: str) -> Path:
    stage = ROOT / f".{key}.part"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    return stage


def _fetch_polyhaven(key: str, pins: dict[str, str], lock: bool) -> None:
    info = _get_json(f"{PH_API}/info/{key}")
    files = _get_json(f"{PH_API}/files/{key}")
    entry = files["gltf"]["1k"]["gltf"]
    rawdir = ROOT / "_raw" / key
    raw: dict[str, str] = {}
    gltf_path = _download(entry["url"], rawdir / Path(urllib.parse.urlparse(entry["url"]).path).name,
                          pins, lock, raw, entry.get("md5"))
    g = json.loads(gltf_path.read_text())
    include = entry.get("include", {})

    # The buffers, and only the images used as base colour.
    wanted = [b["uri"] for b in g.get("buffers", []) if not b.get("uri", "data:").startswith("data:")]
    mats = [_material(g, i) for i in range(len(g.get("materials", [])))]
    wanted += sorted({m["image"] for m in mats if m["image"] and not m["image"].startswith("data:")})
    for uri in wanted:
        rel = urllib.parse.unquote(uri)
        inc = include.get(rel)
        if inc is None:
            raise RuntimeError(f"{rel} is not in the Poly Haven file list")
        _download(inc["url"], rawdir / rel, pins, lock, raw, inc.get("md5"))
    # Alpha masks for alpha-tested (MASK) materials such as leaves: a 1k jpg per material.
    alpha_files: dict[str, Path] = {}
    for m in mats:
        if m["alpha_mode"] == "MASK" and m["image"]:
            name = Path(urllib.parse.unquote(m["image"])).name.replace("_diff_", "_alpha_")
            for v in files.values():
                url = (v.get("1k", {}).get("jpg", {}) if isinstance(v, dict) else {}).get("url", "")
                if isinstance(url, str) and url.endswith("/" + name):
                    md5 = v["1k"]["jpg"].get("md5")
                    alpha_files[m["image"]] = _download(url, rawdir / "alpha" / name, pins, lock, raw, md5)

    split = SPLIT_BY_NODE.get(key, ())
    gltf, bufs = _read_gltf(gltf_path)

    def image_of(m: dict) -> tuple[Path, Path | None] | None:
        if not m["image"] or m["image"].startswith("data:"):
            return None
        return gltf_path.parent / urllib.parse.unquote(m["image"]), alpha_files.get(m["image"])

    parts = _gltf_parts(_gltf_meshes(gltf, bufs), mats, image_of,
                        lambda node, path: node if node in split else "")
    px = TEX_PX if key in LARGE else SMALL_TEX_PX
    _write_model(key, parts, px, {
        "source": f"https://polyhaven.com/a/{key}",
        "license": CC0,
        "origin": "polyhaven",
        "name": info.get("name", key),
        "authors": sorted(info.get("authors", {})),
        "dimensions_mm": info.get("dimensions"),
        "raw": raw,
    })


def _fetch_gso(key: str, pins: dict[str, str], lock: bool) -> None:
    rawdir = ROOT / "_raw" / key
    raw: dict[str, str] = {}
    obj = _download(f"{GSO_BASE}/{key}/model.obj", rawdir / "model.obj", pins, lock, raw)
    png = _download(f"{GSO_BASE}/{key}/texture.png", rawdir / "texture.png", pins, lock, raw)
    P, UV, N, F = _read_obj(obj)  # already Z-up, metres, OBJ V convention
    _write_model(key, [dict(name="material_0", P=P, UV=UV, N=N, F=F, rgba=[1.0, 1.0, 1.0, 1.0],
                            image=(png, None), alpha_mode="OPAQUE", double_sided=False, nodes=["model"])],
                 SMALL_TEX_PX, {
        "source": f"https://github.com/kevinzakka/mujoco_scanned_objects/tree/{GSO_COMMIT}/models/{key}",
        "license": CC_BY,
        "origin": "google_scanned_objects",
        "name": key.replace("_", " "),
        "authors": ["Google Research (Scanned Objects)"],
        "raw": raw,
    })


def _fetch_web(key: str, pins: dict[str, str], lock: bool) -> None:
    import re

    spec = WEB_MODELS[key]
    rawdir = ROOT / "_raw" / key
    raw: dict[str, str] = {}
    src = _download(spec["url"], rawdir / "model.glb", pins, lock, raw)
    g, bufs = _read_gltf(src)
    mats = [_material(g, i) for i in range(len(g.get("materials", [])))]
    images: dict[int, Path] = {}
    for m in mats:
        i = m["image_index"]
        if i is not None and i not in images:
            images[i] = rawdir / f"image_{i}"
            images[i].write_bytes(_image_bytes(g, bufs, i, src.parent))
    keep = re.compile(spec["keep"]) if spec.get("keep") else None
    drop = re.compile(spec["drop"]) if spec.get("drop") else None
    groups = [(label, re.compile(rx)) for label, rx in spec.get("groups", [])]

    def group_of(node: str, path: str) -> str | None:
        if (drop and drop.search(path)) or (keep and not keep.search(path)):
            return None
        return next((label for label, rx in groups if rx.search(path)), "")

    parts = _gltf_parts(_gltf_meshes(g, bufs), mats,
                        lambda m: (images[m["image_index"]], None) if m["image_index"] in images else None,
                        group_of)
    scale = _place(parts, spec)
    for edit in spec.get("edits", []):
        _edit(parts, *edit)
    if spec.get("screen"):
        label, role = spec["screen"]
        if texture(role) is None or _texture_id(role) != TEXTURES[role]:
            _fetch_texture(role, pins, lock)
        for p in parts:
            if p["group"] == label:
                lo, hi = p["P"].min(0), p["P"].max(0)
                p["UV"] = np.column_stack([(p["P"][:, 0] - lo[0]) / (hi[0] - lo[0]),
                                           (p["P"][:, 2] - lo[2]) / (hi[2] - lo[2])])
                p.update(image=(texture(role), None), rgba=[1.0, 1.0, 1.0, 1.0], name=role,
                         alpha_mode="OPAQUE")
    _write_model(key, parts, spec.get("px", TEX_PX), {
        "source": spec["page"],
        "license": spec["license"],
        "origin": spec.get("origin", "objaverse"),
        "name": spec["name"],
        "authors": [spec["author"]],
        "author_url": spec.get("author_url"),
        "download": spec["url"],
        "scale_applied": round(scale, 6),
        "yaw_deg": spec.get("yaw", 0.0),
        "changes": "converted to per-material OBJ/PNG, turned Z-up, uniformly scaled and recentred"
                   + (", screen image replaced" if spec.get("screen") else "")
                   + (", handle edits: " + "; ".join(f"{e[0]} {e[1]}" for e in spec["edits"]) if spec.get("edits") else ""),
        "joints": spec.get("joints", {}),
        **({"screen": spec["screen_rect"]} if "screen_rect" in spec else {}),
        "raw": raw,
    })


def _fetch_mjcf(key: str, pins: dict[str, str], lock: bool) -> None:
    import re
    import xml.etree.ElementTree as ET

    spec = ROBOT_MODELS[key]
    base = f"https://raw.githubusercontent.com/{spec['repo']}/{spec['commit']}/"
    rawdir = ROOT / "_raw" / key
    raw: dict[str, str] = {}
    xml_path = _download(base + spec["file"], rawdir / "model.xml", pins, lock, raw)
    mj = ET.parse(xml_path).getroot()
    comp = mj.find("compiler")
    comp = comp.attrib if comp is not None else {}
    unit = 1.0 if comp.get("angle", "degree") == "radian" else np.pi / 180.0
    seq = comp.get("eulerseq", "xyz")
    meshdir = spec["file"].rsplit("/", 1)[0] + "/" + comp.get("meshdir", "").lstrip("./")
    assets = {m.get("name") or Path(m.get("file")).stem: m for m in mj.iter("mesh") if m.get("file")}

    def axis_rot(ax: str, t: float) -> np.ndarray:
        c, s_ = np.cos(t), np.sin(t)
        return {"x": np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]]),
                "y": np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]]),
                "z": np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])}[ax.lower()]

    def frame(el) -> np.ndarray:
        T = np.eye(4)
        T[:3, 3] = [float(v) for v in el.get("pos", "0 0 0").split()]
        if el.get("quat"):
            w, x, y, z = (float(v) for v in el.get("quat").split())
            n = (w * w + x * x + y * y + z * z) ** 0.5
            w, x, y, z = w / n, x / n, y / n, z / n
            T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
        elif el.get("euler"):
            R = np.eye(3)
            for ax, t in zip(seq, (float(v) * unit for v in el.get("euler").split())):
                # lower case: axes move with the frame (post-multiply); upper case: fixed axes
                R = R @ axis_rot(ax, t) if ax.islower() else axis_rot(ax, t) @ R
            T[:3, :3] = R
        return T

    root = next(b for b in mj.iter("body") if b.get("name") == spec["root"])
    wheel_of = {body: label for label, body in spec["groups"].items()}
    meshes: dict[str, tuple] = {}
    chunks: dict[tuple[str, tuple], list] = {}
    joint_info: dict[str, dict] = {}

    def walk(body, T: np.ndarray, label: str) -> None:
        label = wheel_of.get(body.get("name"), label)
        if body.get("name") in wheel_of:
            j = body.find("joint")
            if j is not None and j.get("type", "hinge") == "hinge":
                pos = T[:3, :3] @ np.array([float(v) for v in j.get("pos", "0 0 0").split()]) + T[:3, 3]
                ax = T[:3, :3] @ np.array([float(v) for v in j.get("axis", "0 0 1").split()])
                joint_info[label] = {"type": "hinge", "mjcf_joint": j.get("name"), "pos": pos,
                                     "axis": ax / np.linalg.norm(ax)}
        for g in body.findall("geom"):
            if g.get("mesh") is None:
                continue
            asset = assets[g.get("mesh")]
            fname = Path(asset.get("file")).name
            fname = spec["same_mesh"].get(fname, fname)
            if fname not in meshes:
                path = _download(base + meshdir + fname, rawdir / "meshes" / fname, pins, lock, raw)
                meshes[fname] = _read_stl(path)
            P, F = meshes[fname]
            scale = np.array([float(v) for v in asset.get("scale", "1 1 1").split()])
            G = T @ frame(g)
            if np.prod(scale) < 0:
                F = F[:, [0, 2, 1]]
            rgba = next(c for rx, c in spec["colors"] if re.search(rx, fname))
            chunks.setdefault((label, tuple(rgba)), []).append(((P * scale) @ G[:3, :3].T + G[:3, 3], F, body.get("name")))
        for child in body.findall("body"):
            walk(child, T @ frame(child), label)

    walk(root, np.eye(4), "")
    # Model frame: the root body's frame moved down so the wheels stand on z = 0.
    shift = np.array([0.0, 0.0, -min(P[:, 2].min() for c in chunks.values() for P, _, _ in c)])
    parts = []
    for (lab, rgba), cs in sorted(chunks.items()):
        P, _, _, F = _concat([(P + shift, None, None, F) for P, F, _ in cs])
        parts.append(dict(name=lab or "body", P=P, UV=None, N=None, F=F, rgba=list(rgba), image=None,
                          alpha_mode="OPAQUE", double_sided=False, nodes=sorted({n for _, _, n in cs}),
                          group=lab))
    _write_model(key, parts, SMALL_TEX_PX, {
        "source": f"https://github.com/{spec['repo']}/tree/{spec['commit']}/{spec['file'].rsplit('/', 1)[0]}",
        "license": spec["license"],
        "origin": "github",
        "name": spec["name"],
        "authors": [spec["author"]],
        "commit": spec["commit"],
        "frame": f"body '{spec['root']}' of {spec['file']}, moved by {shift.round(6).tolist()}",
        "joints": {k: {"type": v["type"], "mjcf_joint": v["mjcf_joint"],
                       "pos": (v["pos"] + shift).round(5).tolist(), "axis": np.round(v["axis"], 5).tolist()}
                   for k, v in sorted(joint_info.items())},
        "changes": "visual meshes of the base subtree only, placed at joint angle 0, welded, "
                   "coloured, decimated to the triangle budget, converted to OBJ",
        "raw": raw,
    })


def _edit(parts: list[dict], op: str, material: str, lo: tuple, hi: tuple, *args) -> None:
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    hits = 0
    for p in parts:
        if p["name"] != material:
            continue
        comp = _components(p["P"], p["F"])
        sel = np.zeros(len(p["P"]), bool)
        for c in np.unique(comp):
            m = comp == c
            centre = (p["P"][m].min(0) + p["P"][m].max(0)) / 2
            if np.all(centre >= lo) and np.all(centre <= hi):
                sel |= m
                hits += 1
        fsel = sel[p["F"][:, 0]]
        if op == "drop":
            keep = np.unique(p["F"][~fsel])
            remap = np.full(len(p["P"]), -1)
            remap[keep] = np.arange(len(keep))
            p["F"] = remap[p["F"][~fsel]]
            for k in ("P", "UV", "N"):
                if p[k] is not None:
                    p[k] = p[k][keep]
        elif op == "mirror_y":
            (y0,) = args
            n = len(p["P"])
            P2 = p["P"].copy()
            P2[:, 1] = 2 * y0 - P2[:, 1]
            p["P"] = np.concatenate([p["P"], P2])
            if p["UV"] is not None:
                p["UV"] = np.concatenate([p["UV"], p["UV"]])
            if p["N"] is not None:
                N2 = p["N"].copy()
                N2[:, 1] *= -1
                p["N"] = np.concatenate([p["N"], N2])
            p["F"] = np.concatenate([p["F"], p["F"][fsel][:, [0, 2, 1]] + n])
        else:
            raise ValueError(f"unknown edit {op}")
    if not hits:
        raise RuntimeError(f"edit {op} on {material} matched nothing")


def _read_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Binary or ASCII STL -> welded (P, F)."""
    data = path.read_bytes()
    n = struct.unpack_from("<I", data, 80)[0] if len(data) >= 84 else -1
    if len(data) == 84 + 50 * n:
        rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                            count=n, offset=84)
        V = rec["v"].reshape(-1, 3).astype(np.float64)
    else:
        V = np.array([[float(x) for x in line.split()[1:4]] for line in data.decode("ascii", "replace").splitlines()
                      if line.strip().startswith("vertex")])
    P, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    F = inv.reshape(-1, 3)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    return P, F


def _place(parts: list[dict], spec: dict) -> float:
    """Turn about +Z by spec['yaw'], scale to spec['height'] (or 'width'), centre x/y, floor at z=0."""
    yaw = np.radians(spec.get("yaw", 0.0))
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    for p in parts:
        p["P"] = p["P"] @ R.T
        if p["N"] is not None:
            p["N"] = p["N"] @ R.T
    lo = np.min([p["P"].min(0) for p in parts], axis=0)
    hi = np.max([p["P"].max(0) for p in parts], axis=0)
    if "height" in spec:
        k = spec["height"] / (hi[2] - lo[2])
    elif "width" in spec:
        k = spec["width"] / (hi[0] - lo[0])
    else:
        k = spec.get("scale", 1.0)
    shift = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    for p in parts:
        p["P"] = (p["P"] - shift) * k
    return float(k)


def _fetch_texture(role: str, pins: dict[str, str], lock: bool) -> None:
    tid = TEXTURES[role]
    info = _get_json(f"{PH_API}/info/{tid}")
    files = _get_json(f"{PH_API}/files/{tid}")
    pic = PICTURES.get(role)
    entry = files["tonemapped"] if pic else files["Diffuse"]["1k"]["jpg"]
    raw: dict[str, str] = {}
    src = _download(entry["url"], ROOT / "_raw" / role / Path(urllib.parse.unquote(entry["url"])).name,
                    pins, lock, raw, entry.get("md5"))
    out = ROOT / "textures"
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f".{role}.png.part"
    if pic:
        _save_crop(src, tmp, pic)
    else:
        _save_png(src, None, tmp, TEX_PX, "OPAQUE")
    dims = info.get("dimensions") or []
    meta = {
        "role": role, "id": tid, "name": info.get("name", tid),
        "source": f"https://polyhaven.com/a/{tid}", "license": CC0,
        "authors": sorted(info.get("authors", {})),
        "size_m": [round(d / 1000.0, 4) for d in dims][:2],  # real-world width/height the image covers
        "raw": raw,
    }
    if pic:
        meta.update(kind="photo", crop=pic)
    tmp.replace(out / f"{role}.png")
    (out / f"{role}.json").write_text(json.dumps(meta, indent=1) + "\n")


# ---------------------------------------------------------------- glTF


_CTYPE = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
_DEFAULT_MAT = {"name": "default", "rgba": (1.0, 1.0, 1.0, 1.0), "image": None, "image_index": None, "texcoord": 0,
                "transform": None, "alpha_mode": "OPAQUE", "double_sided": False}
_SUPPORTED_EXT = {"KHR_texture_transform", "KHR_materials_pbrSpecularGlossiness", "KHR_mesh_quantization",
                  "KHR_materials_emissive_strength", "KHR_materials_clearcoat", "KHR_materials_specular",
                  "KHR_materials_ior", "KHR_materials_transmission", "KHR_materials_volume", "KHR_materials_unlit"}


def _material(g: dict, i: int) -> dict:
    m = g["materials"][i]
    pbr = m.get("pbrMetallicRoughness", {})
    factor = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
    tex = pbr.get("baseColorTexture")
    sg = m.get("extensions", {}).get("KHR_materials_pbrSpecularGlossiness")
    if tex is None and sg:
        tex = sg.get("diffuseTexture")
        factor = sg.get("diffuseFactor", factor)
    image, src = None, None
    if tex is not None:
        t = g["textures"][tex["index"]]
        src = t.get("source")
        if src is None:  # e.g. EXT_texture_webp / KHR_texture_basisu only
            src = next(iter(t.get("extensions", {}).values()), {}).get("source")
        if src is not None:
            im = g["images"][src]
            image = im.get("uri") or f"#image{src}"
    return {
        "name": m.get("name", f"material_{i}"),
        "rgba": tuple(float(c) for c in factor),
        "image": image,
        "image_index": src,
        "texcoord": (tex or {}).get("texCoord", 0),
        "transform": (tex or {}).get("extensions", {}).get("KHR_texture_transform"),
        "alpha_mode": m.get("alphaMode", "OPAQUE"),
        "double_sided": bool(m.get("doubleSided", False)),
    }


def _buffers(path: Path, g: dict) -> list[bytes]:
    out = []
    for b in g.get("buffers", []):
        uri = b.get("uri", "")
        if uri.startswith("data:"):
            out.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            out.append((path.parent / urllib.parse.unquote(uri)).read_bytes())
    return out


def _accessor(g: dict, bufs: list[bytes], i: int) -> np.ndarray:
    a = g["accessors"][i]
    dt = np.dtype(_CTYPE[a["componentType"]]).newbyteorder("<")
    n, count = _NCOMP[a["type"]], a["count"]
    if "bufferView" in a:
        bv = g["bufferViews"][a["bufferView"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride") or dt.itemsize * n
        arr = np.ndarray((count, n), dtype=dt, buffer=bufs[bv["buffer"]], offset=off,
                         strides=(stride, dt.itemsize)).copy()
    else:
        arr = np.zeros((count, n), dtype=dt)
    sp = a.get("sparse")
    if sp:
        ia, va = sp["indices"], sp["values"]
        ibv, vbv = g["bufferViews"][ia["bufferView"]], g["bufferViews"][va["bufferView"]]
        idt = np.dtype(_CTYPE[ia["componentType"]]).newbyteorder("<")
        idx = np.frombuffer(bufs[ibv["buffer"]], idt, sp["count"], ibv.get("byteOffset", 0) + ia.get("byteOffset", 0))
        vals = np.frombuffer(bufs[vbv["buffer"]], dt, sp["count"] * n, vbv.get("byteOffset", 0) + va.get("byteOffset", 0))
        arr[idx.astype(np.int64)] = vals.reshape(-1, n)
    if a.get("normalized") and dt.kind in "iu":
        info = np.iinfo(dt)
        arr = np.maximum(arr.astype(np.float64) / info.max, -1.0)
    return arr.astype(np.float64) if dt.kind == "f" or a.get("normalized") else arr


def _node_matrix(n: dict) -> np.ndarray:
    if "matrix" in n:
        return np.array(n["matrix"], dtype=np.float64).reshape(4, 4).T  # column-major
    t = np.array(n.get("translation", [0, 0, 0]), dtype=np.float64)
    x, y, z, w = n.get("rotation", [0, 0, 0, 1])
    r = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    s = np.array(n.get("scale", [1, 1, 1]), dtype=np.float64)
    m = np.eye(4)
    m[:3, :3] = r * s
    m[:3, 3] = t
    return m


def _triangles(mode: int, idx: np.ndarray) -> np.ndarray:
    if mode == 4:
        return idx[: len(idx) // 3 * 3].reshape(-1, 3)
    if mode == 5:  # strip
        tris = [(idx[i], idx[i + 1], idx[i + 2]) if i % 2 == 0 else (idx[i + 1], idx[i], idx[i + 2])
                for i in range(len(idx) - 2)]
        return np.array(tris, dtype=np.int64).reshape(-1, 3)
    if mode == 6:  # fan
        return np.array([(idx[0], idx[i], idx[i + 1]) for i in range(1, len(idx) - 1)], dtype=np.int64).reshape(-1, 3)
    return np.zeros((0, 3), dtype=np.int64)  # points / lines: nothing to draw


def _gltf_meshes(g: dict, bufs: list[bytes]) -> list:
    """[(node name, node path, material index | None, P, UV, N, F)] with transforms baked, glTF frame."""
    missing = set(g.get("extensionsRequired", [])) - _SUPPORTED_EXT
    if missing:
        raise RuntimeError(f"unsupported glTF extensions: {sorted(missing)}")
    mats = [_material(g, i) for i in range(len(g.get("materials", [])))]
    scene = g.get("scenes", [{}])[g.get("scene", 0)] if g.get("scenes") else {"nodes": list(range(len(g.get("nodes", []))))}
    out = []

    def visit(ni: int, parent: np.ndarray, ppath: str) -> None:
        node = g["nodes"][ni]
        world = parent @ _node_matrix(node)
        name = node.get("name", f"node_{ni}")
        path = f"{ppath}/{name}"
        if "mesh" in node:
            lin = world[:3, :3]
            nrm_m = np.linalg.inv(lin).T
            flip = np.linalg.det(lin) < 0
            for prim in g["meshes"][node["mesh"]]["primitives"]:
                at = prim["attributes"]
                P = _accessor(g, bufs, at["POSITION"]).astype(np.float64)
                count = len(P)
                idx = (_accessor(g, bufs, prim["indices"]).reshape(-1).astype(np.int64)
                       if "indices" in prim else np.arange(count, dtype=np.int64))
                F = _triangles(prim.get("mode", 4), idx)
                if len(F) == 0:
                    continue
                if flip:
                    F = F[:, [0, 2, 1]]
                mi = prim.get("material")
                m = mats[mi] if mi is not None else _DEFAULT_MAT
                uv_key = f"TEXCOORD_{m['texcoord']}"
                UV = _accessor(g, bufs, at[uv_key]).astype(np.float64)[:, :2] if uv_key in at else None
                if UV is not None and m["transform"]:
                    UV = _uv_transform(UV, m["transform"])
                N = _accessor(g, bufs, at["NORMAL"]).astype(np.float64) if "NORMAL" in at else None
                P = P @ lin.T + world[:3, 3]
                if N is not None:
                    N = N @ nrm_m.T
                    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
                out.append((name, path, mi, P, UV, N, F))
        for c in node.get("children", []):
            visit(c, world, path)

    for ni in scene.get("nodes", []):
        visit(ni, np.eye(4), "")
    return out


def _gltf_parts(meshes: list, mats: list[dict], image_of, group_of) -> list[dict]:
    """Group primitives into parts by (group label, material) and turn them Z-up.

    group_of(node name, node path) gives the label ("" = main body) or None to drop it.
    """
    groups: dict[tuple[str, int], list] = {}
    nodes: dict[tuple[str, int], list[str]] = {}
    for node, path, mi, P, UV, N, F in meshes:
        label = group_of(node, path)
        if label is None:
            continue
        gk = (label, -1 if mi is None else mi)
        groups.setdefault(gk, []).append((P, UV, N, F))
        nodes.setdefault(gk, []).append(node)
    parts = []
    for gk in sorted(groups):
        mi = None if gk[1] < 0 else gk[1]
        P, UV, N, F = _concat(groups[gk])
        P = P @ _YUP_TO_ZUP.T
        N = None if N is None else N @ _YUP_TO_ZUP.T
        if UV is not None:
            UV = np.column_stack([UV[:, 0], 1.0 - UV[:, 1]])  # glTF V (top-left) -> OBJ V (bottom-left)
        m = mats[mi] if mi is not None else _DEFAULT_MAT
        image = image_of(m) if UV is not None else None
        parts.append(dict(name=m["name"], P=P, UV=UV, N=N, F=F, rgba=list(m["rgba"]),
                          image=image, alpha_mode=m["alpha_mode"], double_sided=m["double_sided"],
                          nodes=sorted(set(nodes[gk])), group=gk[0]))
    return parts


def _read_gltf(path: Path) -> tuple[dict, list[bytes]]:
    """A .gltf (JSON + external/data buffers) or a binary .glb: the JSON and its buffers."""
    data = path.read_bytes()
    if data[:4] != b"glTF":
        g = json.loads(data)
        return g, _buffers(path, g)
    _, version, length = struct.unpack_from("<4sII", data, 0)
    if version != 2:
        raise RuntimeError(f"GLB version {version} is not supported")
    off, g, bin_chunk = 12, None, b""
    while off + 8 <= min(length, len(data)):
        clen, ctype = struct.unpack_from("<II", data, off)
        chunk = data[off + 8: off + 8 + clen]
        if ctype == 0x4E4F534A:  # JSON
            g = json.loads(chunk)
        elif ctype == 0x004E4942:  # BIN
            bin_chunk = chunk
        off += 8 + clen
    if g is None:
        raise RuntimeError("GLB has no JSON chunk")
    bufs = []
    for b in g.get("buffers", []):
        uri = b.get("uri")
        if uri is None:
            bufs.append(bin_chunk)
        elif uri.startswith("data:"):
            bufs.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            bufs.append((path.parent / urllib.parse.unquote(uri)).read_bytes())
    return g, bufs


def _image_bytes(g: dict, bufs: list[bytes], index: int, base: Path) -> bytes:
    im = g["images"][index]
    if "bufferView" in im:
        bv = g["bufferViews"][im["bufferView"]]
        o = bv.get("byteOffset", 0)
        return bufs[bv["buffer"]][o: o + bv["byteLength"]]
    uri = im.get("uri", "")
    if uri.startswith("data:"):
        return base64.b64decode(uri.split(",", 1)[1])
    return (base / urllib.parse.unquote(uri)).read_bytes()


def _uv_transform(uv: np.ndarray, t: dict) -> np.ndarray:
    ox, oy = t.get("offset", [0.0, 0.0])
    sx, sy = t.get("scale", [1.0, 1.0])
    r = t.get("rotation", 0.0)
    c, s = np.cos(r), np.sin(r)
    u = uv[:, 0] * sx
    v = uv[:, 1] * sy
    return np.column_stack([c * u + s * v + ox, -s * u + c * v + oy])


def _concat(chunks: list) -> tuple:
    Ps, UVs, Ns, Fs, base = [], [], [], [], 0
    has_uv = all(c[1] is not None for c in chunks)
    has_n = all(c[2] is not None for c in chunks)
    for P, UV, N, F in chunks:
        Ps.append(P)
        UVs.append(UV)
        Ns.append(N)
        Fs.append(F + base)
        base += len(P)
    return (np.concatenate(Ps), np.concatenate(UVs) if has_uv else None,
            np.concatenate(Ns) if has_n else None, np.concatenate(Fs))


# ---------------------------------------------------------------- OBJ in/out


def _read_obj(path: Path) -> tuple:
    """Parse an OBJ into unified vertices (P, UV, N, F); polygons are fanned into triangles."""
    vs, vts, vns, corners = [], [], [], []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                vs.append(line.split()[1:4])
            elif line.startswith("vt "):
                vts.append(line.split()[1:3])
            elif line.startswith("vn "):
                vns.append(line.split()[1:4])
            elif line.startswith("f "):
                toks = line.split()[1:]
                poly = []
                for tok in toks:
                    s = tok.split("/")
                    poly.append((int(s[0]), int(s[1]) if len(s) > 1 and s[1] else 0,
                                 int(s[2]) if len(s) > 2 and s[2] else 0))
                for i in range(1, len(poly) - 1):
                    corners.extend((poly[0], poly[i], poly[i + 1]))
    v = np.array(vs, dtype=np.float64)
    vt = np.array(vts, dtype=np.float64).reshape(-1, 2)
    vn = np.array(vns, dtype=np.float64).reshape(-1, 3)
    c = np.array(corners, dtype=np.int64).reshape(-1, 3)
    for col, n in ((0, len(v)), (1, len(vt)), (2, len(vn))):  # 1-based / negative -> 0-based
        x = c[:, col]
        c[:, col] = np.where(x < 0, x + n, x - 1)
    uniq, inv = np.unique(c, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    P = v[uniq[:, 0]]
    UV = vt[uniq[:, 1]] if len(vt) and (uniq[:, 1] >= 0).all() else None
    N = vn[uniq[:, 2]] if len(vn) and (uniq[:, 2] >= 0).all() else None
    return P, UV, N, inv.reshape(-1, 3)


def _write_obj(path: Path, P: np.ndarray, UV: np.ndarray | None, N: np.ndarray | None, F: np.ndarray) -> None:
    """Write triangles with shared (deduplicated) v / vt / vn pools and per-corner indices."""
    def pool(a: np.ndarray, decimals: int) -> tuple[np.ndarray, np.ndarray]:
        r = np.round(a, decimals) + 0.0  # + 0.0 turns -0.0 into 0.0
        u, inv = np.unique(r, axis=0, return_inverse=True)
        return u, inv.reshape(-1)

    pu, pi = pool(P, 5)
    cols = [pi[F]]
    buf = io.StringIO()
    buf.write("# homesim.library: Z-up, metres, OBJ texture convention\n")
    np.savetxt(buf, pu, fmt="v %.5f %.5f %.5f")
    if UV is not None:
        tu, ti = pool(UV, 5)
        np.savetxt(buf, tu, fmt="vt %.5f %.5f")
        cols.append(ti[F])
    if N is not None:
        nu, ni = pool(N, 3)
        np.savetxt(buf, nu, fmt="vn %.3f %.3f %.3f")
        cols.append(ni[F])
    idx = np.stack(cols, axis=2) + 1  # (faces, 3 corners, k)
    corner = {(False, False): "%d", (True, False): "%d/%d", (False, True): "%d//%d", (True, True): "%d/%d/%d"}
    fmt = "f " + " ".join([corner[(UV is not None, N is not None)]] * 3)
    np.savetxt(buf, idx.reshape(len(F), -1), fmt=fmt)
    path.write_text(buf.getvalue())


def _components(P: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Connected-component id per vertex (vertices at the same position count as joined)."""
    _, weld = np.unique(np.round(P, 6), axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    parent = np.arange(int(weld.max()) + 1)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in weld[F].tolist():
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[rc] = ra
    roots = np.array([find(i) for i in range(len(parent))])
    return roots[weld]


def _vertex_normals(P: np.ndarray, F: np.ndarray) -> np.ndarray:
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])  # area-weighted
    N = np.zeros_like(P)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def _decimate(P: np.ndarray, UV: np.ndarray | None, F: np.ndarray, target: int) -> tuple:
    """Vertex clustering on (component, position, uv) cells: separate pieces (leaves) are
    never welded together, and texture seams are not merged."""
    lo = P.min(0)
    ext = float((P.max(0) - lo).max()) or 1.0
    comp = _components(P, F)[:, None]

    def cluster(h: float):
        keys = [comp, np.floor((P - lo) / h).astype(np.int64)]
        if UV is not None:
            keys.append(np.floor(UV / (2.0 * h / ext)).astype(np.int64))
        _, inv = np.unique(np.concatenate(keys, axis=1), axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        f = inv[F]
        keep = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
        return inv, f[keep]

    a, b = ext * 1e-4, ext * 0.05
    best = None
    for _ in range(24):
        h = (a * b) ** 0.5
        inv, f = cluster(h)
        if len(f) > target:
            a = h
        else:
            b, best = h, (inv, f)
        if b / a < 1.02:
            break
    if best is None:
        best = cluster(b)
    inv, f = best
    n = int(inv.max()) + 1
    cnt = np.bincount(inv, minlength=n)[:, None]
    P2 = np.stack([np.bincount(inv, P[:, i], n) for i in range(3)], 1) / cnt
    UV2 = None if UV is None else np.stack([np.bincount(inv, UV[:, i], n) for i in range(2)], 1) / cnt
    f = np.unique(np.sort(f, axis=1), axis=0, return_index=True)[1]
    return P2, UV2, best[1][np.sort(f)]


# ---------------------------------------------------------------- textures and output


def _save_crop(src: Path, dest: Path, pic: dict) -> None:
    """A width x 9/16 crop of an equirectangular photo, resized to pic['size'], as PNG."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None  # tonemapped panoramas are 8k x 4k
    with Image.open(src) as im:
        W, H = im.size
        tw, th = pic["size"]
        w = int(round(W * pic["width"]))
        h = int(round(w * th / tw))
        x0 = int(round(pic["centre"][0] * W - w / 2))
        y0 = int(round(pic["centre"][1] * H - h / 2))
        if x0 < 0 or y0 < 0 or x0 + w > W or y0 + h > H:
            raise RuntimeError(f"crop {pic} falls outside the {W}x{H} image")
        im.convert("RGB").crop((x0, y0, x0 + w, y0 + h)).resize((tw, th), Image.LANCZOS).save(dest, format="PNG")


def _save_png(src: Path, alpha: Path | None, dest: Path, max_px: int, alpha_mode: str) -> None:
    from PIL import Image

    im = Image.open(src)
    im.load()
    has_alpha = alpha is not None or (alpha_mode != "OPAQUE" and "A" in im.getbands())
    im = im.convert("RGBA" if has_alpha else "RGB")
    if alpha is not None:
        a = Image.open(alpha).convert("L").resize(im.size, Image.LANCZOS)
        im.putalpha(a.point(lambda x: 255 if x >= 128 else 0))
    if max(im.size) > max_px:
        s = max_px / max(im.size)
        size = (max(1, round(im.width * s)), max(1, round(im.height * s)))
        if has_alpha:  # keep the mask binary after resampling
            rgb = im.convert("RGB").resize(size, Image.LANCZOS)
            a = im.getchannel("A").resize(size, Image.LANCZOS).point(lambda x: 255 if x >= 128 else 0)
            rgb.putalpha(a)
            im = rgb
        else:
            im = im.resize(size, Image.LANCZOS)
    im.save(dest, format="PNG", optimize=True)


def _write_model(key: str, parts: list[dict], px: int, meta: dict) -> None:
    # MuJoCo culls back faces, so alpha-masked double-sided cards (leaves) get an explicit
    # back side; they count twice towards the triangle budget.
    def doubled(p: dict) -> bool:
        return p["alpha_mode"] == "MASK" and p["double_sided"]

    total = sum(len(p["F"]) * (2 if doubled(p) else 1) for p in parts)
    if total > MAX_TRIS:
        target = int(MAX_TRIS * 0.66)
        print(f"  {key}: {total} triangles, decimating to ~{target}", flush=True)
        for p in parts:
            share = max(200, int(target * len(p["F"]) / total))
            if len(p["F"]) > share:
                p["P"], p["UV"], p["F"] = _decimate(p["P"], p["UV"], p["F"], share)
                if p["N"] is not None:  # parts without normals keep MuJoCo's sharp-edge-aware ones
                    p["N"] = _vertex_normals(p["P"], p["F"])
        meta["decimated_from"] = total
    for p in parts:
        if doubled(p):
            n = len(p["P"])
            p["P"] = np.concatenate([p["P"], p["P"]])
            p["UV"] = None if p["UV"] is None else np.concatenate([p["UV"], p["UV"]])
            p["N"] = None if p["N"] is None else np.concatenate([p["N"], -p["N"]])
            p["F"] = np.concatenate([p["F"], p["F"][:, [0, 2, 1]] + n])

    stage = _stage(key)
    out_parts, lo, hi = [], np.full(3, np.inf), np.full(3, -np.inf)
    for n, p in enumerate(parts):
        if len(p["F"]) == 0:
            continue
        rgba = list(p["rgba"])
        image = p["image"]
        if p["alpha_mode"] == "BLEND" and (image is None or image[1] is None) and rgba[3] >= 0.999:
            # Glass panes (Blender transmission exported as BLEND): tinted, see-through, untextured.
            image, rgba = None, [0.85, 0.9, 0.95, 0.15]
        obj = f"part_{n}.obj"
        _write_obj(stage / obj, p["P"], p["UV"] if image else None, p["N"], p["F"])
        tex = None
        if image is not None:
            tex = f"part_{n}.png"
            _save_png(image[0], image[1], stage / tex, px, p["alpha_mode"])
        lo, hi = np.minimum(lo, p["P"].min(0)), np.maximum(hi, p["P"].max(0))
        out_parts.append({
            "obj": obj, "texture": tex, "rgba": [round(float(c), 4) for c in rgba],
            "material": p["name"], "group": p.get("group", ""), "nodes": p.get("nodes", []),
            "alpha_mode": p["alpha_mode"], "double_sided": p["double_sided"],
            "triangles": int(len(p["F"])),
        })
    if not out_parts:
        raise RuntimeError("no triangles")
    size = sum((stage / q["obj"]).stat().st_size for q in out_parts)
    if size > MAX_OBJ_BYTES:
        raise RuntimeError(f"converted OBJ is {size / 1e6:.1f} MB (> {MAX_OBJ_BYTES / 1e6:.0f} MB)")
    info = {
        "key": key,
        "source": meta.pop("source"),
        "license": meta.pop("license"),
        "parts": out_parts,
        "bounds": [[round(float(x), 5) for x in lo], [round(float(x), 5) for x in hi]],
        "triangles": int(sum(q["triangles"] for q in out_parts)),
        "texture_px": px,
        **meta,
    }
    (stage / "info.json").write_text(json.dumps(info, indent=1) + "\n")
    _publish(stage, ROOT / key)


# ---------------------------------------------------------------- CLI


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help="comma-separated model keys and/or texture roles")
    ap.add_argument("--check", action="store_true", help="verify what is on disk, download nothing")
    ap.add_argument("--lock", action="store_true", help="fetch what is missing, then rewrite library.lock.json")
    a = ap.parse_args()
    if a.check:
        bad = check()
        print("library: ok" if not bad else "library:\n  " + "\n  ".join(bad))
        sys.exit(1 if bad else 0)
    keys = [k.strip() for k in a.only.split(",") if k.strip()] if a.only else None
    failed = ensure(keys, lock=a.lock)
    print(f"library: {ROOT} ({_du(ROOT) / 1e6:.1f} MB)")
    if failed:
        print("failed: " + ", ".join(failed), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
