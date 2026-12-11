"""What the home looks like: real models and photo textures from the web.

Every model and texture here comes from `homesim.library` (Poly Haven CC0 and
Google Scanned Objects CC-BY 4.0, downloaded once and pinned by SHA-256; see
assets/NOTICE.md). The physics never depends on them: furniture keeps its
collision boxes from `world.py` and objects keep their simple collision shapes,
so a missing download only changes the look, never the behaviour.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import library

# ----- placements -----


@dataclass
class Piece:
    """One library model placed in the house (its origin at `pos`, turned by `yaw`)."""

    key: str
    pos: tuple[float, float, float]
    yaw: float = 0.0
    scale: float | tuple[float, float, float] = 1.0
    parts: tuple[int, ...] | None = None  # only these parts (None: all)
    hides: tuple[str, ...] = ()  # furniture boxes this model replaces (they stay, unseen, for collisions)


PI = math.pi
CEILING = 2.4

PIECES = [
    # kitchen
    Piece("electric_stove", (3.1, 0.35, 0.0), PI, hides=("stove",)),
    Piece("vintage_electric_kettle", (3.62, 0.3, 0.90), -2.3, hides=("kettle",)),
    Piece("wooden_table_02", (1.2, 2.2, 0.0), hides=("kitchen_table",)),
    Piece("dining_chair_02", (0.36, 1.98, 0.0), PI / 2, hides=("chairs",)),
    Piece("dining_chair_02", (0.36, 2.42, 0.0), PI / 2),
    Piece("wooden_bowl_01", (1.5, 2.33, 0.80), hides=("fruit_bowl",)),
    Piece("potted_plant_02", (3.6, 3.6, 0.0), 0.6, hides=("plant_kitchen",)),
    Piece("modern_ceiling_lamp_01", (1.2, 2.2, CEILING - 1.173)),
    Piece("wall_clock", (3.3, 3.95, 1.85)),
    # living room
    Piece("sofa_02", (9.47, 1.9, 0.0), -PI / 2, hides=("sofa_seat", "sofa_back")),
    Piece("throw_pillows_01", (9.5, 2.4, 0.42), -PI / 2, 0.8),
    Piece("modern_coffee_table_01", (7.8, 1.9, 0.0), hides=("coffee_table",)),
    Piece("modern_wooden_cabinet", (5.17, 3.68, 0.0), 0.0, (0.8, 1.0, 1.0), hides=("tv_stand",)),
    Piece("ClassicConsole_01", (5.8, 0.388, 0.0), PI, hides=("shelf",)),
    Piece("mantel_clock_01", (6.3, 0.22, 0.949), PI),
    Piece("ArmChair_01", (9.0, 0.5, 0.0), PI, hides=("armchair",)),
    Piece("potted_plant_01", (9.6, 3.6, 0.014), 2.2, hides=("plant_living",)),
    Piece("hanging_picture_frame_02", (8.4, 3.95, 1.55)),
    Piece("modern_ceiling_lamp_01", (7.8, 1.9, CEILING - 1.173)),
    Piece("security_camera_01", (8.6, -0.353, 1.9)),
    # bedroom
    Piece("GothicBed_01", (8.887, 6.12, 0.0), -PI / 2, hides=("bed",)),
    Piece("Lovable_Huggable_Cuddly_Boutique_Teddy_Bear_Beige", (9.35, 6.35, 0.47), PI / 2),
    Piece("ClassicNightstand_01", (7.52, 6.73, 0.0), hides=("nightstand",)),
    Piece("industrial_pipe_lamp", (7.66, 6.86, 0.70)),
    Piece("drawer_cabinet", (4.3, 5.22, 0.0), PI / 2, hides=("wardrobe",)),
    Piece("ceiling_fan", (6.6, 5.5, CEILING), parts=(0,)),
    Piece("hanging_picture_frame_01", (8.9, 6.95, 1.55)),
    # study
    Piece("metal_office_desk", (1.5, 6.478, 0.0), hides=("desk",)),
    Piece("wooden_bookshelf_worn", (0.34, 4.99, 0.0), PI / 2, hides=("bookcase",)),
    Piece("book_encyclopedia_set_01", (0.6, 6.86, 0.788)),
    Piece("classic_laptop", (1.0, 6.62, 0.788), 0.0, 0.55),
    Piece("desk_lamp_arm_01", (2.35, 6.9, 0.788), PI),
    Piece("potted_plant_01", (3.6, 6.6, 0.014), 0.4, hides=("plant_study",)),
    Piece("modern_ceiling_lamp_01", (1.5, 5.3, CEILING - 1.173)),
]

# Objects: (library key, scale, offset of the model origin from the body centre, euler)
OBJECT_MODELS: dict[str, tuple[str, float, tuple[float, float, float], tuple[float, float, float]]] = {
    "apple": ("food_apple_01", 0.77, (0.0, 0.0, -0.033), (0, 0, 0)),
    "lemon": ("lemon", 1.0, (0.0, 0.0, 0.0), (PI / 2, 0, 0)),
    "kiwi": ("food_kiwi_01", 1.0, (0.0, 0.0, -0.035), (PI / 2, 0, 0)),
    "lime": ("food_lime_01", 1.0, (0.0, -0.0, -0.03), (PI / 2, 0, 0)),
    "white mug": ("Room_Essentials_Mug_White_Yellow", 0.78, (0.0, 0.0, -0.041), (0, 0, 0)),
    "blue mug": ("Cole_Hardware_Mug_Classic_Blue", 0.66, (0.0, 0.0, -0.031), (0, 0, 0)),
    "pill bottle": ("Beta_Glucan", 1.0, (0.0, 0.0, -0.049), (0, 0, 0)),
    "bleach": ("bleach_bottle", 1.0, (0.0, 0.0, -0.147), (0, 0, 0)),
    "rubber duck": ("rubber_duck_toy", 0.33, (0.0, 0.0, -0.047), (0, 0, 0)),
    "watch": ("digital_wrist_watch", 1.0, (0.0, 0.0, -0.002), (0, 0, 0)),
}

# Photo textures for the house's surfaces: role, and the metres one image covers.
SURFACES = {
    "kitchen": "floor_tiles",
    "living room": "floor_wood",
    "bedroom": "floor_carpet",
    "study": "floor_study",
}


def available(key: str) -> bool:
    return library.model(key) is not None


def _q(yaw: float) -> str:
    return f"{math.cos(yaw / 2):.6f} 0 0 {math.sin(yaw / 2):.6f}"


def _scale(s) -> tuple[float, float, float]:
    return (s, s, s) if isinstance(s, (int, float)) else tuple(s)


def _sname(s) -> str:
    return "_".join(f"{v:g}".replace(".", "p") for v in _scale(s))


class Assets:
    """Collects the <asset> entries (meshes, textures, materials) the scene uses."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.seen: set[str] = set()

    def add(self, name: str, line: str) -> str:
        if name not in self.seen:
            self.seen.add(name)
            self.lines.append(line)
        return name

    def texture(self, role: str, repeat: tuple[float, float] = (1, 1), rgba: str = "1 1 1 1", **extra) -> str | None:
        p = library.texture(role)
        if p is None:
            return None
        self.add(f"tex_{role}", f'<texture name="tex_{role}" type="2d" file="{p}"/>')
        ex = " ".join(f'{k}="{v}"' for k, v in extra.items())
        return self.add(f"mat_{role}", f'<material name="mat_{role}" texture="tex_{role}" texrepeat="{repeat[0]:g} {repeat[1]:g}" texuniform="true" rgba="{rgba}" {ex}/>')

    def model_parts(self, key: str, scale=1.0, parts=None) -> list[tuple[str, str]]:
        """[(mesh name, material name)] for a library model at a scale."""
        m = library.model(key)
        if m is None:
            return []
        out = []
        sx, sy, sz = _scale(scale)
        for k, part in enumerate(m.parts):
            if parts is not None and k not in parts:
                continue
            mesh = f"m_{key}_{k}_{_sname(scale)}"
            self.add(mesh, f'<mesh name="{mesh}" file="{part.obj}" scale="{sx:g} {sy:g} {sz:g}" inertia="shell"/>')
            r, g, b, a = part.rgba
            mat = f"mt_{key}_{k}"
            if part.texture is not None:
                tex = f"tx_{key}_{k}"
                self.add(tex, f'<texture name="{tex}" type="2d" file="{part.texture}"/>')
                self.add(mat, f'<material name="{mat}" texture="{tex}" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}" specular="0.25" shininess="0.3"/>')
            else:
                spec = ' specular="0.9" shininess="0.9"' if a < 0.5 else ' specular="0.3"'
                self.add(mat, f'<material name="{mat}" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"{spec}/>')
            out.append((mesh, mat))
        return out


def pieces_xml(a: Assets) -> tuple[str, set[str]]:
    """Geoms for every placed model, and the furniture boxes they replace."""
    out, hidden = [], set()
    for p in PIECES:
        parts = a.model_parts(p.key, p.scale, p.parts)
        if not parts:
            continue
        hidden.update(p.hides)
        x, y, z = p.pos
        for mesh, mat in parts:
            out.append(f'<geom type="mesh" mesh="{mesh}" material="{mat}" pos="{x} {y} {z}" quat="{_q(p.yaw)}" '
                       f'contype="0" conaffinity="0" group="1"/>')
    return "\n    ".join(out), hidden


def object_xml(a: Assets, name: str) -> str:
    """Visual geoms for an object's body (empty when its model isn't downloaded)."""
    spec = OBJECT_MODELS.get(name)
    if spec is None:
        return ""
    key, scale, (ox, oy, oz), (ex, ey, ez) = spec
    parts = a.model_parts(key, scale)
    return "".join(f'<geom type="mesh" mesh="{mesh}" material="{mat}" pos="{ox} {oy} {oz}" euler="{ex} {ey} {ez}" '
                   f'mass="0" contype="0" conaffinity="0" group="1"/>' for mesh, mat in parts)


def look_xml(a: Assets, key: str, pos=(0.0, 0.0, 0.0), yaw: float = 0.0, scale=1.0) -> str:
    """A library model's geoms inside a moving body: seen, weightless, never colliding ("" when not downloaded)."""
    x, y, z = pos
    return "".join(f'<geom type="mesh" mesh="{mesh}" material="{mat}" pos="{x} {y} {z}" quat="{_q(yaw)}" '
                   f'mass="0" contype="0" conaffinity="0" group="1"/>' for mesh, mat in a.model_parts(key, scale))


def fan_blades_xml(a: Assets) -> str:
    parts = a.model_parts("ceiling_fan", 1.0, (1,))
    return "".join(f'<geom type="mesh" mesh="{mesh}" material="{mat}" mass="0" contype="0" conaffinity="0" group="1"/>'
                   for mesh, mat in parts)
