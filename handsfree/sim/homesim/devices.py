"""Smart-home devices: lights, appliances, blinds, the front door and the thermostat.

Every device is part of the physics model, not just a flag:

* lamps are MuJoCo lights with a glowing bulb; ceiling lights also have a wall
  switch whose rocker flips on a hinge;
* the fridge door and the front door swing on motor-driven hinges (the fridge
  lights up inside when it opens), and a deadbolt slides into the door frame;
* the microwave's turntable turns and its cavity lights up while it runs, its
  door swings open, and the washing machine's drum spins through a wash;
* the ceiling fan's blades spin on a velocity motor, blinds roll on a slide;
* the stove's plates glow, the kettle heats up and steams, the TV shows a picture,
  and the thermostat warms or cools the house over time.

The appliances, switches and the front door are real models from the web (see
library.py): each moving part is a mesh group on a joint where the model has it.

`Home.control("kitchen light", "off")` is the whole interface: names, rooms and
"all the lights" are resolved for you, and the result says what the physics
shows afterwards.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from . import library

# ----- data -----


@dataclass
class Device:
    name: str
    kind: str  # light | tv | fan | stove | kettle | fridge | microwave | washer | blinds | door | thermostat
    room: str
    aliases: list[str]
    spec: dict = field(default_factory=dict)


CEILING = 2.4
LAMP_DROP = 1.173  # modern_ceiling_lamp_01: canopy top above the model origin
WARM = "1 0.86 0.66"
NEUTRAL = "1 0.95 0.86"

DEVICES = [
    # lights: source position, direction, cone, colour, glowing bulb, wall switch (x, y, z, facing yaw)
    Device("kitchen light", "light", "kitchen", ["kitchen light", "kitchen lights", "kitchen lamp", "light in the kitchen"],
           {"pos": (1.2, 2.2, CEILING - LAMP_DROP + 0.38), "dir": (0, 0, -1), "cutoff": 80, "color": NEUTRAL,
            "bulb": (1.2, 2.2, CEILING - LAMP_DROP + 0.42, 0.035), "switch": (3.94, 1.2, 1.15, math.pi), "on": True}),
    Device("living room light", "light", "living room", ["living room light", "living room lights", "lounge light", "main light"],
           {"pos": (7.8, 1.9, CEILING - LAMP_DROP + 0.38), "dir": (0, 0, -1), "cutoff": 80, "color": NEUTRAL,
            "bulb": (7.8, 1.9, CEILING - LAMP_DROP + 0.42, 0.035), "switch": (4.06, 2.75, 1.15, 0.0), "on": True}),
    Device("bedroom light", "light", "bedroom", ["bedroom light", "bedroom lights", "fan light"],
           {"pos": (6.6, 5.5, CEILING - 0.55), "dir": (0, 0, -1), "cutoff": 80, "color": NEUTRAL,
            "bulb": (6.6, 5.5, CEILING - 0.52, 0.05), "switch": (7.75, 4.06, 1.15, math.pi / 2), "on": False}),
    Device("study light", "light", "study", ["study light", "study lights", "office light"],
           {"pos": (1.5, 5.3, CEILING - LAMP_DROP + 0.38), "dir": (0, 0, -1), "cutoff": 80, "color": NEUTRAL,
            "bulb": (1.5, 5.3, CEILING - LAMP_DROP + 0.42, 0.035), "switch": (2.75, 4.06, 1.15, math.pi / 2), "on": False}),
    Device("desk lamp", "light", "study", ["desk lamp", "reading lamp", "lamp on the desk"],
           {"pos": (2.35, 6.68, 1.40), "dir": (0, 0, -1), "cutoff": 45, "color": WARM,
            "bulb": (2.35, 6.7, 1.44, 0.022), "on": False}),
    Device("bedside lamp", "light", "bedroom", ["bedside lamp", "bed lamp", "night light", "nightstand lamp"],
           {"pos": (7.66, 6.79, 0.99), "dir": (0, -0.74, -0.68), "cutoff": 55, "color": WARM,
            "bulb": (7.66, 6.798, 1.0, 0.022), "on": False}),
    # appliances
    Device("tv", "tv", "living room", ["tv", "television", "telly", "the tv"],
           {"pos": (5.17, 3.76, 0.64), "center": (5.17, 3.735, 1.13), "size": (1.2, 0.68), "base_z": 0.64}),
    Device("ceiling fan", "fan", "bedroom", ["fan", "ceiling fan", "bedroom fan"],
           {"pos": (6.6, 5.5, CEILING), "speeds": {"low": 5.0, "medium": 9.0, "high": 14.0}}),
    Device("stove", "stove", "kitchen", ["stove", "hob", "cooktop", "cooker", "burners", "oven"],
           {"plates": [(3.0, 0.5), (3.2, 0.5), (3.0, 0.28), (3.2, 0.28)], "z": 0.861, "r": 0.065}),
    Device("kettle", "kettle", "kitchen", ["kettle", "electric kettle", "water kettle"],
           {"pos": (3.62, 0.3, 0.90), "boil_secs": 90.0}),
    Device("fridge", "fridge", "kitchen", ["fridge", "refrigerator", "fridge door"],
           {"pos": (0.437, 3.55), "yaw": math.pi / 2, "box": (0.05, 0.8, 3.15, 3.95, 1.8)}),
    Device("microwave", "microwave", "kitchen", ["microwave", "microwave oven", "micro", "microwave door"],
           {"pos": (0.32, 0.25, 0.90), "yaw": math.pi, "secs": 60.0}),
    Device("washing machine", "washer", "kitchen", ["washing machine", "washer", "laundry machine", "washer dryer", "laundry", "wash"],
           {"pos": (3.025, 3.607, 0.0), "yaw": 0.0, "secs": 180.0}),
    Device("living room blinds", "blinds", "living room", ["living room blinds", "blinds", "living room window", "shades", "curtains"],
           {"x": (5.05, 6.55), "y": 0.075, "z": (1.05, 2.05), "open": 100}),
    Device("bedroom blinds", "blinds", "bedroom", ["bedroom blinds", "bedroom window", "bedroom shades", "bedroom curtains"],
           {"x": (5.0, 6.4), "y": 6.925, "z": (1.05, 2.05), "open": 100}),
    Device("front door", "door", "living room", ["front door", "door", "main door", "entrance", "lock", "door lock"],
           {"pos": (7.75, 0.0), "x": (7.3, 8.2), "h": 2.1, "locked": True}),
    Device("thermostat", "thermostat", "living room", ["thermostat", "heating", "temperature", "air conditioning", "ac", "heater"],
           {"pos": (4.06, 3.15, 1.45), "target": 21.0, "start": 19.5, "mode": "auto"}),
]

ROOM_NAMES = ["kitchen", "living room", "bedroom", "study"]
SCENES = {
    "good night": "Lights, TV and fan off, blinds closed, stove off, front door locked.",
    "movie": "Living room light dimmed, TV on, living room blinds closed.",
    "morning": "Blinds open, kitchen light on, kettle on.",
    "away": "Everything off and the front door locked.",
    "home": "Living room and kitchen lights on, blinds open.",
}
SCENE_ALIASES = {
    "good night": ["good night", "goodnight", "bedtime", "night mode", "going to bed", "sleep"],
    "movie": ["movie", "movie mode", "movie time", "cinema", "film"],
    "morning": ["morning", "good morning", "wake up"],
    "away": ["away", "leaving", "i'm leaving", "going out", "away mode"],
    "home": ["home", "i'm home", "welcome home", "arrive"],
}


def _id(name: str) -> str:
    return name.replace(" ", "_")


def _f(v) -> str:
    return " ".join(f"{x:.4g}" for x in v)


ROCKER = 0.07  # rocker tilt (rad) either side: top pressed in = on
ROCKER_RANGE = 0.1


def _q(yaw: float) -> str:
    return f"{math.cos(yaw / 2):.6f} 0 0 {math.sin(yaw / 2):.6f}"


def _rot(yaw: float, x: float, y: float) -> tuple[float, float]:
    c, sn = math.cos(yaw), math.sin(yaw)
    return c * x - sn * y, sn * x + c * y


def _lib(a, key: str, group: str, pos, yaw: float = 0.0, mat: str | None = None) -> str | None:
    """Mesh geoms for one group of a library model ("" is its fixed body), with the
    model's origin at `pos` in the enclosing body's frame, turned by `yaw`.
    None when the model isn't downloaded."""
    m = library.model(key) if a is not None else None
    if m is None:
        return None
    out = []
    for (mesh, mt), part in zip(a.model_parts(key), m.parts):
        if part.group == group:
            out.append(f'<geom type="mesh" mesh="{mesh}" material="{mat or mt}" pos="{_f(pos)}" quat="{_q(yaw)}" '
                       f'mass="0" contype="0" conaffinity="0" group="1"/>')
    return "".join(out)


def _axis_at(key: str, joint: str, origin, yaw: float) -> tuple[float, float]:
    """Where a library model's joint axis stands in the house, for the model at `origin` turned by `yaw`."""
    j = library.model(key).joints[joint]
    dx, dy = _rot(yaw, j["pos"][0], j["pos"][1])
    return origin[0] + dx, origin[1] + dy


# ----- model -----


def xml_assets() -> str:
    out = [
        '<material name="dev_plate" rgba="0.96 0.96 0.95 1" specular="0.3"/>',
        '<material name="dev_steel" rgba="0.72 0.73 0.75 1" specular="0.8" shininess="0.7" reflectance="0.15"/>',
        '<material name="dev_enamel" rgba="0.93 0.93 0.92 1" specular="0.5" shininess="0.5"/>',
        '<material name="dev_dark" rgba="0.08 0.08 0.09 1" specular="0.4" shininess="0.6"/>',
        '<material name="dev_glass" rgba="0.80 0.88 0.95 0.15" specular="0.9" shininess="0.9"/>',
        '<material name="dev_blind" rgba="0.86 0.84 0.79 1" specular="0.05"/>',
        '<material name="dev_door" rgba="0.92 0.91 0.88 1" specular="0.25"/>',
        '<material name="dev_brass" rgba="0.78 0.64 0.32 1" specular="0.9" shininess="0.8" reflectance="0.1"/>',
        '<material name="dev_inside" rgba="0.95 0.97 0.98 1" specular="0.2"/>',
    ]
    for d in DEVICES:
        i = _id(d.name)
        if d.kind == "light":
            out.append(f'<material name="bulb_{i}" rgba="1 0.97 0.9 1" emission="0"/>')
        elif d.kind == "tv":
            tv = library.model("flat_tv")
            scr = next((p for p in tv.parts if p.group == "screen" and p.texture is not None), None) if tv else None
            if scr is not None:  # the screen shows a photo (dark until the TV is on)
                out.append(f'<texture name="tv_picture" type="2d" file="{scr.texture}"/>')
                out.append('<material name="tv_screen" texture="tv_picture" rgba="0.02 0.02 0.025 1" emission="0" specular="0.6" shininess="0.9"/>')
            else:
                out.append('<material name="tv_screen" rgba="0.02 0.02 0.025 1" emission="0" specular="0.6" shininess="0.9"/>')
        elif d.kind == "stove":
            out.append('<material name="hob_glow" rgba="1 0.25 0.05 0" emission="0"/>')
        elif d.kind == "kettle":
            out.append('<material name="kettle_led" rgba="0.25 0.05 0.05 1" emission="0"/>')
            out.append('<material name="steam" rgba="1 1 1 0" emission="0.3"/>')
        elif d.kind == "door":
            out.append('<material name="lock_led" rgba="0.9 0.1 0.1 1" emission="0.8"/>')
        elif d.kind == "thermostat":
            out.append('<material name="thermo_ring" rgba="0.3 0.8 0.4 1" emission="0.7"/>')
        elif d.kind == "fridge":
            out.append('<material name="fridge_glow" rgba="1 1 1 1" emission="0"/>')
    return "\n    ".join(out)


def _switch(a, i: str, x: float, y: float, z: float, yaw: float) -> str:
    """A wall plate with a rocker on a hinge, facing out of the wall along local +x."""
    q = f"{math.cos(yaw / 2):.5f} 0 0 {math.sin(yaw / 2):.5f}"
    # the web model faces -Y with its back at y = +0.003 and its middle 0.0572 up;
    # turned a quarter it faces +x, and the rocker tilts about the plate's width
    plate = _lib(a, "light_switch", "", (0.003, 0, -0.0572), math.pi / 2)
    if plate is not None:
        rocker = _lib(a, "light_switch", "rocker", (0, 0, -0.0572), math.pi / 2)
        return f"""
    <body name="switch_{i}" pos="{x} {y} {z}" quat="{q}">
      {plate}
      <body name="rocker_{i}" pos="0.003 0 0">
        <inertial pos="0.004 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/>
        <joint name="rocker_{i}" type="hinge" axis="0 1 0" range="-{ROCKER_RANGE} {ROCKER_RANGE}" damping="0.02"/>
        {rocker}
      </body>
    </body>"""
    return f"""
    <body name="switch_{i}" pos="{x} {y} {z}" quat="{q}">
      <geom type="box" pos="0.004 0 0" size="0.004 0.042 0.062" material="dev_plate" contype="0" conaffinity="0"/>
      <body name="rocker_{i}" pos="0.009 0 0">
        <inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/>
        <joint name="rocker_{i}" type="hinge" axis="0 1 0" range="-{ROCKER_RANGE} {ROCKER_RANGE}" damping="0.02"/>
        <geom type="box" size="0.005 0.024 0.036" material="dev_plate" contype="0" conaffinity="0"/>
        <geom type="box" pos="0.0052 0 0.024" size="0.0004 0.01 0.004" rgba="0.6 0.6 0.6 1" contype="0" conaffinity="0"/>
      </body>
    </body>"""


def xml_world(lib_fan: str = "", a=None) -> str:
    """Bodies, geoms and lights for every device. `lib_fan` is the fan blades' mesh geom (or "");
    `a` collects the web models' meshes (decor.Assets). Without it, or without a model, plain shapes stand in."""
    out = []
    for d in DEVICES:
        i, s = _id(d.name), d.spec
        if d.kind == "light":
            x, y, z = s["pos"]
            # MuJoCo clips everything (even the ambient) outside a lit spotlight's cone, which blacks out
            # the rest of the house; an open cone lights all round, and lamps fall off fast to stay local
            att = "1 0.05 0.12" if s["cutoff"] >= 70 else "1 0.9 2.5"
            out.append(f'<light name="light_{i}" pos="{x} {y} {z}" dir="{_f(s["dir"])}" cutoff="180" exponent="0" '
                       f'diffuse="{s["color"]}" specular="0.15 0.15 0.15" attenuation="{att}" castshadow="false" active="false"/>')
            bx, by, bz, br = s["bulb"]
            out.append(f'<geom name="bulb_{i}" type="sphere" pos="{bx} {by} {bz}" size="{br}" material="bulb_{i}" contype="0" conaffinity="0"/>')
            if "switch" in s:
                out.append(_switch(a, i, *s["switch"]))
        elif d.kind == "tv" and (frame := _lib(a, "flat_tv", "", s["pos"])) is not None:
            out.append(f'<body name="tv">{frame}{_lib(a, "flat_tv", "screen", s["pos"], 0.0, "tv_screen")}</body>')
        elif d.kind == "tv":
            cx, cy, cz = s["center"]
            w, h = s["size"]
            bz = s["base_z"]
            out.append(f"""
    <body name="tv">
      <geom type="box" pos="{cx} {cy + 0.03} {bz + 0.006}" size="0.22 0.09 0.006" material="dev_dark" contype="0" conaffinity="0"/>
      <geom type="box" pos="{cx} {cy + 0.035} {(bz + cz - h / 2) / 2 + 0.01}" size="0.03 0.012 {(cz - h / 2 - bz) / 2}" material="dev_dark" contype="0" conaffinity="0"/>
      <geom name="tv_panel" type="box" pos="{cx} {cy + 0.022} {cz}" size="{w / 2 + 0.015} 0.02 {h / 2 + 0.015}" material="dev_dark" contype="0" conaffinity="0"/>
      <geom name="tv_screen" type="box" pos="{cx} {cy - 0.001} {cz}" size="{w / 2} 0.0015 {h / 2}" material="tv_screen" contype="0" conaffinity="0"/>
    </body>""")
        elif d.kind == "fan":
            x, y, z = s["pos"]
            out.append(f"""
    <body name="fan_blades" pos="{x} {y} {z}">
      <inertial pos="0 0 -0.39" mass="1.2" diaginertia="0.16 0.16 0.3"/>
      <joint name="fan_spin" type="hinge" axis="0 0 1" damping="0.02"/>
      {lib_fan or f'<geom type="box" pos="0 0 -0.39" size="0.7 0.06 0.004" rgba="0.25 0.18 0.12 1" contype="0" conaffinity="0"/><geom type="box" pos="0 0 -0.39" size="0.06 0.7 0.004" rgba="0.25 0.18 0.12 1" contype="0" conaffinity="0"/>'}
    </body>""")
        elif d.kind == "stove":
            for k, (px, py) in enumerate(s["plates"]):
                out.append(f'<geom name="hob_{k}" type="cylinder" pos="{px} {py} {s["z"]}" size="{s["r"]} 0.0015" material="hob_glow" contype="0" conaffinity="0"/>')
        elif d.kind == "kettle":
            x, y, z = s["pos"]
            out.append(f'<geom name="kettle_led" type="sphere" pos="{x + 0.07} {y + 0.1} {z + 0.03}" size="0.006" material="kettle_led" contype="0" conaffinity="0"/>')
            for k, (dx, dz, r) in enumerate([(-0.12, 0.30, 0.025), (-0.14, 0.36, 0.035), (-0.12, 0.43, 0.045)]):
                out.append(f'<geom name="steam_{k}" type="sphere" pos="{x + dx} {y} {z + dz}" size="{r}" material="steam" contype="0" conaffinity="0"/>')
        elif d.kind == "fridge" and (body := _lib(a, "fridge", "", (*s["pos"], 0.0), s["yaw"])) is not None:
            (ox, oy), yaw = s["pos"], s["yaw"]
            hx, hy = _axis_at("fridge", "door", s["pos"], yaw)
            door = _lib(a, "fridge", "door", (ox - hx, oy - hy, 0.0), yaw)
            fx, fy = _rot(yaw, 0.0, -1.0)  # the way it faces
            out.append(body)
            out.append(f"""
    <body name="fridge_door" pos="{hx:.4f} {hy:.4f} 0">
      <inertial pos="{ox - hx:.3f} {oy - hy:.3f} 0.9" mass="8" diaginertia="2.2 2.2 0.5"/>
      <joint name="fridge_door" type="hinge" axis="0 0 1" range="0 1.6" damping="6"/>
      {door}
    </body>""")
            out.append(f'<light name="fridge_light" pos="{ox - 0.15 * fx:.3f} {oy - 0.15 * fy:.3f} 1.6" dir="{fx:.3f} {fy:.3f} -0.6" cutoff="180" '
                       f'diffuse="0.9 0.95 1" attenuation="1 0.4 2" castshadow="false" active="false"/>')
        elif d.kind == "microwave":
            (ox, oy, oz), yaw = s["pos"], s["yaw"]
            have = library.model("microwave") is not None and a is not None
            hx, hy = _axis_at("microwave", "door", (ox, oy), yaw) if have else (ox, oy)
            tx, ty = _axis_at("microwave", "turntable", (ox, oy), yaw) if have else (ox, oy)
            cx, cy = _rot(yaw, -0.07, 0.0)
            out.append(_lib(a, "microwave", "", s["pos"], yaw) or "")
            out.append(f"""
    <body name="microwave_door" pos="{hx:.4f} {hy:.4f} {oz}">
      <inertial pos="{(ox - hx) * 0.9:.3f} {(oy - hy) * 0.9:.3f} 0.15" mass="1.2" diaginertia="0.01 0.01 0.01"/>
      <joint name="microwave_door" type="hinge" axis="0 0 -1" range="0 1.75" damping="0.5"/>
      {_lib(a, "microwave", "door", (ox - hx, oy - hy, 0.0), yaw) or ""}
    </body>
    <body name="microwave_plate" pos="{tx:.4f} {ty:.4f} {oz}">
      <inertial pos="0 0 0.065" mass="0.4" diaginertia="0.003 0.003 0.005"/>
      <joint name="microwave_plate" type="hinge" axis="0 0 1" damping="0.01"/>
      {_lib(a, "microwave", "turntable", (ox - tx, oy - ty, 0.0), yaw) or ""}
    </body>
    <light name="microwave_light" pos="{ox + cx:.3f} {oy + cy:.3f} {oz + 0.24}" dir="0 0 -1" cutoff="180" diffuse="1 0.88 0.65" attenuation="1 3 40" castshadow="false" active="false"/>""")
        elif d.kind == "washer":
            (ox, oy, oz), yaw = s["pos"], s["yaw"]
            fx, fy = _rot(yaw, 0.0, -1.0)
            for grp in ("", "door", "drawer"):
                out.append(_lib(a, "washing_machine", grp, s["pos"], yaw) or "")
            out.append(f"""
    <body name="washer_drum" pos="{ox} {oy} {oz + 0.439}">
      <inertial pos="0 0 0" mass="5" diaginertia="0.2 0.2 0.2"/>
      <joint name="washer_drum" type="hinge" axis="{fx:.4f} {fy:.4f} 0" damping="0.05"/>
      {_lib(a, "washing_machine", "drum", (0, 0, -0.439), yaw) or ""}
    </body>""")
        elif d.kind == "fridge":
            x0, x1, y0, y1, h = s["box"]
            t = 0.035
            g = []

            def box(name, a0, a1, b0, b1, c0, c1, mat):
                g.append(f'<geom name="{name}" type="box" pos="{_f([(a0 + a1) / 2, (b0 + b1) / 2, (c0 + c1) / 2])}" '
                         f'size="{_f([(a1 - a0) / 2, (b1 - b0) / 2, (c1 - c0) / 2])}" material="{mat}" contype="0" conaffinity="0"/>')

            box("fridge_back", x0, x0 + t, y0, y1, 0.0, h, "dev_steel")
            box("fridge_side_s", x0, x1, y0, y0 + t, 0.0, h, "dev_steel")
            box("fridge_side_n", x0, x1, y1 - t, y1, 0.0, h, "dev_steel")
            box("fridge_top", x0, x1, y0, y1, h - t, h, "dev_steel")
            box("fridge_floor", x0, x1, y0, y1, 0.0, 0.12, "dev_steel")
            box("fridge_liner", x0 + t, x0 + t + 0.004, y0 + t, y1 - t, 0.12, h - t, "dev_inside")
            for k, zz in enumerate((0.55, 1.05, 1.45)):
                box(f"fridge_shelf{k}", x0 + t, x1 - 0.06, y0 + t, y1 - t, zz - 0.006, zz, "dev_glass")
            # what's inside
            g.append(f'<geom type="box" pos="{x0 + 0.2} {y0 + 0.2} {0.55 + 0.1}" size="0.035 0.035 0.1" rgba="0.96 0.96 0.94 1" contype="0" conaffinity="0"/>')
            g.append(f'<geom type="box" pos="{x0 + 0.2} {y0 + 0.3} {0.55 + 0.09}" size="0.035 0.035 0.09" rgba="0.98 0.62 0.12 1" contype="0" conaffinity="0"/>')
            g.append(f'<geom type="cylinder" pos="{x0 + 0.25} {y1 - 0.2} {1.05 + 0.1}" size="0.035 0.1" rgba="0.3 0.55 0.25 0.9" contype="0" conaffinity="0"/>')
            g.append(f'<geom type="ellipsoid" pos="{x0 + 0.3} {y1 - 0.35} {1.05 + 0.03}" size="0.1 0.07 0.03" rgba="0.85 0.3 0.25 1" contype="0" conaffinity="0"/>')
            g.append(f'<geom name="fridge_lamp" type="box" pos="{x0 + 0.3} {(y0 + y1) / 2} {h - t - 0.006}" size="0.08 0.03 0.005" material="fridge_glow" contype="0" conaffinity="0"/>')
            w = y1 - y0
            g.append(f"""
    <body name="fridge_door" pos="{x1} {y1} 0">
      <inertial pos="0.025 {-w / 2} 0.9" mass="8" diaginertia="2.2 2.2 0.5"/>
      <joint name="fridge_door" type="hinge" axis="0 0 1" range="0 1.6" damping="6"/>
      <geom type="box" pos="0.025 {-w / 2} {h / 2 + 0.005}" size="0.025 {w / 2} {h / 2 - 0.01}" material="dev_steel" contype="0" conaffinity="0"/>
      <geom type="box" pos="0.051 {-w / 2} 0.62" size="0.001 {w / 2 - 0.01} 0.003" rgba="0.3 0.3 0.32 1" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="0.075 {-w + 0.06} 0.75 0.075 {-w + 0.06} 1.35" size="0.012" material="dev_steel" contype="0" conaffinity="0"/>
      <geom type="box" pos="0.062 {-w + 0.06} 0.8" size="0.012 0.008 0.008" material="dev_steel" contype="0" conaffinity="0"/>
      <geom type="box" pos="0.062 {-w + 0.06} 1.3" size="0.012 0.008 0.008" material="dev_steel" contype="0" conaffinity="0"/>
      <geom type="box" pos="-0.004 {-w / 2} 1.2" size="0.003 {w / 2 - 0.06} 0.4" material="dev_inside" contype="0" conaffinity="0"/>
    </body>""")
            g.append(f'<light name="fridge_light" pos="{x0 + 0.45} {(y0 + y1) / 2} {h - 0.15}" dir="1 0 -0.5" cutoff="180" diffuse="0.9 0.95 1" attenuation="1 0.4 2" castshadow="false" active="false"/>')
            out.extend(g)
        elif d.kind == "blinds":
            x0, x1 = s["x"]
            y = s["y"]
            z0, z1 = s["z"]
            w = (x1 - x0) / 2 + 0.03
            out.append(f'<geom name="blind_case_{i}" type="box" pos="{(x0 + x1) / 2} {y} {z1 + 0.04}" size="{w + 0.01} 0.03 0.035" material="dev_plate" contype="0" conaffinity="0"/>')
            out.append(f'<geom name="blind_fabric_{i}" type="box" pos="{(x0 + x1) / 2} {y} {z1 - 0.01}" size="{w} 0.004 0.01" material="dev_blind" contype="0" conaffinity="0"/>')
            out.append(f"""
    <body name="blind_bar_{i}" pos="{(x0 + x1) / 2} {y} {z1}">
      <inertial pos="0 0 0" mass="0.3" diaginertia="0.01 0.01 0.01"/>
      <joint name="blind_{i}" type="slide" axis="0 0 1" range="{z0 - z1} 0" damping="3"/>
      <geom type="capsule" fromto="{-w} 0 0 {w} 0 0" size="0.008" material="dev_plate" contype="0" conaffinity="0"/>
    </body>""")
        elif d.kind == "door" and (frame := _lib(a, "front_door", "", (*s["pos"], 0.0))) is not None:
            ox, oy = s["pos"]
            hx, hy = _axis_at("front_door", "leaf", s["pos"], 0.0)
            leaf = _lib(a, "front_door", "leaf", (ox - hx, oy - hy, 0.0))
            w = 0.80  # the leaf, from the hinge (east) to the latch edge (west); its inside face is local y = 0
            out.append(frame)
            out.append(f"""
    <body name="front_door" pos="{hx:.4f} {hy:.4f} 0">
      <inertial pos="{-w / 2} -0.027 1.05" mass="25" diaginertia="9 9 2"/>
      <joint name="front_door" type="hinge" axis="0 0 -1" range="0 1.5" damping="25"/>
      {leaf}
      <geom name="lock_led" type="sphere" pos="{-w + 0.06} 0.003 1.3" size="0.005" material="lock_led" contype="0" conaffinity="0"/>
      <body name="deadbolt" pos="{-w + 0.012} -0.0275 1.25">
        <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
        <joint name="deadbolt" type="slide" axis="-1 0 0" range="0 0.035" damping="1"/>
        <geom type="box" size="0.015 0.008 0.012" material="dev_brass" contype="0" conaffinity="0"/>
      </body>
    </body>""")
        elif d.kind == "door":
            x0, x1 = s["x"]
            hgt = s["h"]
            w = x1 - x0 - 0.02
            out.append(f"""
    <body name="front_door" pos="{x0 + 0.01} 0 0">
      <inertial pos="{w / 2} 0 {hgt / 2}" mass="25" diaginertia="9 9 2"/>
      <joint name="front_door" type="hinge" axis="0 0 1" range="0 1.5" damping="25"/>
      <geom type="box" pos="{w / 2} 0 {hgt / 2}" size="{w / 2} 0.024 {hgt / 2 - 0.005}" material="dev_door" contype="0" conaffinity="0"/>
      <geom type="box" pos="{w / 2} 0.025 {hgt * 0.72}" size="{w / 2 - 0.12} 0.002 {hgt * 0.17}" rgba="0.88 0.87 0.84 1" contype="0" conaffinity="0"/>
      <geom type="box" pos="{w / 2} 0.025 {hgt * 0.3}" size="{w / 2 - 0.12} 0.002 {hgt * 0.17}" rgba="0.88 0.87 0.84 1" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="{w - 0.08} 0.05 1.0 {w - 0.08} 0.05 1.12" size="0.012" material="dev_brass" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="{w - 0.08} -0.05 1.0 {w - 0.08} -0.05 1.12" size="0.012" material="dev_brass" contype="0" conaffinity="0"/>
      <geom type="box" pos="{w - 0.08} 0.03 1.25" size="0.035 0.008 0.06" material="dev_dark" contype="0" conaffinity="0"/>
      <geom name="lock_led" type="sphere" pos="{w - 0.08} 0.04 1.28" size="0.006" material="lock_led" contype="0" conaffinity="0"/>
      <body name="deadbolt" pos="{w - 0.03} 0 1.25">
        <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
        <joint name="deadbolt" type="slide" axis="1 0 0" range="0 0.035" damping="1"/>
        <geom type="box" size="0.015 0.008 0.012" material="dev_brass" contype="0" conaffinity="0"/>
      </body>
    </body>""")
        elif d.kind == "thermostat":
            x, y, z = s["pos"]
            out.append(f'<geom name="thermostat" type="cylinder" pos="{x + 0.012} {y} {z}" size="0.045 0.012" euler="0 1.5708 0" material="dev_plate" contype="0" conaffinity="0"/>')
            out.append(f'<geom name="thermo_ring" type="cylinder" pos="{x + 0.025} {y} {z}" size="0.035 0.002" euler="0 1.5708 0" material="thermo_ring" contype="0" conaffinity="0"/>')
            out.append(f'<geom type="cylinder" pos="{x + 0.027} {y} {z}" size="0.028 0.001" euler="0 1.5708 0" rgba="0.08 0.08 0.09 1" contype="0" conaffinity="0"/>')
    return "\n    ".join(out)


def xml_actuators() -> str:
    out = []
    for d in DEVICES:
        i = _id(d.name)
        if d.kind == "light" and "switch" in d.spec:
            out.append(f'<position name="rocker_{i}" joint="rocker_{i}" kp="0.4" dampratio="1" ctrlrange="-{ROCKER_RANGE} {ROCKER_RANGE}"/>')
        elif d.kind == "fan":
            out.append('<velocity name="fan" joint="fan_spin" kv="3" forcerange="-8 8"/>')
        elif d.kind == "fridge":
            out.append('<position name="fridge_door" joint="fridge_door" kp="120" dampratio="1" forcerange="-60 60" ctrlrange="0 1.6"/>')
        elif d.kind == "microwave":
            out.append('<position name="microwave_door" joint="microwave_door" kp="3" dampratio="1" forcerange="-5 5" ctrlrange="0 1.75"/>')
            out.append('<velocity name="microwave_plate" joint="microwave_plate" kv="0.5" forcerange="-1 1"/>')
        elif d.kind == "washer":
            out.append('<velocity name="washer_drum" joint="washer_drum" kv="5" forcerange="-20 20"/>')
        elif d.kind == "blinds":
            z0, z1 = d.spec["z"]
            out.append(f'<position name="blind_{i}" joint="blind_{i}" kp="60" dampratio="1" forcerange="-20 20" ctrlrange="{z0 - z1} 0"/>')
        elif d.kind == "door":
            out.append('<position name="front_door" joint="front_door" kp="300" dampratio="1" forcerange="-120 120" ctrlrange="0 1.5"/>')
            out.append('<position name="deadbolt" joint="deadbolt" kp="40" dampratio="1" forcerange="-15 15" ctrlrange="0 0.035"/>')
    return "\n    ".join(out)


# ----- runtime -----


class HomeError(Exception):
    pass


def _dur(secs: float) -> str:
    secs = int(round(secs))
    if secs < 90:
        return f"{secs} seconds"
    m, sec = divmod(secs, 60)
    return f"{m} minutes" + (f" {sec} seconds" if sec else "")


def _words(s: str) -> str:
    return " ".join(s.lower().replace("-", " ").replace("_", " ").split())


class Home:
    """The devices' state, and how it shows up in the physics."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.m = model
        self.devices = {d.name: d for d in DEVICES}
        m = model
        self.light = {d.name: m.light(f"light_{_id(d.name)}").id for d in DEVICES if d.kind == "light"}
        self.bulb_mat = {d.name: m.material(f"bulb_{_id(d.name)}").id for d in DEVICES if d.kind == "light"}
        self.aid = {}
        for a in range(m.nu):
            n = m.actuator(a).name
            if n.startswith(("rocker_", "blind_")) or n in ("fan", "fridge_door", "front_door", "deadbolt", "microwave_door", "microwave_plate", "washer_drum"):
                self.aid[n] = a
        self.qadr = {n: m.jnt_qposadr[m.joint(n).id] for n in
                     ["fan_spin", "fridge_door", "front_door", "deadbolt", "microwave_door"] + [f"rocker_{_id(d.name)}" for d in DEVICES if "switch" in d.spec]
                     + [f"blind_{_id(d.name)}" for d in DEVICES if d.kind == "blinds"]}
        self.vadr = {n: m.jnt_dofadr[m.joint(n).id] for n in ("fan_spin", "microwave_plate", "washer_drum")}
        self.mat = {n: m.material(n).id for n in ("tv_screen", "hob_glow", "kettle_led", "steam", "lock_led", "thermo_ring", "fridge_glow")}
        self.fridge_light = m.light("fridge_light").id
        self.microwave_light = m.light("microwave_light").id
        self.fabric = {d.name: m.geom(f"blind_fabric_{_id(d.name)}").id for d in DEVICES if d.kind == "blinds"}
        self.reset()

    # state

    def reset(self) -> None:
        self.state: dict[str, dict] = {}
        for d in DEVICES:
            s = d.spec
            if d.kind == "light":
                self.state[d.name] = {"on": bool(s.get("on")), "brightness": 100}
            elif d.kind in ("tv", "stove"):
                self.state[d.name] = {"on": False}
            elif d.kind == "fan":
                self.state[d.name] = {"on": False, "speed": "medium"}
            elif d.kind == "kettle":
                self.state[d.name] = {"on": False, "temp": 20.0, "boiled_at": None}
            elif d.kind == "fridge":
                self.state[d.name] = {"open": False}
            elif d.kind == "microwave":
                self.state[d.name] = {"on": False, "open": False, "left": 0.0}
            elif d.kind == "washer":
                self.state[d.name] = {"on": False, "left": 0.0}
            elif d.kind == "blinds":
                self.state[d.name] = {"open": int(s["open"])}
            elif d.kind == "door":
                self.state[d.name] = {"open": False, "locked": bool(s["locked"])}
            elif d.kind == "thermostat":
                self.state[d.name] = {"target": s["target"], "temp": s["start"], "mode": s["mode"], "action": "idle"}
        self.stove_heat = 0.0  # 0 cold .. 1 fully hot (plates stay hot a while after switching off)
        self.frozen: dict[str, float] = {}  # motors held where an emergency stop caught them
        self._t = 0.0
        self.dirty = True

    def stove_hot(self) -> bool:
        return self.state["stove"]["on"] or self.stove_heat > 0.15

    # resolving what the person means

    def resolve(self, target: str, action: str = "") -> list[Device]:
        t = _words(target)
        for junk in ("the ", "my ", "all of the ", "please "):
            if t.startswith(junk):
                t = t[len(junk):]
        if t in ("everything", "all", "all devices", "the house", "whole house"):
            return [d for d in DEVICES if d.kind in ("light", "tv", "fan", "stove", "kettle", "microwave")]
        lightish = any(w in t.split() for w in ("light", "lights", "lamp", "lamps", "lighting"))
        room = next((r for r in ROOM_NAMES if r in t or (r == "living room" and ("lounge" in t or "living" in t))), None)
        if lightish and ("all" in t.split() or t.startswith("every") or "house" in t):
            return [d for d in DEVICES if d.kind == "light"]
        # exact names and aliases first
        for d in DEVICES:
            if t == d.name or t in d.aliases:
                if d.kind == "light" or not (lightish and room):
                    return [d]
        for d in DEVICES:
            for a in sorted(d.aliases, key=len, reverse=True):
                if len(a) > 3 and a in t and not (d.kind == "light" and room and d.room != room):
                    return [d]
        if lightish:
            if room:
                return [d for d in DEVICES if d.kind == "light" and d.room == room]
            # "the lights": the room you're in (on the sofa, in the living room)
            return [d for d in DEVICES if d.kind == "light" and d.room == "living room"]
        if room and action in ("on", "off"):
            return [d for d in DEVICES if d.room == room and d.kind in ("light", "tv", "fan")]
        names = ", ".join(d.name for d in DEVICES)
        raise HomeError(f"I don't know a device called '{target}'. I can control: {names}.")

    def find_scene(self, name: str) -> str | None:
        t = _words(name)
        for k, al in SCENE_ALIASES.items():
            if t == k or t in al or any(a in t for a in al if len(a) > 4):
                return k
        return None

    # commands (each returns what changed, as plain sentences)

    def halt(self, d: mujoco.MjData) -> None:
        """Emergency stop: doors and blinds hold where they are until they're told to move again."""
        for n in self.aid:
            if n.startswith("blind_") or n in ("fridge_door", "front_door", "microwave_door"):
                self.frozen[n] = float(d.qpos[self.qadr[n]])

    def set(self, d: Device, action: str, value=None) -> str:
        a = _words(action)
        s = self.state[d.name]
        self.dirty = True
        for n in [n for n in self.frozen if n.startswith(("blind_" + _id(d.name), "fridge_door" if d.kind == "fridge" else "-",
                                                         "front_door" if d.kind == "door" else "-",
                                                         "microwave_door" if d.kind == "microwave" else "-"))]:
            del self.frozen[n]
        if d.kind == "light":
            if a in ("on", "turn on", "switch on"):
                s["on"] = True
                if value is not None:
                    s["brightness"] = int(max(1, min(100, float(value))))
                elif s["brightness"] < 5:
                    s["brightness"] = 100
            elif a in ("off", "turn off", "switch off"):
                s["on"] = False
            elif a == "toggle":
                s["on"] = not s["on"]
            elif a in ("dim", "set", "brightness", "brighten"):
                v = 30 if (value is None and a == "dim") else 100 if (value is None and a == "brighten") else value
                if v is None:
                    raise HomeError("Tell me a brightness, like 40 percent.")
                v = int(max(0, min(100, float(v))))
                s["on"] = v > 0
                s["brightness"] = max(v, 1)
            else:
                raise HomeError(f"A light can be turned on, off or dimmed, not '{action}'.")
            return f"{d.name} {'on' + ('' if s['brightness'] == 100 else f' at {s['brightness']}%') if s['on'] else 'off'}"
        if d.kind in ("tv", "stove", "kettle"):
            if a in ("on", "turn on", "switch on", "start", "boil"):
                s["on"] = True
            elif a in ("off", "turn off", "switch off", "stop"):
                s["on"] = False
            elif a == "toggle":
                s["on"] = not s["on"]
            else:
                raise HomeError(f"The {d.name} can be turned on or off.")
            if d.kind == "kettle" and s["on"]:
                s["boiled_at"] = None
            return f"{d.name} {'on' if s['on'] else 'off'}"
        if d.kind == "fan":
            speeds = d.spec["speeds"]
            v = _words(str(value)) if value is not None else ""
            if a in ("set", "speed") or v in speeds or v in ("1", "2", "3"):
                v = {"1": "low", "2": "medium", "3": "high"}.get(v, v)
                if v not in speeds:
                    raise HomeError("The fan has three speeds: low, medium and high.")
                s["speed"], s["on"] = v, True
            elif a in ("on", "turn on", "switch on", "start"):
                s["on"] = True
            elif a in ("off", "turn off", "switch off", "stop"):
                s["on"] = False
            elif a == "toggle":
                s["on"] = not s["on"]
            elif a in ("faster", "up"):
                order = list(speeds)
                s["speed"], s["on"] = order[min(len(order) - 1, order.index(s["speed"]) + 1)], True
            elif a in ("slower", "down"):
                order = list(speeds)
                s["speed"] = order[max(0, order.index(s["speed"]) - 1)]
            else:
                raise HomeError("The fan can be turned on, off, or set to low, medium or high.")
            return f"fan {'on ' + s['speed'] if s['on'] else 'off'}"
        if d.kind == "fridge":
            if a in ("open", "on"):
                s["open"] = True
            elif a in ("close", "shut", "off"):
                s["open"] = False
            else:
                raise HomeError("The fridge door can be opened or closed.")
            return f"fridge {'open' if s['open'] else 'closed'}"
        if d.kind == "microwave":
            if a in ("on", "turn on", "switch on", "start", "run", "heat", "set"):
                secs = float(value) if value not in (None, "") else d.spec["secs"]
                if not 1 <= secs <= 1800:
                    raise HomeError("The microwave runs from a second up to 30 minutes.")
                s["on"], s["left"], s["open"] = True, secs, False  # it shuts its door to start
                return f"microwave on for {_dur(secs)}"
            if a in ("off", "turn off", "switch off", "stop", "cancel", "pause"):
                s["on"], s["left"] = False, 0.0
                return "microwave off"
            if a in ("open",):
                s["open"], s["on"] = True, False  # opening the door stops it
                return "microwave door open"
            if a in ("close", "shut"):
                s["open"] = False
                return "microwave door closed"
            raise HomeError("The microwave can be started (for some seconds or minutes), stopped, opened or closed.")
        if d.kind == "washer":
            if a in ("on", "turn on", "switch on", "start", "run", "wash"):
                s["on"], s["left"] = True, float(value) if value not in (None, "") else d.spec["secs"]
                return "washing machine started"
            if a in ("off", "turn off", "switch off", "stop", "cancel", "pause"):
                s["on"], s["left"] = False, 0.0
                return "washing machine stopped"
            raise HomeError("The washing machine can be started or stopped.")
        if d.kind == "blinds":
            if a in ("open", "raise", "up", "on"):
                s["open"] = 100 if value is None else int(max(0, min(100, float(value))))
            elif a in ("close", "shut", "lower", "down", "off"):
                s["open"] = 0
            elif a in ("set", "position"):
                if value is None:
                    raise HomeError("Tell me how far to open them, like 50 percent.")
                s["open"] = int(max(0, min(100, float(value))))
            else:
                raise HomeError("Blinds can be opened, closed, or set to a percentage.")
            return f"{d.name} {'open' if s['open'] == 100 else 'closed' if s['open'] == 0 else f'{s['open']}% open'}"
        if d.kind == "door":
            if a in ("lock",):
                if s["open"]:
                    s["open"] = False
                s["locked"] = True
                return "front door closed and locked"
            if a in ("unlock",):
                s["locked"] = False
                return "front door unlocked"
            if a in ("open",):
                if s["locked"]:
                    raise HomeError("The front door is locked. Unlock it first.")
                s["open"] = True
                return "front door open"
            if a in ("close", "shut"):
                s["open"] = False
                return "front door closed"
            raise HomeError("The front door can be locked, unlocked, opened or closed.")
        if d.kind == "thermostat":
            if a in ("set", "temperature", "to") or (value is not None and a not in ("up", "down", "warmer", "cooler", "off", "heat", "cool", "auto")):
                if value is None:
                    raise HomeError("Tell me a temperature, like 21 degrees.")
                v = float(value)
                if v > 40:  # Fahrenheit
                    v = (v - 32) * 5 / 9
                if not 16 <= v <= 28:
                    raise HomeError("I keep the thermostat between 16 and 28 degrees.")
                s["target"] = round(v * 2) / 2
                if s["mode"] == "off":
                    s["mode"] = "auto"
            elif a in ("up", "warmer", "raise"):
                s["target"] = min(28.0, s["target"] + (float(value) if value else 1.0))
            elif a in ("down", "cooler", "lower"):
                s["target"] = max(16.0, s["target"] - (float(value) if value else 1.0))
            elif a in ("off", "turn off"):
                s["mode"] = "off"
            elif a in ("on", "turn on", "auto"):
                s["mode"] = "auto"
            elif a in ("heat", "cool"):
                s["mode"] = a
            else:
                raise HomeError("The thermostat can be set to a temperature, turned up or down, or turned off.")
            return f"thermostat {'off' if s['mode'] == 'off' else f'set to {s['target']:g}°C'}"
        raise HomeError(f"I can't control the {d.name}.")

    def scene_actions(self, name: str) -> list[tuple[str, str, object]]:
        if name == "good night":
            return ([(d.name, "off", None) for d in DEVICES if d.kind in ("light", "tv", "fan", "stove", "microwave")]
                    + [("living room blinds", "close", None), ("bedroom blinds", "close", None), ("front door", "lock", None)])
        if name == "movie":
            return [("living room light", "dim", 20), ("tv", "on", None), ("living room blinds", "close", None)]
        if name == "morning":
            return [("living room blinds", "open", None), ("bedroom blinds", "open", None), ("kitchen light", "on", None), ("kettle", "on", None)]
        if name == "away":
            return ([(d.name, "off", None) for d in DEVICES if d.kind in ("light", "tv", "fan", "stove", "kettle", "microwave")]
                    + [("front door", "lock", None)])
        if name == "home":
            return [("living room light", "on", 100), ("kitchen light", "on", None), ("living room blinds", "open", None)]
        raise HomeError(f"I don't know the scene '{name}'.")

    # physics

    def targets(self) -> dict[str, float]:
        """Actuator targets for the current state."""
        out = {}
        for d in DEVICES:
            i, s = _id(d.name), self.state[d.name]
            if d.kind == "light" and "switch" in d.spec:
                out[f"rocker_{i}"] = -ROCKER if s["on"] else ROCKER
            elif d.kind == "fan":
                out["fan"] = d.spec["speeds"][s["speed"]] if s["on"] else 0.0
            elif d.kind == "fridge":
                out["fridge_door"] = 1.45 if s["open"] else 0.0
            elif d.kind == "microwave":
                out["microwave_door"] = 1.5 if s["open"] else 0.0
                out["microwave_plate"] = 0.6 if s["on"] else 0.0
            elif d.kind == "washer":
                out["washer_drum"] = 6.0 if s["on"] else 0.0
            elif d.kind == "blinds":
                z0, z1 = d.spec["z"]
                out[f"blind_{i}"] = -(z1 - z0) * (1 - s["open"] / 100.0)
            elif d.kind == "door":
                out["front_door"] = 1.35 if s["open"] else 0.0
                out["deadbolt"] = 0.032 if s["locked"] else 0.0
        out.update(self.frozen)
        return out

    def act(self, ctrl: np.ndarray) -> None:
        for n, v in self.targets().items():
            ctrl[self.aid[n]] = v

    def update(self, d: mujoco.MjData, dt: float) -> list[str]:
        """Per control tick: visuals that follow the physics, and slow processes
        (kettle, stove, room temperature). Returns things worth telling the person."""
        m = self.m
        notes = []
        # the fridge lights up inside when its door opens
        door = float(d.qpos[self.qadr["fridge_door"]])
        on = door > 0.15
        m.light_active[self.fridge_light] = on
        m.mat_emission[self.mat["fridge_glow"]] = 1.0 if on else 0.0
        # and the microwave while it runs or stands open
        m.light_active[self.microwave_light] = self.state["microwave"]["on"] or float(d.qpos[self.qadr["microwave_door"]]) > 0.3
        # blinds: the fabric reaches from the roller down to the bar
        for dv in DEVICES:
            if dv.kind == "blinds":
                z0, z1 = dv.spec["z"]
                bar = z1 + float(d.qpos[self.qadr[f"blind_{_id(dv.name)}"]])
                g = self.fabric[dv.name]
                h = max(0.01, (z1 + 0.02 - bar) / 2)
                m.geom_size[g][2] = h
                m.geom_pos[g][2] = z1 + 0.02 - h
        # slow processes, ten times a second
        self._t += dt
        if self._t >= 0.1:
            step, self._t = self._t, 0.0
            st = self.state["stove"]
            self.stove_heat = min(1.0, self.stove_heat + step / 20.0) if st["on"] else max(0.0, self.stove_heat - step / 120.0)
            m.mat_rgba[self.mat["hob_glow"]][3] = 0.85 * self.stove_heat
            m.mat_emission[self.mat["hob_glow"]] = 0.9 * self.stove_heat
            k = self.state["kettle"]
            if k["on"]:
                k["temp"] = min(100.0, k["temp"] + step * 80.0 / self.devices["kettle"].spec["boil_secs"])
                if k["temp"] >= 100.0:
                    k["on"], k["boiled_at"] = False, float(d.time)
                    notes.append("The kettle has boiled.")
                    self.dirty = True
            else:
                k["temp"] = max(20.0, k["temp"] - step * 0.05)
            for name, done in (("microwave", "The microwave is done."), ("washing machine", "The washing machine has finished.")):
                ap = self.state[name]
                if ap["on"]:
                    ap["left"] = max(0.0, ap["left"] - step)
                    if ap["left"] <= 0.0:
                        ap["on"] = False
                        notes.append(done)
                        self.dirty = True
            steaming = k["temp"] > 90.0
            m.mat_rgba[self.mat["steam"]][3] = 0.35 if steaming else 0.0
            th = self.state["thermostat"]
            outdoor = 12.0
            want = th["target"]
            if th["mode"] == "off":
                action = "idle"
            elif th["temp"] < want - 0.3 and th["mode"] in ("auto", "heat"):
                action = "heating"
            elif th["temp"] > want + 0.3 and th["mode"] in ("auto", "cool"):
                action = "cooling"
            elif abs(th["temp"] - want) < 0.05:
                action = "idle"
            else:
                action = th["action"] if th["action"] != "idle" else "idle"
            rate = {"heating": 0.03, "cooling": -0.03}.get(action, 0.0)
            th["temp"] += step * (rate + (outdoor - th["temp"]) * 0.0004)
            if action != th["action"]:
                th["action"] = action
                self.dirty = True
        if self.dirty:
            self.dirty = False
            self._paint()
        return notes

    def _paint(self) -> None:
        m = self.m
        for dv in DEVICES:
            s = self.state[dv.name]
            if dv.kind == "light":
                lid = self.light[dv.name]
                b = s["brightness"] / 100.0 if s["on"] else 0.0
                m.light_active[lid] = s["on"]
                rgb = np.array([float(x) for x in dv.spec["color"].split()])
                m.light_diffuse[lid] = rgb * (0.6 * b)
                m.light_specular[lid] = 0.15 * b
                m.mat_emission[self.bulb_mat[dv.name]] = 1.0 * b
            elif dv.kind == "tv":
                mid = self.mat["tv_screen"]
                m.mat_rgba[mid] = [1, 1, 1, 1] if s["on"] else [0.02, 0.02, 0.025, 1]
                m.mat_emission[mid] = 0.85 if s["on"] else 0.0
            elif dv.kind == "kettle":
                mid = self.mat["kettle_led"]
                m.mat_rgba[mid] = [1, 0.2, 0.1, 1] if s["on"] else [0.25, 0.05, 0.05, 1]
                m.mat_emission[mid] = 1.0 if s["on"] else 0.0
            elif dv.kind == "door":
                m.mat_rgba[self.mat["lock_led"]] = [0.9, 0.1, 0.1, 1] if s["locked"] else [0.1, 0.85, 0.25, 1]
            elif dv.kind == "thermostat":
                c = {"heating": [1, 0.5, 0.1, 1], "cooling": [0.2, 0.55, 1, 1], "idle": [0.3, 0.8, 0.4, 1]}[s["action"]]
                if s["mode"] == "off":
                    c = [0.25, 0.25, 0.27, 1]
                m.mat_rgba[self.mat["thermo_ring"]] = c

    def check(self, d: mujoco.MjData, dv: Device) -> tuple[bool, bool]:
        """(settled, matches): has the physics reached what the state asks for?"""
        s = self.state[dv.name]
        tg = self.targets()
        i = _id(dv.name)
        if dv.kind == "light":
            ok = bool(self.m.light_active[self.light[dv.name]]) == s["on"]
            if "switch" in dv.spec:
                err = abs(float(d.qpos[self.qadr[f"rocker_{i}"]]) - tg[f"rocker_{i}"])
                return err < 0.05, ok and err < 0.08
            return True, ok
        if dv.kind == "fan":
            w = float(d.qvel[self.vadr["fan_spin"]])
            err = abs(w - tg["fan"])
            return err < 0.12 * max(1.0, tg["fan"]), err < 0.2 * max(1.0, tg["fan"])
        if dv.kind == "fridge":
            err = abs(float(d.qpos[self.qadr["fridge_door"]]) - tg["fridge_door"])
            return err < 0.03, err < 0.08
        if dv.kind == "microwave":
            e1 = abs(float(d.qpos[self.qadr["microwave_door"]]) - tg["microwave_door"])
            e2 = abs(float(d.qvel[self.vadr["microwave_plate"]]) - tg["microwave_plate"])
            return e1 < 0.03 and e2 < 0.05, e1 < 0.08 and e2 < 0.12
        if dv.kind == "washer":
            err = abs(float(d.qvel[self.vadr["washer_drum"]]) - tg["washer_drum"])
            return err < 0.3, err < 0.8
        if dv.kind == "blinds":
            err = abs(float(d.qpos[self.qadr[f"blind_{i}"]]) - tg[f"blind_{i}"])
            return err < 0.01, err < 0.03
        if dv.kind == "door":
            e1 = abs(float(d.qpos[self.qadr["front_door"]]) - tg["front_door"])
            e2 = abs(float(d.qpos[self.qadr["deadbolt"]]) - tg["deadbolt"])
            return e1 < 0.03 and e2 < 0.002, e1 < 0.08 and e2 < 0.004
        return True, True

    def describe(self, dv: Device) -> str:
        s = self.state[dv.name]
        if dv.kind == "light":
            return f"{dv.name}: {'on' + ('' if s['brightness'] == 100 else f' ({s['brightness']}%)') if s['on'] else 'off'}"
        if dv.kind == "tv":
            return f"TV: {'on' if s['on'] else 'off'}"
        if dv.kind == "fan":
            return f"ceiling fan: {'on, ' + s['speed'] if s['on'] else 'off'}"
        if dv.kind == "stove":
            return "stove: " + ("on" if s["on"] else "off, but the plates are still hot" if self.stove_hot() else "off")
        if dv.kind == "kettle":
            return "kettle: " + (f"heating ({s['temp']:.0f}°C)" if s["on"] else "just boiled" if s["temp"] > 90 else "off")
        if dv.kind == "fridge":
            return f"fridge door: {'open' if s['open'] else 'closed'}"
        if dv.kind == "microwave":
            return "microwave: " + (f"running, {_dur(s['left'])} left" if s["on"] else "off") + (", door open" if s["open"] else "")
        if dv.kind == "washer":
            return "washing machine: " + (f"washing, {_dur(s['left'])} left" if s["on"] else "off")
        if dv.kind == "blinds":
            o = s["open"]
            return f"{dv.name}: {'open' if o == 100 else 'closed' if o == 0 else f'{o}% open'}"
        if dv.kind == "door":
            return f"front door: {'open' if s['open'] else 'closed'}, {'locked' if s['locked'] else 'unlocked'}"
        if dv.kind == "thermostat":
            if s["mode"] == "off":
                return f"thermostat: off, it's {s['temp']:.1f}°C"
            return f"thermostat: set to {s['target']:g}°C, it's {s['temp']:.1f}°C ({s['action']})"
        return dv.name

    def summary(self) -> list[dict]:
        out = []
        for dv in DEVICES:
            out.append({"name": dv.name, "kind": dv.kind, "room": dv.room, "text": self.describe(dv), **self.state[dv.name]})
        return out
