"""The home: rooms, furniture, everyday objects, smart devices and three home robots.

Everything here is data plus one function, `build()`, that turns it into a
MuJoCo model. The layout is a small flat seen from above:

    y=7 +--------------+----------window----------+
        |   study      |        bedroom           |
     window desk       |   nightstand   bed       |
    y=4 +--door--------+-----door-----------------+
        |   kitchen    door      living room      |
        |  table fridge|   tv   coffee   sofa     |
        | counter sink stove     table   (you)    |
    y=0 +----window----+--window----front door----+
        x=0           x=4                       x=10

What you see comes from the web (decor.py, library.py): Poly Haven furniture
and textures, Google Scanned Objects. Smart devices live in devices.py.

The robots:

* **stretch**: Hello Robot Stretch 3 (MuJoCo Menagerie), the full-size home robot.
* **helper**: a mobile manipulator in the style of LeRobot's LeKiwi and
  XLeRobot: an omni-wheel base, a lift, and the SO-101 arm (Menagerie).
* **vacuum**: a robot vacuum that cleans the floor of a room.

Collision groups (contype / conaffinity bits): 1 static world, 2 objects,
4 robots. Robots touch furniture and objects, never the floor, each other or
themselves; objects touch everything. Geom group 3 holds collision shapes that
a real model covers (never drawn).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from . import assets, decor, devices

# ----- layout -----

WALL_H = 2.4
WALL_T = 0.1
HOUSE = (0.0, 10.0, 0.0, 7.0)


@dataclass
class Room:
    name: str
    aliases: list[str]
    x0: float
    x1: float
    y0: float
    y1: float
    floor_rgb: str

    def contains(self, x: float, y: float) -> bool:
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2)


ROOMS = [
    Room("kitchen", ["kitchen"], 0, 4, 0, 4, "0.70 0.72 0.70"),
    Room("living room", ["living room", "lounge", "living area", "sitting room"], 4, 10, 0, 4, "0.62 0.47 0.33"),
    Room("bedroom", ["bedroom", "bed room"], 4, 10, 4, 7, "0.55 0.58 0.66"),
    Room("study", ["study", "office", "study room", "home office"], 0, 4, 4, 7, "0.60 0.52 0.40"),
]

LOW_WALLS: list[tuple[float, float, float, float]] = []  # (kept for older layouts: none now)

# Wall segments (x0, y0, x1, y1) with door gaps left open between rooms.
WALLS = [
    (0, 0, 10, 0), (0, 7, 10, 7), (0, 0, 0, 7), (10, 0, 10, 7),
    (4, 0, 4, 1.4), (4, 2.6, 4, 7),            # kitchen | living room, door at y 1.4-2.6
    (0, 4, 1.4, 4), (2.6, 4, 6.4, 4),          # kitchen | study, door at x 1.4-2.6
    (7.6, 4, 10, 4),                           # living room | bedroom, door at x 6.4-7.6
]

# Holes in the outside walls: (axis the wall runs along, wall coordinate, from, to, z0, z1, kind).
# Robots never plan through them: path planning uses WALLS, which stay closed.
OPENINGS = [
    ("x", 0.0, 1.9, 2.8, 1.05, 2.0, "window"),    # kitchen, over the sink
    ("x", 0.0, 5.05, 6.55, 1.05, 2.05, "window"),  # living room, over the sideboard
    ("x", 0.0, 7.34, 8.16, 0.0, 2.11, "door"),     # the front door (its frame model covers the edges)
    ("x", 7.0, 5.0, 6.4, 1.05, 2.05, "window"),    # bedroom
    ("y", 0.0, 5.85, 6.85, 1.05, 2.05, "window"),  # study
]


@dataclass
class Furniture:
    """A static box for collisions and path planning. Most are covered by a real model
    (see decor.py) and then drawn unseen; `mat` names a photo texture when it shows."""

    name: str
    x0: float
    x1: float
    y0: float
    y1: float
    z1: float
    rgba: str
    z0: float = 0.0
    solid: bool = True  # blocks the robots' paths
    mat: str | None = None  # library texture role, or a devices material ("dev_steel")
    hidden: bool = False  # never drawn (something else draws it)


@dataclass
class Place:
    """Somewhere objects can be put: a surface or the inside of a container."""

    name: str
    aliases: list[str]
    room: str
    x0: float
    x1: float
    y0: float
    y1: float
    z: float  # height things rest at
    sides: str  # sides a robot can reach it from: any of "NSEW"
    container: bool = False
    hazard: str | None = None  # "hot": never put things here (the stove: only while it's hot)
    rim: float = 0.0  # top of a container's wall

    def contains(self, x: float, y: float, margin: float = 0.0) -> bool:
        return self.x0 - margin <= x <= self.x1 + margin and self.y0 - margin <= y <= self.y1 + margin


WOOD = "0.55 0.40 0.27 1"


def _counter(name: str, x0: float, x1: float) -> list[Furniture]:
    return [Furniture(name, x0, x1, 0.05, 0.65, 0.86, WOOD, mat="cabinet_wood"),
            Furniture(name + "_top", x0, x1, 0.05, 0.65, 0.90, "0.85 0.84 0.80 1", z0=0.86, mat="counter_top")]


FURNITURE = [
    # kitchen: a counter run along the south wall with the sink and the stove in it
    *_counter("counter", 0.05, 2.0),
    Furniture("sink_left", 2.0, 2.06, 0.05, 0.65, 0.90, "0.85 0.84 0.80 1", mat="counter_top"),
    Furniture("sink_right", 2.64, 2.7, 0.05, 0.65, 0.90, "0.85 0.84 0.80 1", mat="counter_top"),
    Furniture("sink_back", 2.06, 2.64, 0.05, 0.11, 0.90, "0.85 0.84 0.80 1", mat="counter_top"),
    Furniture("sink_front", 2.06, 2.64, 0.59, 0.65, 0.90, WOOD, mat="cabinet_wood"),
    Furniture("sink_cabinet", 2.06, 2.64, 0.11, 0.59, 0.70, WOOD, mat="cabinet_wood"),
    Furniture("sink_basin", 2.06, 2.64, 0.11, 0.59, 0.72, "0.72 0.73 0.75 1", z0=0.70, mat="dev_steel"),
    *_counter("counter_b", 2.7, 2.85),
    Furniture("stove", 2.85, 3.35, 0.05, 0.65, 0.859, "0.93 0.93 0.92 1", mat="dev_enamel"),
    *_counter("counter_c", 3.35, 3.9),
    Furniture("kettle", 3.5, 3.74, 0.18, 0.42, 1.2, "0.8 0.8 0.78 1", z0=0.9, solid=False),
    Furniture("fridge", 0.05, 0.83, 3.2, 3.9, 1.8, "0.72 0.73 0.75 1", hidden=True),
    Furniture("microwave", 0.06, 0.58, 0.06, 0.44, 1.21, "0.7 0.7 0.72 1", z0=0.90, hidden=True),
    Furniture("washing_machine", 2.70, 3.35, 3.27, 3.95, 0.85, "0.95 0.95 0.95 1", hidden=True),
    Furniture("kitchen_table", 0.633, 1.767, 1.847, 2.553, 0.80, "0.62 0.42 0.25 1"),
    Furniture("chairs", 0.05, 0.6, 1.76, 2.64, 0.5, "0.30 0.22 0.18 1"),
    Furniture("plant_kitchen", 3.42, 3.78, 3.42, 3.78, 0.45, "0.55 0.35 0.25 1"),
    # living room
    Furniture("sofa_seat", 9.13, 9.95, 1.0, 2.8, 0.45, "0.20 0.22 0.20 1"),
    Furniture("sofa_back", 9.65, 9.95, 1.0, 2.8, 0.71, "0.20 0.22 0.20 1"),
    Furniture("coffee_table", 7.5, 8.1, 1.3, 2.5, 0.39, "0.70 0.50 0.30 1"),
    Furniture("tv_stand", 4.19, 6.15, 3.43, 3.95, 0.64, "0.40 0.28 0.18 1"),
    Furniture("tv", 4.95, 5.39, 3.68, 3.86, 1.5, "0.05 0.05 0.06 1", z0=0.64, solid=False, hidden=True),
    Furniture("shelf", 5.03, 6.57, 0.05, 0.64, 0.949, "0.25 0.18 0.14 1"),
    Furniture("mantel_clock", 6.13, 6.47, 0.157, 0.283, 1.11, "0.3 0.2 0.12 1", z0=0.949, solid=False, hidden=True),
    Furniture("armchair", 8.58, 9.42, 0.08, 0.85, 0.5, "0.80 0.80 0.78 1"),
    Furniture("plant_living", 9.4, 9.8, 3.4, 3.8, 0.45, "0.55 0.35 0.25 1"),
    # bedroom
    Furniture("bed", 7.9, 9.94, 5.34, 6.83, 0.463, "0.92 0.92 0.96 1"),
    Furniture("nightstand", 7.236, 7.804, 6.518, 6.942, 0.70, "0.30 0.20 0.14 1"),
    Furniture("bedside_lamp", 7.6, 7.72, 6.8, 6.92, 1.07, "0.5 0.5 0.5 1", z0=0.70, solid=False, hidden=True),
    Furniture("wardrobe", 4.05, 4.54, 4.65, 5.79, 1.88, "0.55 0.40 0.28 1"),
    Furniture("laundry_floor", 5.3, 5.75, 6.25, 6.65, 0.02, "0.80 0.66 0.45 1", solid=True, mat="wicker"),
    # study
    Furniture("desk", 0.5, 2.5, 6.0, 6.947, 0.788, "0.45 0.47 0.50 1"),
    Furniture("laptop", 0.82, 1.18, 6.49, 6.75, 1.09, "0.85 0.84 0.80 1", z0=0.788, solid=False, hidden=True),
    Furniture("books", 0.58, 1.13, 6.80, 6.92, 1.03, "0.4 0.2 0.1 1", z0=0.788, solid=False, hidden=True),
    Furniture("desk_lamp", 2.3, 2.4, 6.85, 6.95, 0.9, "0.9 0.4 0.1 1", z0=0.788, solid=False, hidden=True),
    Furniture("bookcase", 0.05, 0.63, 4.30, 5.68, 2.06, "0.50 0.36 0.24 1"),
    Furniture("plant_study", 3.42, 3.78, 6.42, 6.78, 0.45, "0.55 0.35 0.25 1"),
]

# Low rims that make containers (look-only walls; the box underneath blocks).
RIMS = [
    # the wooden fruit bowl on the kitchen table
    ("fruit_bowl", 1.35, 1.65, 2.18, 2.48, 0.80, 0.875, 0.02, "0.55 0.35 0.20 1"),
    # the wicker laundry basket on the bedroom floor
    ("laundry_basket", 5.3, 5.75, 6.25, 6.65, 0.0, 0.22, 0.02, "0.80 0.66 0.45 1"),
]

PLACES = [
    Place("kitchen counter", ["counter", "kitchen counter", "worktop", "countertop"], "kitchen", 0.1, 1.95, 0.1, 0.6, 0.90, "N"),
    Place("sink", ["sink", "kitchen sink"], "kitchen", 2.08, 2.62, 0.13, 0.57, 0.72, "N", container=True, rim=0.90),
    Place("stove", ["stove", "cooker", "hob", "oven"], "kitchen", 2.88, 3.32, 0.1, 0.6, 0.86, "N", hazard="hot"),
    Place("kitchen table", ["table", "kitchen table", "dining table"], "kitchen", 0.66, 1.74, 1.87, 2.53, 0.80, "NSE"),
    Place("fruit bowl", ["fruit bowl", "bowl", "fruit basket"], "kitchen", 1.38, 1.62, 2.21, 2.45, 0.815, "NE", container=True, rim=0.875),
    Place("coffee table", ["coffee table", "living room table"], "living room", 7.53, 8.07, 1.33, 2.47, 0.39, "NSW"),
    Place("tv stand", ["tv stand", "tv table", "tv cabinet", "media unit"], "living room", 4.25, 6.1, 3.47, 3.9, 0.64, "S"),
    Place("shelf", ["shelf", "living room shelf", "sideboard", "console"], "living room", 5.08, 6.52, 0.25, 0.58, 0.949, "N"),
    Place("bed", ["bed", "my bed"], "bedroom", 7.95, 9.4, 5.4, 6.78, 0.463, "S"),
    Place("nightstand", ["nightstand", "bedside table", "night stand", "bedside"], "bedroom", 7.28, 7.76, 6.55, 6.9, 0.70, "S"),
    Place("laundry basket", ["laundry basket", "laundry", "hamper", "basket"], "bedroom", 5.33, 5.72, 6.28, 6.62, 0.02, "SE", container=True, rim=0.22),
    Place("desk", ["desk", "study desk", "work desk"], "study", 0.55, 2.45, 6.05, 6.9, 0.788, "S"),
]


@dataclass
class Obj:
    """A thing a robot can pick up: a simple collision shape, dressed in a scanned or
    photographed model from the web when one is downloaded (decor.OBJECT_MODELS)."""

    name: str
    aliases: list[str]
    shape: str  # "cylinder" | "sphere" | "box" | "capsule"
    size: tuple[float, ...]  # MuJoCo half sizes
    rgba: str
    mass: float
    place: str
    x: float
    y: float
    yaw: float = 0.0
    hazard: str | None = None  # "sharp"/"chemical": never carried; "medication": strong confirmation

    @property
    def half_height(self) -> float:
        if self.shape == "sphere":
            return self.size[0]
        if self.shape == "capsule":  # lying down
            return self.size[0]
        return self.size[-1] if self.shape == "box" else self.size[1]

    @property
    def footprint(self) -> float:
        """Largest horizontal half-extent, whichever way it lies."""
        if self.shape == "capsule":
            return self.size[0] + self.size[1]
        if self.shape == "box":
            return math.hypot(self.size[0], self.size[1])
        return self.size[0]

    @property
    def grip_width(self) -> float:
        """How wide the jaws must close across it (top-down)."""
        if self.shape in ("sphere", "cylinder", "capsule"):
            return 2 * self.size[0]
        return 2 * min(self.size[0], self.size[1])


OBJECTS = [
    # kitchen
    Obj("white mug", ["white mug", "mug", "cup", "coffee mug", "white cup", "my mug"], "cylinder", (0.04, 0.041), "0.95 0.95 0.93 1", 0.25, "kitchen counter", 0.75, 0.42),
    Obj("lime", ["lime"], "sphere", (0.03,), "0.45 0.70 0.20 1", 0.07, "kitchen counter", 1.45, 0.45),
    Obj("sponge", ["sponge", "dish sponge"], "box", (0.045, 0.03, 0.015), "0.95 0.85 0.15 1", 0.03, "kitchen counter", 1.75, 0.42, yaw=1.57),
    Obj("knife", ["knife", "kitchen knife"], "box", (0.1, 0.012, 0.006), "0.75 0.75 0.78 1", 0.08, "kitchen counter", 0.98, 0.47, hazard="sharp"),
    Obj("bleach", ["bleach", "bleach bottle", "cleaner", "cleaning bottle", "toilet cleaner"], "box", (0.044, 0.031, 0.147), "0.55 0.25 0.65 1", 0.6, "kitchen counter", 1.2, 0.3, hazard="chemical"),
    Obj("apple", ["apple", "red apple"], "sphere", (0.034,), "0.80 0.10 0.10 1", 0.15, "kitchen table", 1.0, 2.0),
    Obj("lemon", ["lemon"], "sphere", (0.034,), "0.98 0.85 0.20 1", 0.12, "kitchen table", 0.85, 2.38),
    Obj("blue mug", ["blue mug", "blue cup", "teal mug", "green mug"], "cylinder", (0.041, 0.031), "0.20 0.55 0.55 1", 0.2, "kitchen table", 1.45, 2.0),
    Obj("kiwi", ["kiwi", "kiwi fruit"], "sphere", (0.035,), "0.55 0.42 0.25 1", 0.09, "fruit bowl", 1.5, 2.33),
    # living room
    Obj("tv remote", ["remote", "tv remote", "remote control", "the remote"], "box", (0.075, 0.022, 0.01), "0.12 0.12 0.12 1", 0.1, "coffee table", 7.62, 1.9, yaw=1.57),
    Obj("water bottle", ["water bottle", "bottle", "water"], "cylinder", (0.028, 0.08), "0.55 0.80 0.95 0.9", 0.25, "coffee table", 7.85, 2.3),
    Obj("pill bottle", ["pill bottle", "pills", "medicine", "medication", "my pills", "tablets", "vitamins", "supplements"], "cylinder", (0.027, 0.049), "0.95 0.95 0.95 1", 0.08, "tv stand", 5.85, 3.62, hazard="medication"),
    Obj("rubber duck", ["rubber duck", "duck", "toy", "toy duck", "the toy"], "box", (0.035, 0.049, 0.047), "1.0 0.75 0.05 1", 0.05, "floor", 6.3, 2.7),
    # bedroom
    Obj("phone", ["phone", "my phone", "mobile", "smartphone", "cell phone"], "box", (0.072, 0.035, 0.005), "0.10 0.10 0.12 1", 0.17, "bed", 8.4, 5.6, yaw=1.57),
    Obj("glasses", ["glasses", "reading glasses", "my glasses", "spectacles"], "box", (0.06, 0.02, 0.012), "0.35 0.20 0.12 1", 0.03, "nightstand", 7.42, 6.62, yaw=1.57),
    Obj("watch", ["watch", "my watch", "wrist watch", "wristwatch"], "box", (0.018, 0.1, 0.005), "0.75 0.75 0.75 1", 0.05, "nightstand", 7.6, 6.68),
    Obj("sock", ["sock", "socks", "dirty sock"], "box", (0.05, 0.02, 0.01), "0.90 0.90 0.90 1", 0.02, "floor", 6.6, 5.3),
    # study
    Obj("keys", ["keys", "my keys", "house keys", "key"], "box", (0.03, 0.015, 0.008), "0.80 0.70 0.25 1", 0.05, "desk", 1.8, 6.2),
    Obj("pen", ["pen", "biro"], "capsule", (0.006, 0.06), "0.10 0.20 0.70 1", 0.01, "desk", 1.4, 6.2, yaw=1.57),
]

HELPER_HOME = (5.0, 2.0, 0.0)
STRETCH_HOME = (2.9, 5.1, 3.1416)  # Hello Robot Stretch 3 parks in the study
STRETCH_R = 0.25
STRETCH_MOUNT_X = 0.11  # puts the middle of Stretch's footprint on the turning axis
VACUUM_DOCK = (4.35, 0.35, 0.0)
USER_SEAT = (9.25, 1.9)  # the person on the sofa ("me")
USER_STAND = (8.5, 2.95)  # where a robot waits beside them
HANDOVER_PLACE = "coffee table"  # "bring me X" puts X here, as close to them as it can reach
FLOOR_PLACE = Place("floor", ["floor", "ground"], "", 0, 10, 0, 7, 0.0, "NSEW")

# Helper robot geometry (metres)
HELPER_R = 0.2
ARM_X = 0.23  # arm base, forward of the base centre
LIFT_Z0 = 0.10  # arm base height with the lift at 0
LIFT_MAX = 0.95
VACUUM_R = 0.17


def blocked_on(place: Place, x: float, y: float, r: float) -> bool:
    """Is (x, y) on `place` taken by something standing on it (a lamp, the TV, a laptop)?"""
    for f in FURNITURE:
        if place.z - 0.005 <= f.z0 < place.z + 0.03 and f.x0 - r < x < f.x1 + r and f.y0 - r < y < f.y1 + r:
            return True
    return False


def room_at(x: float, y: float) -> Room | None:
    for r in ROOMS:
        if r.contains(x, y):
            return r
    return None


# ----- occupancy -----

RES = 0.05


class Grid:
    """2D occupancy of the static world, for path planning."""

    def __init__(self) -> None:
        x0, x1, y0, y1 = HOUSE
        self.nx = int(round((x1 - x0) / RES))
        self.ny = int(round((y1 - y0) / RES))
        occ = np.zeros((self.nx, self.ny), dtype=bool)
        for (ax, ay, bx, by) in WALLS + LOW_WALLS:
            self._box(occ, min(ax, bx) - WALL_T / 2, max(ax, bx) + WALL_T / 2, min(ay, by) - WALL_T / 2, max(ay, by) + WALL_T / 2)
        for f in FURNITURE:
            if f.solid:
                self._box(occ, f.x0, f.x1, f.y0, f.y1)
        # the person on the sofa (feet in front of it)
        self._box(occ, USER_SEAT[0] - 0.55, USER_SEAT[0] + 0.2, USER_SEAT[1] - 0.3, USER_SEAT[1] + 0.3)
        self.occ = occ
        self._inflated: dict[float, np.ndarray] = {}

    def _box(self, occ: np.ndarray, x0: float, x1: float, y0: float, y1: float) -> None:
        i0, i1 = max(0, int(math.floor(x0 / RES))), min(self.nx, int(math.ceil(x1 / RES)))
        j0, j1 = max(0, int(math.floor(y0 / RES))), min(self.ny, int(math.ceil(y1 / RES)))
        occ[i0:i1, j0:j1] = True

    def cell(self, x: float, y: float) -> tuple[int, int]:
        return (min(self.nx - 1, max(0, int(x / RES))), min(self.ny - 1, max(0, int(y / RES))))

    def center(self, i: int, j: int) -> tuple[float, float]:
        return ((i + 0.5) * RES, (j + 0.5) * RES)

    def inflated(self, r: float) -> np.ndarray:
        key = round(r, 3)
        if key not in self._inflated:
            k = int(math.ceil(r / RES))
            out = self.occ.copy()
            pts = np.argwhere(self.occ)
            offs = [(di, dj) for di in range(-k, k + 1) for dj in range(-k, k + 1) if (di * di + dj * dj) * RES * RES <= r * r]
            for di, dj in offs:
                i = np.clip(pts[:, 0] + di, 0, self.nx - 1)
                j = np.clip(pts[:, 1] + dj, 0, self.ny - 1)
                out[i, j] = True
            self._inflated[key] = out
        return self._inflated[key]

    def occupancy(self, r: float, discs=()) -> np.ndarray:
        """Inflated occupancy plus round obstacles (x, y, radius), e.g. other robots."""
        occ = self.inflated(r)
        if not discs:
            return occ
        occ = occ.copy()
        cx = (np.arange(self.nx)[:, None] + 0.5) * RES
        cy = (np.arange(self.ny)[None, :] + 0.5) * RES
        for x, y, rr in discs:
            occ |= (cx - x) ** 2 + (cy - y) ** 2 <= (rr + r) ** 2
        return occ

    def free(self, x: float, y: float, r: float, discs=()) -> bool:
        return not self.occupancy(r, discs)[self.cell(x, y)]

    def line_free(self, a: tuple[float, float], b: tuple[float, float], r: float, discs=(), occ=None) -> bool:
        occ = self.occupancy(r, discs) if occ is None else occ
        d = math.dist(a, b)
        n = max(2, int(d / (RES / 2)))
        for t in np.linspace(0, 1, n):
            if occ[self.cell(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)]:
                return False
        return True

    def nearest_free(self, x: float, y: float, r: float, max_d: float = 1.0, discs=()) -> tuple[float, float] | None:
        occ = self.occupancy(r, discs)
        ci, cj = self.cell(x, y)
        k = int(max_d / RES)
        best = None
        for di in range(-k, k + 1):
            for dj in range(-k, k + 1):
                i, j = ci + di, cj + dj
                if 0 <= i < self.nx and 0 <= j < self.ny and not occ[i, j]:
                    d = di * di + dj * dj
                    if best is None or d < best[0]:
                        best = (d, i, j)
        return self.center(best[1], best[2]) if best else None

    def path(self, a: tuple[float, float], b: tuple[float, float], r: float, discs=()) -> list[tuple[float, float]] | None:
        """A* on the inflated grid (plus round obstacles), then shortcut to straight segments."""
        import heapq

        occ = self.occupancy(r, discs)
        start, goal = self.cell(*a), self.cell(*b)
        if occ[goal]:
            return None
        if occ[start]:  # started inside the margin (e.g. parked at a table): step out first
            s = self.nearest_free(a[0], a[1], r, 0.6, discs)
            if s is None:
                return None
            start = self.cell(*s)
        dirs = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
        g = {start: 0.0}
        came: dict[tuple[int, int], tuple[int, int]] = {}
        h = lambda c: math.hypot(c[0] - goal[0], c[1] - goal[1])  # noqa: E731
        openq = [(h(start), start)]
        while openq:
            _, c = heapq.heappop(openq)
            if c == goal:
                break
            for di, dj, w in dirs:
                n = (c[0] + di, c[1] + dj)
                if not (0 <= n[0] < self.nx and 0 <= n[1] < self.ny) or occ[n]:
                    continue
                ng = g[c] + w
                if ng < g.get(n, 1e18):
                    g[n] = ng
                    came[n] = c
                    heapq.heappush(openq, (ng + h(n), n))
        if goal not in g:
            return None
        cells = [goal]
        while cells[-1] != start:
            cells.append(came[cells[-1]])
        cells.reverse()
        pts = [a] + [self.center(*c) for c in cells[1:-1]] + [b]
        # shortcut: keep the farthest point still in line of sight
        occ_s = self.occupancy(r * 0.95, discs)
        out = [pts[0]]
        i = 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and not self.line_free(pts[i], pts[j], r * 0.95, occ=occ_s):
                j -= 1
            out.append(pts[j])
            i = j
        return out


# ----- model -----


def _f(v) -> str:
    return " ".join(f"{x:.4g}" for x in v)


def _box_geom(name: str, x0, x1, y0, y1, z0, z1, rgba: str, contype=1, conaffinity=6, extra="") -> str:
    return (
        f'<geom name="{name}" type="box" pos="{_f([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2])}" '
        f'size="{_f([(x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2])}" rgba="{rgba}" contype="{contype}" conaffinity="{conaffinity}" {extra}/>'
    )


def dirt_spots(grid: Grid, per_room: int = 30, seed: int = 7) -> list[tuple[str, float, float]]:
    rng = random.Random(seed)
    free = grid.inflated(VACUUM_R)
    spots = []
    for room in ROOMS:
        n = 0
        tries = 0
        while n < per_room and tries < 5000:
            tries += 1
            x = rng.uniform(room.x0 + 0.2, room.x1 - 0.2)
            y = rng.uniform(room.y0 + 0.2, room.y1 - 0.2)
            if not free[grid.cell(x, y)]:
                spots.append((room.name, x, y))
                n += 1
    return spots


def _lookat(pos, target) -> str:
    """xyaxes for a camera at `pos` looking at `target` (horizon kept level)."""
    p, t = np.array(pos, float), np.array(target, float)
    f = t - p
    f /= np.linalg.norm(f)
    x = np.cross(f, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    return _f(list(x) + list(y))


def _walls(a: "decor.Assets") -> list[str]:
    """Wall boxes, with holes cut for the windows and the front door, plus frames and glass."""
    wall_mat = a.texture("wall", (0.5, 0.5))
    look = f'material="{wall_mat}"' if wall_mat else 'rgba="0.96 0.95 0.92 1"'
    out = []

    def box(name, x0, x1, y0, y1, z0, z1, extra):
        out.append(f'<geom name="{name}" type="box" pos="{_f([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2])}" '
                   f'size="{_f([(x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2])}" {extra}/>')

    h = WALL_T / 2
    for k, (ax, ay, bx, by) in enumerate(WALLS):
        along = "x" if ay == by else "y"
        c = ay if along == "x" else ax
        lo, hi = (min(ax, bx), max(ax, bx)) if along == "x" else (min(ay, by), max(ay, by))
        holes = sorted((o for o in OPENINGS if o[0] == along and abs(o[1] - c) < 1e-6 and lo <= o[2] and o[3] <= hi),
                       key=lambda o: o[2])
        cuts = [(lo - h, h)]  # solid stretches: (from, to) along the wall, full height
        spans = []
        s = lo - h
        for o in holes:
            spans.append((s, o[2], 0.0, WALL_H))
            if o[4] > 0:
                spans.append((o[2], o[3], 0.0, o[4]))
            spans.append((o[2], o[3], o[5], WALL_H))
            s = o[3]
        spans.append((s, hi + h, 0.0, WALL_H))
        del cuts
        for j, (s0, s1, z0, z1) in enumerate(spans):
            if s1 - s0 < 1e-4:
                continue
            col = 'contype="1" conaffinity="6"' if z0 == 0.0 else 'contype="0" conaffinity="0"'
            if along == "x":
                box(f"wall{k}_{j}", s0, s1, c - h, c + h, z0, z1, f"{look} {col}")
            else:
                box(f"wall{k}_{j}", c - h, c + h, s0, s1, z0, z1, f"{look} {col}")
        for j, o in enumerate(holes):
            if o[6] != "window":
                continue
            _, _, s0, s1, z0, z1, _ = o
            t = 0.03
            frame = 'material="dev_plate" contype="0" conaffinity="0"'
            glass = 'material="dev_glass" contype="0" conaffinity="0"'
            if along == "x":
                box(f"win{k}_{j}_glass", s0, s1, c - 0.006, c + 0.006, z0, z1, glass)
                box(f"win{k}_{j}_sill", s0 - 0.04, s1 + 0.04, c - h - 0.04, c + h, z0 - 0.03, z0, frame)
                box(f"win{k}_{j}_l", s0, s0 + t, c - h, c + h, z0, z1, frame)
                box(f"win{k}_{j}_r", s1 - t, s1, c - h, c + h, z0, z1, frame)
                box(f"win{k}_{j}_t", s0, s1, c - h, c + h, z1 - t, z1, frame)
                box(f"win{k}_{j}_m", (s0 + s1) / 2 - 0.015, (s0 + s1) / 2 + 0.015, c - 0.02, c + 0.02, z0, z1, frame)
            else:
                box(f"win{k}_{j}_glass", c - 0.006, c + 0.006, s0, s1, z0, z1, glass)
                box(f"win{k}_{j}_sill", c - h, c + h + 0.04, s0 - 0.04, s1 + 0.04, z0 - 0.03, z0, frame)
                box(f"win{k}_{j}_l", c - h, c + h, s0, s0 + t, z0, z1, frame)
                box(f"win{k}_{j}_r", c - h, c + h, s1 - t, s1, z0, z1, frame)
                box(f"win{k}_{j}_t", c - h, c + h, s0, s1, z1 - t, z1, frame)
                box(f"win{k}_{j}_m", c - 0.02, c + 0.02, (s0 + s1) / 2 - 0.015, (s0 + s1) / 2 + 0.015, z0, z1, frame)
    return out


def _xml(grid: Grid) -> str:
    a = decor.Assets()
    g = []
    # floors per room (visual, slightly raised to avoid z-fighting with the ground)
    for r in ROOMS:
        role = decor.SURFACES.get(r.name)
        cover = {"floor_wood": 1.7, "floor_tiles": 1.9, "floor_carpet": 0.27, "floor_study": 1.7}.get(role, 1.0)
        mat = a.texture(role, (1 / cover, 1 / cover)) if role else None
        look = f'material="{mat}"' if mat else f'rgba="{r.floor_rgb} 1"'
        g.append(f'<geom name="floor_{_id(r.name)}" type="box" pos="{_f([(r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, -0.00475])}" '
                 f'size="{_f([(r.x1 - r.x0) / 2, (r.y1 - r.y0) / 2, 0.00525])}" {look} contype="0" conaffinity="0"/>')
    rug = a.texture("rug", (1 / 0.31, 1 / 0.39))
    if rug:
        g.append(f'<geom name="rug" type="box" pos="7.8 1.9 0.002" size="0.85 0.95 0.002" material="{rug}" contype="0" conaffinity="0"/>')
    g.extend(_walls(a))
    pieces, covered = decor.pieces_xml(a)
    cover_of = {"cabinet_wood": 0.6, "counter_top": 1.8}
    wicker = None
    m_basket = decor.library.model("wicker_basket_02")
    if m_basket is not None and m_basket.parts and m_basket.parts[0].texture is not None:
        a.add("tex_wicker", f'<texture name="tex_wicker" type="2d" file="{m_basket.parts[0].texture}"/>')
        wicker = a.add("mat_wicker", '<material name="mat_wicker" texture="tex_wicker" texrepeat="3 3" texuniform="true"/>')
    for f in FURNITURE:
        if f.name.endswith("_floor") and f.mat != "wicker":
            continue
        if f.hidden or f.name in covered:
            extra = 'group="3"'  # collides, never drawn: a real model stands here
        elif f.mat == "wicker" and wicker:
            extra = f'material="{wicker}"'
        elif f.mat and f.mat.startswith("dev_"):
            extra = f'material="{f.mat}"'
        elif f.mat:
            c = cover_of.get(f.mat, 1.0)
            mat = a.texture(f.mat, (1 / c, 1 / c))
            extra = f'material="{mat}"' if mat else ""
        else:
            extra = ""
        g.append(_box_geom(f.name, f.x0, f.x1, f.y0, f.y1, f.z0, f.z1, f.rgba, extra=extra))
    for (name, x0, x1, y0, y1, z0, z1, t, rgba) in RIMS:
        show = "" if (name == "laundry_basket" and wicker) else 'group="3"' if name in covered else ""
        look = f'material="{wicker}"' if (name == "laundry_basket" and wicker) else ""
        extra = f"{show} {look}".strip()
        g.append(_box_geom(f"{name}_base", x0, x1, y0, y1, z0, z0 + 0.015, rgba, extra=extra))
        g.append(_box_geom(f"{name}_w", x0, x0 + t, y0, y1, z0, z1, rgba, extra=extra))
        g.append(_box_geom(f"{name}_e", x1 - t, x1, y0, y1, z0, z1, rgba, extra=extra))
        g.append(_box_geom(f"{name}_s", x0, x1, y0, y0 + t, z0, z1, rgba, extra=extra))
        g.append(_box_geom(f"{name}_n", x0, x1, y1 - t, y1, z0, z1, rgba, extra=extra))
    # docks
    hx, hy, _ = HELPER_HOME
    vx, vy, _ = VACUUM_DOCK
    g.append(f'<geom name="vacuum_dock" type="box" pos="{vx - 0.18} {vy} 0.04" size="0.03 0.15 0.04" rgba="0.2 0.2 0.22 1" contype="0" conaffinity="0"/>')
    g.append(f'<geom name="helper_spot" type="cylinder" pos="{hx} {hy} 0.0045" size="0.26 0.0008" rgba="0.3 0.6 0.9 0.35" contype="0" conaffinity="0"/>')
    # dirt for the vacuum: look-only specks, hidden once vacuumed
    for k, (_, x, y) in enumerate(dirt_spots(grid)):
        g.append(f'<geom name="dirt{k}" type="cylinder" pos="{x:.3f} {y:.3f} 0.0052" size="0.018 0.0008" rgba="0.33 0.25 0.18 1" contype="0" conaffinity="0"/>')

    objs = []
    places = {p.name: p for p in PLACES}
    for o in OBJECTS:
        z = (places[o.place].z if o.place in places else 0.0) + o.half_height + 0.002
        quat = f"{math.cos(o.yaw / 2):.5f} 0 0 {math.sin(o.yaw / 2):.5f}"
        look = decor.object_xml(a, o.name)
        hide = ' group="3"' if look else ""
        roll = 'condim="6" friction="1 0.02 0.01"' if o.shape in ("sphere", "capsule") else 'condim="4" friction="1 0.01 0.001"'
        phys = f'mass="{o.mass}" contype="2" conaffinity="7" {roll} solref="0.01 1" priority="1"{hide}'
        if o.shape == "capsule":  # lying down: the capsule axis turned from z to x
            geom = f'<geom name="{_id(o.name)}" type="capsule" size="{o.size[0]} {o.size[1]}" euler="0 1.5708 0" rgba="{o.rgba}" {phys}/>'
        else:
            geom = f'<geom name="{_id(o.name)}" type="{o.shape}" size="{_f(o.size)}" rgba="{o.rgba}" {phys}/>'
        objs.append(f'<body name="obj_{_id(o.name)}" pos="{o.x} {o.y} {z:.4f}" quat="{quat}"><freejoint name="obj_{_id(o.name)}"/>{geom}{look}</body>')

    ground = a.texture("outdoor", (0.5, 0.5))
    ground_look = f'material="{ground}"' if ground else 'material="ground"'
    dev_world = devices.xml_world(decor.fan_blades_xml(a), a)
    # the robots' bodies: LeKiwi's base (from XLeRobot) under the helper, a real robot vacuum
    helper_look = decor.look_xml(a, "lekiwi_base", yaw=-math.pi / 2, scale=1.3)
    vacuum_look = decor.look_xml(a, "robot_vacuum", yaw=math.pi / 2)
    cams = {
        "overview": ((5.0, 0.2, 11.5), (5.0, 3.6, 0.0)),
        "kitchen": ((3.6, 0.7, 2.35), (1.2, 2.6, 0.5)),
        "living_room": ((4.6, 0.7, 2.35), (8.4, 2.6, 0.4)),
        "bedroom": ((4.9, 4.45, 2.35), (8.6, 6.3, 0.4)),
        "study": ((3.6, 4.45, 2.35), (1.2, 6.3, 0.5)),
        "front_door": ((9.0, -2.3, 2.0), (7.75, 0.0, 1.0)),  # the porch: the door, its lock light, who comes
    }
    fov = {"overview": 48, "front_door": 60}
    cam_xml = "\n    ".join(f'<camera name="{n}" pos="{_f(p)}" xyaxes="{_lookat(p, t)}" fovy="{fov.get(n, 72)}"/>' for n, (p, t) in cams.items())

    hx, hy, hyaw = HELPER_HOME
    vx, vy, vyaw = VACUUM_DOCK
    body = "\n    ".join(g)
    return f"""
<mujoco model="home">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" iterations="30" ls_iterations="30"/>
  <size memory="400M"/>
  <visual>
    <global offwidth="1280" offheight="800" azimuth="-90" elevation="-55"/>
    <headlight ambient="0.42 0.42 0.42" diffuse="0.2 0.2 0.2" specular="0.03 0.03 0.03"/>
    <quality shadowsize="4096"/>
    <map znear="0.01" zfar="60"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.80 0.86 0.92" rgb2="0.55 0.62 0.72" width="256" height="1536"/>
    <texture name="ground" type="2d" builtin="checker" rgb1="0.62 0.68 0.58" rgb2="0.58 0.64 0.54" width="300" height="300"/>
    <material name="ground" texture="ground" texrepeat="12 12" texuniform="true"/>
    <material name="robot_white" rgba="0.94 0.94 0.95 1" specular="0.3"/>
    <material name="robot_dark" rgba="0.15 0.16 0.18 1"/>
    <material name="robot_accent" rgba="1 0.82 0.12 1"/>
    {devices.xml_assets()}
    {"\n    ".join(a.lines)}
  </asset>
  <default>
    <default class="robotgeom">
      <geom contype="4" conaffinity="2"/>
    </default>
    <default class="look">
      <geom contype="0" conaffinity="0"/>
    </default>
  </default>
  <worldbody>
    <light name="sun" pos="7 -6 12" dir="-0.25 0.45 -0.86" directional="true" diffuse="0.42 0.40 0.37" specular="0.1 0.1 0.1" castshadow="true"/>
    <geom name="ground" type="plane" size="30 30 0.1" pos="5 3.5 -0.011" {ground_look} contype="1" conaffinity="2"/>
    <geom name="floor" type="box" pos="5 3.5 -0.05" size="5 3.5 0.05" rgba="0 0 0 0" group="3" contype="1" conaffinity="2"/>
    {cam_xml}
    {body}
    {pieces}
    {dev_world}
    {"".join(objs)}

    <body name="helper" pos="0 0 0" childclass="robotgeom">
      <joint name="helper_x" type="slide" axis="1 0 0" damping="20"/>
      <joint name="helper_y" type="slide" axis="0 1 0" damping="20"/>
      <joint name="helper_yaw" type="hinge" axis="0 0 1" damping="5"/>
      <geom name="helper_base" type="cylinder" pos="0 0 0.075" size="{HELPER_R} 0.045" material="robot_white" mass="7"{' group="3"' if helper_look else ''}/>
      {helper_look or '<geom type="cylinder" pos="0 0 0.124" size="0.17 0.004" material="robot_dark" class="look"/>'}
      <geom name="helper_mast" type="box" pos="0.16 0 0.66" size="0.025 0.05 0.52" material="robot_dark" mass="1.5"/>
      <geom type="box" pos="0.16 0 1.2" size="0.05 0.08 0.035" material="robot_white" class="look"/>
      <geom type="sphere" pos="0.2 0.04 1.2" size="0.012" rgba="0.1 0.7 1 1" class="look"/>
      <geom type="sphere" pos="0.2 -0.04 1.2" size="0.012" rgba="0.1 0.7 1 1" class="look"/>
      <camera name="helper_eye" pos="0.21 0 1.2" xyaxes="0 -1 0 0.55 0 0.84" fovy="75"/>
      <camera name="helper_follow" mode="track" pos="-1.6 -1.4 1.9" xyaxes="0.66 -0.75 0 0.4 0.35 0.85" fovy="60"/>
      <body name="helper_carriage" pos="{ARM_X - 0.03} 0 {LIFT_Z0 - 0.02}" gravcomp="1">
        <joint name="helper_lift" type="slide" axis="0 0 1" range="0 {LIFT_MAX}" damping="50"/>
        <geom name="helper_carriage" type="box" pos="-0.02 0 0" size="0.035 0.06 0.02" material="robot_accent" mass="0.4"/>
        <frame name="arm_mount" pos="0.03 0 0.02"/>
      </body>
    </body>

    <body name="stretch" pos="0 0 0" childclass="robotgeom">
      <joint name="stretch_x" type="slide" axis="1 0 0" damping="40"/>
      <joint name="stretch_y" type="slide" axis="0 1 0" damping="40"/>
      <joint name="stretch_yaw" type="hinge" axis="0 0 1" damping="10"/>
      <geom type="box" pos="0 0 0.02" size="0.01 0.01 0.01" class="look" mass="1"/>
      <camera name="stretch_follow" mode="track" pos="-1.6 1.5 1.9" xyaxes="-0.68 -0.73 0 0.4 -0.37 0.84" fovy="60"/>
      <frame name="stretch_mount" pos="{STRETCH_MOUNT_X} 0 0"/>
    </body>

    <body name="vacuum" pos="0 0 0" childclass="robotgeom">
      <joint name="vacuum_x" type="slide" axis="1 0 0" damping="10"/>
      <joint name="vacuum_y" type="slide" axis="0 1 0" damping="10"/>
      <joint name="vacuum_yaw" type="hinge" axis="0 0 1" damping="2"/>
      <geom name="vacuum_body" type="cylinder" pos="0 0 0.045" size="{VACUUM_R} 0.035" material="robot_dark" mass="3"{' group="3"' if vacuum_look else ''}/>
      {vacuum_look or '<geom type="box" pos="0.11 0 0.07" size="0.04 0.12 0.012" rgba="0.25 0.27 0.3 1" class="look"/>'}
    </body>
  </worldbody>

  <actuator>
    <position name="helper_x" joint="helper_x" kp="6000" dampratio="1" forcerange="-400 400"/>
    <position name="helper_y" joint="helper_y" kp="6000" dampratio="1" forcerange="-400 400"/>
    <position name="helper_yaw" joint="helper_yaw" kp="600" dampratio="1" forcerange="-150 150"/>
    <position name="helper_lift" joint="helper_lift" kp="8000" dampratio="1" forcerange="-500 500" ctrlrange="0 {LIFT_MAX}"/>
    <position name="stretch_x" joint="stretch_x" kp="12000" dampratio="1" forcerange="-900 900"/>
    <position name="stretch_y" joint="stretch_y" kp="12000" dampratio="1" forcerange="-900 900"/>
    <position name="stretch_yaw" joint="stretch_yaw" kp="1500" dampratio="1" forcerange="-400 400"/>
    <position name="vacuum_x" joint="vacuum_x" kp="2000" dampratio="1" forcerange="-150 150"/>
    <position name="vacuum_y" joint="vacuum_y" kp="2000" dampratio="1" forcerange="-150 150"/>
    <position name="vacuum_yaw" joint="vacuum_yaw" kp="100" dampratio="1" forcerange="-30 30"/>
    {devices.xml_actuators()}
  </actuator>
</mujoco>
"""


def _id(name: str) -> str:
    return name.replace(" ", "_")


@dataclass
class World:
    model: mujoco.MjModel
    grid: Grid
    rooms: list[Room] = field(default_factory=lambda: ROOMS)
    places: list[Place] = field(default_factory=lambda: PLACES)
    objects: list[Obj] = field(default_factory=lambda: OBJECTS)


def build() -> World:
    """Compile the home with both robots and the SO-101 arm on the helper."""
    so101 = assets.so101_dir()
    if so101 is None:
        print("Fetching the SO-101 arm model (one time, ~17 MB, pinned and checksummed)...", flush=True)
        so101 = assets.fetch()
    grid = Grid()
    spec = mujoco.MjSpec.from_string(_xml(grid))
    arm = mujoco.MjSpec.from_file(str(so101 / "so101.xml"))
    spec.compiler.conflict = getattr(mujoco.mjtConflict, "mjCONFLICT_SILENT", spec.compiler.conflict) if hasattr(mujoco, "mjtConflict") else spec.compiler.conflict
    frame = spec.frame("arm_mount")
    frame.attach_body(arm.body("base"), "arm_", "")
    stretch_xml = assets.model_file("stretch3")
    if stretch_xml is None:
        print("Fetching the Stretch 3 model (one time, ~76 MB, pinned and checksummed)...", flush=True)
        assets.fetch("stretch3")
        stretch_xml = assets.model_file("stretch3")
    st = mujoco.MjSpec.from_file(str(stretch_xml))
    for j in list(st.body("base_link").joints):  # our planar joints move it instead of a free joint
        st.delete(j)
    for a in list(st.actuators):
        if "wheel" in a.name:  # wheels spin passively; the base is driven like the others
            st.delete(a)
    for k in list(st.keys):
        st.delete(k)
    spec.frame("stretch_mount").attach_body(st.body("base_link"), "st_", "")
    spec.body("st_link_grasp_center").add_site(name="st_grasp")
    # one weld per object, off until the jaws hold it (see sim.Sim.grasp)
    for robot, hand in (("helper", "arm_gripper"), ("stretch", "st_link_SG3_gripper_body")):
        for o in OBJECTS:
            spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name=f"grasp_{robot}_{_id(o.name)}", name1=hand,
                              name2=f"obj_{_id(o.name)}", objtype=mujoco.mjtObj.mjOBJ_BODY, active=False,
                              solref=[0.01, 1.0])
    model = spec.compile()
    _robot_collisions(model)
    # start poses are written into qpos by sim.Sim.reset (bodies sit at the origin)
    return World(model=model, grid=grid)


def _robot_collisions(model: mujoco.MjModel) -> None:
    """Put every colliding geom of the robots into the robot group (4, touching objects 2)."""
    roots = {model.body("helper").id, model.body("stretch").id}
    for gid in range(model.ngeom):
        b = model.geom_bodyid[gid]
        root = b
        while root != 0 and model.body_parentid[root] != 0:
            root = model.body_parentid[root]
        if root not in roots:
            continue
        if model.geom_contype[gid] or model.geom_conaffinity[gid]:
            model.geom_contype[gid] = 4
            model.geom_conaffinity[gid] = 2


SIM_DIR = Path(__file__).resolve().parent.parent
