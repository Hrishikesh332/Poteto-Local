"""The running home: physics, the two robots, and their skills.

The language model never moves a joint. It asks for a *skill* ("pick up the
apple", "clean the kitchen"), and the skill does the rest with ordinary
robotics: A* paths on the floor plan, a lift, inverse kinematics for the
SO-101 arm, a gripper, and a check afterwards that the world really changed.

Skills are Python generators. Each `yield` is one control tick (10 ms of
simulated time); the physics thread advances every active skill, then steps
MuJoCo. Each robot runs one skill at a time, and the two robots run at once.

Grasping: the SO-101 jaws close on the object with real contact. Once they
hold it, a weld constraint keeps it steady while the base drives (a common
simulation aid; on real hardware the servo's grip force does this). It is
released before the object is put down, so placing is pure physics.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Generator, Iterable

import mujoco
import numpy as np

from . import world as W
from . import devices as DV

CTRL_DT = 0.01
Skill = Generator[None, None, dict]

ARM_JOINTS = ["arm_shoulder_pan", "arm_shoulder_lift", "arm_elbow_flex", "arm_wrist_flex", "arm_wrist_roll"]
GRIPPER_OPEN = 1.1
GRIPPER_CLOSED = -0.17
STOW = np.array([0.0, -1.74, 1.55, 1.25, 0.0])  # folded up over the carriage, jaws down
CARRY_LIFT = 0.45


class SkillError(Exception):
    """A skill could not finish; the message is spoken to the user."""


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def words_of(text: str) -> list[str]:
    t = text.lower().replace("'s", "").replace("-", " ")
    out = []
    for w in "".join(c if c.isalnum() or c == " " else " " for c in t).split():
        if w in {"the", "a", "an", "my", "our", "your", "this", "that", "some", "please", "of", "in", "on", "into", "onto", "to"}:
            continue
        out.append(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w)
    return out


# ----- results -----


@dataclass
class Result:
    ok: bool
    text: str
    verified: bool | None = None
    data: dict = field(default_factory=dict)

    def json(self) -> dict:
        d = {"ok": self.ok, "text": self.text, "data": self.data}
        if self.verified is not None:
            d["verified"] = self.verified
        return d


@dataclass
class Task:
    name: str
    gen: Skill
    done: threading.Event = field(default_factory=threading.Event)
    result: Result | None = None
    started: float = 0.0


# ----- the robots -----


class Robot:
    name = "robot"

    def __init__(self, sim: "Sim") -> None:
        self.sim = sim
        self.task: Task | None = None
        self.queue: list[Task] = []
        self.status = "idle"

    def act(self, ctrl: np.ndarray) -> None:  # write targets into ctrl
        raise NotImplementedError

    def cancel(self, why: str = "stopped") -> None:
        for t in ([self.task] if self.task else []) + self.queue:
            t.result = Result(False, f"The {self.name} {why}.")
            t.done.set()
        self.task = None
        self.queue = []
        self.status = why
        self.hold()

    def hold(self) -> None:
        pass

    def tick(self) -> None:
        if self.task is None and self.queue:
            self.task = self.queue.pop(0)
            self.task.started = self.sim.data.time
        t = self.task
        if t is None:
            return
        try:
            next(t.gen)
        except StopIteration as e:
            r = e.value if isinstance(e.value, Result) else Result(True, str(e.value or "Done."))
            t.result = r
            self.task = None
            self.status = "idle"
            t.done.set()
        except SkillError as e:
            t.result = Result(False, str(e))
            self.task = None
            self.status = "idle"
            self.hold()
            t.done.set()
        except Exception as e:  # a bug must not kill the physics thread
            t.result = Result(False, f"The {self.name} hit an internal error: {e}")
            self.task = None
            self.status = "idle"
            self.hold()
            t.done.set()


class House(Robot):
    """Runs smart-home commands: sets the devices, then waits for the physics to show it."""

    name = "house"

    def act(self, ctrl: np.ndarray) -> None:
        self.sim.home.act(ctrl)

    def control(self, target: str, action: str, value=None) -> Skill:
        sim, home = self.sim, self.sim.home
        if not target and action:
            target, action = action, ""
        scene = home.find_scene(target) if not action or action in ("scene", "run", "start", "set") else None
        if scene is None and action in ("", "scene", "run"):
            scene = home.find_scene(f"{target} {action}".strip())
        try:
            if scene is not None:
                steps = home.scene_actions(scene)
                devs, said = [], []
                for name, act, val in steps:
                    dv = home.devices[name]
                    said.append(home.set(dv, act, val))
                    devs.append(dv)
                label = f"{scene} scene"
            else:
                if not action:
                    raise DV.HomeError(f"What should I do with the {target}? On, off, open, close, lock or a setting?")
                devs = home.resolve(target, _words(action))
                said = [home.set(dv, action, value) for dv in devs]
                label = None
        except DV.HomeError as e:
            raise SkillError(str(e))
        except (TypeError, ValueError):
            raise SkillError(f"I didn't understand the value '{value}'.")
        self.status = "adjusting " + (label or ", ".join(d.name for d in devs))
        sim.note("house", (label + ": " if label else "") + "; ".join(said) + ".")
        ok = True
        for _ in range(int(4.0 / CTRL_DT)):
            yield
            states = [home.check(sim.data, dv) for dv in devs]
            if all(st[0] for st in states):
                break
        ok = all(home.check(sim.data, dv)[1] for dv in devs)
        text = ("Done: " if label is None else f"The {label} is set: ") + "; ".join(said) + "."
        return Result(True, text[0].upper() + text[1:], ok, {"devices": [home.describe(dv) for dv in devs]})


def _words(s: str) -> str:
    return " ".join(str(s or "").lower().split())


class Base:
    """A holonomic base driven through three position-controlled joints."""

    def __init__(self, sim: "Sim", prefix: str, radius: float, vmax: float, wmax: float, acc: float) -> None:
        m = sim.model
        self.sim = sim
        self.q = [m.jnt_qposadr[m.joint(f"{prefix}_{a}").id] for a in ("x", "y", "yaw")]
        self.a = [m.actuator(f"{prefix}_{a}").id for a in ("x", "y", "yaw")]
        self.radius = radius
        self.vmax, self.wmax, self.acc = vmax, wmax, acc
        self.target = np.zeros(3)
        self.speed_scale = 1.0

    def pose(self) -> np.ndarray:
        d = self.sim.data
        return np.array([d.qpos[i] for i in self.q])

    def act(self, ctrl: np.ndarray) -> None:
        for i, a in enumerate(self.a):
            ctrl[a] = self.target[i]

    def hold(self) -> None:
        self.target = self.pose()

    def turn_to(self, yaw: float) -> Skill:
        diff = wrap(yaw - self.target[2])
        start = self.target[2]
        n = max(1, int(abs(diff) / (self.wmax * CTRL_DT)))
        for k in range(1, n + 1):
            s = k / n
            s = s * s * (3 - 2 * s)
            self.target[2] = start + diff * s
            yield
        yield from self.settle()

    def line(self, b: tuple[float, float], face: bool = True, check: Callable[[], None] | None = None) -> Skill:
        a = self.target[:2].copy()
        d = math.dist(a, b)
        if d < 1e-3:
            return
        if face:
            yield from self.turn_to(math.atan2(b[1] - a[1], b[0] - a[0]))
        u = (np.array(b) - a) / d
        s, v = 0.0, 0.0
        stuck = 0
        while s < d - 1e-4:
            vmax = self.vmax * self.speed_scale
            v = min(vmax, v + self.acc * CTRL_DT, math.sqrt(2 * self.acc * max(0.0, d - s)) + 0.02)
            s = min(d, s + v * CTRL_DT)
            self.target[:2] = a + u * s
            if check:
                check()
            err = np.linalg.norm(self.pose()[:2] - self.target[:2])
            stuck = stuck + 1 if err > 0.12 else 0
            if stuck > 80:
                self.target[:2] = self.pose()[:2]
                raise SkillError("I bumped into something and stopped.")
            yield
        yield from self.settle()

    def follow(self, path: list[tuple[float, float]], check: Callable[[], None] | None = None, face: bool = True) -> Skill:
        for p in path[1:]:
            yield from self.line(p, face=face, check=check)

    def settle(self, tol: float = 0.02, secs: float = 1.5) -> Skill:
        for _ in range(int(secs / CTRL_DT)):
            e = self.pose() - self.target
            if np.linalg.norm(e[:2]) < tol and abs(wrap(e[2])) < 0.05:
                return
            yield


@dataclass
class Var:
    """One thing the arm planner can move: a joint, or several joints moving together."""

    name: str
    joints: list[tuple[str, float]]
    actuator: str
    lo: float
    hi: float


@dataclass
class Profile:
    robot: str
    title: str
    radius: float
    home: tuple[float, float, float]
    vars: list[Var]  # vars[0] is always the lift
    roll: Var
    site: str
    approach: tuple[int, float]  # site axis (column) and sign that points out of the fingers
    jaw: int  # site axis the jaws close along
    hand: str  # body an object is welded to
    fingers: tuple[str, ...]
    gripper: str
    grip_open: float
    grip_closed: float
    stow: list[float]  # one value per var, lift included
    carry_lift: float
    arm_dir: float  # direction the arm reaches, in the base frame
    reach: float  # comfortable reach from the base centre, for floor pick-ups
    seed: Callable[[float], list[list[float]]]  # target height -> starting guesses
    eye: str
    vmax: float = 0.6
    wmax: float = 1.4
    pad_drop: float = 0.013  # how far below the grasp point the closed fingers reach
    pads: tuple[str, str] | None = None  # fingertip bodies, for shaping the grip to the object
    fixed_jaw: float | None = None  # one-sided grippers: the fixed jaw's inner face, this far behind the grasp point


def helper_profile() -> Profile:
    lim = {"arm_shoulder_pan": (-1.91, 1.91), "arm_shoulder_lift": (-1.74, 1.74), "arm_elbow_flex": (-1.69, 1.69),
           "arm_wrist_flex": (-1.65, 1.65)}
    arm = [Var(j.split("_", 1)[1], [(j, 1.0)], j, *lim[j]) for j in ARM_JOINTS[:4]]
    return Profile(
        robot="helper", title="the helper robot (LeRobot SO-101 arm on a mobile base)", radius=W.HELPER_R,
        home=W.HELPER_HOME,
        vars=[Var("lift", [("helper_lift", 1.0)], "helper_lift", 0.0, W.LIFT_MAX)] + arm,
        roll=Var("roll", [("arm_wrist_roll", 1.0)], "arm_wrist_roll", -2.74, 2.84),
        site="arm_gripperframe", approach=(0, 1.0), jaw=2, hand="arm_gripper",
        fingers=("arm_moving_jaw_so101_v1", "arm_gripper", "arm_camera_mount"),
        gripper="arm_gripper", grip_open=GRIPPER_OPEN, grip_closed=GRIPPER_CLOSED,
        stow=[0.3] + list(STOW[:4]), carry_lift=CARRY_LIFT, arm_dir=0.0, reach=W.ARM_X + 0.2,
        seed=lambda z: [[float(np.clip(z + dz - W.LIFT_Z0, 0, W.LIFT_MAX)), 0.0, -1.0, 1.2, 1.2] for dz in (0.10, 0.14, 0.06, 0.18)],
        eye="helper_eye", vmax=0.7, wmax=1.6, fixed_jaw=0.02,
    )


def stretch_profile() -> Profile:
    ext = [(f"st_joint_arm_l{i}", 0.25) for i in range(4)]
    return Profile(
        robot="stretch", title="Stretch, the home assistant robot (Hello Robot Stretch 3)", radius=W.STRETCH_R,
        home=W.STRETCH_HOME,
        vars=[Var("lift", [("st_joint_lift", 1.0)], "st_lift", 0.0, 1.1),
              Var("extend", ext, "st_arm", 0.0, 0.52),
              Var("wrist_yaw", [("st_joint_wrist_yaw", 1.0)], "st_wrist_yaw", -1.39, 4.42),
              Var("wrist_pitch", [("st_joint_wrist_pitch", 1.0)], "st_wrist_pitch", -1.57, 0.56)],
        roll=Var("roll", [("st_joint_wrist_roll", 1.0)], "st_wrist_roll", -3.14, 3.14),
        site="st_grasp", approach=(1, -1.0), jaw=2, hand="st_link_SG3_gripper_body",
        fingers=("st_link_gripper_finger_left", "st_link_gripper_finger_right", "st_rubber_tip_left", "st_rubber_tip_right"),
        gripper="st_gripper", grip_open=0.035, grip_closed=-0.02,
        stow=[0.45, 0.0, 0.0, -1.57], carry_lift=0.9, arm_dir=-math.pi / 2, reach=0.42,
        seed=lambda z: [[float(np.clip(z + dz, 0, 1.1)), 0.25, 0.0, -1.57] for dz in (0.13, 0.17, 0.10)],
        eye="st_d435i_camera_rgb", vmax=0.55, wmax=1.2, pads=("st_rubber_tip_left", "st_rubber_tip_right"),
    )


class Manipulator(Robot):
    """A mobile robot with a lift and an arm: navigation, inverse kinematics and the
    pick / put / bring skills. The same code drives every arm; a Profile says how."""

    def __init__(self, sim: "Sim", p: Profile) -> None:
        super().__init__(sim)
        m = sim.model
        self.p = p
        self.name = p.robot
        self.base = Base(sim, p.robot, p.radius, vmax=p.vmax, wmax=p.wmax, acc=0.9)
        self.vars = p.vars
        self.var_q = [[(m.jnt_qposadr[m.joint(j).id], c) for j, c in v.joints] for v in p.vars]
        self.var_dof = [[(m.jnt_dofadr[m.joint(j).id], c) for j, c in v.joints] for v in p.vars]
        self.var_a = [m.actuator(v.actuator).id for v in p.vars]
        self.lo = np.array([v.lo for v in p.vars])
        self.hi = np.array([v.hi for v in p.vars])
        self.roll_q = m.jnt_qposadr[m.joint(p.roll.joints[0][0]).id]
        self.roll_a = m.actuator(p.roll.actuator).id
        self.grip_a = m.actuator(p.gripper).id
        self.site = m.site(p.site).id
        self.hand = m.body(p.hand).id
        self.t = np.array(p.stow, float)
        self.roll_t = 0.0
        self.grip_t = p.grip_closed
        self.held: W.Obj | None = None
        self.where = "home"
        self.ik_data = mujoco.MjData(m)
        self.lateral = 0.0
        self._calibrate()
        self.grip_table = self._grip_table()

    # ----- low level -----

    def values(self, d: mujoco.MjData | None = None) -> np.ndarray:
        d = d or self.sim.data
        out = []
        for qs in self.var_q:
            num = sum(c * d.qpos[a] for a, c in qs)
            den = sum(c * c for _, c in qs)
            out.append(num / den)
        return np.array(out)

    def _set(self, d: mujoco.MjData, vals: np.ndarray) -> None:
        for qs, v in zip(self.var_q, vals):
            for a, c in qs:
                d.qpos[a] = c * v

    def act(self, ctrl: np.ndarray) -> None:
        self.base.act(ctrl)
        for a, v in zip(self.var_a, self.t):
            ctrl[a] = v
        ctrl[self.roll_a] = self.roll_t
        ctrl[self.grip_a] = self.grip_t

    def hold(self) -> None:
        self.base.hold()
        self.t = self.values()
        self.roll_t = float(self.sim.data.qpos[self.roll_q])

    def move(self, target: Iterable[float], speed: float = 1.0, settle: float = 0.25, roll: float | None = None) -> Skill:
        """Move lift and arm together to `target` (one value per var), smoothly."""
        target = np.clip(np.asarray(target, float), self.lo, self.hi)
        start = self.t.copy()
        r0 = self.roll_t
        r1 = r0 if roll is None else roll
        # slides move in metres, joints in radians: ~0.25 m/s and ~1.2 rad/s at speed 1
        scale = np.array([0.25 if (v.name in ("lift", "extend")) else 1.2 for v in self.vars]) * speed
        n = max(15, int(np.max(np.abs(target - start) / scale) / CTRL_DT), int(abs(r1 - r0) / (1.5 * speed * CTRL_DT)))
        for k in range(1, n + 1):
            s = k / n
            s = s * s * (3 - 2 * s)
            self.t = start + (target - start) * s
            self.roll_t = r0 + (r1 - r0) * s
            yield
        yield from self.sim.wait(settle)

    def lift_to(self, z: float, speed: float = 1.0) -> Skill:
        t = self.t.copy()
        t[0] = z
        yield from self.move(t, speed=speed, settle=0.05)

    def gripper(self, open_: bool, secs: float = 0.5, value: float | None = None) -> Skill:
        self.grip_t = value if value is not None else (self.p.grip_open if open_ else self.p.grip_closed)
        yield from self.sim.wait(secs)

    def _grip_table(self):
        """How the fingertips move as the gripper opens, measured on the model with the hand
        pointing down: rows of (gripper value, gap between the pads, pad centre and pad bottom
        relative to the grasp point). None when the profile names no pads."""
        if not self.p.pads:
            return None
        m, d = self.sim.model, self.ik_data
        gj = m.actuator_trnid[self.grip_a][0]
        coupled = [(m.eq_obj1id[e], m.eq_data[e][0], m.eq_data[e][1]) for e in range(m.neq)
                   if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and m.eq_obj2id[e] == gj]
        pads = [next(g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(b).id and m.geom_contype[g]) for b in self.p.pads]
        a = self.p.arm_dir
        target = np.array([math.cos(a) * 0.45 - math.sin(a) * self.lateral, math.sin(a) * 0.45 + math.cos(a) * self.lateral, 0.5])
        q, _, _ = self.solve(np.zeros(3), target, self.p.seed(0.5)[0])
        if q is None:
            return None
        self._set(d, q)
        up = np.array([0.0, 0.0, 1.0])

        def ext(g, axis):
            return float(np.abs(d.geom_xmat[g].reshape(3, 3).T @ axis) @ m.geom_size[g])

        rows = []
        for v in np.linspace(self.p.grip_closed, self.p.grip_open, 23):
            d.qpos[m.jnt_qposadr[gj]] = v
            for j1, c0, c1 in coupled:
                d.qpos[m.jnt_qposadr[j1]] = c0 + c1 * v
            mujoco.mj_kinematics(m, d)
            jaw = self._axis(d, self.p.jaw)
            pa, pb = d.geom_xpos[pads[0]], d.geom_xpos[pads[1]]
            gap = abs(float(np.dot(pa - pb, jaw))) - ext(pads[0], jaw) - ext(pads[1], jaw)
            sz = d.site_xpos[self.site][2]
            bottom = min(pa[2] - ext(pads[0], up), pb[2] - ext(pads[1], up)) - sz
            rows.append((float(v), gap, (pa[2] + pb[2]) / 2 - sz, bottom))
        # keep the part where the gap grows as the gripper opens
        out = []
        for r in rows:
            if r[1] > 0 and (not out or r[1] > out[-1][1]):
                out.append(r)
        return out if len(out) >= 3 else None

    def grip_at(self, gap: float):
        """(gripper value, pad centre, pad bottom) for a given gap between the pads."""
        t = self.grip_table
        gaps = [r[1] for r in t]
        return tuple(float(np.interp(gap, gaps, [r[k] for r in t])) for k in (0, 2, 3))

    def stow(self, lift: float | None = None) -> Skill:
        s = np.array(self.p.stow, float)
        s[0] = self.t[0] if lift is None else lift
        yield from self.move(s, speed=1.2, settle=0.1)

    # ----- inverse kinematics -----

    def _axis(self, d: mujoco.MjData, col: int) -> np.ndarray:
        return d.site_xmat[self.site].reshape(3, 3)[:, col]

    def solve(self, base_pose, target, seed, jaw_yaw: float | None = None, signed: bool = False):
        """Values for every var that put the fingertips at `target`, pointing down.
        Returns (values, roll, residual) - values is None when it can't."""
        m, d = self.sim.model, self.ik_data
        with self.sim.lock:
            d.qpos[:] = self.sim.data.qpos
        for i, a in enumerate(self.base.q):
            d.qpos[a] = base_pose[i]
        q = np.clip(np.array(seed, float), self.lo, self.hi)
        col, sign = self.p.approach
        down = np.array([0.0, 0.0, -1.0])
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        ep = np.zeros(3)
        ok = False
        for _ in range(300):
            self._set(d, q)
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            ep = target - d.site_xpos[self.site]
            er = np.cross(sign * self._axis(d, col), down)
            if np.linalg.norm(ep) < 0.004 and np.linalg.norm(er) < 0.06:
                ok = True
                break
            mujoco.mj_jacSite(m, d, jp, jr, self.site)
            J = np.zeros((6, len(q)))
            for i, dofs in enumerate(self.var_dof):
                for a, c in dofs:
                    J[:3, i] += c * jp[:, a]
                    J[3:, i] += c * 0.3 * jr[:, a]
            e = np.concatenate([ep, 0.3 * er])
            dq = J.T @ np.linalg.solve(J @ J.T + 3e-4 * np.eye(6), e)
            q += np.clip(dq, -0.12, 0.12)
            q = np.clip(q, self.lo, self.hi)
        if not ok:
            return None, 0.0, ep
        roll = float(d.qpos[self.roll_q])
        if jaw_yaw is not None:
            jaw = self._axis(d, self.p.jaw)
            cur = math.atan2(jaw[1], jaw[0])
            best = None
            wants = (jaw_yaw,) if signed else (jaw_yaw, jaw_yaw + math.pi, jaw_yaw - math.pi)
            for want in wants:
                for turn in (0.0, 2 * math.pi, -2 * math.pi):
                    r = roll + wrap(want - cur) + turn
                    if self.p.roll.lo <= r <= self.p.roll.hi and (best is None or abs(r) < abs(best)):
                        best = r
            if best is not None:
                roll = best
            elif signed:  # the wrist can't turn that far
                return None, 0.0, np.zeros(3)
        return q, roll, ep

    def plan_reach(self, base_pose, points, z_ref: float, jaw_yaw: float | None = None, signed: bool = False):
        """One base pose from which the arm reaches every point in turn. Nudges the base
        sideways when the arm's line misses. Returns (base_pose, [(values, roll)...]) or None."""
        pose = np.array(base_pose, float)
        side = np.array([math.cos(pose[2] + self.p.arm_dir + math.pi / 2), math.sin(pose[2] + self.p.arm_dir + math.pi / 2)])
        grid = self.sim.world.grid
        for _attempt in range(4):
            for seed in self.p.seed(z_ref):
                sols = []
                prev = seed
                miss = None
                for pt in points:
                    q, roll, ep = self.solve(pose, pt, prev, jaw_yaw, signed)
                    if q is None:
                        miss = ep
                        break
                    sols.append((q, roll))
                    prev = q
                if len(sols) == len(points):
                    return pose, sols
            if miss is None:
                return None
            shift = float(np.dot(miss[:2], side))
            if abs(shift) < 0.01 or abs(shift) > 0.3:
                return None
            pose[:2] += side * shift
            if not grid.free(pose[0], pose[1], self.p.radius - 0.02):
                return None
        return None

    def _calibrate(self) -> None:
        """Where the arm's reach line sits beside the base centre (0 for an arm in front)."""
        q, roll, ep = self.solve(np.zeros(3), np.array([0.0, 0.0, 0.0]), self.p.seed(0.5)[0])
        m, d = self.sim.model, self.ik_data
        for i, a in enumerate(self.base.q):
            d.qpos[a] = 0.0
        self._set(d, np.array(self.p.seed(0.5)[0]))
        mujoco.mj_kinematics(m, d)
        tip = d.site_xpos[self.site]
        perp = np.array([math.cos(self.p.arm_dir + math.pi / 2), math.sin(self.p.arm_dir + math.pi / 2)])
        self.lateral = float(np.dot(tip[:2], perp))

    # ----- navigation -----

    def drive_to(self, pose, pre=None) -> Skill:
        grid = self.sim.world.grid
        here = tuple(self.base.pose()[:2])
        goal = pre if pre is not None else pose[:2]
        r = self.p.radius + 0.06
        others = self.sim.obstacles(self)
        path = grid.path(here, goal, r, others) or grid.path(here, goal, self.p.radius + 0.02, others)
        if path is None:  # a tight spot: drive to the nearest roomy point, then creep in
            near = grid.nearest_free(goal[0], goal[1], self.p.radius + 0.02, 0.5, others)
            if near is not None and grid.free(goal[0], goal[1], self.p.radius - 0.03, others):
                path = grid.path(here, near, self.p.radius + 0.02, others)
                if path is not None:
                    path = path + [tuple(goal)]
        if path is None:
            raise SkillError("I can't find a way there from here.")
        self.status = "driving"
        yield from self.base.follow(path, check=self.sim.watch_person)
        if pre is not None:
            yield from self.base.turn_to(pose[2])
            self.base.speed_scale = 0.4
            try:
                yield from self.base.line(pose[:2], face=False)
            finally:
                self.base.speed_scale = 1.0
        yield from self.base.turn_to(pose[2])

    def approaches(self, place: W.Place, x: float, y: float):
        """Ways to stand so the arm reaches (x, y): [(pose, pre-point, depth)], best first."""
        out = []
        dist = self.p.radius + 0.03
        normals = {"N": (0.0, 1.0), "S": (0.0, -1.0), "E": (1.0, 0.0), "W": (-1.0, 0.0)}
        floor = place is W.FLOOR_PLACE
        cands = []
        if floor:
            for k in range(8):
                ang = k * math.pi / 4
                cands.append(((math.cos(ang), math.sin(ang)), (x, y), self.p.reach))
        else:
            for s in place.sides:
                n = normals[s]
                edge = self.sim.edge_from(x, y, n)
                if edge is None:
                    continue
                depth = abs((x - edge[0]) * n[0] + (y - edge[1]) * n[1])
                cands.append((n, edge, dist))
        for n, origin, off in cands:
            arm_w = math.atan2(-n[1], -n[0])
            yaw = wrap(arm_w - self.p.arm_dir)
            side = (math.cos(yaw + self.p.arm_dir + math.pi / 2), math.sin(yaw + self.p.arm_dir + math.pi / 2))
            if floor:
                cx, cy = x + n[0] * off - side[0] * self.lateral, y + n[1] * off - side[1] * self.lateral
            else:
                # stand at the edge, shifted so the arm's line passes over (x, y)
                ex, ey = origin
                cx = ex + n[0] * off + (x - ex) * abs(n[1]) - side[0] * self.lateral
                cy = ey + n[1] * off + (y - ey) * abs(n[0]) - side[1] * self.lateral
            depth = math.dist((x, y), (cx, cy))
            out.append(((cx, cy, yaw), n, depth))
        grid = self.sim.world.grid
        others = self.sim.obstacles(self)
        good = []
        for pose, n, depth in out:
            if not grid.free(pose[0], pose[1], self.p.radius - 0.02, others):
                continue
            # a lead-in point to line up from: as far back as there's room for (tight corners: none)
            for back, margin in ((0.3, 0.04), (0.18, 0.04), (0.08, 0.04), (0.18, 0.0), (0.08, 0.0), (0.0, -0.02)):
                pre = (pose[0] + n[0] * back, pose[1] + n[1] * back)
                if grid.free(pre[0], pre[1], self.p.radius + margin, others):
                    good.append((pose, pre, depth))
                    break
        here = self.base.pose()[:2]
        good.sort(key=lambda a: math.dist(here, a[1]))
        return good

    # ----- skills -----

    def go_to(self, target: str) -> Skill:
        sim = self.sim
        kind, thing = sim.resolve_destination(target)
        if kind == "room":
            room: W.Room = thing
            spot = sim.world.grid.nearest_free(*room.center, self.p.radius + 0.1, 1.5, sim.obstacles(self))
            if spot is None:
                raise SkillError(f"I can't find space in the {room.name}.")
            here = self.base.pose()[:2]
            yield from self.stow()
            yield from self.drive_to((spot[0], spot[1], math.atan2(spot[1] - here[1], spot[0] - here[0])))
            self.where = room.name
            return Result(True, f"{self.title_short()} is in the {room.name}.", True)
        if kind == "user":
            x, y = W.USER_STAND
            yaw = math.atan2(W.USER_SEAT[1] - y, W.USER_SEAT[0] - x) - self.p.arm_dir
            yield from self.stow()
            yield from self.drive_to((x, y, yaw))
            self.where = "with you"
            return Result(True, f"{self.title_short()} is next to you.", True)
        if kind == "home":
            yield from self.stow(lift=self.p.stow[0])
            yield from self.drive_to(self.p.home)
            self.where = "home"
            return Result(True, f"{self.title_short()} is back at its spot.", True)
        if kind in ("place", "object"):
            if kind == "object":
                o: W.Obj = thing
                pos = sim.obj_pos(o)
                place = sim.place_of(o) or W.FLOOR_PLACE
                x, y, label = pos[0], pos[1], f"the {o.name}"
            else:
                place = thing
                x, y, label = (place.x0 + place.x1) / 2, (place.y0 + place.y1) / 2, f"the {place.name}"
            ap = self.approaches(place, x, y)
            if not ap:
                raise SkillError(f"I can't get close to {label}.")
            pose, pre, _ = ap[0]
            yield from self.stow()
            yield from self.drive_to((pre[0], pre[1], pose[2]))
            self.where = f"at {label}"
            return Result(True, f"{self.title_short()} is at {label}.", True)
        raise SkillError(f"I don't know where {target} is.")

    def _clear_way(self, x: float, y: float) -> Skill:
        """Idle robots standing near (x, y) go back to their spots. True if any had to move."""
        sim = self.sim
        moving = []
        for r in sim.arms():
            if r is self or r.task is not None or r.queue:
                continue
            rx, ry = r.base.pose()[:2]
            if math.dist((rx, ry), (x, y)) < 1.6 and math.dist((rx, ry), r.p.home[:2]) > 0.3:
                sim.note(self.name, f"Asking {r.title_short().lower()} to make room.")
                moving.append(sim.submit(r.name, "go_to:home", r.go_to("home")))
        if not moving:
            return False
        for _ in range(int(120 / CTRL_DT)):
            if all(t.done.is_set() for t in moving):
                break
            yield
        return True

    def held_offset(self) -> tuple[float, float, float]:
        """Where the held object sits from the grasp point: along the jaws, across them, and how far below."""
        d = self.sim.data
        with self.sim.lock:
            v = self.sim.obj_pos(self.held) - d.site_xpos[self.site]
            ax = self._axis(d, self.p.jaw)
        a = np.array([ax[0], ax[1]]) / max(1e-6, math.hypot(ax[0], ax[1]))
        return float(v[0] * a[0] + v[1] * a[1]), float(-v[0] * a[1] + v[1] * a[0]), float(-v[2])

    def jaw_dir(self, base_pose, q, roll: float) -> np.ndarray:
        """Horizontal direction the jaws close along, for an arm pose and wrist roll."""
        m, d = self.sim.model, self.ik_data
        for i, a in enumerate(self.base.q):
            d.qpos[a] = base_pose[i]
        self._set(d, q)
        d.qpos[self.roll_q] = roll
        mujoco.mj_kinematics(m, d)
        ax = self._axis(d, self.p.jaw)
        return np.array([ax[0], ax[1]]) / max(1e-6, math.hypot(ax[0], ax[1]))

    def top_reach(self) -> float:
        """Highest the grasp point gets with the hand pointing down (measured once on the model)."""
        if getattr(self, "_top", None) is None:
            a, best = self.p.arm_dir, 0.0
            for z in np.arange(0.6, 1.5, 0.02):
                for dist in (0.3, 0.4, 0.5):
                    tgt = np.array([math.cos(a) * dist - math.sin(a) * self.lateral, math.sin(a) * dist + math.cos(a) * self.lateral, z])
                    if any(self.solve(np.zeros(3), tgt, seed)[0] is not None for seed in self.p.seed(z)[:2]):
                        best = float(z)
                        break
            self._top = best
        return self._top

    def title_short(self) -> str:
        return "Stretch" if self.p.robot == "stretch" else "The helper robot"

    def pick(self, name: str) -> Skill:
        sim = self.sim
        o = sim.resolve_object(name)
        if self.held is not None:
            if self.held is o:
                return Result(True, f"I'm already holding the {o.name}.", True)
            raise SkillError(f"I'm already holding the {self.held.name}. Tell me where to put it first.")
        other = sim.holder(o)
        if other is not None:
            raise SkillError(f"The {other.name} robot is holding the {o.name}.")
        if o.hazard == "sharp":
            raise SkillError(f"For safety I don't pick up sharp things like the {o.name}.")
        if o.hazard == "chemical":
            raise SkillError(f"For safety I don't carry cleaning chemicals like the {o.name}.")
        if o.grip_width > sim.max_grip(self) - 0.01:
            raise SkillError(f"The {o.name} is too wide for {self.title_short().lower()}'s gripper.")
        pos = sim.obj_pos(o)
        place = sim.place_of(o) or W.FLOOR_PLACE
        top = pos[2] + o.half_height
        surface = place.z if place is not W.FLOOR_PLACE else 0.0
        want = top - min(0.03, o.half_height) if o.half_height > 0.012 else pos[2] + 0.004
        preshape = None
        if self.grip_table:
            # open just wider than the object, and put the pads (not the wrist) at the right height;
            # on a thin object the pads may brush the surface, like real fingers sliding in
            preshape, _, bot_o = self.grip_at(o.grip_width + 0.03)
            _, mid_c, bot_c = self.grip_at(o.grip_width)
            grasp_z = max(want - mid_c, surface - 0.004 - bot_c, surface - 0.004 - bot_o)
        else:
            grasp_z = max(want, surface + self.p.pad_drop + 0.004)  # closed fingers stay off the surface
        jaw_yaw = sim.obj_jaw_yaw(o)
        # if the arm can't get that low, grip a little higher (never right at the top)
        heights = [z for z in (grasp_z, grasp_z + 0.008, grasp_z + 0.016) if z == grasp_z or z < top - 0.012]

        def options(pose):
            """(jaw direction, grasp-point offset, exact direction?) to try from this pose."""
            if self.p.fixed_jaw is None:
                return [(jaw_yaw, np.zeros(3), False)]
            # the SO-101 has one fixed jaw: it goes just beside the object, the moving jaw closes onto it
            reach = pose[2] + self.p.arm_dir
            yaws = [jaw_yaw, jaw_yaw + math.pi] if jaw_yaw is not None else [reach, reach + math.pi / 2, reach - math.pi / 2, reach + math.pi]
            shift = o.grip_width / 2 + 0.004 - self.p.fixed_jaw
            return [(wrap(y), -shift * np.array([math.cos(y), math.sin(y), 0.0]), True) for y in yaws]

        def find():
            for pose, pre, _ in self.approaches(place, pos[0], pos[1]):
                for z in heights:
                    for jy, off, signed in options(pose):
                        grasp = np.array([pos[0], pos[1], z]) + off
                        for up in (0.09, 0.06, 0.04):  # come down from lower when the lift runs out of height
                            plan = self.plan_reach(pose, [grasp + np.array([0, 0, up]), grasp], z, jy, signed)
                            if plan:
                                return plan, (plan[0][0] + (pre[0] - pose[0]), plan[0][1] + (pre[1] - pose[1]))
            return None, None

        plan, pre = find()
        if not plan and (yield from self._clear_way(pos[0], pos[1])):
            plan, pre = find()
        if not plan:
            raise SkillError(f"I can't reach the {o.name} from anywhere I can stand.")
        bpose, ((q_pre, roll), (q_grasp, _)) = plan
        self.status = f"fetching the {o.name}"
        sim.note(self.name, f"Going to pick up the {o.name}.")
        yield from self.stow(lift=max(self.t[0], q_pre[0]))
        yield from self.drive_to(tuple(bpose), pre)
        yield from self.gripper(True, 0.2, value=preshape)
        yield from self.move(q_pre, roll=roll)
        yield from self.move(q_grasp, speed=0.4, settle=0.3)
        # close gradually and hold on at the first touch, as a grasp controller would
        got = False
        v0 = self.grip_t
        ramp = int(0.6 / CTRL_DT)
        for k in range(1, ramp + int(0.4 / CTRL_DT)):
            self.grip_t = v0 + (self.p.grip_closed - v0) * min(1.0, k / ramp)
            yield
            if sim.grasp(self, o):
                got = True
                break
        if got:
            yield from sim.wait(0.3)
        if not got:
            yield from self.gripper(True, 0.3)
            yield from self.move(q_pre)
            yield from self.stow()
            yield from self.base.line(pre, face=False)
            raise SkillError(f"I couldn't get a grip on the {o.name}.")
        self.held = o
        z0 = sim.obj_pos(o)[2]
        yield from self.move(q_pre, speed=0.6)
        up = sim.obj_pos(o)[2] - z0
        yield from self.stow()
        yield from self.base.line(pre, face=False)
        yield from self.lift_to(max(self.p.carry_lift, self.t[0]) if place.z > 0.5 else self.p.carry_lift)
        # verified: it came up with the gripper and is still off the surface it lay on
        lifted = max(up, sim.obj_pos(o)[2] - z0) > 0.015 and sim.holder(o) is self
        return Result(True, f"{self.title_short()} picked up the {o.name}.", bool(lifted), {"object": o.name})

    def put(self, place_name: str, obj_name: str = "", near=None, to_user: bool = False) -> Skill:
        sim = self.sim
        if obj_name:
            o = sim.resolve_object(obj_name, held_first=self.held)
            if self.held is not None and self.held is not o:
                raise SkillError(f"I'm holding the {self.held.name}, not the {o.name}.")
            if self.held is None:
                r = yield from self.pick(o.name)
                if not r.ok:
                    return r
        if self.held is None:
            raise SkillError("I'm not holding anything.")
        o = self.held
        kind, thing = sim.resolve_destination(place_name)
        if kind == "room":
            place = sim.default_place(thing)
            if place is None:
                raise SkillError(f"I don't know where to put things in the {thing.name}.")
        elif kind == "user":
            place = sim.place(W.HANDOVER_PLACE)
            near = W.USER_SEAT
            to_user = True
        elif kind == "place":
            place = thing
        elif kind == "object":
            place = sim.place_of(thing)
            if place is None or place is W.FLOOR_PLACE:
                raise SkillError(f"I can't put things on the {thing.name}.")
        else:
            raise SkillError(f"I don't know where {place_name} is.")
        if place.hazard == "hot" and self.sim.home.stove_hot():
            raise SkillError(f"For safety I don't put things on the {place.name}.")
        drop = -min(r[3] for r in self.grip_table) if self.grip_table else self.p.pad_drop
        if place.z + 2 * o.half_height + 0.015 + drop > self.top_reach() + 0.005:
            me, other = ("Stretch", "the helper robot") if self.p.robot == "stretch" else ("the helper robot", "Stretch")
            raise SkillError(f"The {place.name} is too high for {me} to set the {o.name} down without knocking it over "
                             f"(its hand can't rise above the {o.name}). Try somewhere lower, or ask {other}.")

        along, across, below = self.held_offset()

        def find():
            for sx, sy in sim.free_spots(place, o, near=near, robot=self):
                rest = place.z + o.half_height + 0.008
                target = np.array([sx, sy, rest - below])
                # come down from above; lower when the lift runs out of height, but always clear of a
                # rim, and high enough that the open fingers lift off over the top of a tall thing
                clear = (place.rim + 0.01 - (place.z + 0.008)) if place.container else 0.04
                need = place.z + 2 * o.half_height + 0.015 - target[2] + drop
                ups = sorted({max(0.1, clear + 0.04, need), max(0.05, clear, need)}, reverse=True)
                for pose, pre, _ in self.approaches(place, sx, sy):
                    plan = None
                    for up in ups:
                        plan = self.plan_reach(pose, [target + np.array([0, 0, up]), target], target[2])
                        if plan:
                            break
                    if plan is None and place.container:  # let it drop the last bit into the container
                        hover = target + np.array([0, 0, ups[-1]])
                        plan = self.plan_reach(pose, [hover, hover - np.array([0, 0, 0.03])], hover[2] - 0.03)
                    if plan and math.hypot(along, across) > 0.005:
                        # the object sits off the grasp point: shift the hand so the object lands on the spot
                        ax = self.jaw_dir(plan[0], plan[1][1][0], self.roll_t)
                        off = np.array([along * ax[0] - across * ax[1], along * ax[1] + across * ax[0], 0.0])
                        t2 = target - off
                        plan2 = self.plan_reach(pose, [t2 + np.array([0, 0, up]), t2], t2[2])
                        if plan2 is None and place.container:
                            continue
                        plan = plan2 or plan
                    if plan:
                        return plan, (plan[0][0] + (pre[0] - pose[0]), plan[0][1] + (pre[1] - pose[1]))
            return None, None

        plan, pre = find()
        if not plan and (yield from self._clear_way((place.x0 + place.x1) / 2, (place.y0 + place.y1) / 2)):
            plan, pre = find()
        if not plan:
            raise SkillError(f"I can't find a free spot I can reach on the {place.name}.")
        bpose, ((q_hover, _), (q_down, _)) = plan
        self.status = f"taking the {o.name} to the {place.name}"
        sim.note(self.name, f"Taking the {o.name} to the {place.name}.")
        yield from self.lift_to(max(self.t[0], q_hover[0]))
        yield from self.drive_to(tuple(bpose), pre)
        yield from self.move(q_hover)  # keeps the wrist roll it grasped with
        yield from self.move(q_down, speed=0.35, settle=0.3)
        sim.release(self, o)
        yield from self.gripper(True, 0.5)
        self.held = None
        yield from self.move(q_hover, speed=0.6)
        yield from self.gripper(False, 0.1)
        yield from self.stow()
        yield from sim.wait(0.6)
        yield from self.base.line(pre, face=False)
        yield from self.stow(lift=self.p.stow[0])
        on = sim.place_of(o)
        where = f"right in front of you on the {place.name}" if to_user else f"{'in' if place.container else 'on'} the {place.name}"
        if on is place:
            return Result(True, f"{self.title_short()} put the {o.name} {where}.", True, {"object": o.name, "place": place.name})
        return Result(True, f"{self.title_short()} put the {o.name} down, but it ended up {sim.describe_location(o)}.", False,
                      {"object": o.name, "place": place.name})

    def bring(self, name: str, to: str = "me") -> Skill:
        o = self.sim.resolve_object(name, held_first=self.held)
        r = yield from self.put(to or "me", o.name)
        return r

    def look(self) -> dict:
        return self.sim.visible_from(self.p.eye, exclude=self.p.robot)


class Vacuum(Robot):
    name = "vacuum"

    def __init__(self, sim: "Sim") -> None:
        super().__init__(sim)
        self.base = Base(sim, "vacuum", W.VACUUM_R, vmax=0.35, wmax=2.0, acc=0.6)
        self.room: str | None = None
        self.progress = ""
        self.goal = None

    def act(self, ctrl: np.ndarray) -> None:
        self.base.act(ctrl)

    def hold(self) -> None:
        self.base.hold()

    def yield_to_helper(self) -> None:
        """The vacuum always gives way: it waits for a robot that is moving nearby,
        and skips the stretch of floor a parked robot is standing on."""
        v = self.base.pose()[:2]
        for arm in self.sim.arms():
            away = arm.base.pose()[:2] - v
            dist = np.linalg.norm(away)
            if arm.task is not None and dist < arm.p.radius + W.VACUUM_R + 0.15:
                self.base.target[:2] = v
                raise _Pause()
            if arm.task is None and dist < arm.p.radius + W.VACUUM_R + 0.01 and self.goal is not None and np.dot(away, np.asarray(self.goal) - v) > 0:
                self.base.target[:2] = v
                raise _Skip()

    def _drive(self, p, face: bool = True) -> Skill:
        """Drive to p, waiting for moving robots and giving up on p if a parked one is in the way."""
        self.goal = p
        try:
            while True:
                try:
                    yield from self.base.line(p, face=face, check=self.yield_to_helper)
                    return True
                except _Pause:
                    for _ in range(100):
                        yield
                except _Skip:
                    return False
        finally:
            self.goal = None

    def clean(self, room_name: str) -> Skill:
        sim = self.sim
        kind, room = sim.resolve_destination(room_name)
        if kind != "room":
            raise SkillError("Tell me which room to vacuum: the kitchen, living room, bedroom or study.")
        grid = sim.world.grid
        r = W.VACUUM_R + 0.03
        pts = coverage(grid, room, r)
        if not pts:
            raise SkillError(f"I can't find any open floor in the {room.name}.")
        before = sim.dirt_left(room.name)
        self.room = room.name
        self.status = f"vacuuming the {room.name}"
        here = tuple(self.base.pose()[:2])
        route = [here]
        others = sim.obstacles(self)
        pts = [p for p in pts if grid.free(p[0], p[1], r, others)]
        for p in pts:
            seg = grid.path(route[-1], p, r, others)
            if seg is None:
                continue
            route.extend(seg[1:])
        for p in route[1:]:
            yield from self._drive(p)
            sim.vacuum_dirt(self.base.pose()[:2])
            left = sim.dirt_left(room.name)
            self.progress = f"{before - left} of {before} spots picked up"
        yield from self.dock_skill()
        left = sim.dirt_left(room.name)
        self.room = None
        return Result(True, f"I vacuumed the {room.name}: picked up {before - left} of {before} dirt spots, and I'm back on my dock.",
                      left < before * 0.25, {"room": room.name, "before": before, "left": left})

    def dock_skill(self) -> Skill:
        grid = self.sim.world.grid
        r = W.VACUUM_R + 0.03
        here = tuple(self.base.pose()[:2])
        others = self.sim.obstacles(self)
        path = grid.path(here, W.VACUUM_DOCK[:2], r, others) or grid.path(here, W.VACUUM_DOCK[:2], W.VACUUM_R, others)
        if path is None:
            raise SkillError("I can't find my way back to the dock.")
        self.status = "going to the dock"
        for p in path[1:]:
            yield from self._drive(p, face=False)
        yield from self.base.turn_to(W.VACUUM_DOCK[2])
        return Result(True, "The vacuum is on its dock.", True)


class _Pause(Exception):
    pass


class _Skip(Exception):
    pass


def coverage(grid: W.Grid, room: W.Room, r: float, lane: float = 0.3) -> list[tuple[float, float]]:
    """Back-and-forth lanes over the free floor of a room."""
    occ = grid.inflated(r)
    pts = []
    y = room.y0 + r + 0.05
    flip = False
    while y <= room.y1 - r - 0.05:
        row = []
        x = room.x0 + r + 0.05
        while x <= room.x1 - r - 0.05:
            if not occ[grid.cell(x, y)]:
                row.append((x, y))
            x += 0.1
        # keep the ends of each free run
        runs, cur = [], []
        for p in row:
            if cur and p[0] - cur[-1][0] > 0.15:
                runs.append(cur)
                cur = []
            cur.append(p)
        if cur:
            runs.append(cur)
        ends = []
        for run in runs:
            ends.append(run[0])
            if len(run) > 1:
                ends.append(run[-1])
        if flip:
            ends.reverse()
        pts.extend(ends)
        flip = not flip
        y += lane
    return pts


# ----- the simulation -----


class Sim:
    def __init__(self, speed: float = 1.0) -> None:
        self.world = W.build()
        self.model = self.world.model
        self.data = mujoco.MjData(self.model)
        self.lock = threading.RLock()
        self.speed = speed
        self.log: list[dict] = []
        self.stopped = False
        m = self.model
        self.obj_body = {o.name: m.body("obj_" + W._id(o.name)).id for o in self.world.objects}
        self.obj_geom = {o.name: m.geom(W._id(o.name)).id for o in self.world.objects}
        self.dirt = []  # (geom id, room, x, y)
        for k, (room, x, y) in enumerate(W.dirt_spots(self.world.grid)):
            self.dirt.append((m.geom(f"dirt{k}").id, room, x, y))
        self.weld = {(r, o.name): m.equality(f"grasp_{r}_{W._id(o.name)}").id
                     for r in ("helper", "stretch") for o in self.world.objects}
        self.stretch = Manipulator(self, stretch_profile())
        self.helper = Manipulator(self, helper_profile())
        self.vacuum = Vacuum(self)
        self.robots: dict[str, Robot] = {"stretch": self.stretch, "helper": self.helper, "vacuum": self.vacuum}
        self.home = DV.Home(self.model)
        self.house = House(self)
        self._grip_cache: dict[str, float] = {}
        self.reset()
        self._thread: threading.Thread | None = None
        self._running = False

    def obstacles(self, me: Robot) -> list[tuple[float, float, float]]:
        """The other robots as round obstacles (x, y, radius) for path planning."""
        out = []
        for r in self.robots.values():
            if r is me:
                continue
            x, y = r.base.pose()[:2]
            out.append((float(x), float(y), r.base.radius))
        return out

    def arms(self) -> list[Manipulator]:
        return [self.stretch, self.helper]

    # ----- lifecycle -----

    def reset(self) -> None:
        with self.lock:
            m, d = self.model, self.data
            for r in self.robots.values():
                r.cancel("was reset")
                r.status = "idle"
            mujoco.mj_resetData(m, d)
            for eq in self.weld.values():  # grasp welds off; the robots' own couplings stay on
                d.eq_active[eq] = 0
            for arm in self.arms():
                for a, v in zip(arm.base.q, arm.p.home):
                    d.qpos[a] = v
                arm._set(d, np.array(arm.p.stow, float))
                arm.held = None
                arm.t = np.array(arm.p.stow, float)
                arm.roll_t = 0.0
                arm.grip_t = arm.p.grip_closed
                arm.base.target = np.array(arm.p.home, float)
                arm.where = "home"
            for a, v in zip(self.vacuum.base.q, W.VACUUM_DOCK):
                d.qpos[a] = v
            self.vacuum.base.target = np.array(W.VACUUM_DOCK, float)
            self.vacuum.progress = ""
            for g, *_ in self.dirt:
                m.geom_rgba[g][3] = 1.0
            self.house.cancel("was reset")
            self.home.reset()
            self.home.act(d.ctrl)
            mujoco.mj_forward(m, d)
            self.home.update(d, 0.0)
            for r in self.robots.values():
                r.act(d.ctrl)
                r.status = "idle"
            self.stopped = False
        self.note("house", "The house is reset.")

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="physics", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._running = False

    def _loop(self) -> None:
        steps = int(round(CTRL_DT / self.model.opt.timestep))
        wall = time.perf_counter()
        sim_t = 0.0
        while self._running:
            self.tick(steps)
            sim_t += CTRL_DT / max(self.speed, 1e-3)
            now = time.perf_counter()
            ahead = (wall + sim_t) - now
            if ahead > 0:
                time.sleep(ahead)
            elif ahead < -0.5:  # fell behind: don't try to catch up forever
                wall = now - sim_t

    def tick(self, steps: int | None = None) -> None:
        steps = steps or int(round(CTRL_DT / self.model.opt.timestep))
        with self.lock:
            for r in self.robots.values():
                r.tick()
                r.act(self.data.ctrl)
            self.house.tick()
            self.house.act(self.data.ctrl)
            for _ in range(steps):
                mujoco.mj_step(self.model, self.data)
            self.vacuum_dirt(self.vacuum.base.pose()[:2])
            for text in self.home.update(self.data, CTRL_DT):
                self.note("house", text)

    def run_until(self, task: Task, max_secs: float) -> None:
        """Headless: step as fast as possible until `task` is done (tests)."""
        for _ in range(int(max_secs / CTRL_DT)):
            self.tick()
            if task.done.is_set():
                return

    def wait(self, secs: float) -> Skill:
        for _ in range(max(1, int(secs / CTRL_DT))):
            yield

    # ----- commands -----

    def submit(self, robot: str, name: str, gen: Skill) -> Task:
        t = Task(name, gen)
        with self.lock:
            self.stopped = False
            (self.house if robot == "house" else self.robots[robot]).queue.append(t)
        return t

    def stop(self, robot: str | None = None) -> str:
        with self.lock:
            for name, r in self.robots.items():
                if robot in (None, "", name):
                    r.cancel("stopped")
            if robot in (None, ""):  # everything: device commands too, and moving doors and blinds hold still
                self.house.cancel("stopped")
                self.home.halt(self.data)
            self.stopped = True
        self.note("house", "STOP: every robot is holding still." if not robot else f"STOP: the {robot} is holding still.")
        return "Stopped. Every robot is holding still." if not robot else f"Stopped the {robot}."

    def note(self, who: str, text: str) -> None:
        self.log.append({"t": round(float(self.data.time), 1), "who": who, "text": text})
        del self.log[:-60]

    def watch_person(self) -> None:
        """Slow down near the person (a real robot would use its own sensors for this)."""
        for arm in self.arms():
            d = math.dist(arm.base.pose()[:2], W.USER_SEAT)
            arm.base.speed_scale = min(arm.base.speed_scale, 0.45) if d < 1.4 else arm.base.speed_scale

    # ----- the world, in words -----

    def obj_pos(self, o: W.Obj) -> np.ndarray:
        return self.data.xpos[self.obj_body[o.name]].copy()

    def holder(self, o: W.Obj) -> Manipulator | None:
        return next((a for a in self.arms() if a.held is o), None)

    def max_grip(self, arm: Manipulator) -> float:
        return {"helper": 0.095, "stretch": 0.19}[arm.p.robot]

    def obj_jaw_yaw(self, o: W.Obj) -> float | None:
        """Close the jaws across the narrow side of long things."""
        if (o.shape == "box" and abs(o.size[0] - o.size[1]) > 0.005) or o.shape == "capsule":
            R = self.data.xmat[self.obj_body[o.name]].reshape(3, 3)
            if o.shape == "capsule":
                long_axis = R[:, 0]
            else:
                long_axis = R[:, 0] if o.size[0] >= o.size[1] else R[:, 1]
            return wrap(math.atan2(long_axis[1], long_axis[0]) + math.pi / 2)
        return None

    def edge_from(self, x: float, y: float, n: tuple[float, float]) -> tuple[float, float] | None:
        """Walk from (x, y) along n to where the furniture under it ends."""
        g = self.world.grid
        last = None
        for k in range(0, 60):
            px, py = x + n[0] * k * W.RES * 0.5, y + n[1] * k * W.RES * 0.5
            if g.occ[g.cell(px, py)]:
                last = (px, py)
            elif last is not None or k > 3:
                break
        if last is None:
            return None
        return (last[0] + n[0] * W.RES * 0.5, last[1] + n[1] * W.RES * 0.5)

    def place(self, name: str) -> W.Place:
        return next(p for p in self.world.places if p.name == name)

    def place_of(self, o: W.Obj) -> W.Place | None:
        if self.holder(o) is not None:
            return None
        p = self.obj_pos(o)
        best = None
        for pl in self.world.places:
            above = p[2] - o.half_height - pl.z
            if pl.contains(p[0], p[1], 0.02) and -0.04 <= above <= 0.06 + (0.2 if pl.container else 0):
                best = pl
        if best is None and p[2] < o.half_height + 0.05:
            return W.FLOOR_PLACE
        return best

    def describe_location(self, o: W.Obj) -> str:
        h = self.holder(o)
        if h is not None:
            return f"held by {h.title_short() if h.p.robot == 'stretch' else 'the helper robot'}"
        p = self.obj_pos(o)
        room = W.room_at(p[0], p[1])
        pl = self.place_of(o)
        r = f" in the {room.name}" if room else ""
        if pl is W.FLOOR_PLACE:
            return f"on the floor{r}"
        if pl is not None:
            say_room = room is not None and room.name.split()[0] not in pl.name
            return f"{'in' if pl.container else 'on'} the {pl.name}{r if say_room else ''}"
        return f"somewhere{r}"

    def resolve_object(self, text: str, held_first: W.Obj | None = None) -> W.Obj:
        q = words_of(text)
        if not q or q in (["it"], ["that"], ["thing"], ["one"]):
            if held_first is not None:
                return held_first
            raise SkillError("Which object do you mean?")
        names = lambda o: [o.name] + o.aliases  # noqa: E731
        exact = [o for o in self.world.objects if any(words_of(a) == q for a in names(o))]
        if len(exact) == 1:
            return exact[0]
        cands = exact or [o for o in self.world.objects if any(set(q) <= set(words_of(a)) for a in names(o))]
        if not cands:
            cands = [o for o in self.world.objects
                     if len(set(q) & set(words_of(o.name))) >= max(1, len(q) - 1)]
        if len(cands) == 1:
            return cands[0]
        if held_first is not None and held_first in cands:
            return held_first
        if not cands:
            raise SkillError(f"I don't see {'a ' + ' '.join(q)} in the house.")
        listed = ", ".join(f"the {o.name}" for o in cands[:-1]) + f" or the {cands[-1].name}"
        raise SkillError(f"Which one: {listed}?")

    def resolve_destination(self, text: str):
        q = words_of(text)
        s = " ".join(q)
        if s in ("me", "you", "here", "user", "", "over here", "where i am", "person") or s.startswith("me "):
            return "user", None
        if s in ("home", "dock", "charger", "base", "your spot", "spot", "back", "start", "parking spot"):
            return "home", None
        for p in self.world.places:
            if any(words_of(a) == q for a in [p.name] + p.aliases):
                return "place", p
        for r in self.world.rooms:
            if any(words_of(a) == q for a in [r.name] + r.aliases):
                return "room", r
        for p in self.world.places:
            if any(set(q) <= set(words_of(a)) for a in [p.name] + p.aliases):
                return "place", p
        for r in self.world.rooms:
            if set(q) & set(words_of(r.name)) - {"room"}:
                return "room", r
        try:
            return "object", self.resolve_object(text)
        except SkillError:
            pass
        raise SkillError(f"I don't know where {text} is. The rooms are the kitchen, living room, bedroom and study.")

    def default_place(self, room: W.Room) -> W.Place | None:
        prefs = {"kitchen": "kitchen table", "living room": "coffee table", "bedroom": "nightstand", "study": "desk"}
        return next((p for p in self.world.places if p.name == prefs.get(room.name)), None)

    def free_spots(self, place: W.Place, o: W.Obj, near=None, robot: Manipulator | None = None):
        """Candidate spots on a place, best first, clear of other objects."""
        others = [(self.obj_pos(x), x) for x in self.world.objects if x is not o and self.holder(x) is None]
        pts = []
        margin = max(0.04, o.footprint + 0.02) if not place.container else max(0.02, o.grip_width / 2)
        step = 0.035
        x = place.x0 + margin
        while x <= place.x1 - margin + 1e-9:
            y = place.y0 + margin
            while y <= place.y1 - margin + 1e-9:
                if not W.blocked_on(place, x, y, o.footprint + 0.01) and all(
                        math.dist((x, y), (p[0], p[1])) > o.grip_width / 2 + max(ob.grip_width, 0.05) / 2 + (0.012 if place.container else 0.05)
                        for p, ob in others if abs(p[2] - place.z) < 0.25):
                    pts.append((x, y))
                y += step
            x += step
        here = (robot.base.pose()[:2] if robot else self.stretch.base.pose()[:2])
        if near is not None:
            pts.sort(key=lambda p: math.dist(p, near))
        elif place.container:
            c = ((place.x0 + place.x1) / 2, (place.y0 + place.y1) / 2)
            pts.sort(key=lambda p: math.dist(p, c))
        else:
            # near an edge a robot can stand at first (deep spots are out of reach), then nearest
            def depth(p):
                edge = {"N": place.y1 - p[1], "S": p[1] - place.y0, "E": place.x1 - p[0], "W": p[0] - place.x0}
                return min(edge[s] for s in place.sides)
            pts.sort(key=lambda p: (round(depth(p) / 0.12), math.dist(p, here)))
        return pts[:40]

    def grasp(self, arm: Manipulator, o: W.Obj) -> bool:
        """After the jaws close: is the object between them? Then hold it steady."""
        m, d = self.model, self.data
        with self.lock:
            g = self.obj_geom[o.name]
            touching = set()
            for k in range(d.ncon):
                c = d.contact[k]
                if g in (c.geom1, c.geom2):
                    other = c.geom2 if c.geom1 == g else c.geom1
                    touching.add(m.body(m.geom_bodyid[other]).name)
            tip = d.site_xpos[arm.site]
            near = np.linalg.norm(self.obj_pos(o) - tip) < 0.07
            fingers = touching & set(arm.p.fingers)
            if not (near and fingers):
                return False
            eq = self.weld[(arm.p.robot, o.name)]
            b1, b2 = arm.hand, self.obj_body[o.name]
            R1 = d.xmat[b1].reshape(3, 3)
            rel_p = R1.T @ (d.xpos[b2] - d.xpos[b1])
            q1 = d.xquat[b1]
            rel_q = np.zeros(4)
            mujoco.mju_mulQuat(rel_q, np.array([q1[0], -q1[1], -q1[2], -q1[3]]), d.xquat[b2].copy())
            m.eq_data[eq][0:3] = 0
            m.eq_data[eq][3:6] = rel_p
            m.eq_data[eq][6:10] = rel_q
            d.eq_active[eq] = 1
        self.note(arm.name, f"Holding the {o.name}.")
        return True

    def release(self, arm: Manipulator, o: W.Obj) -> None:
        with self.lock:
            self.data.eq_active[self.weld[(arm.p.robot, o.name)]] = 0

    def dirt_left(self, room: str) -> int:
        return sum(1 for g, r, *_ in self.dirt if r == room and self.model.geom_rgba[g][3] > 0)

    def vacuum_dirt(self, at: np.ndarray) -> None:
        if self.vacuum.task is None:
            return
        for g, _, x, y in self.dirt:
            if self.model.geom_rgba[g][3] > 0 and abs(x - at[0]) < W.VACUUM_R and math.dist((x, y), at) < W.VACUUM_R - 0.01:
                self.model.geom_rgba[g][3] = 0.0

    def visible_from(self, cam: str, exclude: str = "") -> dict:
        """Which objects a camera can see (in frame and not hidden behind something)."""
        m, d = self.model, self.data
        with self.lock:
            c = m.camera(cam).id
            pos = d.cam_xpos[c].copy()
            R = d.cam_xmat[c].reshape(3, 3).copy()
            half = math.radians(m.cam_fovy[c]) / 2
            body_ex = m.body(exclude).id if exclude else -1
            seen = []
            for o in self.world.objects:
                p = self.obj_pos(o)
                v = R.T @ (p - pos)  # the camera looks along its -z
                if v[2] >= -0.05 or abs(v[1] / -v[2]) > math.tan(half) or abs(v[0] / -v[2]) > math.tan(half) * 1.6:
                    continue
                dirv = p - pos
                dist = float(np.linalg.norm(dirv))
                gid = np.array([-1], dtype=np.int32)
                hit = mujoco.mj_ray(m, d, pos, dirv / dist, None, 1, body_ex, gid)
                if hit < 0 or gid[0] == self.obj_geom[o.name] or hit >= dist - 0.05:
                    seen.append({"name": o.name, "distance": round(dist, 2), "where": self.describe_location(o)})
        seen.sort(key=lambda s: s["distance"])
        return {"objects": seen}

    def robot_state(self, r: Robot) -> dict:
        pose = r.base.pose()
        room = W.room_at(pose[0], pose[1])
        out = {"room": room.name if room else "", "pose": [round(float(x), 3) for x in pose], "status": r.status,
               "busy": r.task is not None or bool(r.queue)}
        if isinstance(r, Manipulator):
            out.update(kind=r.p.title, holding=r.held.name if r.held else None)
        else:
            out.update(kind="robot vacuum", progress=self.vacuum.progress)
        return out

    def state(self) -> dict:
        with self.lock:
            return {
                "time": round(float(self.data.time), 1),
                "stopped": self.stopped,
                "robots": {name: self.robot_state(r) for name, r in self.robots.items()},
                "rooms": {r.name: {"dirt": self.dirt_left(r.name)} for r in self.world.rooms},
                "places": [{"name": p.name, "room": p.room, "hazard": p.hazard} for p in self.world.places],
                "objects": [{"name": o.name, "where": self.describe_location(o),
                             "room": (W.room_at(*self.obj_pos(o)[:2]) or W.ROOMS[0]).name, "hazard": o.hazard}
                            for o in self.world.objects],
                "person": {"where": "on the sofa in the living room"},
                "home": self.home.summary(),
                "log": self.log[-14:],
            }
