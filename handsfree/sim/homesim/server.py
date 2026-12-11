"""The simulated home over HTTP: what handsfree's robot and home tools talk to.

    python -m homesim.server [--port 8765] [--speed 1] [--open]

It binds 127.0.0.1 only. GET requests read (state, camera frames); POST
requests act and must carry the X-Homesim-Token header. The token is made at
start-up and written to <data dir>/handsfree/homesim.token (readable by you
only), where the handsfree app finds it. The viewer page at / carries it too,
so its STOP button and switches work; other web pages can't read it.

Physics runs on its own thread in real time (times --speed). MuJoCo renders on
the main thread, which is why this module owns the main loop.

Endpoints
  GET  /                      live viewer: cameras, STOP, switches, robots, log
  GET  /api/state             everything: robots, objects, devices, recent log
  GET  /api/describe          names: robots, objects, places, rooms, devices, scenes, cameras
  GET  /api/frame.jpg?cam=    one camera frame (JPEG)
  GET  /stream.mjpg?cam=      live camera (MJPEG)
  GET  /api/task?id=          a skill's result, once it's done
  POST /api/act               {"skill", "robot"?, "object"?, "place"?, "room"?, "to"?, "wait"?}
  POST /api/home              {"device", "action", "value"?} or {"scene"}
  POST /api/view              {"camera", "show"?}: point the viewer at a camera

A robot or home command with "show": true opens the viewer, on the camera of
the room or robot it concerns, when no viewer page is open; open viewers switch
to that camera (GET /api/state has "focus" and "viewers").
  POST /api/stop              {"robot"?}  (no robot: everything)
  POST /api/reset

The handsfree agent, while it runs, links itself here (<data dir>/handsfree/agent.json):
  GET  /api/agent             is it running; its AI server (Lemonade) and models
  GET  /api/agent/events?t=   its live events: what it heard, did, asked and said
  POST /api/agent/say         {"text"}: a command, the same path as a spoken one
  POST /api/agent/talk        push to talk: it listens to the microphone once
  POST /api/agent/confirm     {"yes"}: answer its question before a risky step
  POST /api/agent/stop        stop what it is doing
"""

from __future__ import annotations

import argparse
import io
import itertools
import json
import os
import queue
import secrets
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import mujoco
from PIL import Image

from . import devices as DV
from . import world as W
from .sim import Manipulator, Result, Sim, SkillError, Task

DEFAULT_PORT = 8765
MAX_W, MAX_H = 1280, 800
ROBOT_NAMES = {
    "stretch": "stretch", "stretch 3": "stretch", "hello robot": "stretch", "big robot": "stretch", "tall robot": "stretch",
    "helper": "helper", "helper robot": "helper", "lekiwi": "helper", "so101": "helper", "so-101": "helper", "small robot": "helper",
    "arm": "helper", "vacuum": "vacuum", "robot vacuum": "vacuum", "vacuum cleaner": "vacuum", "hoover": "vacuum",
}
SKILLS = ("go_to", "pick", "put", "bring", "clean", "dock", "look", "find", "home")
VIEW_CAMS = ["overview", "living_room", "kitchen", "bedroom", "study", "front_door",
             "stretch_follow", "helper_follow", "helper_eye"]
ROOM_CAMS = {"kitchen": "kitchen", "living room": "living_room", "bedroom": "bedroom", "study": "study"}
SCENE_CAMS = {"movie": "living_room", "away": "front_door", "morning": "kitchen", "home": "living_room", "good night": "overview"}
ROBOT_CAMS = {"stretch": "stretch_follow", "helper": "helper_follow"}


def data_dir() -> Path:
    """Where the handsfree app keeps its data (the same folder Rust's dirs::data_dir() gives)."""
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    elif os.name == "nt":
        base = Path(os.environ.get("APPDATA", Path.home()))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "handsfree"


def write_token(token: str) -> Path:
    p = data_dir() / "homesim.token"
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(token)
    os.chmod(p, 0o600)
    return p


# ----- the handsfree agent, when it runs -----


class AgentDown(Exception):
    pass


class AgentLink:
    """Typed and spoken commands go to the handsfree agent; its events come back.

    Each running agent leaves its local address and access token in
    home-viewer/<pid>.json (readable by you only). The viewer links to the one
    using your normal settings, else the longest-running one, so a test run of
    a second agent (with its own --config) can't take it over. Only loopback
    addresses are used."""

    def __init__(self) -> None:
        self.dir = data_dir() / "home-viewer"
        self.open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open

    @staticmethod
    def _alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except (OSError, ValueError):
            return False
        return True

    def info(self) -> dict:
        live = []
        for f in self.dir.glob("*.json") if self.dir.is_dir() else ():
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                pid = int(d.get("pid", 0))
            except (OSError, ValueError, TypeError):
                continue
            if pid > 0 and self._alive(pid):
                live.append((not d.get("main", False), float(d.get("started") or 0), d))
            else:
                f.unlink(missing_ok=True)  # that agent has quit: its link is stale
        if not live:
            raise AgentDown("Handsfree isn't running. Start it with `handsfree run`.")
        d = min(live, key=lambda x: x[:2])[2]
        base = str(d.get("base", ""))
        if not base.startswith(("http://127.0.0.1:", "http://localhost:")):
            raise AgentDown("Handsfree's link isn't a local address.")
        return {"base": base.rstrip("/"), "token": str(d.get("token", "")), "pid": int(d["pid"])}

    def request(self, method: str, path: str, body=None, timeout: float = 4.0):
        a = self.info()
        req = urllib.request.Request(a["base"] + path, method=method,
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers={"x-handsfree-token": a["token"], "Content-Type": "application/json",
                                              "User-Agent": "handsfree-homesim/0.1"})
        try:
            return self.open(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            return e
        except (OSError, urllib.error.URLError) as e:
            raise AgentDown("Handsfree isn't running. Start it with `handsfree run`.") from e

    def status(self) -> dict:
        try:
            with self.request("GET", "/api/status", timeout=2.5) as r:
                st = json.loads(r.read() or b"{}")
        except (AgentDown, ValueError, OSError) as e:
            return {"connected": False, "text": str(e) or "Handsfree isn't running."}
        b = st.get("backend") or {}
        return {"connected": True, "version": st.get("version"), "mic": st.get("mic"), "listening": st.get("listening"),
                "input": st.get("input"), "dry_run": st.get("dry_run"), "server": b.get("server"), "flavor": b.get("flavor"),
                "server_version": b.get("version"), "profile": b.get("profile"), "models": b.get("models"),
                "available": b.get("available"), "loaded": b.get("loaded"), "error": b.get("error")}

    def post(self, path: str, body=None) -> dict:
        with self.request("POST", path, body if body is not None else {}) as r:
            text = (r.read() or b"").decode("utf-8", "replace")
            return {"ok": 200 <= r.status < 300, "text": "" if r.status < 300 else text}


# ----- frames: rendered on the main thread, asked for from any thread -----


class Frames:
    def __init__(self, sim: Sim) -> None:
        self.sim = sim
        self.jobs: queue.Queue = queue.Queue()
        self.cache: dict[tuple, tuple[float, bytes]] = {}
        self.renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        m = sim.model
        self.cameras = [m.camera(i).name for i in range(m.ncam)]

    def get(self, cam: str, w: int, h: int, max_age: float = 0.07) -> bytes:
        key = (cam, w, h)
        hit = self.cache.get(key)
        if hit and time.monotonic() - hit[0] < max_age:
            return hit[1]
        job = {"key": key, "done": threading.Event(), "out": None, "err": None}
        self.jobs.put(job)
        if not job["done"].wait(10):
            raise TimeoutError("the renderer is busy")
        if job["err"] is not None:
            raise job["err"]
        return job["out"]

    def serve(self, stop: threading.Event) -> None:
        """Main thread: render whatever the handlers ask for."""
        while not stop.is_set():
            try:
                job = self.jobs.get(timeout=0.2)
            except queue.Empty:
                continue
            cam, w, h = job["key"]
            hit = self.cache.get(job["key"])
            if hit and time.monotonic() - hit[0] < 0.03:  # several viewers asked at once
                job["out"] = hit[1]
                job["done"].set()
                continue
            try:
                r = self.renderers.get((w, h))
                if r is None:
                    r = self.renderers[(w, h)] = mujoco.Renderer(self.sim.model, h, w)
                with self.sim.lock:
                    r.update_scene(self.sim.data, camera=cam)
                buf = io.BytesIO()
                Image.fromarray(r.render()).save(buf, "JPEG", quality=82)
                out = buf.getvalue()
                self.cache[job["key"]] = (time.monotonic(), out)
                job["out"] = out
            except Exception as e:  # noqa: BLE001 - reported to the caller
                job["err"] = e
            job["done"].set()


# ----- commands -----


class Commands:
    def __init__(self, sim: Sim) -> None:
        self.sim = sim
        self.tasks: dict[str, tuple[str, Task]] = {}
        self.ids = itertools.count(1)
        self.lock = threading.Lock()
        # the viewer: which camera commands point it at, how many pages show it,
        # and how to open one (set by main)
        self.focus = {"camera": "", "seq": 0}
        self.boot = secrets.token_hex(4)  # this run: open pages reconnect when it changes
        self.streams = 0  # live camera streams
        self.pages: dict[str, float] = {}  # viewer pages, by when each last asked for the state
        self.cams: set[str] = set()
        self.popup = None
        self.opened_at = -1e9

    @property
    def viewers(self) -> int:
        """Viewer pages open now: a page's stream may drop for a moment, but it keeps polling."""
        now = time.monotonic()
        recent = sum(1 for t in self.pages.values() if now - t < 6)
        return max(self.streams, recent)

    def seen(self, page: str) -> None:
        if page:
            with self.lock:
                self.pages[page[:40]] = time.monotonic()
                if len(self.pages) > 100:
                    self.pages = dict(sorted(self.pages.items(), key=lambda kv: kv[1])[-50:])

    def show(self, camera: str, popup: bool) -> dict:
        """Point open viewers at this camera; with popup, open one if none is open."""
        camera = camera if camera in self.cams else ""
        with self.lock:
            if camera:
                self.focus = {"camera": camera, "seq": self.focus["seq"] + 1}
            # a page takes a moment to connect: don't open a second one meanwhile
            opened = bool(popup and self.popup and self.viewers == 0 and time.monotonic() - self.opened_at > 15)
            if opened:
                self.opened_at = time.monotonic()
            viewers = self.viewers
        if opened:
            print(f"Opening the viewer on {camera or 'the whole home'} (no viewer was open).", flush=True)
            threading.Thread(target=self.popup, args=(camera,), daemon=True).start()
        return {"camera": camera, "viewers": viewers, "opened": opened}

    def camera_for_home(self, req: dict) -> str:
        house = self.sim.home
        if req.get("scene"):
            return SCENE_CAMS.get(house.find_scene(str(req["scene"])) or "", "overview")
        try:
            devs = house.resolve(str(req.get("device") or ""), str(req.get("action") or ""))
        except Exception:  # noqa: BLE001 (the command itself reports a bad name)
            return ""
        if len(devs) == 1 and devs[0].kind == "door":
            return "front_door"
        rooms = {d.room for d in devs}
        return ROOM_CAMS.get(rooms.pop(), "overview") if len(rooms) == 1 else "overview"

    def camera_for_robot(self, robot: str, room: str = "") -> str:
        if robot in ROBOT_CAMS:
            return ROBOT_CAMS[robot]
        return ROOM_CAMS.get(room.lower(), "overview")

    def _track(self, robot: str, task: Task) -> str:
        with self.lock:
            tid = f"t{next(self.ids)}"
            self.tasks[tid] = (robot, task)
            if len(self.tasks) > 200:
                for k in list(self.tasks)[:50]:
                    del self.tasks[k]
        return tid

    def robot_named(self, name: str) -> str:
        n = " ".join(str(name or "").lower().replace("the ", "").split())
        if n in self.sim.robots:
            return n
        if n in ROBOT_NAMES:
            return ROBOT_NAMES[n]
        raise SkillError(f"I don't know a robot called '{name}'. There's Stretch, the helper robot and the vacuum.")

    def choose(self, skill: str, obj: str) -> str:
        """Which robot, when the person didn't say: the vacuum cleans; whoever holds the thing
        puts it down; otherwise the free arm closest to it that can reach where it lies."""
        sim = self.sim
        if skill in ("clean", "dock"):
            return "vacuum"
        o = sim.resolve_object(obj) if obj else None
        if o is not None and sim.holder(o) is not None:
            return sim.holder(o).p.robot
        if skill == "put":
            holding = [a for a in sim.arms() if a.held is not None]
            if len(holding) == 1:
                return holding[0].p.robot
            if not holding:
                raise SkillError("Neither robot is holding anything.")
            raise SkillError("Both robots are holding something. Which one should put it down?")
        if o is None:
            return "stretch"
        pos = sim.obj_pos(o)
        arms = [a for a in sim.arms() if a.held is None] or sim.arms()
        if sim.place_of(o) is None:  # on the floor: only Stretch's gripper gets that low
            arms = [a for a in arms if a.p.robot == "stretch"] or arms
        busy = lambda a: a.task is not None or bool(a.queue)  # noqa: E731
        arms.sort(key=lambda a: (busy(a), ((a.base.pose()[0] - pos[0]) ** 2 + (a.base.pose()[1] - pos[1]) ** 2)))
        return arms[0].p.robot

    def act(self, req: dict) -> dict:
        sim = self.sim
        skill = str(req.get("skill", "")).strip().lower().replace(" ", "_").replace("-", "_")
        skill = {"pick_up": "pick", "goto": "go_to", "go": "go_to", "fetch": "bring", "vacuum": "clean",
                 "where": "find", "locate": "find", "return": "home", "go_home": "home"}.get(skill, skill)
        if skill not in SKILLS:
            raise SkillError(f"I don't know the skill '{skill}'. I can: {', '.join(SKILLS)}.")
        obj = str(req.get("object") or "").strip()
        if skill == "find":
            o = sim.resolve_object(obj)
            return Result(True, f"The {o.name} is {sim.describe_location(o)}.", True,
                          {"object": o.name, "where": sim.describe_location(o)}).json()
        robot = self.robot_named(req["robot"]) if req.get("robot") else self.choose(skill, obj)
        r = sim.robots[robot]
        if skill == "look":
            if not isinstance(r, Manipulator):
                raise SkillError("The vacuum has no camera to look with.")
            self.show(self.camera_for_robot(robot), bool(req.get("show")))
            seen = r.look()["objects"]
            names = ", ".join(f"the {s['name']}" for s in seen[:8]) or "nothing I can pick up"
            return Result(True, f"{r.title_short()} can see {names}.", True, {"robot": robot, "objects": seen}).json()
        if skill in ("clean", "dock") and robot != "vacuum":
            raise SkillError("Only the vacuum cleans the floor.")
        if skill not in ("clean", "dock") and robot == "vacuum":
            raise SkillError("The vacuum only cleans floors. Stretch or the helper robot can do that.")
        place = str(req.get("place") or req.get("to") or "").strip()
        room = str(req.get("room") or req.get("target") or place).strip()
        if skill == "go_to":
            gen, label = r.go_to(room or "home"), f"go_to:{room}"
        elif skill == "home":
            gen, label = (r.dock_skill() if robot == "vacuum" else r.go_to("home")), "home"
        elif skill == "pick":
            gen, label = r.pick(obj), f"pick:{obj}"
        elif skill == "put":
            if not place:
                raise SkillError("Where should I put it?")
            gen, label = r.put(place, obj), f"put:{place}"
        elif skill == "bring":
            gen, label = r.bring(obj, place or "me"), f"bring:{obj}"
        elif skill == "clean":
            gen, label = r.clean(room or "living room"), f"clean:{room}"
        else:
            gen, label = r.dock_skill(), "dock"
        task = sim.submit(robot, label, gen)
        tid = self._track(robot, task)
        self.show(self.camera_for_robot(robot, room), bool(req.get("show")))
        return self.wait(tid, req)

    def home(self, req: dict) -> dict:
        sim = self.sim
        if req.get("scene"):
            target, action, value = str(req["scene"]), "scene", None
        else:
            target, action, value = str(req.get("device") or ""), str(req.get("action") or ""), req.get("value")
            if not target and not action:
                raise SkillError("Which device, and what should it do?")
        self.show(self.camera_for_home(req), bool(req.get("show")))
        task = sim.submit("house", f"home:{target}:{action}", sim.house.control(target, action, value))
        tid = self._track("house", task)
        return self.wait(tid, {"wait": True, "timeout": req.get("timeout", 15)})

    def wait(self, tid: str, req: dict) -> dict:
        robot, task = self.tasks[tid]
        if req.get("wait", True):
            task.done.wait(float(req.get("timeout", 300)))
        if not task.done.is_set():
            st = self.sim.robots[robot].status if robot in self.sim.robots else "busy"
            return {"ok": True, "pending": True, "task": tid, "robot": robot, "text": f"The {robot} is {st}."}
        out = (task.result or Result(False, "It didn't finish.")).json()
        out.update(task=tid, robot=robot)
        return out

    def task(self, tid: str) -> dict:
        if tid not in self.tasks:
            raise SkillError("I don't know that task.")
        return self.wait(tid, {"wait": False})

    def describe(self, cams: list[str]) -> dict:
        sim = self.sim
        return {
            "robots": {n: sim.robot_state(r)["kind"] for n, r in sim.robots.items()},
            "objects": [{"name": o.name, "aliases": o.aliases, "hazard": o.hazard} for o in sim.world.objects],
            "places": [{"name": p.name, "room": p.room, "aliases": p.aliases} for p in sim.world.places],
            "rooms": [r.name for r in W.ROOMS],
            "devices": [{"name": d.name, "kind": d.kind, "room": d.room, "aliases": d.aliases} for d in DV.DEVICES],
            "scenes": DV.SCENES,
            "cameras": [c for c in VIEW_CAMS if c in cams],
            "skills": list(SKILLS),
        }


# ----- HTTP -----


def make_handler(sim: Sim, frames: Frames, cmds: Commands, token: str, port: int, agent: AgentLink | None = None):
    agent = agent or AgentLink()
    viewer_path = Path(__file__).with_name("viewer.html")
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}
    origins = {f"http://{h}" for h in hosts}

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "homesim/0.1"

        def log_message(self, fmt, *args):  # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def _host_ok(self) -> bool:
            # refuse other host names (DNS rebinding) and other sites' pages
            if self.headers.get("Host", "") not in hosts:
                self._json({"ok": False, "text": "Wrong host."}, 403)
                return False
            origin = self.headers.get("Origin")
            if origin and origin not in origins:
                self._json({"ok": False, "text": "Cross-site requests are refused."}, 403)
                return False
            return True

        def do_GET(self):  # noqa: N802
            if not self._host_ok():
                return
            u = urlparse(self.path)
            q = {k: v[-1] for k, v in parse_qs(u.query).items()}
            try:
                if u.path == "/":
                    page = viewer_path.read_text(encoding="utf-8").replace("__TOKEN__", token).replace("__CAMS__", json.dumps([c for c in VIEW_CAMS if c in frames.cameras]))
                    self._send(200, page.encode(), "text/html; charset=utf-8",
                               {"Content-Security-Policy": "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src 'self'",
                                "Referrer-Policy": "no-referrer"})
                elif u.path == "/api/state":
                    cmds.seen(q.get("page", ""))
                    st = sim.state()
                    st["focus"], st["viewers"], st["boot"] = dict(cmds.focus), cmds.viewers, cmds.boot
                    self._json(st)
                elif u.path == "/api/describe":
                    self._json(cmds.describe(frames.cameras))
                elif u.path == "/api/task":
                    self._json(cmds.task(q.get("id", "")))
                elif u.path == "/api/frame.jpg":
                    cam, w, h = self._cam(q)
                    self._send(200, frames.get(cam, w, h), "image/jpeg")
                elif u.path == "/stream.mjpg":
                    self._stream(q)
                elif u.path == "/api/agent":
                    self._json(agent.status())
                elif u.path == "/api/agent/events":
                    self._agent_events(q)
                elif u.path == "/favicon.ico":
                    self._send(204, b"", "image/x-icon")
                else:
                    self._json({"ok": False, "text": "Not found."}, 404)
            except SkillError as e:
                self._json({"ok": False, "text": str(e)}, 400)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _cam(self, q: dict) -> tuple[str, int, int]:
            cam = q.get("cam", "overview")
            if cam not in frames.cameras:
                raise SkillError(f"No camera called '{cam}'.")
            w = max(160, min(MAX_W, int(q.get("w", 960))))
            h = max(120, min(MAX_H, int(q.get("h", 600))))
            return cam, w, h

        def _stream(self, q: dict) -> None:
            cam, w, h = self._cam(q)
            fps = max(1.0, min(25.0, float(q.get("fps", 12))))
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            with cmds.lock:  # an open viewer page: commands needn't open another
                cmds.streams += 1
            try:
                while True:
                    t0 = time.monotonic()
                    jpg = frames.get(cam, w, h, max_age=0.5 / fps)
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    self.wfile.flush()
                    time.sleep(max(0.0, 1.0 / fps - (time.monotonic() - t0)))
            finally:
                with cmds.lock:
                    cmds.streams -= 1

        def _agent_events(self, q: dict) -> None:
            """Relay the agent's event stream (what you said is in it, so it needs the token)."""
            if not secrets.compare_digest(q.get("t", ""), token):
                self._json({"ok": False, "text": "Missing or wrong token."}, 401)
                return
            try:
                a = agent.info()
                up = agent.open(urllib.request.Request(a["base"] + "/events", headers={
                    "x-handsfree-token": a["token"], "Accept": "text/event-stream", "User-Agent": "handsfree-homesim/0.1"}), timeout=45)
            except (AgentDown, OSError, urllib.error.URLError) as e:
                self._json({"ok": False, "text": str(e) or "Handsfree isn't running."}, 503)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            with up:
                while True:
                    line = up.readline()
                    if not line:
                        return
                    self.wfile.write(line)
                    if line in (b"\n", b"\r\n"):
                        self.wfile.flush()

        def do_POST(self):  # noqa: N802
            if not self._host_ok():
                return
            if not secrets.compare_digest(self.headers.get("X-Homesim-Token", ""), token):
                self._json({"ok": False, "text": "Missing or wrong X-Homesim-Token."}, 401)
                return
            n = int(self.headers.get("Content-Length") or 0)
            if n > 65536:
                self._json({"ok": False, "text": "Request too large."}, 413)
                return
            try:
                req = json.loads(self.rfile.read(n) or b"{}") if n else {}
                if not isinstance(req, dict):
                    raise ValueError
            except ValueError:
                self._json({"ok": False, "text": "Send a JSON object."}, 400)
                return
            path = urlparse(self.path).path
            try:
                if path == "/api/act":
                    self._json(cmds.act(req))
                elif path == "/api/home":
                    self._json(cmds.home(req))
                elif path == "/api/view":
                    cam = str(req.get("camera") or "overview").strip().lower().replace(" ", "_")
                    if cam not in cmds.cams:
                        raise SkillError(f"No camera called '{cam}'. There's {', '.join(c for c in VIEW_CAMS if c in cmds.cams)}.")
                    v = cmds.show(cam, bool(req.get("show", True)))
                    nice = cam.replace("_follow", "").replace("_", " ")
                    text = ("Opening the home view." if v["opened"] else
                            f"The home view is showing the {nice}." if v["viewers"] else "The home view isn't open.")
                    self._json({"ok": True, "text": text, **v})
                elif path == "/api/stop":
                    robot = cmds.robot_named(req["robot"]) if req.get("robot") else None
                    self._json({"ok": True, "text": sim.stop(robot), "verified": True})
                elif path in ("/api/agent/say", "/api/agent/talk", "/api/agent/confirm", "/api/agent/stop"):
                    sub = path.rsplit("/", 1)[1]
                    body = {}
                    if sub == "say":
                        text = str(req.get("text", "")).strip()
                        if not text or len(text) > 500:
                            raise SkillError("Say what to do, in a sentence.")
                        body = {"text": text}
                    elif sub == "confirm":
                        body = {"yes": bool(req.get("yes"))}
                    try:
                        self._json(agent.post(f"/api/{sub}", body))
                    except AgentDown as e:
                        self._json({"ok": False, "text": str(e)})
                elif path == "/api/reset":
                    sim.reset()
                    self._json({"ok": True, "text": "The house is back to how it started.", "verified": True})
                else:
                    self._json({"ok": False, "text": "Not found."}, 404)
            except SkillError as e:
                self._json({"ok": False, "text": str(e)})
            except (BrokenPipeError, ConnectionResetError):
                pass

    return H


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="homesim.server", description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=int(os.environ.get("HOMESIM_PORT", DEFAULT_PORT)))
    ap.add_argument("--speed", type=float, default=1.0, help="simulated seconds per real second")
    ap.add_argument("--open", action="store_true", help="open the viewer in the browser")
    args = ap.parse_args(argv)

    print("Building the home...", flush=True)
    sim = Sim(speed=args.speed)
    frames = Frames(sim)
    cmds = Commands(sim)
    cmds.cams = set(frames.cameras)
    cmds.popup = lambda cam: webbrowser.open(f"http://127.0.0.1:{args.port}/" + (f"#{cam}" if cam else ""))
    token = secrets.token_urlsafe(24)
    tpath = write_token(token)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(sim, frames, cmds, token, args.port))
    server.daemon_threads = True
    sim.start()
    threading.Thread(target=server.serve_forever, name="http", daemon=True).start()
    url = f"http://127.0.0.1:{args.port}/"
    print(f"homesim ready at {url}  (token in {tpath})", flush=True)
    if args.open:
        webbrowser.open(url)
    stop = threading.Event()
    try:
        frames.serve(stop)  # the main thread renders
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        server.shutdown()
        sim.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
