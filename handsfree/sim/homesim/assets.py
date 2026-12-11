"""Fetch the robot models once, from MuJoCo Menagerie at a pinned commit.

* `so101`: The Robot Studio SO-101, the arm LeRobot uses (Apache-2.0).
* `stretch3`: Hello Robot Stretch 3, a home assistant robot (Apache-2.0).

Every file is checked against the SHA-256 in `menagerie.lock.json`, so a
fetch is reproducible and a changed or tampered file is refused.

    python -m homesim.assets            # download what is missing
    python -m homesim.assets --check    # verify, download nothing
    python -m homesim.assets --lock     # maintainers: list files at COMMIT and record their hashes
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

COMMIT = "3abca2e302625cec9429c49806121ea2855cef81"
REPO = "google-deepmind/mujoco_menagerie"
PACKAGES = {"so101": ("robotstudio_so101", "so101.xml"), "stretch3": ("hello_robot_stretch_3", "stretch.xml")}
HERE = Path(__file__).resolve().parent
LOCK = HERE / "menagerie.lock.json"
VENDOR = HERE.parent / "assets" / "vendor"
UA = {"User-Agent": "handsfree-homesim/0.1"}


def _lock() -> dict[str, dict[str, str]]:
    return json.loads(LOCK.read_text()) if LOCK.is_file() else {}


def package_dir(key: str) -> Path | None:
    """The fetched package folder, or None if it is missing or incomplete."""
    files = _lock().get(key)
    if not files:
        return None
    d = VENDOR / key
    return d if all((d / p).is_file() for p in files) else None


def model_file(key: str) -> Path | None:
    d = package_dir(key)
    return d / PACKAGES[key][1] if d else None


def so101_dir() -> Path | None:
    return package_dir("so101")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _get(url: str, timeout: float = 120) -> bytes:
    last = None
    for _ in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except OSError as e:  # retry flaky downloads
            last = e
    raise SystemExit(f"download failed: {url}: {last}")


def fetch(key: str = "so101", force: bool = False) -> Path:
    files = _lock().get(key)
    if not files:
        raise SystemExit(f"{key}: not in {LOCK.name}; run with --lock first")
    folder, _ = PACKAGES[key]
    dest_root = VENDOR / key
    todo = [(rel, want) for rel, want in files.items()
            if force or not (dest_root / rel).is_file() or _sha((dest_root / rel).read_bytes()) != want]
    for i, (rel, want) in enumerate(todo, 1):
        print(f"[{key} {i}/{len(todo)}] {rel}", flush=True)
        data = _get(f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{folder}/{rel}")
        if _sha(data) != want:
            raise SystemExit(f"{key}/{rel}: checksum mismatch; refusing to use it")
        dest = dest_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(dest)
    return dest_root


def ensure(keys: list[str] | None = None) -> None:
    for k in keys or list(PACKAGES):
        if package_dir(k) is None:
            fetch(k)


def check() -> list[str]:
    bad = []
    for key, files in _lock().items():
        for rel, want in files.items():
            p = VENDOR / key / rel
            if not p.is_file():
                bad.append(f"{key}: missing {rel}")
            elif _sha(p.read_bytes()) != want:
                bad.append(f"{key}: changed {rel}")
    return bad


def lock(only: list[str] | None = None) -> None:
    """List every file of each package at COMMIT and record its hash (downloads each once)."""
    out = _lock()
    for key, (folder, _) in PACKAGES.items():
        if only and key not in only:
            continue
        files: dict[str, str] = {}
        stack = [folder]
        while stack:
            path = stack.pop()
            listing = json.loads(_get(f"https://api.github.com/repos/{REPO}/contents/{path}?ref={COMMIT}"))
            for e in listing:
                rel = e["path"][len(folder) + 1:]
                if e["type"] == "dir":
                    stack.append(e["path"])
                elif "/" in rel or rel.endswith(".xml") or rel == "LICENSE":
                    data = _get(f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{e['path']}")
                    files[rel] = _sha(data)
                    dest = VENDOR / key / rel  # keep it: the lock run is also the first fetch
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(data)
                    print(f"locked {key}/{rel}", flush=True)
        out[key] = dict(sorted(files.items()))
        LOCK.write_text(json.dumps(out, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--lock", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    only = [x for x in a.only.split(",") if x]
    if a.lock:
        lock(only or None)
        return
    if a.check:
        bad = check()
        print("robot models: ok" if not bad else "\n".join(bad))
        sys.exit(1 if bad else 0)
    for k in only or list(PACKAGES):
        print(f"{k}: ready in {fetch(k, force=a.force)}")
    print(f"MuJoCo Menagerie {COMMIT[:7]} (Apache-2.0)")


if __name__ == "__main__":
    main()
