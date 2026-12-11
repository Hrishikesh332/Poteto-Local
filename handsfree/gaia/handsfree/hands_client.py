"""A small MCP client for `handsfree-hands`, using only the standard library.

`handsfree-hands` is Handsfree's MCP server (Rust, rmcp). It speaks MCP over
stdio: one JSON-RPC message per line. This client starts it, does the MCP
handshake, and calls its tools. It is what lets a GAIA agent control the
desktop on Windows and macOS.

Safety: the server is started with `--max-tier T1`, so only read-only and
everyday actions (open an app, type, click, search) are offered. Anything
riskier (quitting apps, sending mail, payments) is not reachable from here;
it needs the Handsfree assistant itself, which asks the user first.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

PROTOCOL = "2025-06-18"


def find_server() -> str:
    """Where `handsfree-hands` is: $HANDSFREE_HANDS, then PATH, then the
    repository's own build folders."""
    env = os.environ.get("HANDSFREE_HANDS")
    if env:
        return env
    exe = "handsfree-hands.exe" if sys.platform == "win32" else "handsfree-hands"
    found = shutil.which(exe)
    if found:
        return found
    repo = Path(__file__).resolve().parents[2]
    for build in ("release", "debug"):
        candidate = repo / "target" / build / exe
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError(
        "handsfree-hands was not found. Build it with `cargo build --release` "
        "or set HANDSFREE_HANDS to its path."
    )


class HandsClient:
    """Talks to one `handsfree-hands` process. Thread-safe; starts lazily."""

    def __init__(self, server: str | None = None, max_tier: str = "T1", dry_run: bool = False, timeout: float = 60.0):
        self.server = server
        self.max_tier = max_tier
        self.dry_run = dry_run
        self.timeout = timeout
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._next_id = 0
        self.tools: dict[str, dict[str, Any]] = {}

    # ---- process ----
    def _start(self) -> None:
        args = [self.server or find_server(), "--max-tier", self.max_tier]
        if self.dry_run:
            args.append("--dry-run")
        self._proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self._request("initialize", {
            "protocolVersion": PROTOCOL,
            "capabilities": {},
            "clientInfo": {"name": "gaia-handsfree", "version": "0.1.0"},
        })
        self._notify("notifications/initialized")
        listed = self._request("tools/list", {})
        self.tools = {t["name"]: t for t in listed.get("tools", [])}

    def _ensure(self) -> None:
        if self._proc is None or self._proc.poll() is not None:
            self._start()

    def close(self) -> None:
        with self._lock:
            if self._proc and self._proc.poll() is None:
                try:
                    self._proc.stdin.close()  # the server exits when its input closes
                    self._proc.wait(timeout=3)
                except Exception:
                    self._proc.kill()
            self._proc = None

    # ---- JSON-RPC ----
    def _send(self, msg: dict[str, Any]) -> None:
        assert self._proc and self._proc.stdin
        self._proc.stdin.write(json.dumps(msg) + "\n")
        self._proc.stdin.flush()

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self._send(msg)

    def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self._next_id += 1
        rid = self._next_id
        self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        result: dict[str, Any] = {}
        done = threading.Event()

        def read() -> None:
            nonlocal result
            assert self._proc and self._proc.stdout
            for line in self._proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if msg.get("id") != rid:
                    continue  # notifications or other replies
                result = msg
                break
            done.set()

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        if not done.wait(self.timeout):
            self._proc.kill()
            raise TimeoutError(f"handsfree-hands did not answer {method} in {self.timeout:.0f}s")
        if "error" in result:
            raise RuntimeError(result["error"].get("message", str(result["error"])))
        if "result" not in result:
            raise RuntimeError("handsfree-hands stopped unexpectedly")
        return result["result"]

    # ---- public ----
    def list_tools(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            self._ensure()
            return dict(self.tools)

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        """Run one desktop action and return what happened, as text."""
        with self._lock:
            self._ensure()
            if name not in self.tools:
                return f"'{name}' isn't available here. Available: {', '.join(sorted(self.tools))}."
            res = self._request("tools/call", {"name": name, "arguments": arguments or {}})
        parts = []
        for item in res.get("content", []):
            if item.get("type") == "text":
                parts.append(item["text"])
            elif item.get("type") == "image":
                parts.append("[screenshot taken]")
        text = "\n".join(parts) or "Done."
        return ("Couldn't do that: " + text) if res.get("isError") else text


if __name__ == "__main__":
    # Quick check: python hands_client.py [--dry-run] [tool] [json-args]
    argv = sys.argv[1:]
    dry = "--dry-run" in argv
    argv = [a for a in argv if a != "--dry-run"]
    client = HandsClient(dry_run=dry)
    try:
        if not argv:
            for name, spec in client.list_tools().items():
                print(f"{name}: {json.dumps(spec.get('inputSchema', {}).get('properties', {}))}")
        else:
            print(client.call(argv[0], json.loads(argv[1]) if len(argv) > 1 else {}))
    finally:
        client.close()
