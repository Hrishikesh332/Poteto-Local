"""Handsfree for GAIA: a GAIA custom agent that operates the computer.

Install: copy this folder to ~/.gaia/agents/handsfree/ (agent.py, agent.yaml,
hands_client.py), then:

    gaia agent status                         # "handsfree" should be listed
    gaia chat --agent handsfree -q "open notes and type hello"
    gaia chat --agent handsfree               # interactive

The desktop actions come from `handsfree-hands`, Handsfree's MCP server,
started with --max-tier T1. Opening apps, typing, clicking, searching and
reading the screen work; risky actions (quitting apps, sending mail, payments)
are not offered to the model at all. Set HANDSFREE_DRY_RUN=1 to have actions
described instead of performed.
"""

from __future__ import annotations

import atexit
import os
import sys
from pathlib import Path

from gaia.agents.base.agent import Agent
from gaia.agents.base.tools import _TOOL_REGISTRY, tool

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hands_client import HandsClient  # noqa: E402

HANDS = HandsClient(dry_run=os.environ.get("HANDSFREE_DRY_RUN") == "1")
atexit.register(HANDS.close)

SYSTEM_PROMPT = """You are Handsfree, a voice-first assistant that operates this computer for \
people who find a mouse and keyboard hard to use, including people with low vision.

How to work:
- Use the tools to act. One small step at a time; after opening or switching apps, the app is in front.
- To press a button you can't see, call list_elements first, then click_element with the exact label.
- Type only what the user asked for. Never type passwords, card numbers or other secrets: \
tell the user to type those themselves.
- If a tool says it couldn't do something, say so plainly and suggest what the user can do.
- Answer in one or two short sentences that read well aloud. No markdown."""


class HandsfreeAgent(Agent):
    AGENT_ID = "handsfree"
    AGENT_NAME = "Handsfree"
    AGENT_DESCRIPTION = "Operates the computer by voice or text: opens apps, types, clicks buttons, searches, reads the screen."

    def _get_system_prompt(self) -> str:
        return SYSTEM_PROMPT

    def _register_tools(self) -> None:
        _TOOL_REGISTRY.clear()

        @tool
        def open_app(name: str) -> str:
            """Open (launch) an application by name, e.g. Notes, Calculator, Paint, Chrome."""
            return HANDS.call("open_app", {"name": name})

        @tool
        def switch_to_app(name: str) -> str:
            """Bring an application that is already open to the front."""
            return HANDS.call("switch_to_app", {"name": name})

        @tool
        def active_window() -> str:
            """Tell which application and window are in front."""
            return HANDS.call("active_window")

        @tool
        def type_text(text: str) -> str:
            """Type text into the focused field, exactly as given."""
            return HANDS.call("type_text", {"text": text})

        @tool
        def press_keys(keys: str) -> str:
            """Press a key or combination such as enter, tab, escape, cmd+s or ctrl+shift+t."""
            return HANDS.call("press_keys", {"keys": keys})

        @tool
        def shortcut(action: str) -> str:
            """Run a common action with the right shortcut for this computer: save, copy, paste, undo,
            redo, select_all, find, new, new_tab, close_tab, print, zoom_in, zoom_out, refresh, back,
            forward, bold, italic, underline, scroll_down, scroll_up, top, bottom."""
            return HANDS.call("shortcut", {"action": action})

        @tool
        def list_elements() -> str:
            """List the buttons, links and fields in the front window, so you know what can be clicked."""
            return HANDS.call("list_elements")

        @tool
        def click_element(name: str) -> str:
            """Click a button, link, checkbox or menu item in the front window by its visible label."""
            return HANDS.call("click_element", {"name": name})

        @tool
        def open_url(url: str) -> str:
            """Open a web address in the default browser."""
            return HANDS.call("open_url", {"url": url})

        @tool
        def web_search(query: str) -> str:
            """Search the web in the default browser."""
            return HANDS.call("web_search", {"query": query})

        @tool
        def find_files(query: str) -> str:
            """Find files by name in the user's folders."""
            return HANDS.call("find_files", {"query": query, "limit": 10})

        @tool
        def open_file(path: str) -> str:
            """Open a file with its default application."""
            return HANDS.call("open_file", {"path": path})

        @tool
        def read_selection() -> str:
            """Read the text the user has selected in the front app."""
            return HANDS.call("read_selection")

        @tool
        def new_note(title: str, body: str) -> str:
            """Create a new note with a title and text."""
            return HANDS.call("new_note", {"title": title, "body": body})

        @tool
        def volume(action: str, level: int = 50) -> str:
            """Change the volume: action is up, down, mute, unmute or set (with level 0-100)."""
            args = {"action": action}
            if action == "set":
                args["level"] = max(0, min(100, int(level)))
            return HANDS.call("volume", args)
