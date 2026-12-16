"""Tier-0 Local Reflex Fast-Path (<5ms execution with zero LLM call).

Handles deterministic voice/text navigation, window shortcuts, annotation clearing,
and conversational 'again' / 'a little more' follow-ups across macOS, Windows, and Linux.
"""

from __future__ import annotations

import re

from sky.config import detect_platform, primary_modifier
from sky.dsl import Action, ActionType


_PUNCT_RE = re.compile(r"[^\w\s\+\-]")


def normalize_key_combo(combo: str, platform_name: str | None = None) -> str:
    """Expand 'mod' or 'cmd_or_ctrl' to 'command' on macOS and 'ctrl' on Windows/Linux."""
    mod = primary_modifier(platform_name)
    parts = [p.strip().lower() for p in combo.replace("-", "+").split("+") if p.strip()]
    mapped: list[str] = []
    for p in parts:
        if p in ("mod", "cmd_or_ctrl", "primary"):
            mapped.append(mod)
        elif p in ("cmd", "command", "super", "meta") and (platform_name or detect_platform()) == "macos":
            mapped.append("command")
        elif p in ("enter", "ret"):
            mapped.append("return")
        elif p == "esc":
            mapped.append("escape")
        else:
            mapped.append(p)
    return "+".join(mapped)


class ReflexRouter:
    """Stateful sub-millisecond command matcher for deterministic desktop intents."""

    def __init__(self, platform_name: str | None = None) -> None:
        self.platform = platform_name or detect_platform()
        self._last_repeatable: Action | None = None

    def match(self, utterance: str, mode: str = "live") -> list[Action] | None:
        text = _PUNCT_RE.sub("", utterance.strip().lower())
        text = " ".join(text.split())
        if not text:
            return None

        # Emergency stop / cancel always runs regardless of guide-only mode
        if text in ("stop", "cancel", "abort", "halt", "freeze", "never mind", "nevermind"):
            return [Action(kind=ActionType.STOP, raw=utterance, source="reflex")]

        # Overlay clearing always runs
        if text in (
            "clear",
            "clear screen",
            "clear marks",
            "clear annotations",
            "clear drawings",
            "clear notes",
            "hide overlay",
            "remove annotations",
        ):
            return [
                Action(kind=ActionType.CLEAR_ANNOTATIONS, raw=utterance, source="reflex"),
                Action(kind=ActionType.DONE, text="Cleared screen annotations", source="reflex"),
            ]

        # In guide-only mode, do not trigger mutating HID shortcuts
        if mode == "guide-only":
            return None

        # Stateful repetition ("again", "more", "a little more")
        if text in ("again", "more", "do that again", "one more time") and self._last_repeatable:
            rep = Action(**{**self._last_repeatable.__dict__})
            rep.source = "reflex"
            return [rep, Action(kind=ActionType.DONE, text="Repeated previous action", source="reflex")]

        if text in ("a little more", "slightly more") and self._last_repeatable:
            if self._last_repeatable.kind == ActionType.SCROLL:
                half_dy = int(self._last_repeatable.dy / 2) or (-2 if self._last_repeatable.dy < 0 else 2)
                act = Action(kind=ActionType.SCROLL, dx=0, dy=half_dy, raw=utterance, source="reflex")
                return [act, Action(kind=ActionType.DONE, text="Scrolled a little more", source="reflex")]

        # Scroll reflexes
        scroll_map: dict[str, tuple[int, int]] = {
            "scroll down": (0, -6),
            "scroll down more": (0, -12),
            "page down": (0, -14),
            "scroll up": (0, 6),
            "scroll up more": (0, 12),
            "page up": (0, 14),
            "scroll left": (-6, 0),
            "scroll right": (6, 0),
        }
        if text in scroll_map:
            dx, dy = scroll_map[text]
            act = Action(kind=ActionType.SCROLL, dx=dx, dy=dy, raw=utterance, source="reflex")
            self._last_repeatable = act
            return [act, Action(kind=ActionType.DONE, text=f"Executed {text}", source="reflex")]

        # Deterministic OS/Browser keyboard shortcuts
        mod = primary_modifier(self.platform)
        prev_tab = "command+shift+[" if self.platform == "macos" else "ctrl+shift+tab"
        next_tab = "command+shift+]" if self.platform == "macos" else "ctrl+tab"
        go_back = "command+[" if self.platform == "macos" else "alt+left"
        go_forward = "command+]" if self.platform == "macos" else "alt+right"

        shortcut_map: dict[str, str] = {
            "next tab": next_tab,
            "previous tab": prev_tab,
            "prev tab": prev_tab,
            "new tab": f"{mod}+t",
            "close tab": f"{mod}+w",
            "reopen tab": f"{mod}+shift+t",
            "refresh": f"{mod}+r",
            "reload page": f"{mod}+r",
            "go back": go_back,
            "go forward": go_forward,
            "undo": f"{mod}+z",
            "redo": f"{mod}+shift+z",
            "copy": f"{mod}+c",
            "paste": f"{mod}+v",
            "cut": f"{mod}+x",
            "select all": f"{mod}+a",
            "save": f"{mod}+s",
            "zoom in": f"{mod}+=",
            "zoom out": f"{mod}+-",
            "reset zoom": f"{mod}+0",
            "press enter": "return",
            "hit enter": "return",
            "press return": "return",
            "press escape": "escape",
        }
        if text in shortcut_map:
            act = Action(kind=ActionType.KEY, text=shortcut_map[text], raw=utterance, source="reflex")
            self._last_repeatable = act
            return [act, Action(kind=ActionType.DONE, text=f"Triggered {shortcut_map[text]}", source="reflex")]

        # Explicit "press <combo>" (e.g. "press cmd+k" or "press ctrl+shift+p")
        m_press = re.match(r"^press\s+([a-z0-9\+\-]+)$", text)
        if m_press:
            combo = normalize_key_combo(m_press.group(1), self.platform)
            act = Action(kind=ActionType.KEY, text=combo, raw=utterance, source="reflex")
            self._last_repeatable = act
            return [act, Action(kind=ActionType.DONE, text=f"Pressed {combo}", source="reflex")]

        # Literal typing ("type hello world")
        m_type = re.match(r"^type\s+(.+)$", utterance.strip(), flags=re.IGNORECASE)
        if m_type:
            literal = m_type.group(1).strip().strip('"').strip("'")
            if literal and len(literal) <= 120:
                act = Action(kind=ActionType.TYPE, text=literal, raw=utterance, source="reflex")
                return [act, Action(kind=ActionType.DONE, text=f'Typed "{literal}"', source="reflex")]

        # Direct app open ("open calculator", "launch safari")
        m_open = re.match(r"^(?:open|launch)\s+([a-z0-9\.\-\s]{2,30})$", text)
        if m_open:
            target = m_open.group(1).strip()
            # Only intercept simple single-target app opens, not multi-step instructions ("open mail and send...")
            if " and " not in target and " then " not in target and " to " not in target:
                act = Action(kind=ActionType.OPEN_APP, text=target, raw=utterance, source="reflex")
                return [act, Action(kind=ActionType.DONE, text=f"Opened {target}", source="reflex")]

        return None
