"""Line-streamed Action DSL for Operate & On-Screen Annotation commands.

Every action occupies a single line so the planner can stream SSE tokens and
Sky can execute Action #1 while the VLM is still generating Action #2.
Coordinates use a normalized 0..1000 grid across width and height to eliminate
Retina / HiDPI scaling bugs across macOS, Windows, and Linux.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import shlex
from typing import Any


class ActionType(str, Enum):
    CLICK = "CLICK"
    DOUBLE_CLICK = "DOUBLE_CLICK"
    RIGHT_CLICK = "RIGHT_CLICK"
    MOVE = "MOVE"
    DRAG = "DRAG"
    TYPE = "TYPE"
    KEY = "KEY"
    SCROLL = "SCROLL"
    OPEN_APP = "OPEN_APP"
    WAIT = "WAIT"
    # Skydive-style transparent overlay teaching & visual guidance
    ANNOTATE_CIRCLE = "ANNOTATE_CIRCLE"
    ANNOTATE_ARROW = "ANNOTATE_ARROW"
    ANNOTATE_NOTE = "ANNOTATE_NOTE"
    CLEAR_ANNOTATIONS = "CLEAR_ANNOTATIONS"
    # Dialogue & lifecycle
    SAY = "SAY"
    DONE = "DONE"
    STOP = "STOP"


OVERLAY_ACTIONS: frozenset[ActionType] = frozenset(
    {
        ActionType.ANNOTATE_CIRCLE,
        ActionType.ANNOTATE_ARROW,
        ActionType.ANNOTATE_NOTE,
        ActionType.CLEAR_ANNOTATIONS,
        ActionType.SAY,
        ActionType.DONE,
    }
)


@dataclass
class Action:
    kind: ActionType
    x: int | None = None
    y: int | None = None
    x2: int | None = None
    y2: int | None = None
    dx: int = 0
    dy: int = 0
    radius: int = 42
    text: str = ""
    color: str = "#10b981"
    wait_ms: int = 0
    raw: str = ""
    source: str = "planner"  # "reflex" | "planner"
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_overlay_only(self) -> bool:
        return self.kind in OVERLAY_ACTIONS

    def to_dsl(self) -> str:
        k = self.kind
        if k in (ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.RIGHT_CLICK):
            suffix = f' "{self.text}"' if self.text else ""
            return f"{k.value} {self.x} {self.y}{suffix}"
        if k == ActionType.MOVE:
            return f"MOVE {self.x} {self.y}"
        if k == ActionType.DRAG:
            return f"DRAG {self.x} {self.y} {self.x2} {self.y2}"
        if k == ActionType.TYPE:
            return f'TYPE "{self.text}"'
        if k == ActionType.KEY:
            return f'KEY "{self.text}"'
        if k == ActionType.SCROLL:
            coords = f" {self.x} {self.y}" if self.x is not None and self.y is not None else ""
            return f"SCROLL {self.dx} {self.dy}{coords}"
        if k == ActionType.OPEN_APP:
            return f'OPEN_APP "{self.text}"'
        if k == ActionType.WAIT:
            return f"WAIT {self.wait_ms}"
        if k == ActionType.ANNOTATE_CIRCLE:
            return f'ANNOTATE_CIRCLE {self.x} {self.y} {self.radius} "{self.text}" "{self.color}"'
        if k == ActionType.ANNOTATE_ARROW:
            return f'ANNOTATE_ARROW {self.x} {self.y} {self.x2} {self.y2} "{self.text}" "{self.color}"'
        if k == ActionType.ANNOTATE_NOTE:
            return f'ANNOTATE_NOTE {self.x} {self.y} "{self.text}" "{self.color}"'
        if k == ActionType.CLEAR_ANNOTATIONS:
            return "CLEAR_ANNOTATIONS"
        if k in (ActionType.SAY, ActionType.DONE):
            return f'{k.value} "{self.text}"'
        if k == ActionType.STOP:
            return "STOP"
        return self.raw or k.value

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["kind"] = self.kind.value
        d["dsl"] = self.to_dsl()
        return d


def _clamp_norm(val: str | int) -> int:
    n = int(round(float(val)))
    return max(0, min(1000, n))


def parse_dsl_line(line: str, source: str = "planner") -> Action | None:
    """Parse a single DSL line into an Action, ignoring blank lines, comments, or code fences."""
    cleaned = line.strip()
    if not cleaned or cleaned.startswith("#") or cleaned.startswith("//") or cleaned.startswith("```"):
        return None
    # Strip optional leading bullet/numbering produced by chatty local VLMs (e.g., "1. CLICK 500 300")
    if cleaned[0].isdigit() and ". " in cleaned[:5]:
        cleaned = cleaned.split(". ", 1)[1].strip()
    elif cleaned.startswith("- "):
        cleaned = cleaned[2:].strip()

    try:
        tokens = shlex.split(cleaned)
    except ValueError:
        # Unclosed quote fallback
        tokens = cleaned.split()
    if not tokens:
        return None

    verb = tokens[0].upper()
    try:
        kind = ActionType(verb)
    except ValueError:
        return None

    try:
        if kind in (ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.RIGHT_CLICK):
            if len(tokens) < 3:
                return None
            label = tokens[3] if len(tokens) >= 4 else ""
            return Action(
                kind=kind,
                x=_clamp_norm(tokens[1]),
                y=_clamp_norm(tokens[2]),
                text=label,
                raw=cleaned,
                source=source,
            )
        if kind == ActionType.MOVE:
            if len(tokens) < 3:
                return None
            return Action(
                kind=kind,
                x=_clamp_norm(tokens[1]),
                y=_clamp_norm(tokens[2]),
                raw=cleaned,
                source=source,
            )
        if kind == ActionType.DRAG:
            if len(tokens) < 5:
                return None
            return Action(
                kind=kind,
                x=_clamp_norm(tokens[1]),
                y=_clamp_norm(tokens[2]),
                x2=_clamp_norm(tokens[3]),
                y2=_clamp_norm(tokens[4]),
                raw=cleaned,
                source=source,
            )
        if kind in (ActionType.TYPE, ActionType.KEY, ActionType.OPEN_APP, ActionType.SAY, ActionType.DONE):
            payload = " ".join(tokens[1:]) if len(tokens) > 1 else ""
            return Action(kind=kind, text=payload, raw=cleaned, source=source)
        if kind == ActionType.SCROLL:
            if len(tokens) < 3:
                return None
            dx = int(round(float(tokens[1])))
            dy = int(round(float(tokens[2])))
            x = _clamp_norm(tokens[3]) if len(tokens) >= 5 else None
            y = _clamp_norm(tokens[4]) if len(tokens) >= 5 else None
            return Action(kind=kind, dx=dx, dy=dy, x=x, y=y, raw=cleaned, source=source)
        if kind == ActionType.WAIT:
            ms = int(round(float(tokens[1]))) if len(tokens) >= 2 else 300
            return Action(kind=kind, wait_ms=max(0, min(10000, ms)), raw=cleaned, source=source)
        if kind == ActionType.ANNOTATE_CIRCLE:
            if len(tokens) < 4:
                return None
            radius = max(10, min(400, int(round(float(tokens[3])))))
            label = tokens[4] if len(tokens) >= 5 else ""
            color = tokens[5] if len(tokens) >= 6 else "#10b981"
            return Action(
                kind=kind,
                x=_clamp_norm(tokens[1]),
                y=_clamp_norm(tokens[2]),
                radius=radius,
                text=label,
                color=color,
                raw=cleaned,
                source=source,
            )
        if kind == ActionType.ANNOTATE_ARROW:
            if len(tokens) < 5:
                return None
            label = tokens[5] if len(tokens) >= 6 else ""
            color = tokens[6] if len(tokens) >= 7 else "#0ea5e9"
            return Action(
                kind=kind,
                x=_clamp_norm(tokens[1]),
                y=_clamp_norm(tokens[2]),
                x2=_clamp_norm(tokens[3]),
                y2=_clamp_norm(tokens[4]),
                text=label,
                color=color,
                raw=cleaned,
                source=source,
            )
        if kind == ActionType.ANNOTATE_NOTE:
            if len(tokens) < 4:
                return None
            color = tokens[4] if len(tokens) >= 5 else "#f59e0b"
            return Action(
                kind=kind,
                x=_clamp_norm(tokens[1]),
                y=_clamp_norm(tokens[2]),
                text=tokens[3],
                color=color,
                raw=cleaned,
                source=source,
            )
        if kind in (ActionType.CLEAR_ANNOTATIONS, ActionType.STOP):
            return Action(kind=kind, raw=cleaned, source=source)
    except (ValueError, IndexError):
        return None
    return None


class StreamingDSLParser:
    """Incremental parser that turns arbitrary SSE token chunks into immediate Actions."""

    def __init__(self, source: str = "planner") -> None:
        self._buffer = ""
        self._source = source

    def feed(self, chunk: str) -> list[Action]:
        self._buffer += chunk
        actions: list[Action] = []
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            act = parse_dsl_line(line, source=self._source)
            if act is not None:
                actions.append(act)
        return actions

    def flush(self) -> list[Action]:
        rem = self._buffer.strip()
        self._buffer = ""
        if not rem:
            return []
        act = parse_dsl_line(rem, source=self._source)
        return [act] if act is not None else []


DSL_SYSTEM_PROMPT = """You are Sky, a real-time desktop co-pilot operating on {platform}.
You see the user's screen (coordinates normalized 0..1000 horizontally and 0..1000 vertically, where 0,0 is top-left and 1000,1000 is bottom-right).
Active window context: {window_context}
Mode: {mode}
{custom_instructions}

Output ONLY one command per line using this exact DSL (no markdown prose, no explanations outside SAY/ANNOTATE_NOTE/DONE):
CLICK <x> <y> "<target_label>"
DOUBLE_CLICK <x> <y> "<target_label>"
RIGHT_CLICK <x> <y> "<target_label>"
MOVE <x> <y>
DRAG <x1> <y1> <x2> <y2>
TYPE "<text>"
KEY "<shortcut>"          # Use 'mod' for primary OS shortcut key (e.g. "mod+c", "mod+t", "return", "escape")
SCROLL <dx> <dy>          # Negative dy scrolls down, positive dy scrolls up (e.g. SCROLL 0 -5)
OPEN_APP "<app_name>"
WAIT <milliseconds>
ANNOTATE_CIRCLE <x> <y> <radius> "<label>" "<hex_color>"
ANNOTATE_ARROW <x1> <y1> <x2> <y2> "<label>" "<hex_color>"
ANNOTATE_NOTE <x> <y> "<message>" "<hex_color>"
CLEAR_ANNOTATIONS
SAY "<short_reply>"
DONE "<summary>"

Rules:
1. Start with the immediate first step right away so execution begins with minimal latency.
2. If the user asks WHERE something is, HOW to do something, or mode is 'guide-only', DO NOT CLICK—use ANNOTATE_CIRCLE, ANNOTATE_ARROW, and ANNOTATE_NOTE to point and teach on screen.
3. Always include a descriptive "<target_label>" on CLICK commands (e.g. CLICK 840 920 "Send Email Button") so the safety gate can inspect intent.
4. End every completed sequence with DONE "<summary>".
"""
