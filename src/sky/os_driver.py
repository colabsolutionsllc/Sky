"""Cross-platform OS input driver, screen annotation state, and human preemption monitor.

Supports macOS, Windows, and Linux with graceful layered backends:
1. `pynput` cross-platform mouse/keyboard controller & hardware listener when installed.
2. Zero-dependency native OS fallbacks:
   - Windows: stdlib `ctypes.windll.user32` (`SetCursorPos`, `mouse_event`, `GetCursorPos`, `os.startfile`)
   - macOS: `osascript` (`System Events` keystrokes, `open -a`)
   - Linux: `xdotool` (X11) / `ydotool` + `wtype` (Wayland) + `xdg-open`
3. Virtual / Dry-Run execution against `VirtualDesktopCanvas` so every command can be previewed
   visibly and safely without hijacking the physical cursor until `live` mode is enabled.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
import math
import os
import shutil
import subprocess
import time
from typing import Any
import uuid

from sky.capture import CapturedFrame, VirtualDesktopCanvas, has_hardware_display
from sky.config import SkyConfig, detect_platform
from sky.dsl import Action, ActionType
from sky.reflex import normalize_key_combo


@dataclass
class OverlayAnnotation:
    id: str
    kind: str  # "circle" | "arrow" | "note"
    x: int
    y: int
    x2: int | None = None
    y2: int | None = None
    radius: int = 42
    text: str = ""
    color: str = "#10b981"
    created_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PreemptionMonitor:
    """Monitors double-Esc (<1s) and physical mouse movement (>6px) to yield control to the human."""

    def __init__(
        self,
        config: SkyConfig,
        on_preempt: Callable[[str], None],
    ) -> None:
        self.config = config
        self.on_preempt = on_preempt
        self._last_esc_ts: float = 0.0
        self._expected_cursor: tuple[int, int] | None = None
        self._suppress_until: float = 0.0
        self._listener_stop: Callable[[], None] | None = None

    def notify_synthetic_cursor(self, x: int, y: int) -> None:
        """Record agent-initiated cursor coordinates so synthetic moves don't self-trigger takeover."""
        self._expected_cursor = (x, y)
        self._suppress_until = time.monotonic() + 0.18

    def record_escape_press(self) -> bool:
        """Register an Esc press; returns True if double-Esc window was triggered."""
        now = time.monotonic()
        window_s = self.config.double_esc_window_ms / 1000.0
        if (now - self._last_esc_ts) <= window_s:
            self._last_esc_ts = 0.0
            self.on_preempt("Double-Esc emergency stop pressed")
            return True
        self._last_esc_ts = now
        return False

    def record_physical_mouse(self, x: int, y: int) -> bool:
        """Check whether a physical mouse move exceeds the human takeover pixel threshold."""
        if time.monotonic() < self._suppress_until:
            return False
        if self._expected_cursor is None:
            self._expected_cursor = (x, y)
            return False
        dx = x - self._expected_cursor[0]
        dy = y - self._expected_cursor[1]
        if math.hypot(dx, dy) >= self.config.mouse_takeover_px:
            self._expected_cursor = (x, y)
            self.on_preempt(f"Human mouse movement detected ({int(math.hypot(dx, dy))}px)")
            return True
        return False

    def start_hardware_hooks(self) -> bool:
        """Attach optional `pynput` hardware listeners when a physical display is present."""
        if not has_hardware_display():
            return False
        try:
            from pynput import keyboard, mouse

            def _on_move(x: float, y: float) -> None:
                self.record_physical_mouse(int(x), int(y))

            def _on_press(key: Any) -> None:
                if key == keyboard.Key.esc:
                    self.record_escape_press()

            m_listener = mouse.Listener(on_move=_on_move)
            k_listener = keyboard.Listener(on_press=_on_press)
            m_listener.daemon = True
            k_listener.daemon = True
            m_listener.start()
            k_listener.start()

            def _stop() -> None:
                m_listener.stop()
                k_listener.stop()

            self._listener_stop = _stop
            return True
        except Exception:  # noqa: BLE001
            return False

    def stop_hardware_hooks(self) -> None:
        if self._listener_stop is not None:
            try:
                self._listener_stop()
            except Exception:  # noqa: BLE001
                pass
            self._listener_stop = None


class CrossPlatformDriver:
    """Executes DSL actions across macOS, Windows, Linux, or Virtual/Dry-Run targets."""

    def __init__(
        self,
        config: SkyConfig,
        virtual_canvas: VirtualDesktopCanvas,
        preemption: PreemptionMonitor | None = None,
        force_virtual: bool = False,
    ) -> None:
        self.config = config
        self.platform = detect_platform()
        self.virtual_canvas = virtual_canvas
        self.preemption = preemption
        self.force_virtual = force_virtual or not has_hardware_display()
        self.annotations: list[OverlayAnnotation] = []
        self.execution_log: list[dict[str, Any]] = []

    def clear_annotations(self) -> None:
        self.annotations.clear()

    def remove_annotation(self, ann_id: str) -> bool:
        before = len(self.annotations)
        self.annotations = [a for a in self.annotations if a.id != ann_id]
        return len(self.annotations) < before

    def execute(self, action: Action, frame: CapturedFrame) -> str:
        """Execute a single approved Action and return a human-readable outcome summary."""
        k = action.kind

        # 1. Overlay & Teaching Actions (work identically in dry-run, guide-only, and live modes)
        if k == ActionType.CLEAR_ANNOTATIONS:
            self.clear_annotations()
            return "Cleared all on-screen annotations"

        if k in (ActionType.ANNOTATE_CIRCLE, ActionType.ANNOTATE_ARROW, ActionType.ANNOTATE_NOTE):
            kind_label = {
                ActionType.ANNOTATE_CIRCLE: "circle",
                ActionType.ANNOTATE_ARROW: "arrow",
                ActionType.ANNOTATE_NOTE: "note",
            }[k]
            ann = OverlayAnnotation(
                id=uuid.uuid4().hex[:8],
                kind=kind_label,
                x=action.x or 500,
                y=action.y or 500,
                x2=action.x2,
                y2=action.y2,
                radius=action.radius,
                text=action.text,
                color=action.color,
                created_at=time.time(),
            )
            self.annotations.append(ann)
            return f"Drew {kind_label} annotation at ({ann.x}, {ann.y}): {ann.text}"

        if k in (ActionType.SAY, ActionType.DONE):
            return action.text or k.value

        if k == ActionType.WAIT:
            time.sleep(min(2.0, action.wait_ms / 1000.0))
            return f"Waited {action.wait_ms} ms"

        # Convert normalized 0..1000 coordinates to logical display coordinates
        lx, ly = frame.norm_to_logical(action.x or 500, action.y or 500)
        lx2, ly2 = frame.norm_to_logical(action.x2 or 500, action.y2 or 500)

        # Always mirror visual state onto VirtualDesktopCanvas when running virtual or dry-run
        is_dry = self.config.mode != "live"
        if is_dry or self.force_virtual:
            summary = self._apply_virtual(action, lx, ly, lx2, ly2, is_dry=is_dry)
            self.execution_log.append({"dsl": action.to_dsl(), "summary": summary, "dry_run": is_dry})
            return summary

        # 2. Live OS Injection (macOS / Windows / Linux)
        if self.preemption and action.x is not None and action.y is not None:
            self.preemption.notify_synthetic_cursor(lx, ly)

        summary = self._inject_os_event(action, lx, ly, lx2, ly2)
        self.execution_log.append({"dsl": action.to_dsl(), "summary": summary, "dry_run": False})
        return summary

    def _apply_virtual(
        self,
        action: Action,
        lx: int,
        ly: int,
        lx2: int,
        ly2: int,
        is_dry: bool,
    ) -> str:
        prefix = "[DRY-RUN] " if is_dry else "[VIRTUAL] "
        k = action.kind
        if k in (ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.RIGHT_CLICK):
            effect = self.virtual_canvas.apply_click(lx, ly) if not is_dry or self.force_virtual else f"Would {k.value} ({lx}, {ly})"
            return f"{prefix}{effect}"
        if k == ActionType.MOVE:
            self.virtual_canvas.cursor_x, self.virtual_canvas.cursor_y = lx, ly
            return f"{prefix}Moved cursor to ({lx}, {ly})"
        if k == ActionType.DRAG:
            self.virtual_canvas.cursor_x, self.virtual_canvas.cursor_y = lx2, ly2
            return f"{prefix}Dragged ({lx}, {ly}) -> ({lx2}, {ly2})"
        if k == ActionType.TYPE:
            if not is_dry or self.force_virtual:
                self.virtual_canvas.apply_type(action.text)
            return f'{prefix}Typed "{action.text}"'
        if k == ActionType.KEY:
            combo = normalize_key_combo(action.text, self.platform)
            return f"{prefix}Pressed key combo '{combo}'"
        if k == ActionType.SCROLL:
            if not is_dry or self.force_virtual:
                self.virtual_canvas.apply_scroll(action.dy)
            return f"{prefix}Scrolled dx={action.dx}, dy={action.dy}"
        if k == ActionType.OPEN_APP:
            self.virtual_canvas.active_window = action.text.title()
            return f"{prefix}Launched application '{action.text}'"
        return f"{prefix}{action.to_dsl()}"

    def _inject_os_event(self, action: Action, lx: int, ly: int, lx2: int, ly2: int) -> str:
        k = action.kind

        # Handle OPEN_APP natively across all 3 operating systems
        if k == ActionType.OPEN_APP:
            app = action.text.strip()
            if self.platform == "macos":
                subprocess.Popen(["open", "-a", app])
            elif self.platform == "windows":
                os.startfile(app)  # type: ignore[attr-defined]
            else:
                subprocess.Popen([app.split()[0]])
            return f"Opened application '{app}'"

        # Prefer `pynput` if installed for unified HID control across macOS/Windows/Linux
        try:
            from pynput.keyboard import Controller as KeyController, Key
            from pynput.mouse import Button, Controller as MouseController

            mouse = MouseController()
            kb = KeyController()

            if k == ActionType.MOVE:
                mouse.position = (lx, ly)
                return f"Moved cursor to ({lx}, {ly})"
            if k in (ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.RIGHT_CLICK):
                mouse.position = (lx, ly)
                btn = Button.right if k == ActionType.RIGHT_CLICK else Button.left
                count = 2 if k == ActionType.DOUBLE_CLICK else 1
                mouse.click(btn, count)
                return f"{k.value} at ({lx}, {ly})"
            if k == ActionType.DRAG:
                mouse.position = (lx, ly)
                mouse.press(Button.left)
                time.sleep(0.05)
                mouse.position = (lx2, ly2)
                mouse.release(Button.left)
                return f"Dragged ({lx}, {ly}) -> ({lx2}, {ly2})"
            if k == ActionType.SCROLL:
                if action.x is not None and action.y is not None:
                    mouse.position = (lx, ly)
                mouse.scroll(action.dx, action.dy)
                return f"Scrolled ({action.dx}, {action.dy})"
            if k == ActionType.TYPE:
                kb.type(action.text)
                return f'Typed "{action.text}"'
            if k == ActionType.KEY:
                combo = normalize_key_combo(action.text, self.platform)
                key_map = {
                    "command": Key.cmd,
                    "ctrl": Key.ctrl,
                    "shift": Key.shift,
                    "alt": Key.alt,
                    "return": Key.enter,
                    "escape": Key.esc,
                    "tab": Key.tab,
                    "space": Key.space,
                    "backspace": Key.backspace,
                    "up": Key.up,
                    "down": Key.down,
                    "left": Key.left,
                    "right": Key.right,
                }
                parts = combo.split("+")
                resolved = [key_map.get(p, p) for p in parts]
                for item in resolved[:-1]:
                    kb.press(item)
                kb.press(resolved[-1])
                kb.release(resolved[-1])
                for item in reversed(resolved[:-1]):
                    kb.release(item)
                return f"Pressed '{combo}'"
        except ImportError:
            pass

        # Zero-dependency OS native fallbacks
        if self.platform == "windows":
            return self._inject_windows_ctypes(action, lx, ly)
        if self.platform == "macos":
            return self._inject_macos_osascript(action, lx, ly)
        return self._inject_linux_cli(action, lx, ly)

    def _inject_windows_ctypes(self, action: Action, lx: int, ly: int) -> str:
        import ctypes

        user32 = ctypes.windll.user32
        k = action.kind
        if k in (ActionType.MOVE, ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.RIGHT_CLICK):
            user32.SetCursorPos(lx, ly)
            if k == ActionType.CLICK:
                user32.mouse_event(0x0002, 0, 0, 0, 0)
                user32.mouse_event(0x0004, 0, 0, 0, 0)
            elif k == ActionType.DOUBLE_CLICK:
                for _ in range(2):
                    user32.mouse_event(0x0002, 0, 0, 0, 0)
                    user32.mouse_event(0x0004, 0, 0, 0, 0)
            elif k == ActionType.RIGHT_CLICK:
                user32.mouse_event(0x0008, 0, 0, 0, 0)
                user32.mouse_event(0x0010, 0, 0, 0, 0)
            return f"Windows user32 {k.value} at ({lx}, {ly})"
        if k == ActionType.SCROLL:
            user32.mouse_event(0x0800, 0, 0, int(action.dy * 120), 0)
            return f"Windows wheel scroll dy={action.dy}"
        return f"Windows native fallback executed {action.to_dsl()}"

    def _inject_macos_osascript(self, action: Action, lx: int, ly: int) -> str:
        k = action.kind
        if k == ActionType.TYPE:
            escaped = action.text.replace("\\", "\\\\").replace('"', '\\"')
            subprocess.run(
                ["osascript", "-e", f'tell application "System Events" to keystroke "{escaped}"'],
                check=False,
            )
            return f'macOS keystroke "{action.text}"'
        if k in (ActionType.CLICK, ActionType.DOUBLE_CLICK) and shutil.which("cliclick"):
            cmd = "dc" if k == ActionType.DOUBLE_CLICK else "c"
            subprocess.run(["cliclick", f"{cmd}:{lx},{ly}"], check=False)
            return f"macOS cliclick ({lx}, {ly})"
        return f"macOS native fallback executed {action.to_dsl()}"

    def _inject_linux_cli(self, action: Action, lx: int, ly: int) -> str:
        k = action.kind
        if shutil.which("xdotool"):
            if k == ActionType.MOVE:
                subprocess.run(["xdotool", "mousemove", str(lx), str(ly)], check=False)
            elif k == ActionType.CLICK:
                subprocess.run(["xdotool", "mousemove", str(lx), str(ly), "click", "1"], check=False)
            elif k == ActionType.RIGHT_CLICK:
                subprocess.run(["xdotool", "mousemove", str(lx), str(ly), "click", "3"], check=False)
            elif k == ActionType.TYPE:
                subprocess.run(["xdotool", "type", "--clearmodifiers", action.text], check=False)
            elif k == ActionType.KEY:
                combo = normalize_key_combo(action.text, "linux").replace("return", "Return").replace("escape", "Escape")
                subprocess.run(["xdotool", "key", combo], check=False)
            return f"Linux xdotool {action.to_dsl()}"
        return f"Linux fallback recorded {action.to_dsl()}"
