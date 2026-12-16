"""Cross-platform change-gated screen capture, dHash delta filtering, and privacy redaction.

Supports:
1. Live hardware displays via `mss` (macOS, Windows, Linux X11) and native OS fallbacks
   (`screencapture` on macOS, `grim` on Linux Wayland).
2. `VirtualDesktopCanvas` for headless Linux servers, automated tests, and interactive demos—
   rendering a realistic multi-window desktop (Mail, Spreadsheet, Browser, Password Vault)
   that visibly reacts to clicks, typing, scrolling, and privacy redaction.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import io
import os
import shutil
import subprocess
import tempfile
import time

from PIL import Image, ImageDraw

from sky.config import SkyConfig, detect_platform


@dataclass
class WindowRect:
    title: str
    app: str
    x: int
    y: int
    width: int
    height: int


@dataclass
class CapturedFrame:
    image: Image.Image
    jpeg_b64: str
    logical_width: int
    logical_height: int
    dhash: int
    hamming_distance: int
    changed: bool
    capture_ms: float
    active_window: str
    redacted_windows: list[str] = field(default_factory=list)
    backend: str = "mss"

    def norm_to_logical(self, nx: int, ny: int) -> tuple[int, int]:
        """Convert normalized 0..1000 model coordinates to OS logical pixel coordinates."""
        lx = int(round((max(0, min(1000, nx)) / 1000.0) * max(1, self.logical_width - 1)))
        ly = int(round((max(0, min(1000, ny)) / 1000.0) * max(1, self.logical_height - 1)))
        return lx, ly


def compute_dhash(img: Image.Image) -> int:
    """Compute a 64-bit perceptual difference hash (dHash) in <1ms."""
    small = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    pixels = list(small.get_flattened_data() if hasattr(small, "get_flattened_data") else small.getdata())
    bits = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
    return bits


def hamming_distance(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


class VirtualDesktopCanvas:
    """Interactive synthetic desktop for headless servers, tests, and live HUD previews."""

    def __init__(self, width: int = 1280, height: int = 800) -> None:
        self.width = width
        self.height = height
        self.cursor_x = 640
        self.cursor_y = 400
        self.active_window = "Workspace Studio — Q4 Revenue Sheet"
        self.search_query = ""
        self.email_body = "Hi team, attached is the Q4 summary."
        self.email_sent = False
        self.header_bold = False
        self.scroll_offset = 0
        self.show_password_vault = False
        self.last_click_ripple: tuple[int, int] | None = None

    def get_windows(self) -> list[WindowRect]:
        wins = [
            WindowRect("Browser — Product Docs", "Browser", 40, 56, 560, 330),
            WindowRect("Q4 Revenue Sheet", "Sheets", 630, 56, 610, 330),
            WindowRect("Mail — Compose Message", "Mail", 40, 415, 760, 340),
        ]
        if self.show_password_vault:
            wins.append(WindowRect("1Password — Production Vault", "1Password", 830, 415, 410, 340))
        return wins

    def apply_click(self, lx: int, ly: int) -> str:
        self.cursor_x, self.cursor_y = lx, ly
        self.last_click_ripple = (lx, ly)
        # Hit-test simulated desktop controls
        if 80 <= lx <= 500 and 112 <= ly <= 148:
            self.active_window = "Browser — Search Input"
            return "Focused Browser Search Input"
        if 655 <= lx <= 825 and 108 <= ly <= 140:
            self.header_bold = not self.header_bold
            self.active_window = "Q4 Revenue Sheet"
            return "Toggled Bold Header in Q4 Revenue Sheet"
        if 660 <= lx <= 775 and 695 <= ly <= 735:
            self.email_sent = True
            self.active_window = "Mail — Sent"
            return "Clicked Send Email Button"
        if 80 <= lx <= 620 and 490 <= ly <= 670:
            self.active_window = "Mail — Compose Body"
            return "Focused Mail Compose Body"
        return f"Clicked ({lx}, {ly})"

    def apply_type(self, text: str) -> None:
        if "Browser" in self.active_window:
            self.search_query += text
        else:
            self.email_body += " " + text

    def apply_scroll(self, dy: int) -> None:
        self.scroll_offset = max(-200, min(200, self.scroll_offset - dy * 12))

    def render(self) -> Image.Image:
        img = Image.new("RGB", (self.width, self.height), "#11161d")
        d = ImageDraw.Draw(img)

        # Top desktop menu bar
        d.rectangle([0, 0, self.width, 34], fill="#1a222d")
        d.text((18, 10), f"Sky Desktop  |  Active: {self.active_window}", fill="#e2e8f0")
        d.text((self.width - 175, 10), "1280x800  |  Ready", fill="#94a3b8")

        # Window 1: Browser
        d.rounded_rectangle([40, 56, 600, 386], radius=10, fill="#18202a", outline="#2d3a4b", width=2)
        d.rectangle([40, 56, 600, 92], fill="#202b38")
        d.text((58, 68), "Browser — Product Docs", fill="#f1f5f9")
        # Search box (norm ~218, 162)
        d.rounded_rectangle([80, 112, 500, 148], radius=6, fill="#0f141b", outline="#3b82f6", width=1)
        q_text = self.search_query or "Search documentation or type URL..."
        d.text((94, 124), q_text, fill="#f8fafc" if self.search_query else "#64748b")
        for idx in range(4):
            y_line = 176 + idx * 44 - (self.scroll_offset // 4)
            if 160 <= y_line <= 360:
                d.rounded_rectangle([80, y_line, 560, y_line + 32], radius=5, fill="#202a37")
                d.text((94, y_line + 9), f"Section {idx + 1}: Multimodal Streaming Pipeline Latency", fill="#cbd5e1")

        # Window 2: Q4 Revenue Sheet
        d.rounded_rectangle([630, 56, 1240, 386], radius=10, fill="#18202a", outline="#2d3a4b", width=2)
        d.rectangle([630, 56, 1240, 92], fill="#202b38")
        d.text((648, 68), "Sheets — Q4 Revenue Sheet", fill="#f1f5f9")
        # Format Header button (norm ~578, 155)
        btn_fill = "#059669" if self.header_bold else "#2a3849"
        d.rounded_rectangle([655, 108, 825, 140], radius=6, fill=btn_fill, outline="#34d399", width=1)
        d.text((670, 118), "Bold Header Row" + (" [ON]" if self.header_bold else ""), fill="#ffffff")
        # Pivot Table button (norm ~720, 155)
        d.rounded_rectangle([845, 108, 1005, 140], radius=6, fill="#2a3849", outline="#475569", width=1)
        d.text((865, 118), "Insert Pivot Table", fill="#e2e8f0")

        headers = ["Region", "Oct", "Nov", "Dec"]
        rows = [
            ["North America", "$142K", "$168K", "$194K"],
            ["Europe", "$98K", "$112K", "$129K"],
            ["APAC", "$76K", "$89K", "$115K"],
        ]
        hdr_bg = "#1e3a2f" if self.header_bold else "#222e3c"
        for c_idx, col_name in enumerate(headers):
            cx = 655 + c_idx * 140
            d.rectangle([cx, 160, cx + 132, 194], fill=hdr_bg, outline="#334155")
            label = col_name.upper() if self.header_bold else col_name
            d.text((cx + 12, 171), label, fill="#f8fafc")
        for r_idx, row in enumerate(rows):
            ry = 198 + r_idx * 42
            for c_idx, cell in enumerate(row):
                cx = 655 + c_idx * 140
                d.rectangle([cx, ry, cx + 132, ry + 38], fill="#141b24", outline="#283546")
                d.text((cx + 12, ry + 12), cell, fill="#cbd5e1")

        # Window 3: Mail Compose
        d.rounded_rectangle([40, 415, 800, 755], radius=10, fill="#18202a", outline="#2d3a4b", width=2)
        d.rectangle([40, 415, 800, 451], fill="#202b38")
        d.text((58, 427), "Mail — Compose Message", fill="#f1f5f9")
        d.text((64, 464), "To: ops-team@company.example   |   Subject: Q4 Summary", fill="#94a3b8")
        d.rounded_rectangle([64, 490, 776, 675], radius=6, fill="#0f141b", outline="#293548")
        status_txt = "[EMAIL SENT]" if self.email_sent else self.email_body[:95]
        d.text((80, 510), status_txt, fill="#34d399" if self.email_sent else "#e2e8f0")
        # Send button (norm ~560, 893) & Delete Draft button (norm ~435, 893)
        d.rounded_rectangle([495, 695, 635, 735], radius=6, fill="#3f1d24", outline="#ef4444")
        d.text((520, 709), "Delete Draft", fill="#fca5a5")
        d.rounded_rectangle([660, 695, 775, 735], radius=6, fill="#0284c7", outline="#38bdf8")
        d.text((692, 709), "Send", fill="#ffffff")

        # Optional Window 4: Sensitive Password Manager (for testing automatic privacy redaction)
        if self.show_password_vault:
            d.rounded_rectangle([830, 415, 1240, 755], radius=10, fill="#231c2e", outline="#f43f5e", width=2)
            d.text((850, 435), "1Password — Production Vault", fill="#fda4af")
            d.text((850, 485), "PROD_DB_PASSWORD = super-secret-do-not-leak", fill="#fef08a")

        # Render click ripple & Sky cursor
        if self.last_click_ripple:
            rx, ry = self.last_click_ripple
            d.ellipse([rx - 16, ry - 16, rx + 16, ry + 16], outline="#10b981", width=2)
        cx, cy = self.cursor_x, self.cursor_y
        d.polygon([(cx, cy), (cx, cy + 18), (cx + 5, cy + 14), (cx + 12, cy + 14)], fill="#10b981", outline="#ffffff")
        return img


def has_hardware_display() -> bool:
    plat = detect_platform()
    if plat in ("macos", "windows"):
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


class ScreenCapturer:
    """Change-gated cross-platform screen capturer with sensitive-window redaction."""

    def __init__(
        self,
        config: SkyConfig,
        virtual_canvas: VirtualDesktopCanvas | None = None,
        force_virtual: bool = False,
    ) -> None:
        self.config = config
        self.platform = detect_platform()
        self.force_virtual = force_virtual or not has_hardware_display()
        self.virtual_canvas = virtual_canvas or VirtualDesktopCanvas()
        self._last_dhash: int | None = None

    def list_visible_windows(self) -> tuple[str, list[WindowRect]]:
        """Best-effort active window title & open window bounding boxes across OSes."""
        if self.force_virtual:
            return self.virtual_canvas.active_window, self.virtual_canvas.get_windows()

        if self.platform == "macos":
            try:
                out = subprocess.check_output(
                    [
                        "osascript",
                        "-e",
                        'tell application "System Events" to get name of first application process whose frontmost is true',
                    ],
                    timeout=0.8,
                    stderr=subprocess.DEVNULL,
                )
                return out.decode("utf-8", errors="ignore").strip() or "macOS Desktop", []
            except Exception:  # noqa: BLE001
                return "macOS Desktop", []

        if self.platform == "windows":
            try:
                import ctypes

                user32 = ctypes.windll.user32
                hwnd = user32.GetForegroundWindow()
                length = user32.GetWindowTextLengthW(hwnd)
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                return buf.value or "Windows Desktop", []
            except Exception:  # noqa: BLE001
                return "Windows Desktop", []

        # Linux X11 / Wayland best-effort
        if shutil.which("xdotool"):
            try:
                out = subprocess.check_output(
                    ["xdotool", "getactivewindow", "getwindowname"],
                    timeout=0.6,
                    stderr=subprocess.DEVNULL,
                )
                return out.decode("utf-8", errors="ignore").strip() or "Linux Desktop", []
            except Exception:  # noqa: BLE001
                pass
        return "Linux Desktop", []

    def _grab_raw_image(self) -> tuple[Image.Image, int, int, str]:
        if self.force_virtual:
            img = self.virtual_canvas.render()
            return img, img.width, img.height, "virtual"

        # Primary fast cross-platform path: `mss`
        try:
            import mss

            with mss.mss() as sct:
                mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
                shot = sct.grab(mon)
                img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
                return img, int(mon["width"]), int(mon["height"]), "mss"
        except Exception:  # noqa: BLE001
            pass

        # Native OS CLI fallbacks (macOS `screencapture`, Linux Wayland `grim`)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            if self.platform == "macos" and shutil.which("screencapture"):
                subprocess.run(["screencapture", "-x", tmp_path], check=True, timeout=2.0)
                img = Image.open(tmp_path).convert("RGB")
                return img, img.width, img.height, "screencapture"
            if self.platform == "linux" and shutil.which("grim"):
                subprocess.run(["grim", tmp_path], check=True, timeout=2.0)
                img = Image.open(tmp_path).convert("RGB")
                return img, img.width, img.height, "grim"
        except Exception:  # noqa: BLE001
            pass
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

        # Safe fallback to virtual canvas if display server refused connection
        self.force_virtual = True
        img = self.virtual_canvas.render()
        return img, img.width, img.height, "virtual-fallback"

    def _apply_privacy_redaction(
        self,
        img: Image.Image,
        active_window: str,
        windows: list[WindowRect],
        logical_w: int,
        logical_h: int,
    ) -> list[str]:
        keywords = [k.lower() for k in self.config.excluded_window_keywords if k.strip()]
        if not keywords:
            return []

        redacted: list[str] = []
        draw = ImageDraw.Draw(img)
        scale_x = img.width / max(1, logical_w)
        scale_y = img.height / max(1, logical_h)

        # Redact matching bounding boxes when window geometry is available
        for w in windows:
            hay = f"{w.app} {w.title}".lower()
            if any(kw in hay for kw in keywords):
                x1 = int(w.x * scale_x)
                y1 = int(w.y * scale_y)
                x2 = int((w.x + w.width) * scale_x)
                y2 = int((w.y + w.height) * scale_y)
                draw.rectangle([x1, y1, x2, y2], fill="#090d14", outline="#ef4444", width=3)
                draw.text((x1 + 16, y1 + 20), f"[REDACTED BY SKY PRIVACY FILTER: {w.app}]", fill="#fca5a5")
                redacted.append(w.title)

        # Full-frame redaction if the frontmost active window is a sensitive app and no rect was isolated
        if not redacted and any(kw in active_window.lower() for kw in keywords):
            draw.rectangle([0, 0, img.width, img.height], fill="#090d14")
            draw.text(
                (32, 32),
                f"[FULL SCREEN REDACTED — SENSITIVE ACTIVE WINDOW: {active_window}]",
                fill="#fca5a5",
            )
            redacted.append(active_window)

        return redacted

    def capture(self, force: bool = False) -> CapturedFrame:
        t0 = time.perf_counter()
        active_win, windows = self.list_visible_windows()
        img, logical_w, logical_h, backend = self._grab_raw_image()
        redacted = self._apply_privacy_redaction(img, active_win, windows, logical_w, logical_h)

        # Downscale cleanly while preserving aspect ratio for fast VLM prefill
        if img.width > self.config.max_frame_width:
            ratio = self.config.max_frame_width / float(img.width)
            new_h = max(1, int(round(img.height * ratio)))
            img = img.resize((self.config.max_frame_width, new_h), Image.Resampling.BILINEAR)

        dh = compute_dhash(img)
        dist = 64 if self._last_dhash is None else hamming_distance(self._last_dhash, dh)
        changed = force or (self._last_dhash is None) or (dist >= self.config.dhash_threshold)
        if changed:
            self._last_dhash = dh

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=self.config.jpeg_quality, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return CapturedFrame(
            image=img,
            jpeg_b64=b64,
            logical_width=logical_w,
            logical_height=logical_h,
            dhash=dh,
            hamming_distance=dist,
            changed=changed,
            capture_ms=elapsed_ms,
            active_window=active_win,
            redacted_windows=redacted,
            backend=backend,
        )
