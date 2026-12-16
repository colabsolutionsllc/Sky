"""Async HTTP + WebSocket HUD & Overlay Control Server for Sky.

Exposes:
- `GET  /`                       -> Interactive Skydive-style Control Pill + Annotated Desktop Studio
- `GET  /api/state`              -> Current config, presets, desktop frame, annotations & telemetry
- `POST /api/config`             -> Live-switch OpenAI-compatible presets/URLs (OpenAI, Ollama, LM Studio, vLLM...)
- `POST /api/probe`              -> Test `GET {base_url}/models` connectivity and discover loaded models
- `POST /api/instruct`           -> Submit voice/text instruction (supports mid-task barge-in steering)
- `POST /api/audio`              -> Transcribe WAV via OpenAI-compatible `/v1/audio/transcriptions` & execute
- `POST /api/confirm`            -> Approve or cancel a high-risk action confirmation gate
- `POST /api/stop`               -> Emergency stop / double-Esc preemption
- `DELETE /api/annotations/{id}` -> Dismiss one or all on-screen overlay annotations
- `GET  /ws`                     -> Bidirectional WebSocket live stream
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from aiohttp import WSMsgType, web

from sky.config import PRESETS, SkyConfig
from sky.mock_openai import create_mock_openai_app
from sky.session import SkySession


STATIC_DIR = Path(__file__).parent / "hud_static"


class SkyHUDServer:
    """Hosts the real-time WebSocket HUD and optional local mock OpenAI server."""

    def __init__(self, session: SkySession, mock_url: str = "") -> None:
        self.session = session
        self.mock_url = mock_url
        self.ws_clients: set[web.WebSocketResponse] = set()
        self.session.subscribe(self._broadcast_event)

    async def _broadcast_event(self, event: dict[str, Any]) -> None:
        dead: list[web.WebSocketResponse] = []
        for ws in list(self.ws_clients):
            if ws.closed:
                dead.append(ws)
                continue
            try:
                await ws.send_json(event)
            except Exception:  # noqa: BLE001
                dead.append(ws)
        for ws in dead:
            self.ws_clients.discard(ws)

    def create_app(self) -> web.Application:
        app = web.Application(client_max_size=16 * 1024 * 1024)
        app.router.add_get("/", self.handle_index)
        app.router.add_get("/api/state", self.handle_state)
        app.router.add_post("/api/config", self.handle_update_config)
        app.router.add_post("/api/probe", self.handle_probe)
        app.router.add_post("/api/instruct", self.handle_instruct)
        app.router.add_post("/api/audio", self.handle_audio)
        app.router.add_post("/api/confirm", self.handle_confirm)
        app.router.add_post("/api/stop", self.handle_stop)
        app.router.add_delete("/api/annotations/{ann_id}", self.handle_delete_annotation)
        app.router.add_get("/ws", self.handle_ws)
        return app

    async def handle_index(self, _request: web.Request) -> web.FileResponse:
        return web.FileResponse(STATIC_DIR / "index.html")

    async def handle_state(self, _request: web.Request) -> web.Response:
        frame = await self.session.refresh_frame(force=self.session.last_frame is None)
        presets_info = {
            k: {
                "name": p.name,
                "label": p.label,
                "base_url": p.base_url,
                "planner_model": p.planner_model,
                "decider_model": p.decider_model,
                "stt_base_url": p.stt_base_url,
                "is_local": p.is_local,
                "notes": p.notes,
            }
            for k, p in PRESETS.items()
        }
        if self.mock_url:
            presets_info["builtin-mock"] = {
                "name": "builtin-mock",
                "label": "Built-in Local Mock OpenAI Server (Zero Key Demo)",
                "base_url": self.mock_url,
                "planner_model": "sky-mock-vlm-1",
                "decider_model": "sky-mock-decider-fast",
                "stt_base_url": self.mock_url,
                "is_local": True,
                "notes": "Embedded OpenAI-compatible SSE simulator running in-process.",
            }
        return web.json_response(
            {
                "config": self.session.config.public_dict(),
                "presets": presets_info,
                "mock_url": self.mock_url,
                "show_password_vault": self.session.virtual_canvas.show_password_vault,
                "frame": {
                    "jpeg_b64": frame.jpeg_b64,
                    "width": frame.logical_width,
                    "height": frame.logical_height,
                    "active_window": frame.active_window,
                    "redacted_windows": frame.redacted_windows,
                    "backend": frame.backend,
                },
                "annotations": [a.to_dict() for a in self.session.driver.annotations],
                "telemetry": [t.to_dict() for t in self.session.telemetry_history[-15:]],
            }
        )

    async def handle_update_config(self, request: web.Request) -> web.Response:
        data = await request.json()
        cfg = self.session.config

        preset = data.get("preset")
        preset_changed = bool(preset and preset != cfg.preset)
        if preset == "builtin-mock" and self.mock_url:
            cfg.preset = "builtin-mock"
            cfg.base_url = self.mock_url
            cfg.api_key = "mock"
            cfg.planner_model = "sky-mock-vlm-1"
            cfg.decider_model = "sky-mock-decider-fast"
            cfg.decider_base_url = self.mock_url
            cfg.decider_api_key = ""
            cfg.stt_base_url = self.mock_url
            self.session.capturer.force_virtual = True
            self.session.driver.force_virtual = True
        elif preset and preset in PRESETS and preset != cfg.preset:
            fresh = SkyConfig.from_preset(preset)
            cfg.preset = fresh.preset
            cfg.base_url = fresh.base_url
            cfg.api_key = fresh.api_key
            cfg.planner_model = fresh.planner_model
            cfg.decider_model = fresh.decider_model
            cfg.decider_base_url = fresh.decider_base_url
            cfg.decider_api_key = fresh.decider_api_key
            cfg.stt_base_url = fresh.stt_base_url

        for field_name in (
            "base_url",
            "planner_model",
            "decider_model",
            "decider_base_url",
            "stt_base_url",
            "stt_model",
            "stt_language",
            "mode",
            "action_speed",
            "custom_instructions",
            "vision_enabled",
        ):
            if field_name in data and data[field_name] is not None:
                setattr(cfg, field_name, data[field_name])

        if "api_key" in data and data["api_key"] and data["api_key"] != "***":
            cfg.api_key = str(data["api_key"])

        if "show_password_vault" in data:
            self.session.virtual_canvas.show_password_vault = bool(data["show_password_vault"])

        if preset_changed or "show_password_vault" in data:
            await self.session.refresh_frame(force=True)

        await self._broadcast_event({"type": "config_updated", "config": cfg.public_dict()})
        return web.json_response({"ok": True, "config": cfg.public_dict()})

    async def handle_probe(self, request: web.Request) -> web.Response:
        data = await request.json() if request.can_read_body else {}
        base_url = data.get("base_url") or self.session.config.base_url
        raw_key = data.get("api_key")
        api_key = self.session.config.api_key if (raw_key in (None, "", "***")) else str(raw_key)
        res = await self.session.client.probe_endpoint(base_url=base_url, api_key=api_key)
        return web.json_response(
            {
                "ok": res.ok,
                "base_url": res.base_url,
                "latency_ms": round(res.latency_ms, 1),
                "models": res.models,
                "error": res.error,
            }
        )

    async def handle_instruct(self, request: web.Request) -> web.Response:
        data = await request.json()
        instruction = str(data.get("instruction", "")).strip()
        if not instruction:
            return web.json_response({"ok": False, "error": "Empty instruction"}, status=400)
        # Launch asynchronously so HTTP returns promptly and WebSocket streams every action live
        asyncio.create_task(self._safe_run_instruction(instruction))
        return web.json_response({"ok": True, "queued": instruction})

    async def _safe_run_instruction(self, instruction: str) -> None:
        try:
            await self.session.submit_instruction(instruction)
        except asyncio.CancelledError:
            pass

    async def handle_audio(self, request: web.Request) -> web.Response:
        reader = await request.multipart()
        wav_bytes = b""
        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name == "file":
                wav_bytes = await part.read()
        if not wav_bytes:
            return web.json_response({"ok": False, "error": "No audio uploaded"}, status=400)
        try:
            transcript = await self.session.client.transcribe_audio(wav_bytes)
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"ok": False, "error": str(exc)}, status=502)
        if transcript:
            asyncio.create_task(self._safe_run_instruction(transcript))
        return web.json_response({"ok": True, "transcript": transcript})

    async def handle_confirm(self, request: web.Request) -> web.Response:
        data = await request.json()
        conf_id = str(data.get("confirmation_id", ""))
        approved = bool(data.get("approved", False))
        resolved = self.session.resolve_confirmation(conf_id, approved)
        return web.json_response({"ok": resolved, "approved": approved})

    async def handle_stop(self, request: web.Request) -> web.Response:
        data = await request.json() if request.can_read_body else {}
        reason = str(data.get("reason", "Emergency stop triggered"))
        self.session.stop(reason=reason)
        return web.json_response({"ok": True, "reason": reason})

    async def handle_delete_annotation(self, request: web.Request) -> web.Response:
        ann_id = request.match_info.get("ann_id", "")
        if ann_id == "all":
            self.session.driver.clear_annotations()
        else:
            self.session.driver.remove_annotation(ann_id)
        anns = [a.to_dict() for a in self.session.driver.annotations]
        await self._broadcast_event({"type": "annotations_updated", "annotations": anns})
        return web.json_response({"ok": True, "annotations": anns})

    async def handle_ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=25.0)
        await ws.prepare(request)
        self.ws_clients.add(ws)
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    data = msg.json()
                    mtype = data.get("type")
                    if mtype == "esc":
                        self.session.preemption.record_escape_press()
                    elif mtype == "stop":
                        self.session.stop("Stopped from HUD")
                    elif mtype == "instruct" and data.get("instruction"):
                        asyncio.create_task(self._safe_run_instruction(str(data["instruction"])))
        finally:
            self.ws_clients.discard(ws)
        return ws


async def run_hud_server(
    config: SkyConfig,
    host: str = "127.0.0.1",
    port: int = 8765,
    with_mock: bool = True,
    force_virtual: bool = False,
) -> tuple[web.AppRunner, web.AppRunner | None, SkySession, str]:
    mock_runner: web.AppRunner | None = None
    mock_url = ""
    if with_mock:
        mock_app = create_mock_openai_app(chunk_delay_s=0.04)
        mock_runner = web.AppRunner(mock_app)
        await mock_runner.setup()
        mock_site = web.TCPSite(mock_runner, "127.0.0.1", 0)
        await mock_site.start()
        # Discover assigned ephemeral port
        sockets = mock_site._server.sockets  # type: ignore[union-attr]
        mock_port = sockets[0].getsockname()[1]
        mock_url = f"http://127.0.0.1:{mock_port}/v1"
        if config.preset == "builtin-mock":
            config.base_url = mock_url
            config.api_key = "mock"
            config.planner_model = "sky-mock-vlm-1"
            config.decider_model = "sky-mock-decider-fast"
            config.decider_base_url = mock_url
            config.stt_base_url = mock_url

    session = SkySession(config=config, force_virtual=force_virtual)
    hud = SkyHUDServer(session=session, mock_url=mock_url)
    app = hud.create_app()
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host, port)
    await site.start()
    return runner, mock_runner, session, mock_url
