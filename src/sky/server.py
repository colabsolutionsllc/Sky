"""Async HTTP + WebSocket HUD & Overlay Control Server for Sky.

Exposes:
- `GET    /`                              -> Interactive Skydive-style Control Pill + Annotated Desktop Studio
- `GET    /api/state`                     -> Current config, presets, saved endpoints, frame, annotations & telemetry
- `POST   /api/config`                    -> Live-switch OpenAI-compatible presets/URLs or screen capture target
- `POST   /api/probe`                     -> Test `GET {base_url}/models` connectivity and discover loaded models
- `GET    /api/endpoints`                 -> List saved LAN / DGX Spark / cloud endpoints and active selection
- `POST   /api/endpoints`                 -> Add or update a named endpoint profile (with optional /v1/models sync)
- `POST   /api/endpoints/probe-all`       -> Concurrently probe all (or one) saved endpoints and merge models
- `POST   /api/endpoints/scan`            -> Scan a LAN host (e.g. dgx-spark.local) for live OpenAI ports
- `DELETE /api/endpoints/{id}`            -> Delete a saved endpoint profile
- `POST   /api/endpoints/{id}/models`     -> Add or remove model IDs on a saved endpoint
- `POST   /api/endpoints/{id}/activate`   -> 1-click live swap to an endpoint and specific model
- `POST   /api/instruct`                  -> Submit voice/text instruction (supports mid-task barge-in steering)
- `POST   /api/audio`                     -> Transcribe WAV via OpenAI-compatible `/v1/audio/transcriptions` & execute
- `POST   /api/confirm`                   -> Approve or cancel a high-risk action confirmation gate
- `POST   /api/stop`                      -> Emergency stop / double-Esc preemption
- `DELETE /api/annotations/{id}`        -> Dismiss one or all on-screen overlay annotations
- `GET    /ws`                            -> Bidirectional WebSocket live stream
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from aiohttp import WSMsgType, web

from sky.capture import has_hardware_display
from sky.config import PRESETS, SkyConfig
from sky.endpoints import EndpointProfile, EndpointRegistry
from sky.mock_openai import create_mock_openai_app
from sky.session import SkySession


STATIC_DIR = Path(__file__).parent / "hud_static"


class SkyHUDServer:
    """Hosts the real-time WebSocket HUD, Endpoint Registry API, and optional mock server."""

    def __init__(
        self,
        session: SkySession,
        mock_url: str = "",
        registry: EndpointRegistry | None = None,
        cli_force_virtual: bool = False,
    ) -> None:
        self.session = session
        self.mock_url = mock_url
        self.registry = registry or EndpointRegistry()
        self._cli_force_virtual = cli_force_virtual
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

    def _endpoints_payload(self) -> dict[str, Any]:
        return {
            "endpoints": [ep.public_dict() for ep in self.registry.list_endpoints()],
            "active_endpoint_id": self.registry.active_endpoint_id,
            "active_model": self.registry.active_model,
        }

    def create_app(self) -> web.Application:
        app = web.Application(client_max_size=16 * 1024 * 1024)
        app.router.add_get("/", self.handle_index)
        app.router.add_get("/api/state", self.handle_state)
        app.router.add_post("/api/config", self.handle_update_config)
        app.router.add_post("/api/probe", self.handle_probe)

        # Register literal endpoint routes before parameterized /{endpoint_id}
        app.router.add_get("/api/endpoints", self.handle_list_endpoints)
        app.router.add_post("/api/endpoints", self.handle_upsert_endpoint)
        app.router.add_post("/api/endpoints/probe-all", self.handle_probe_all_endpoints)
        app.router.add_post("/api/endpoints/scan", self.handle_scan_endpoints)
        app.router.add_delete("/api/endpoints/{endpoint_id}", self.handle_delete_endpoint)
        app.router.add_post("/api/endpoints/{endpoint_id}/models", self.handle_update_endpoint_models)
        app.router.add_post("/api/endpoints/{endpoint_id}/activate", self.handle_activate_endpoint)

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
                **self._endpoints_payload(),
                "mock_url": self.mock_url,
                "virtual_canvas_active": self.session.capturer.force_virtual,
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
            cfg.active_endpoint_id = ""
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
            cfg.active_endpoint_id = ""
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

        virtual_changed = False
        if "force_virtual" in data and data["force_virtual"] is not None:
            fv = bool(data["force_virtual"])
            if not fv and not has_hardware_display():
                fv = True
            self.session.capturer.force_virtual = fv
            self.session.driver.force_virtual = fv
            virtual_changed = True

        if "show_password_vault" in data:
            self.session.virtual_canvas.show_password_vault = bool(data["show_password_vault"])

        if preset_changed or virtual_changed or "show_password_vault" in data:
            await self.session.refresh_frame(force=True)

        await self._broadcast_event(
            {
                "type": "config_updated",
                "config": cfg.public_dict(),
                "virtual_canvas_active": self.session.capturer.force_virtual,
            }
        )
        return web.json_response(
            {
                "ok": True,
                "config": cfg.public_dict(),
                "virtual_canvas_active": self.session.capturer.force_virtual,
            }
        )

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

    async def handle_list_endpoints(self, _request: web.Request) -> web.Response:
        return web.json_response(self._endpoints_payload())

    async def handle_upsert_endpoint(self, request: web.Request) -> web.Response:
        data = await request.json()
        raw_url = str(data.get("base_url") or "").strip()
        if not raw_url:
            return web.json_response({"ok": False, "error": "base_url is required"}, status=400)

        raw_models = data.get("models") or []
        if isinstance(raw_models, str):
            models = [m.strip() for m in raw_models.split(",") if m.strip()]
        else:
            models = [str(m).strip() for m in raw_models if str(m).strip()]

        ep_id = str(data.get("id") or "").strip()
        existing = self.registry.get(ep_id) if ep_id else None
        raw_key = data.get("api_key")
        if raw_key == "***" and existing is not None:
            api_key = existing.api_key
        elif raw_key is not None and str(raw_key).strip() != "":
            api_key = str(raw_key).strip()
        elif existing is not None:
            api_key = existing.api_key
        else:
            api_key = "EMPTY"

        prof = EndpointProfile.from_dict(
            {
                "id": ep_id,
                "name": str(data.get("name") or raw_url),
                "base_url": raw_url,
                "api_key": api_key,
                "models": models,
                "default_model": str(data.get("default_model") or (models[0] if models else "")),
                "decider_model": str(data.get("decider_model") or "local-rules"),
                "decider_endpoint_id": str(data.get("decider_endpoint_id") or ""),
                "stt_base_url": str(data.get("stt_base_url") or ""),
                "tags": data.get("tags") or ["lan"],
                "is_local": bool(data.get("is_local", not raw_url.startswith("https://api.openai.com"))),
            }
        )
        prof = self.registry.upsert(prof)

        probe_res = None
        if data.get("probe", True):
            probe_res = await self.registry.probe_endpoint(self.session.client, prof.id, sync_models=True)
            prof = self.registry.get(prof.id) or prof

        if data.get("activate"):
            chosen_model = str(data.get("default_model") or "").strip() or None
            prof, _ = self.registry.set_active(prof.id, model=chosen_model)
            self.registry.apply_to_config(self.session.config, prof.id, model=chosen_model)
            if not self._cli_force_virtual and has_hardware_display():
                self.session.capturer.force_virtual = False
                self.session.driver.force_virtual = False
                await self.session.refresh_frame(force=True)
            await self._broadcast_event(
                {
                    "type": "config_updated",
                    "config": self.session.config.public_dict(),
                    "virtual_canvas_active": self.session.capturer.force_virtual,
                }
            )

        payload = self._endpoints_payload()
        await self._broadcast_event({"type": "endpoints_updated", **payload})
        return web.json_response({"ok": True, "endpoint": prof.public_dict(), "probe": probe_res, **payload})

    async def handle_delete_endpoint(self, request: web.Request) -> web.Response:
        ep_id = request.match_info.get("endpoint_id", "")
        if not self.registry.remove(ep_id):
            return web.json_response({"ok": False, "error": f"Unknown endpoint '{ep_id}'"}, status=404)
        if self.session.config.active_endpoint_id == ep_id:
            self.session.config.active_endpoint_id = ""
        payload = self._endpoints_payload()
        await self._broadcast_event({"type": "endpoints_updated", **payload})
        return web.json_response({"ok": True, **payload})

    async def handle_update_endpoint_models(self, request: web.Request) -> web.Response:
        ep_id = request.match_info.get("endpoint_id", "")
        if self.registry.get(ep_id) is None:
            return web.json_response({"ok": False, "error": f"Unknown endpoint '{ep_id}'"}, status=404)
        data = await request.json()

        to_add = data.get("add") or []
        if isinstance(to_add, str):
            to_add = [m.strip() for m in to_add.split(",") if m.strip()]
        to_rem = data.get("remove") or []
        if isinstance(to_rem, str):
            to_rem = [m.strip() for m in to_rem.split(",") if m.strip()]

        if to_add:
            self.registry.add_models(ep_id, [str(m) for m in to_add])
        for m in to_rem:
            self.registry.remove_model(ep_id, str(m))

        prof = self.registry.get(ep_id)
        if prof is not None and data.get("default_model"):
            prof.default_model = str(data["default_model"]).strip()
            if prof.default_model and prof.default_model not in prof.models:
                prof.models.insert(0, prof.default_model)
            self.registry.save()

        payload = self._endpoints_payload()
        await self._broadcast_event({"type": "endpoints_updated", **payload})
        return web.json_response({"ok": True, "endpoint": prof.public_dict() if prof else None, **payload})

    async def handle_activate_endpoint(self, request: web.Request) -> web.Response:
        ep_id = request.match_info.get("endpoint_id", "")
        data = await request.json() if request.can_read_body else {}
        model = str(data.get("model") or "").strip() or None
        decider_model = str(data.get("decider_model") or "").strip() or None
        try:
            prof, chosen = self.registry.set_active(ep_id, model=model, decider_model=decider_model)
            self.registry.apply_to_config(self.session.config, ep_id, model=chosen)
        except KeyError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=404)

        if "force_virtual" in data and data["force_virtual"] is not None:
            fv = bool(data["force_virtual"])
            if not fv and not has_hardware_display():
                fv = True
            self.session.capturer.force_virtual = fv
            self.session.driver.force_virtual = fv
        elif not self._cli_force_virtual and has_hardware_display() and self.session.capturer.force_virtual:
            # Restore live desktop capture when switching away from builtin-mock unless user forced virtual
            self.session.capturer.force_virtual = False
            self.session.driver.force_virtual = False
        await self.session.refresh_frame(force=True)

        ep_payload = self._endpoints_payload()
        await self._broadcast_event(
            {
                "type": "config_updated",
                "config": self.session.config.public_dict(),
                "virtual_canvas_active": self.session.capturer.force_virtual,
            }
        )
        await self._broadcast_event({"type": "endpoints_updated", **ep_payload})
        return web.json_response(
            {
                "ok": True,
                "config": self.session.config.public_dict(),
                "endpoint": prof.public_dict(),
                "virtual_canvas_active": self.session.capturer.force_virtual,
                **ep_payload,
            }
        )

    async def handle_probe_all_endpoints(self, request: web.Request) -> web.Response:
        data = await request.json() if request.can_read_body else {}
        ep_id = str(data.get("endpoint_id") or "").strip()
        if ep_id:
            try:
                results = [await self.registry.probe_endpoint(self.session.client, ep_id, sync_models=True)]
            except KeyError as exc:
                return web.json_response({"ok": False, "error": str(exc)}, status=404)
        else:
            results = await self.registry.probe_all(self.session.client, sync_models=True)
        payload = self._endpoints_payload()
        await self._broadcast_event({"type": "endpoints_updated", **payload})
        return web.json_response({"ok": True, "results": results, **payload})

    async def handle_scan_endpoints(self, request: web.Request) -> web.Response:
        data = await request.json()
        host = str(data.get("host") or "").strip()
        if not host:
            return web.json_response({"ok": False, "error": "host is required"}, status=400)
        name_prefix = str(data.get("name_prefix") or "DGX Spark").strip() or "DGX Spark"
        api_key = str(data.get("api_key") or "EMPTY").strip() or "EMPTY"
        raw_ports = data.get("ports")
        ports: list[int] | None = None
        if isinstance(raw_ports, list) and raw_ports:
            ports = [int(p) for p in raw_ports]
        elif isinstance(raw_ports, str) and raw_ports.strip():
            ports = [int(p.strip()) for p in raw_ports.split(",") if p.strip()]

        found = await self.registry.scan_host(
            self.session.client,
            host=host,
            name_prefix=name_prefix,
            ports=ports,
            api_key=api_key,
        )
        if data.get("activate_first") and found:
            self.registry.set_active(found[0].id)
            self.registry.apply_to_config(self.session.config, found[0].id)
            await self._broadcast_event(
                {
                    "type": "config_updated",
                    "config": self.session.config.public_dict(),
                    "virtual_canvas_active": self.session.capturer.force_virtual,
                }
            )

        payload = self._endpoints_payload()
        await self._broadcast_event({"type": "endpoints_updated", **payload})
        return web.json_response(
            {
                "ok": True,
                "discovered": [ep.public_dict() for ep in found],
                **payload,
            }
        )

    async def handle_instruct(self, request: web.Request) -> web.Response:
        data = await request.json()
        instruction = str(data.get("instruction", "")).strip()
        if not instruction:
            return web.json_response({"ok": False, "error": "Empty instruction"}, status=400)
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
    registry: EndpointRegistry | None = None,
) -> tuple[web.AppRunner, web.AppRunner | None, SkySession, str]:
    mock_runner: web.AppRunner | None = None
    mock_url = ""
    if with_mock:
        mock_app = create_mock_openai_app(chunk_delay_s=0.04)
        mock_runner = web.AppRunner(mock_app)
        await mock_runner.setup()
        mock_site = web.TCPSite(mock_runner, "127.0.0.1", 0)
        await mock_site.start()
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
    hud = SkyHUDServer(
        session=session,
        mock_url=mock_url,
        registry=registry or EndpointRegistry(),
        cli_force_virtual=force_virtual,
    )
    app = hud.create_app()
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host, port)
    await site.start()
    return runner, mock_runner, session, mock_url
