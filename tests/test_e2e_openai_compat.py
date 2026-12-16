"""End-to-end integration tests over real HTTP/SSE against an OpenAI-compatible server."""

from __future__ import annotations

import asyncio

from aiohttp import ClientSession, web
import pytest

from sky.config import SkyConfig
from sky.mock_openai import create_mock_openai_app
from sky.server import SkyHUDServer
from sky.session import SkySession


@pytest.mark.asyncio
async def test_e2e_openai_compatible_streaming_teaching_safety_and_barge_in() -> None:
    mock_app = create_mock_openai_app(chunk_delay_s=0.02)
    runner = web.AppRunner(mock_app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    base_url = f"http://127.0.0.1:{port}/v1"

    cfg = SkyConfig(
        preset="ollama",
        base_url=base_url,
        api_key="local-test",
        planner_model="sky-mock-vlm-1",
        decider_model="sky-mock-decider-fast",
        decider_base_url=base_url,
        stt_base_url=base_url,
        mode="live",
        action_speed="fast",
    )
    session = SkySession(config=cfg, force_virtual=True)

    try:
        # 1. Endpoint discovery (/v1/models) & STT (/v1/audio/transcriptions)
        probe = await session.client.probe_endpoint()
        assert probe.ok is True
        assert "sky-mock-vlm-1" in probe.models

        transcript = await session.client.transcribe_audio(b"RIFF0000WAVEfmt ")
        assert "pivot table" in transcript.lower()

        # 2. On-screen teaching annotations via streamed SSE
        t_teach = await session.submit_instruction("Where do I insert a pivot table?")
        assert t_teach.lane == "openai-stream"
        assert t_teach.status == "completed"
        assert len(session.driver.annotations) == 3

        # 3. Real virtual desktop click mutates spreadsheet bold state
        assert session.virtual_canvas.header_bold is False
        t_act = await session.submit_instruction("Bold the header row in the Q4 revenue sheet")
        assert t_act.status == "completed"
        assert session.virtual_canvas.header_bold is True

        # 4. Pre-send safety confirmation gate: declined vs approved
        t_decline = await session.submit_instruction("Send the email now", auto_confirm=False)
        assert session.virtual_canvas.email_sent is False
        assert t_decline.actions_blocked == 1

        t_approve = await session.submit_instruction("Send the email now", auto_confirm=True)
        assert session.virtual_canvas.email_sent is True
        assert t_approve.actions_blocked == 0

        # 5. Mid-task barge-in steering cancels slow workflow in flight
        slow_task = asyncio.create_task(session.submit_instruction("Run slow multi-step research"))
        await asyncio.sleep(0.08)
        steered = await session.submit_instruction("scroll down")
        assert steered.lane == "reflex"
        assert steered.status == "completed"
        with pytest.raises(asyncio.CancelledError):
            await slow_task

        # 6. HUD HTTP & WebSocket server integration check
        hud = SkyHUDServer(session=session, mock_url=base_url)
        hud_runner = web.AppRunner(hud.create_app())
        await hud_runner.setup()
        hud_site = web.TCPSite(hud_runner, "127.0.0.1", 0)
        await hud_site.start()
        hud_port = hud_site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        async with ClientSession() as http:
            st_resp = await http.get(f"http://127.0.0.1:{hud_port}/api/state")
            assert st_resp.status == 200
            st_json = await st_resp.json()
            assert st_json["config"]["planner_model"] == "sky-mock-vlm-1"

            pr_resp = await http.post(f"http://127.0.0.1:{hud_port}/api/probe", json={})
            pr_json = await pr_resp.json()
            assert pr_json["ok"] is True

        await hud_runner.cleanup()
    finally:
        await session.aclose()
        await runner.cleanup()
