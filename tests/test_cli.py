"""CLI parser, builtin-mock, HUD static packaging, and preset-switching tests."""

from __future__ import annotations

from aiohttp import ClientSession
import pytest

from sky.cli import build_parser, cmd_doctor, cmd_presets, cmd_run
from sky.config import SkyConfig
from sky.server import STATIC_DIR, run_hud_server


def test_cli_flags_work_before_and_after_subcommands() -> None:
    parser = build_parser()

    assert parser.parse_args(["presets"]).command == "presets"
    assert parser.parse_args(["demo"]).command == "demo"

    # Exact Quick Start `sky serve` invocation (flags AFTER subcommand)
    a1 = parser.parse_args(["serve", "--preset", "builtin-mock", "--mode", "live", "--port", "8765"])
    assert a1.command == "serve"
    assert a1.preset == "builtin-mock"
    assert a1.mode == "live"
    assert a1.port == 8765

    # Flags BEFORE subcommand
    a2 = parser.parse_args(["--preset", "builtin-mock", "--mode", "live", "serve", "--port", "9000"])
    assert a2.command == "serve"
    assert a2.preset == "builtin-mock"
    assert a2.mode == "live"
    assert a2.port == 9000

    # `sky run` with flags AFTER positional instruction (README custom endpoint example)
    a3 = parser.parse_args(
        ["run", "Bold the header row", "--base-url", "https://example.test/v1", "--api-key", "k", "--model", "vlm"]
    )
    assert a3.command == "run"
    assert a3.instruction == "Bold the header row"
    assert a3.base_url == "https://example.test/v1"
    assert a3.api_key == "k"
    assert a3.model == "vlm"

    # `sky doctor` with --preset and --virtual after subcommand
    a4 = parser.parse_args(["doctor", "--preset", "builtin-mock", "--virtual"])
    assert a4.command == "doctor"
    assert a4.preset == "builtin-mock"
    assert a4.virtual is True


def test_presets_command_and_hud_static_asset_present() -> None:
    assert cmd_presets() == 0
    assert (STATIC_DIR / "index.html").is_file()


@pytest.mark.asyncio
async def test_doctor_and_run_with_builtin_mock(capsys: pytest.CaptureFixture[str]) -> None:
    cfg_doc = SkyConfig(preset="builtin-mock", mode="dry-run")
    rc_doc = await cmd_doctor(cfg_doc, use_virtual=True)
    assert rc_doc == 0
    out_doc = capsys.readouterr().out
    assert "CONNECTED" in out_doc
    assert "sky-mock-vlm-1" in out_doc

    cfg_run = SkyConfig(preset="builtin-mock", mode="live", action_speed="fast")
    rc_run = await cmd_run(cfg_run, "Bold the header row", auto_yes=True, virtual=True)
    assert rc_run == 0
    out_run = capsys.readouterr().out
    assert "Bold Header Row" in out_run


@pytest.mark.asyncio
async def test_hud_server_builtin_mock_virtual_and_preset_switch() -> None:
    cfg = SkyConfig(preset="builtin-mock", mode="live")
    runner, mock_runner, session, mock_url = await run_hud_server(
        config=cfg,
        host="127.0.0.1",
        port=0,
        with_mock=True,
        force_virtual=True,
    )
    try:
        sites = list(runner.sites)
        port = sites[0]._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        base = f"http://127.0.0.1:{port}"

        async with ClientSession() as http:
            r_idx = await http.get(f"{base}/")
            assert r_idx.status == 200
            html = await r_idx.text()
            assert "Sky Control Studio" in html

            r_state = await http.get(f"{base}/api/state")
            assert r_state.status == 200
            st = await r_state.json()
            assert st["frame"]["backend"] == "virtual"
            assert st["config"]["preset"] == "builtin-mock"
            assert st["config"]["base_url"] == mock_url

            # Switch preset from builtin-mock -> openai: decider_base_url must reset cleanly
            r_cfg = await http.post(f"{base}/api/config", json={"preset": "openai"})
            assert r_cfg.status == 200
            cfg_resp = (await r_cfg.json())["config"]
            assert cfg_resp["preset"] == "openai"
            assert cfg_resp["decider_base_url"] == ""
            assert cfg_resp["base_url"] == "https://api.openai.com/v1"
    finally:
        await session.aclose()
        await runner.cleanup()
        if mock_runner:
            await mock_runner.cleanup()
