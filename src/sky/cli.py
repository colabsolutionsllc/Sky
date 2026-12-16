"""Command-line interface for Sky (`sky-agent`).

Commands:
- `sky presets` : List cloud & local OpenAI-compatible presets (OpenAI, OpenRouter, Ollama, LM Studio, vLLM, llama.cpp)
- `sky doctor`  : Inspect OS display/driver readiness and probe the configured OpenAI-compatible `/v1/models` endpoint
- `sky run`     : Run a single spoken/typed instruction via Tier-0 reflex or OpenAI-compatible streaming planner
- `sky demo`    : Run an end-to-end zero-key offline walkthrough against the built-in OpenAI-compatible SSE simulator
- `sky serve`   : Launch the real-time Skydive-style Control Pill & Annotated Desktop Studio over HTTP/WebSocket
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import sys

from aiohttp import web

from sky.capture import has_hardware_display
from sky.client import OpenAICompatClient
from sky.config import PRESETS, SkyConfig, detect_platform
from sky.mock_openai import create_mock_openai_app
from sky.server import run_hud_server
from sky.session import SkySession


def _apply_cli_overrides(cfg: SkyConfig, args: argparse.Namespace) -> SkyConfig:
    if getattr(args, "base_url", None):
        cfg.base_url = args.base_url
    if getattr(args, "api_key", None):
        cfg.api_key = args.api_key
    if getattr(args, "model", None):
        cfg.planner_model = args.model
    if getattr(args, "decider", None):
        cfg.decider_model = args.decider
    if getattr(args, "mode", None):
        cfg.mode = args.mode
    if getattr(args, "speed", None):
        cfg.action_speed = args.speed
    return cfg


@asynccontextmanager
async def _ephemeral_mock_server(
    cfg: SkyConfig,
    explicit_base_url: bool = False,
    explicit_api_key: bool = False,
    explicit_model: bool = False,
    explicit_decider: bool = False,
) -> AsyncIterator[str]:
    mock_app = create_mock_openai_app(chunk_delay_s=0.02)
    runner = web.AppRunner(mock_app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    mock_url = f"http://127.0.0.1:{port}/v1"

    if not explicit_base_url:
        cfg.base_url = mock_url
    if not explicit_api_key:
        cfg.api_key = "mock"
    if not explicit_model:
        cfg.planner_model = "sky-mock-vlm-1"
    if not explicit_decider:
        cfg.decider_model = "sky-mock-decider-fast"
    if not cfg.decider_base_url:
        cfg.decider_base_url = mock_url
    if not cfg.stt_base_url or cfg.stt_base_url == "http://127.0.0.1:8178/v1":
        cfg.stt_base_url = mock_url

    try:
        yield mock_url
    finally:
        await runner.cleanup()


def cmd_presets() -> int:
    print("Sky OpenAI-Compatible Provider Presets:\n")
    print(f"{'PRESET':<12} {'SCOPE':<7} {'BASE URL':<34} {'DEFAULT PLANNER MODEL'}")
    print("-" * 86)
    for key, p in PRESETS.items():
        scope = "Local" if p.is_local else "Cloud"
        print(f"{key:<12} {scope:<7} {p.base_url:<34} {p.planner_model}")
    print("\nTip: Override any OpenAI-compatible URL or model via `--base-url` and `--model`.")
    return 0


async def _run_doctor_checks(cfg: SkyConfig, use_virtual: bool) -> int:
    plat = detect_platform()
    hw_disp = has_hardware_display()
    print("=== Sky Environment & OpenAI-Compatible Endpoint Check ===")
    print(f"Operating System : {plat}")
    print(f"Hardware Display : {'Detected' if hw_disp else 'Headless (using VirtualDesktopCanvas)'}")
    print(f"Active Preset    : {cfg.preset}")
    print(f"Planner Base URL : {cfg.base_url}")
    print(f"Planner Model    : {cfg.planner_model}")
    print(f"Fast Decider     : {cfg.decider_model}")
    print(f"STT Endpoint     : {cfg.stt_base_url} ({cfg.stt_model})")
    print(f"Execution Mode   : {cfg.mode} (Action speed: {cfg.action_speed})")

    session = SkySession(config=cfg, force_virtual=use_virtual)
    try:
        frame = await session.refresh_frame(force=True)
        print(
            f"Screen Capture   : OK ({frame.logical_width}x{frame.logical_height} via '{frame.backend}', "
            f"{frame.capture_ms:.1f} ms)"
        )
        probe = await session.client.probe_endpoint()
        if probe.ok:
            preview = ", ".join(probe.models[:5]) or "(no model IDs listed)"
            print(f"API Probe (/v1)  : CONNECTED ({probe.latency_ms:.1f} ms) -> Models: {preview}")
        else:
            print(f"API Probe (/v1)  : UNREACHABLE ({probe.error})")
            print(
                "                   Local Ollama is optional: run `sky demo` or `sky serve` for the zero-key\n"
                "                   built-in simulator, or use `--preset openai` / `--preset openrouter`."
            )
    finally:
        await session.aclose()
    return 0


async def cmd_doctor(
    cfg: SkyConfig,
    use_virtual: bool = False,
    explicit_base_url: bool = False,
    explicit_api_key: bool = False,
    explicit_model: bool = False,
    explicit_decider: bool = False,
) -> int:
    if cfg.preset == "builtin-mock":
        async with _ephemeral_mock_server(
            cfg,
            explicit_base_url=explicit_base_url,
            explicit_api_key=explicit_api_key,
            explicit_model=explicit_model,
            explicit_decider=explicit_decider,
        ):
            return await _run_doctor_checks(cfg, use_virtual=use_virtual)
    return await _run_doctor_checks(cfg, use_virtual=use_virtual)


async def _execute_run(cfg: SkyConfig, text: str, auto_yes: bool, virtual: bool) -> int:
    session = SkySession(config=cfg, force_virtual=virtual)

    def _printer(ev: dict) -> None:
        et = ev.get("type")
        if et == "action_executed":
            print(f"  [EXEC:{ev['source']}] {ev['dsl']} -> {ev['outcome']}")
        elif et in ("action_blocked", "action_cancelled"):
            print(f"  [SAFETY:{ev['verdict'].upper()}] {ev['dsl']} ({ev['reason']})")

    session.subscribe(_printer)
    try:
        tel = await session.submit_instruction(text, auto_confirm=True if auto_yes else False)
        print(
            f"\nSummary [{tel.lane}] status={tel.status} | TTFA={tel.ttfa_ms:.1f}ms | "
            f"capture={tel.capture_ms:.1f}ms | safety={tel.safety_ms:.1f}ms | total={tel.total_ms:.1f}ms"
        )
        return 0 if tel.status == "completed" else 1
    finally:
        await session.aclose()


async def cmd_run(
    cfg: SkyConfig,
    text: str,
    auto_yes: bool,
    virtual: bool,
    explicit_base_url: bool = False,
    explicit_api_key: bool = False,
    explicit_model: bool = False,
    explicit_decider: bool = False,
) -> int:
    if cfg.preset == "builtin-mock":
        async with _ephemeral_mock_server(
            cfg,
            explicit_base_url=explicit_base_url,
            explicit_api_key=explicit_api_key,
            explicit_model=explicit_model,
            explicit_decider=explicit_decider,
        ):
            return await _execute_run(cfg, text, auto_yes, virtual)
    return await _execute_run(cfg, text, auto_yes, virtual)


async def cmd_demo() -> int:
    print("=== Sky Clean-Room Cross-Platform Demo (Embedded OpenAI-Compatible SSE Server) ===\n")
    cfg = SkyConfig(preset="builtin-mock", mode="live", action_speed="fast")
    async with _ephemeral_mock_server(cfg):
        session = SkySession(config=cfg, force_virtual=True)

        def _log(ev: dict) -> None:
            et = ev.get("type")
            if et == "action_executed":
                print(f"    -> [{ev['source']:<7}] {ev['dsl']:<58} | {ev['outcome']}")
            elif et in ("action_blocked", "action_cancelled"):
                print(f"    -> [SAFETY:{ev['verdict'].upper()}] {ev['dsl']} | {ev['reason']}")

        session.subscribe(_log)
        scenarios = [
            ("Tier-0 Local Reflex (<5ms, 0 LLM tokens)", "scroll down", None),
            ("Stateful Conversational Follow-up", "again", None),
            ("On-Screen Teaching Overlay (Circles, Arrows, Notes)", "Where do I insert a pivot table?", None),
            ("Streamed VLM Desktop Execution", "Bold the header row in the Q4 revenue sheet", None),
            ("Pre-Send Safety Gate (Declined)", "Send the email now", False),
            ("Hard Code Block Against Prompt-Injected Shell Attack", "Run rm -rf on temporary folder", True),
        ]
        try:
            for title, prompt, confirm_choice in scenarios:
                print(f"[*] {title}: \"{prompt}\"")
                tel = await session.submit_instruction(prompt, auto_confirm=confirm_choice)
                print(
                    f"    Telemetry: lane={tel.lane} | TTFA={tel.ttfa_ms:.2f}ms | "
                    f"safety={tel.safety_ms:.2f}ms | total={tel.total_ms:.2f}ms\n"
                )
        finally:
            await session.aclose()
    return 0


async def cmd_serve(
    cfg: SkyConfig,
    host: str,
    port: int,
    with_mock: bool,
    virtual: bool,
    real_screen: bool = False,
    explicit_preset: bool = False,
    explicit_base_url: bool = False,
) -> int:
    use_virtual = virtual or (cfg.preset == "builtin-mock" and not real_screen)

    if not explicit_preset and not explicit_base_url and cfg.preset == "ollama" and with_mock:
        probe_client = OpenAICompatClient(cfg)
        try:
            probe = await probe_client.probe_endpoint()
        finally:
            await probe_client.aclose()
        if not probe.ok:
            print(f"Ollama not detected at {cfg.base_url}; defaulting to builtin-mock zero-key demo.")
            cfg.preset = "builtin-mock"
            use_virtual = not real_screen

    runner, mock_runner, session, mock_url = await run_hud_server(
        config=cfg,
        host=host,
        port=port,
        with_mock=with_mock,
        force_virtual=use_virtual,
    )
    print(f"Sky Control Pill & Annotated Desktop Studio listening on http://{host}:{port}")
    if mock_url:
        print(f"Embedded OpenAI-compatible demo server active at {mock_url}")
    print(f"Active preset: {cfg.preset} -> {cfg.base_url} (model: {cfg.planner_model}, mode: {cfg.mode})")
    stop_event = asyncio.Event()
    try:
        await stop_event.wait()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await session.aclose()
        await runner.cleanup()
        if mock_runner:
            await mock_runner.cleanup()
    return 0


def _add_common_options(parser: argparse.ArgumentParser, suppress_defaults: bool = False) -> None:
    dflt = argparse.SUPPRESS if suppress_defaults else None
    parser.add_argument(
        "--preset",
        choices=[*PRESETS.keys(), "builtin-mock"],
        default=dflt,
        help="Provider preset (openai, openrouter, ollama, lmstudio, vllm, llamacpp, builtin-mock)",
    )
    parser.add_argument("--base-url", default=dflt, help="OpenAI-compatible /v1 base URL")
    parser.add_argument("--api-key", default=dflt, help="Bearer API key (use 'ollama' or 'EMPTY' for local servers)")
    parser.add_argument("--model", default=dflt, help="Planner VLM/LLM model ID")
    parser.add_argument("--decider", default=dflt, help="Fast decider model ID or 'local-rules'")
    parser.add_argument("--mode", choices=["dry-run", "guide-only", "live"], default=dflt, help="Execution mode")
    parser.add_argument("--speed", choices=["deliberate", "balanced", "fast"], default=dflt, help="Cursor/action speed")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sky",
        description="Sky: Cross-platform clean-room computer-use agent for any OpenAI-compatible cloud or local AI.",
    )
    _add_common_options(parser, suppress_defaults=False)

    sub = parser.add_subparsers(dest="command")
    sub.add_parser("presets", help="List cloud and local OpenAI-compatible provider presets")
    sub.add_parser("demo", help="Run zero-key end-to-end walkthrough using embedded OpenAI SSE simulator")

    p_doc = sub.add_parser("doctor", help="Verify OS display drivers and probe the configured OpenAI-compatible API")
    _add_common_options(p_doc, suppress_defaults=True)
    p_doc.add_argument("--virtual", action="store_true", help="Check VirtualDesktopCanvas")
    p_doc.add_argument("--real-screen", action="store_true", help="Check hardware display even with builtin-mock")

    p_run = sub.add_parser("run", help="Execute a single instruction from the terminal")
    _add_common_options(p_run, suppress_defaults=True)
    p_run.add_argument("instruction", help="Spoken or typed instruction")
    p_run.add_argument("--yes", action="store_true", help="Auto-approve confirmation prompts")
    p_run.add_argument("--virtual", action="store_true", help="Run against VirtualDesktopCanvas")
    p_run.add_argument("--real-screen", action="store_true", help="Capture hardware screen even with builtin-mock")

    p_serve = sub.add_parser("serve", help="Start the live WebSocket Control Pill & Overlay HUD")
    _add_common_options(p_serve, suppress_defaults=True)
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8765, help="HTTP/WebSocket port (default: 8765)")
    p_serve.add_argument("--no-mock", action="store_true", help="Disable embedded zero-key mock OpenAI endpoint")
    p_serve.add_argument("--virtual", action="store_true", help="Force VirtualDesktopCanvas display")
    p_serve.add_argument("--real-screen", action="store_true", help="Capture hardware screen even with builtin-mock")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cmd = args.command or "doctor"

    if cmd == "presets":
        return cmd_presets()
    if cmd == "demo":
        return asyncio.run(cmd_demo())

    preset_arg = getattr(args, "preset", None)
    mode_arg = getattr(args, "mode", None)
    base_url_arg = getattr(args, "base_url", None)
    api_key_arg = getattr(args, "api_key", None)
    model_arg = getattr(args, "model", None)
    decider_arg = getattr(args, "decider", None)

    if preset_arg == "builtin-mock":
        cfg = SkyConfig(preset="builtin-mock", mode=mode_arg or "dry-run")
    elif preset_arg:
        cfg = SkyConfig.from_preset(preset_arg)
    else:
        cfg = SkyConfig.load()
    cfg = _apply_cli_overrides(cfg, args)

    use_virtual = bool(getattr(args, "virtual", False)) or (
        cfg.preset == "builtin-mock" and not bool(getattr(args, "real_screen", False))
    )

    if cmd == "doctor":
        return asyncio.run(
            cmd_doctor(
                cfg,
                use_virtual=use_virtual,
                explicit_base_url=bool(base_url_arg),
                explicit_api_key=bool(api_key_arg),
                explicit_model=bool(model_arg),
                explicit_decider=bool(decider_arg),
            )
        )
    if cmd == "run":
        return asyncio.run(
            cmd_run(
                cfg,
                args.instruction,
                args.yes,
                use_virtual,
                explicit_base_url=bool(base_url_arg),
                explicit_api_key=bool(api_key_arg),
                explicit_model=bool(model_arg),
                explicit_decider=bool(decider_arg),
            )
        )
    if cmd == "serve":
        return asyncio.run(
            cmd_serve(
                cfg,
                args.host,
                args.port,
                not args.no_mock,
                bool(getattr(args, "virtual", False)),
                real_screen=bool(getattr(args, "real_screen", False)),
                explicit_preset=bool(preset_arg),
                explicit_base_url=bool(base_url_arg),
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
