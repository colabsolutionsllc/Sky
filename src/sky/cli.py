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
import sys

from aiohttp import web

from sky.capture import has_hardware_display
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


def cmd_presets() -> int:
    print("Sky OpenAI-Compatible Provider Presets:\n")
    print(f"{'PRESET':<12} {'SCOPE':<7} {'BASE URL':<34} {'DEFAULT PLANNER MODEL'}")
    print("-" * 86)
    for key, p in PRESETS.items():
        scope = "Local" if p.is_local else "Cloud"
        print(f"{key:<12} {scope:<7} {p.base_url:<34} {p.planner_model}")
    print("\nTip: Override any OpenAI-compatible URL or model via `--base-url` and `--model`.")
    return 0


async def cmd_doctor(cfg: SkyConfig) -> int:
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

    session = SkySession(config=cfg)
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
            print("                   Start Ollama/LM Studio/vLLM, set SKY_API_KEY, or run `sky demo` / `sky serve`.")
    finally:
        await session.aclose()
    return 0


async def cmd_run(cfg: SkyConfig, text: str, auto_yes: bool, virtual: bool) -> int:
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


async def cmd_demo() -> int:
    print("=== Sky Clean-Room Cross-Platform Demo (Embedded OpenAI-Compatible SSE Server) ===\n")
    mock_app = create_mock_openai_app(chunk_delay_s=0.02)
    runner = web.AppRunner(mock_app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    mock_url = f"http://127.0.0.1:{port}/v1"

    cfg = SkyConfig(
        preset="builtin-mock",
        base_url=mock_url,
        api_key="mock",
        planner_model="sky-mock-vlm-1",
        decider_model="sky-mock-decider-fast",
        decider_base_url=mock_url,
        stt_base_url=mock_url,
        mode="live",
        action_speed="fast",
    )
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
        await runner.cleanup()
    return 0


async def cmd_serve(cfg: SkyConfig, host: str, port: int, with_mock: bool, virtual: bool) -> int:
    runner, mock_runner, session, mock_url = await run_hud_server(
        config=cfg,
        host=host,
        port=port,
        with_mock=with_mock,
        force_virtual=virtual,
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sky",
        description="Sky: Cross-platform clean-room computer-use agent for any OpenAI-compatible cloud or local AI.",
    )
    parser.add_argument(
        "--preset",
        choices=[*PRESETS.keys(), "builtin-mock"],
        default=None,
        help="Provider preset (openai, openrouter, ollama, lmstudio, vllm, llamacpp, builtin-mock)",
    )
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible /v1 base URL")
    parser.add_argument("--api-key", default=None, help="Bearer API key (use 'ollama' or 'EMPTY' for local servers)")
    parser.add_argument("--model", default=None, help="Planner VLM/LLM model ID")
    parser.add_argument("--decider", default=None, help="Fast decider model ID or 'local-rules'")
    parser.add_argument("--mode", choices=["dry-run", "guide-only", "live"], default=None, help="Execution mode")
    parser.add_argument("--speed", choices=["deliberate", "balanced", "fast"], default=None, help="Cursor/action speed")

    sub = parser.add_subparsers(dest="command")
    sub.add_parser("presets", help="List cloud and local OpenAI-compatible provider presets")
    sub.add_parser("doctor", help="Verify OS display drivers and probe the configured OpenAI-compatible API")
    sub.add_parser("demo", help="Run zero-key end-to-end walkthrough using embedded OpenAI SSE simulator")

    p_run = sub.add_parser("run", help="Execute a single instruction from the terminal")
    p_run.add_argument("instruction", help="Spoken or typed instruction")
    p_run.add_argument("--yes", action="store_true", help="Auto-approve confirmation prompts")
    p_run.add_argument("--virtual", action="store_true", help="Run against VirtualDesktopCanvas")

    p_serve = sub.add_parser("serve", help="Start the live WebSocket Control Pill & Overlay HUD")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8765, help="HTTP/WebSocket port (default: 8765)")
    p_serve.add_argument("--no-mock", action="store_true", help="Disable embedded zero-key mock OpenAI endpoint")
    p_serve.add_argument("--virtual", action="store_true", help="Force VirtualDesktopCanvas display")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cmd = args.command or "doctor"

    if cmd == "presets":
        return cmd_presets()
    if cmd == "demo":
        return asyncio.run(cmd_demo())

    if args.preset == "builtin-mock":
        cfg = SkyConfig(preset="builtin-mock", mode=args.mode or "dry-run")
    elif args.preset:
        cfg = SkyConfig.from_preset(args.preset)
    else:
        cfg = SkyConfig.load()
    cfg = _apply_cli_overrides(cfg, args)

    if cmd == "doctor":
        return asyncio.run(cmd_doctor(cfg))
    if cmd == "run":
        return asyncio.run(cmd_run(cfg, args.instruction, args.yes, args.virtual))
    if cmd == "serve":
        if not args.preset and cfg.preset == "ollama":
            # Probe local Ollama quickly; if not running and mock is enabled, default HUD to builtin-mock
            pass
        return asyncio.run(cmd_serve(cfg, args.host, args.port, not args.no_mock, args.virtual))
    return 0


if __name__ == "__main__":
    sys.exit(main())
