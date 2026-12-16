"""Command-line interface for Sky (`sky-agent`).

Commands:
- `sky presets`   : List built-in cloud & local OpenAI-compatible presets
- `sky endpoints` : Manage multiple LAN / DGX Spark / localhost / cloud OpenAI endpoints & models
- `sky doctor`    : Inspect OS display/driver readiness and probe the active OpenAI-compatible endpoint
- `sky run`       : Run a single spoken/typed instruction via Tier-0 reflex or OpenAI-compatible streaming planner
- `sky demo`      : Run an end-to-end zero-key offline walkthrough against the built-in OpenAI SSE simulator
- `sky serve`     : Launch the real-time Skydive-style Control Pill & Annotated Desktop Studio over HTTP/WebSocket
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import json
import sys

from aiohttp import web

from sky.capture import has_hardware_display
from sky.client import OpenAICompatClient
from sky.config import PRESETS, SkyConfig, detect_platform
from sky.endpoints import EndpointProfile, EndpointRegistry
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
    print(f"{'PRESET':<12} {'SCOPE':<7} {'BASE URL':<36} {'DEFAULT PLANNER MODEL'}")
    print("-" * 88)
    for key, p in PRESETS.items():
        scope = "Local" if p.is_local else "Cloud"
        print(f"{key:<12} {scope:<7} {p.base_url:<36} {p.planner_model}")
    print("\nTip: Save & swap multiple LAN/DGX Spark endpoints with `sky endpoints scan <host>` or `sky endpoints add`.")
    return 0


def _print_endpoints_table(registry: EndpointRegistry) -> None:
    endpoints = registry.list_endpoints()
    if not endpoints:
        print(f"No saved endpoints in {registry.path}.")
        print("Try: `sky endpoints scan dgx-spark.local` or `sky endpoints add \"DGX vLLM\" http://dgx-spark.local:8000/v1`")
        return

    print(f"Saved Endpoints ({registry.path}):\n")
    print(f"{'ACT':<3} {'ID':<20} {'STATUS':<15} {'BASE URL':<34} {'ACTIVE/DEFAULT MODEL'} (TOTAL)")
    print("-" * 104)
    for ep in endpoints:
        is_act = ep.id == registry.active_endpoint_id
        mark = "*" if is_act else " "
        lat = f" {ep.last_latency_ms:.0f}ms" if ep.last_latency_ms is not None else ""
        status = f"{ep.last_status}{lat}"
        model_shown = (
            registry.active_model
            if is_act and registry.active_model
            else (ep.default_model or (ep.models[0] if ep.models else "-"))
        )
        print(f" {mark}  {ep.id:<20} {status:<15} {ep.base_url:<34} {model_shown} ({len(ep.models)})")


async def cmd_endpoints(args: argparse.Namespace, registry: EndpointRegistry) -> int:
    action = getattr(args, "ep_action", None) or "list"

    if action == "list":
        _print_endpoints_table(registry)
        return 0

    if action == "add":
        models: list[str] = []
        for item in getattr(args, "model", None) or []:
            models.extend([m.strip() for m in item.split(",") if m.strip()])
        tags: list[str] = []
        for item in getattr(args, "tag", None) or []:
            tags.extend([t.strip() for t in item.split(",") if t.strip()])
        prof = EndpointProfile(
            id=getattr(args, "id", None) or "",
            name=args.name,
            base_url=args.base_url,
            api_key=getattr(args, "api_key", "EMPTY"),
            models=models,
            default_model=models[0] if models else "",
            decider_model=getattr(args, "decider", "local-rules"),
            decider_endpoint_id=getattr(args, "decider_endpoint", "") or "",
            stt_base_url=getattr(args, "stt_url", "") or "",
            tags=tags,
            is_local=not args.base_url.startswith("https://api.openai.com"),
        )
        prof = registry.upsert(prof)
        if not getattr(args, "no_probe", False):
            client = OpenAICompatClient(SkyConfig())
            try:
                res = await registry.probe_endpoint(client, prof.id, sync_models=True)
                status_msg = (
                    f"online ({res['latency_ms']} ms, {len(res['discovered_models'])} models)"
                    if res["ok"]
                    else f"offline ({res['error']})"
                )
            finally:
                await client.aclose()
        else:
            status_msg = "not probed"

        if getattr(args, "activate", False):
            prof, chosen = registry.set_active(prof.id)
            print(f"Added & activated '{prof.id}' ({prof.base_url}, model={chosen}) [{status_msg}]")
        else:
            print(f"Saved endpoint '{prof.id}' ({prof.base_url}) [{status_msg}]")
        return 0

    if action == "add-model":
        try:
            prof = registry.add_models(args.endpoint_id, args.models)
        except KeyError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(f"Updated '{prof.id}' models ({len(prof.models)}): {', '.join(prof.models)}")
        return 0

    if action == "remove-model":
        try:
            prof = registry.remove_model(args.endpoint_id, args.model_name)
        except KeyError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(f"Updated '{prof.id}' models ({len(prof.models)}): {', '.join(prof.models)}")
        return 0

    if action == "use":
        try:
            prof, chosen = registry.set_active(args.endpoint_id, model=getattr(args, "model", None))
        except KeyError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(f"Active endpoint set to '{prof.id}' ({prof.base_url}) | model: {chosen or '(default)'}")
        return 0

    if action == "remove":
        ok = registry.remove(args.endpoint_id)
        if not ok:
            print(f"Unknown endpoint '{args.endpoint_id}'", file=sys.stderr)
            return 1
        print(f"Removed endpoint '{args.endpoint_id}'")
        return 0

    if action == "probe":
        client = OpenAICompatClient(SkyConfig())
        try:
            target_id = getattr(args, "endpoint_id", None)
            if target_id:
                try:
                    results = [await registry.probe_endpoint(client, target_id, sync_models=True)]
                except KeyError as exc:
                    print(f"Error: {exc}", file=sys.stderr)
                    return 1
            else:
                results = await registry.probe_all(client, sync_models=True)
        finally:
            await client.aclose()

        if not results:
            print("No endpoints registered to probe.")
            return 0
        for r in results:
            if r["ok"]:
                preview = ", ".join(r["models"][:5]) or "(no models listed)"
                print(f"[ONLINE ] {r['id']:<20} {r['latency_ms']:>6.1f} ms  {r['base_url']} -> {preview}")
            else:
                print(f"[OFFLINE] {r['id']:<20} {r['base_url']} -> {r['error']}")
        return 0

    if action == "scan":
        raw_ports = getattr(args, "ports", None)
        ports = [int(p.strip()) for p in raw_ports.split(",") if p.strip()] if raw_ports else None
        client = OpenAICompatClient(SkyConfig())
        try:
            found = await registry.scan_host(
                client,
                host=args.host,
                name_prefix=getattr(args, "name_prefix", "DGX Spark"),
                ports=ports,
                api_key=getattr(args, "api_key", "EMPTY"),
            )
        finally:
            await client.aclose()

        if not found:
            print(f"No OpenAI-compatible endpoints responded on '{args.host}'.")
            return 1
        for ep in found:
            preview = ", ".join(ep.models[:4]) or "(no models listed)"
            print(f"[FOUND] {ep.id:<20} {ep.base_url:<34} ({ep.last_latency_ms} ms) -> {preview}")
        if getattr(args, "activate", False):
            prof, chosen = registry.set_active(found[0].id)
            print(f"Activated '{prof.id}' (model: {chosen})")
        return 0

    if action == "import":
        imported = registry.import_file(args.file)
        print(f"Imported {len(imported)} endpoints into {registry.path}.")
        _print_endpoints_table(registry)
        return 0

    if action == "export":
        print(json.dumps(registry.export_dict(), indent=2))
        return 0

    return 0


async def _run_doctor_checks(cfg: SkyConfig, use_virtual: bool) -> int:
    plat = detect_platform()
    hw_disp = has_hardware_display()
    print("=== Sky Environment & OpenAI-Compatible Endpoint Check ===")
    print(f"Operating System : {plat}")
    print(f"Hardware Display : {'Detected' if hw_disp else 'Headless (using VirtualDesktopCanvas)'}")
    print(f"Active Preset    : {cfg.preset}")
    if cfg.active_endpoint_id:
        print(f"Active Endpoint  : {cfg.active_endpoint_id}")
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
                "                   built-in simulator, or use `sky endpoints scan <dgx-host>` / `--preset openai`."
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
    registry: EndpointRegistry,
    host: str,
    port: int,
    with_mock: bool,
    virtual: bool,
    real_screen: bool = False,
    explicit_preset: bool = False,
    explicit_base_url: bool = False,
) -> int:
    use_virtual = virtual or (cfg.preset == "builtin-mock" and not real_screen)

    if (
        not explicit_preset
        and not explicit_base_url
        and not cfg.active_endpoint_id
        and cfg.preset == "ollama"
        and with_mock
    ):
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
        registry=registry,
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
        help="Provider preset (openai, openrouter, ollama, lmstudio, vllm, llamacpp, dgx-spark, builtin-mock)",
    )
    parser.add_argument("--endpoint", default=dflt, help="Saved endpoint profile ID from `sky endpoints`")
    parser.add_argument("--endpoints-file", default=dflt, help="Path to multi-endpoint JSON registry file")
    parser.add_argument("--base-url", default=dflt, help="OpenAI-compatible /v1 base URL")
    parser.add_argument("--api-key", default=dflt, help="Bearer API key (use 'ollama' or 'EMPTY' for local servers)")
    parser.add_argument("--model", default=dflt, help="Planner VLM/LLM model ID")
    parser.add_argument("--decider", default=dflt, help="Fast decider model ID or 'local-rules'")
    parser.add_argument("--mode", choices=["dry-run", "guide-only", "live"], default=dflt, help="Execution mode")
    parser.add_argument("--speed", choices=["deliberate", "balanced", "fast"], default=dflt, help="Cursor/action speed")


def _add_endpoints_subparser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_ep = sub.add_parser("endpoints", help="Manage multiple LAN / DGX Spark / local / cloud OpenAI endpoints")
    p_ep.add_argument("--endpoints-file", default=argparse.SUPPRESS, help="Path to multi-endpoint JSON registry")
    ep_sub = p_ep.add_subparsers(dest="ep_action")

    p_list = ep_sub.add_parser("list", help="List saved endpoints and their models")
    p_list.add_argument("--endpoints-file", default=argparse.SUPPRESS)

    p_add = ep_sub.add_parser("add", help="Add or update a named OpenAI-compatible endpoint")
    p_add.add_argument("name", help="Human-readable name (e.g. 'DGX Spark vLLM')")
    p_add.add_argument("base_url", help="Endpoint URL or host:port (auto-normalized to /v1)")
    p_add.add_argument("--id", default=None, help="Explicit profile slug ID")
    p_add.add_argument("--model", action="append", default=None, help="Model ID (repeatable or comma-separated)")
    p_add.add_argument("--api-key", default="EMPTY", help="API key or '$ENV_VAR' (default: EMPTY)")
    p_add.add_argument("--decider", default="local-rules", help="Safety decider model (default: local-rules)")
    p_add.add_argument("--decider-endpoint", default="", help="Optional separate endpoint ID for safety decider")
    p_add.add_argument("--stt-url", default="", help="Optional Whisper STT endpoint base URL")
    p_add.add_argument("--tag", action="append", default=None, help="Tag (repeatable)")
    p_add.add_argument("--no-probe", action="store_true", help="Skip /v1/models auto-discovery probe")
    p_add.add_argument("--activate", action="store_true", help="Immediately switch Sky to this endpoint")
    p_add.add_argument("--endpoints-file", default=argparse.SUPPRESS)

    p_am = ep_sub.add_parser("add-model", help="Register one or more model IDs on a saved endpoint")
    p_am.add_argument("endpoint_id", help="Endpoint ID")
    p_am.add_argument("models", nargs="+", help="Model IDs to register")
    p_am.add_argument("--endpoints-file", default=argparse.SUPPRESS)

    p_rm = ep_sub.add_parser("remove-model", help="Remove a model ID from a saved endpoint")
    p_rm.add_argument("endpoint_id", help="Endpoint ID")
    p_rm.add_argument("model_name", help="Model ID to remove")
    p_rm.add_argument("--endpoints-file", default=argparse.SUPPRESS)

    p_use = ep_sub.add_parser("use", help="Switch active endpoint and optional model immediately")
    p_use.add_argument("endpoint_id", help="Endpoint ID")
    p_use.add_argument("--model", default=None, help="Model ID on that endpoint")
    p_use.add_argument("--endpoints-file", default=argparse.SUPPRESS)

    p_del = ep_sub.add_parser("remove", help="Remove a saved endpoint profile")
    p_del.add_argument("endpoint_id", help="Endpoint ID")
    p_del.add_argument("--endpoints-file", default=argparse.SUPPRESS)

    p_pr = ep_sub.add_parser("probe", help="Probe one or all saved endpoints and sync models")
    p_pr.add_argument("endpoint_id", nargs="?", default=None, help="Optional endpoint ID (default: probe all)")
    p_pr.add_argument("--endpoints-file", default=argparse.SUPPRESS)

    p_scan = ep_sub.add_parser("scan", help="Scan a LAN host (e.g. dgx-spark.local) for live OpenAI ports")
    p_scan.add_argument("host", help="Hostname or IP address (e.g. dgx-spark.local or 192.168.1.50)")
    p_scan.add_argument("--name-prefix", default="DGX Spark", help="Display prefix for discovered endpoints")
    p_scan.add_argument("--ports", default=None, help="Comma-separated ports (default: 8000,8001,11434,8080,1234,30000)")
    p_scan.add_argument("--api-key", default="EMPTY", help="API key or '$ENV_VAR' (default: EMPTY)")
    p_scan.add_argument("--activate", action="store_true", help="Activate the first discovered endpoint")
    p_scan.add_argument("--endpoints-file", default=argparse.SUPPRESS)

    p_imp = ep_sub.add_parser("import", help="Import endpoint profiles from a JSON file")
    p_imp.add_argument("file", help="Path to JSON file")
    p_imp.add_argument("--endpoints-file", default=argparse.SUPPRESS)

    p_exp = ep_sub.add_parser("export", help="Print current multi-endpoint registry as JSON")
    p_exp.add_argument("--endpoints-file", default=argparse.SUPPRESS)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sky",
        description="Sky: Cross-platform clean-room computer-use agent for any OpenAI-compatible cloud or local AI.",
    )
    _add_common_options(parser, suppress_defaults=False)

    sub = parser.add_subparsers(dest="command")
    sub.add_parser("presets", help="List cloud and local OpenAI-compatible provider presets")
    sub.add_parser("demo", help="Run zero-key end-to-end walkthrough using embedded OpenAI SSE simulator")
    _add_endpoints_subparser(sub)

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

    registry = EndpointRegistry(path=getattr(args, "endpoints_file", None))
    if cmd == "endpoints":
        return asyncio.run(cmd_endpoints(args, registry))

    preset_arg = getattr(args, "preset", None)
    endpoint_arg = getattr(args, "endpoint", None)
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

    if endpoint_arg:
        try:
            registry.apply_to_config(cfg, endpoint_arg, model=model_arg)
        except KeyError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    elif (
        not preset_arg
        and not base_url_arg
        and registry.active_endpoint_id
        and registry.get(registry.active_endpoint_id) is not None
    ):
        registry.apply_to_config(cfg, registry.active_endpoint_id, model=model_arg)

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
                registry,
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
