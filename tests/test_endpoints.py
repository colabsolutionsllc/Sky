"""Tests for Multi-Endpoint & Model Registry Extension (LAN/DGX Spark scanning, CLI, and HUD API)."""

from __future__ import annotations

import json
from pathlib import Path

from aiohttp import ClientSession, web
import pytest

from sky.cli import main as cli_main
from sky.client import OpenAICompatClient
from sky.config import SkyConfig
from sky.endpoints import EndpointProfile, EndpointRegistry, normalize_base_url, slugify_endpoint_id
from sky.mock_openai import create_mock_openai_app
from sky.server import SkyHUDServer
from sky.session import SkySession


def _make_custom_openai_app(models: list[str]) -> web.Application:
    """Create a lightweight OpenAI-compatible server exposing custom model IDs."""
    app = create_mock_openai_app(chunk_delay_s=0.01)

    async def handle_models(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "object": "list",
                "data": [{"id": m, "object": "model", "owned_by": "dgx-spark"} for m in models],
            }
        )

    # Override /v1/models cleanly by inserting a fresh route resource
    app2 = web.Application()
    app2.router.add_get("/v1/models", handle_models)
    for r in app.router.routes():
        if r.resource and r.resource.canonical != "/v1/models":
            app2.router.add_route(r.method, r.resource.canonical, r.handler)
    return app2


def test_url_normalization_slugs_and_secret_masking(monkeypatch: pytest.MonkeyPatch) -> None:
    assert normalize_base_url("dgx-spark.local:8000") == "http://dgx-spark.local:8000/v1"
    assert normalize_base_url("http://192.168.1.50:11434/") == "http://192.168.1.50:11434/v1"
    assert normalize_base_url("https://api.example.com/v1/") == "https://api.example.com/v1"
    assert normalize_base_url("http://host:8000/proxy/v1") == "http://host:8000/proxy/v1"
    assert slugify_endpoint_id("Nvidia DGX Spark (vLLM :8000)") == "nvidia-dgx-spark-vllm-8000"

    monkeypatch.setenv("DGX_TEST_SECRET", "super-token-123")
    prof_env = EndpointProfile(
        id="dgx",
        name="DGX",
        base_url="http://dgx:8000/v1",
        api_key="$DGX_TEST_SECRET",
    )
    assert prof_env.resolve_api_key() == "super-token-123"
    assert prof_env.public_dict()["api_key"] == "$DGX_TEST_SECRET"
    assert prof_env.public_dict()["has_api_key"] is True

    prof_raw = EndpointProfile(
        id="cloud",
        name="Cloud",
        base_url="https://api.openai.com/v1",
        api_key="sk-live-secret",
    )
    assert prof_raw.public_dict()["api_key"] == "***"


def test_registry_persistence_models_and_cross_endpoint_decider(tmp_path: Path) -> None:
    reg_file = tmp_path / "endpoints.json"
    reg = EndpointRegistry(path=reg_file)

    reg.upsert(
        EndpointProfile(
            id="dgx-decider",
            name="DGX Fast Decider",
            base_url="http://10.0.0.50:8001/v1",
            api_key="EMPTY",
            models=["Qwen/Qwen3-4B-Instruct"],
        )
    )
    reg.upsert(
        EndpointProfile(
            id="dgx-vllm",
            name="DGX vLLM",
            base_url="10.0.0.50:8000",
            api_key="EMPTY",
            models=["Qwen/Qwen2.5-VL-72B-Instruct"],
            decider_model="Qwen/Qwen3-4B-Instruct",
            decider_endpoint_id="dgx-decider",
            stt_base_url="10.0.0.50:8178",
        )
    )
    reg.add_models("dgx-vllm", ["Qwen/Qwen2.5-VL-32B-Instruct", "Qwen/Qwen2.5-VL-72B-Instruct"])
    reg.set_active("dgx-vllm", model="Qwen/Qwen2.5-VL-32B-Instruct")

    # Reload from disk
    reg2 = EndpointRegistry(path=reg_file)
    assert reg2.active_endpoint_id == "dgx-vllm"
    assert reg2.active_model == "Qwen/Qwen2.5-VL-32B-Instruct"
    vllm = reg2.get("dgx-vllm")
    assert vllm is not None
    assert vllm.models == ["Qwen/Qwen2.5-VL-72B-Instruct", "Qwen/Qwen2.5-VL-32B-Instruct"]
    assert vllm.stt_base_url == "http://10.0.0.50:8178/v1"

    cfg = SkyConfig()
    reg2.apply_to_config(cfg, "dgx-vllm")
    assert cfg.active_endpoint_id == "dgx-vllm"
    assert cfg.base_url == "http://10.0.0.50:8000/v1"
    assert cfg.planner_model == "Qwen/Qwen2.5-VL-32B-Instruct"
    assert cfg.decider_base_url == "http://10.0.0.50:8001/v1"
    assert cfg.decider_model == "Qwen/Qwen3-4B-Instruct"
    assert cfg.stt_base_url == "http://10.0.0.50:8178/v1"

    reg2.remove_model("dgx-vllm", "Qwen/Qwen2.5-VL-32B-Instruct")
    assert reg2.active_model == "Qwen/Qwen2.5-VL-72B-Instruct"
    assert reg2.remove("dgx-vllm") is True
    assert reg2.active_endpoint_id == ""


@pytest.mark.asyncio
async def test_multi_endpoint_scan_probe_and_hud_api(tmp_path: Path) -> None:
    # Spin up two simultaneous LAN-style OpenAI servers (simulating DGX Spark vLLM + Ollama)
    app_a = _make_custom_openai_app(["Qwen/Qwen2.5-VL-72B-Instruct", "nvidia/Llama-3.1-Nemotron-70B"])
    app_b = _make_custom_openai_app(["gemma4:27b", "qwen2.5vl:32b"])

    run_a = web.AppRunner(app_a)
    run_b = web.AppRunner(app_b)
    await run_a.setup()
    await run_b.setup()
    site_a = web.TCPSite(run_a, "127.0.0.1", 0)
    site_b = web.TCPSite(run_b, "127.0.0.1", 0)
    await site_a.start()
    await site_b.start()
    port_a = site_a._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    port_b = site_b._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

    reg_file = tmp_path / "cli_endpoints.json"
    client = OpenAICompatClient(SkyConfig())

    try:
        # 1. Host scan discovers both live OpenAI-compatible ports concurrently
        reg = EndpointRegistry(path=reg_file)
        discovered = await reg.scan_host(
            client,
            host="127.0.0.1",
            name_prefix="DGX Spark",
            ports=[port_a, port_b],
        )
        assert len(discovered) == 2
        assert any("Qwen/Qwen2.5-VL-72B-Instruct" in ep.models for ep in discovered)
        assert any("gemma4:27b" in ep.models for ep in discovered)

        # 2. HUD Server REST API tests for multi-endpoint management & 1-click swapping
        cfg = SkyConfig(preset="builtin-mock", mode="live")
        session = SkySession(config=cfg, force_virtual=True)
        hud = SkyHUDServer(
            session=session,
            mock_url=f"http://127.0.0.1:{port_a}/v1",
            registry=reg,
            cli_force_virtual=True,
        )
        hud_runner = web.AppRunner(hud.create_app())
        await hud_runner.setup()
        hud_site = web.TCPSite(hud_runner, "127.0.0.1", 0)
        await hud_site.start()
        hud_port = hud_site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        base = f"http://127.0.0.1:{hud_port}"

        async with ClientSession() as http:
            # List endpoints
            r_list = await http.get(f"{base}/api/endpoints")
            assert r_list.status == 200
            eps = (await r_list.json())["endpoints"]
            assert len(eps) == 2

            # Activate endpoint B with gemma4:27b in 1 click
            ep_b_id = f"dgx-spark-{port_b}"
            r_act = await http.post(f"{base}/api/endpoints/{ep_b_id}/activate", json={"model": "gemma4:27b"})
            assert r_act.status == 200
            act_data = await r_act.json()
            assert act_data["config"]["active_endpoint_id"] == ep_b_id
            assert act_data["config"]["planner_model"] == "gemma4:27b"
            assert act_data["config"]["base_url"] == f"http://127.0.0.1:{port_b}/v1"

            # Add custom model via REST
            r_mod = await http.post(f"{base}/api/endpoints/{ep_b_id}/models", json={"add": ["gemma4:12b"]})
            assert r_mod.status == 200
            assert "gemma4:12b" in (await r_mod.json())["endpoint"]["models"]

            # Probe all concurrently
            r_probe = await http.post(f"{base}/api/endpoints/probe-all", json={})
            assert r_probe.status == 200
            pr_json = await r_probe.json()
            assert all(item["ok"] for item in pr_json["results"])

            # Upsert a manual endpoint via POST /api/endpoints
            r_up = await http.post(
                f"{base}/api/endpoints",
                json={
                    "id": "manual-dgx",
                    "name": "Manual DGX",
                    "base_url": f"127.0.0.1:{port_a}",
                    "models": "custom-vl-1",
                    "probe": True,
                    "activate": True,
                },
            )
            assert r_up.status == 200
            up_json = await r_up.json()
            assert up_json["endpoint"]["id"] == "manual-dgx"
            assert "Qwen/Qwen2.5-VL-72B-Instruct" in up_json["endpoint"]["models"]

            # Delete manual endpoint
            r_del = await http.delete(f"{base}/api/endpoints/manual-dgx")
            assert r_del.status == 200

            # Scan via HTTP /api/endpoints/scan
            r_scan = await http.post(
                f"{base}/api/endpoints/scan",
                json={"host": "127.0.0.1", "name_prefix": "Rack Node", "ports": [port_a]},
            )
            assert r_scan.status == 200
            assert len((await r_scan.json())["discovered"]) == 1

        await hud_runner.cleanup()
        await session.aclose()
    finally:
        await client.aclose()
        await run_a.cleanup()
        await run_b.cleanup()


def test_sky_endpoints_cli_and_example_import(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli_reg = tmp_path / "cli_only.json"
    assert cli_main([
        "--endpoints-file",
        str(cli_reg),
        "endpoints",
        "add",
        "DGX One",
        "192.168.1.99:8000",
        "--model",
        "qwen2.5vl:72b",
        "--no-probe",
        "--activate",
    ]) == 0
    assert cli_main(["endpoints", "add-model", "dgx-one", "gemma4:27b", "--endpoints-file", str(cli_reg)]) == 0
    assert cli_main(["endpoints", "use", "dgx-one", "--model", "gemma4:27b", "--endpoints-file", str(cli_reg)]) == 0
    assert cli_main(["endpoints", "list", "--endpoints-file", str(cli_reg)]) == 0
    out = capsys.readouterr().out
    assert "dgx-one" in out and "gemma4:27b" in out

    # Validate bundled example JSON loads cleanly
    example_path = Path(__file__).resolve().parent.parent / "examples" / "dgx-spark.endpoints.json"
    assert example_path.is_file()
    imported = EndpointRegistry(path=tmp_path / "imported.json").import_file(example_path)
    assert len(imported) == 4
    data = json.loads(example_path.read_text(encoding="utf-8"))
    assert data["active_endpoint_id"] == "dgx-vllm"
