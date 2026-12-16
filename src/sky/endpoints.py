"""Persistent Multi-Endpoint & Model Registry Extension for Sky.

Designed for seamless switching across multiple local-network OpenAI-compatible
servers (such as Nvidia DGX Spark running vLLM, NVIDIA NIM, Ollama, SGLang,
or llama.cpp), localhost endpoints, and cloud APIs.
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlparse, urlunparse

from sky.client import OpenAICompatClient
from sky.config import SkyConfig


DEFAULT_SCAN_PORTS: list[tuple[int, str]] = [
    (8000, "vLLM / NIM"),
    (8001, "vLLM / NIM Alt"),
    (11434, "Ollama"),
    (8080, "llama.cpp"),
    (1234, "LM Studio"),
    (30000, "SGLang"),
]

SAFE_PLACEHOLDER_KEYS: frozenset[str] = frozenset(
    {"", "EMPTY", "ollama", "lm-studio", "llamacpp", "local", "dgx", "local-test", "mock"}
)


def normalize_base_url(raw_url: str) -> str:
    """Normalize host/port/URL inputs into a canonical OpenAI `/v1` base URL."""
    raw = raw_url.strip().rstrip("/")
    if not raw:
        return ""
    if not raw.startswith(("http://", "https://")):
        raw = "http://" + raw
    parsed = urlparse(raw)
    path = parsed.path.rstrip("/")
    if not path:
        path = "/v1"
    elif not path.endswith("/v1") and "/v1/" not in (path + "/"):
        path = f"{path}/v1"
    return urlunparse((parsed.scheme, parsed.netloc, path, "", "", ""))


def slugify_endpoint_id(name: str) -> str:
    """Generate a clean lowercase `[a-z0-9-]` slug for an endpoint profile ID."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return slug or "endpoint"


def _dedupe_str_list(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        s = str(item).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _strip_host(raw_host: str) -> str:
    """Extract clean `hostname` or `[ipv6]` from a user-supplied host/URL string."""
    h = raw_host.strip()
    if h.startswith(("http://", "https://")):
        parsed = urlparse(h)
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            return f"[{host}]"
        return host
    h = h.split("/", 1)[0]
    if h.startswith("[") and "]" in h:
        return h[: h.index("]") + 1]
    if ":" in h and h.count(":") == 1:
        return h.split(":", 1)[0]
    return h


@dataclass
class EndpointProfile:
    id: str
    name: str
    base_url: str
    api_key: str = "EMPTY"
    models: list[str] = field(default_factory=list)
    default_model: str = ""
    decider_model: str = "local-rules"
    decider_endpoint_id: str = ""
    stt_base_url: str = ""
    tags: list[str] = field(default_factory=list)
    is_local: bool = True
    last_status: str = "unknown"  # "unknown" | "online" | "offline"
    last_latency_ms: float | None = None

    def resolve_api_key(self) -> str:
        """Resolve `$ENV_VAR` references cleanly without storing secrets in plaintext."""
        key = self.api_key.strip()
        if key.startswith("$") and len(key) > 1:
            return os.environ.get(key[1:], "")
        return self.api_key

    def public_dict(self) -> dict[str, Any]:
        d = asdict(self)
        raw_key = self.api_key.strip()
        if raw_key.startswith("$") or raw_key in SAFE_PLACEHOLDER_KEYS:
            d["api_key"] = raw_key
        else:
            d["api_key"] = "***"
        d["has_api_key"] = bool(self.resolve_api_key())
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EndpointProfile:
        raw_name = str(data.get("name") or data.get("id") or "Endpoint").strip()
        ep_id = slugify_endpoint_id(str(data.get("id") or raw_name))
        models = _dedupe_str_list([str(m) for m in (data.get("models") or [])])
        default_model = str(data.get("default_model") or "").strip()
        if default_model and default_model not in models:
            models.insert(0, default_model)
        if not default_model and models:
            default_model = models[0]
        raw_lat = data.get("last_latency_ms")
        return cls(
            id=ep_id,
            name=raw_name,
            base_url=normalize_base_url(str(data.get("base_url") or "")),
            api_key=str(data.get("api_key") if data.get("api_key") is not None else "EMPTY"),
            models=models,
            default_model=default_model,
            decider_model=str(data.get("decider_model") or "local-rules"),
            decider_endpoint_id=str(data.get("decider_endpoint_id") or ""),
            stt_base_url=normalize_base_url(str(data.get("stt_base_url") or "")) if data.get("stt_base_url") else "",
            tags=_dedupe_str_list([str(t) for t in (data.get("tags") or [])]),
            is_local=bool(data.get("is_local", True)),
            last_status=str(data.get("last_status") or "unknown"),
            last_latency_ms=float(raw_lat) if raw_lat is not None else None,
        )


def default_endpoints_path() -> Path:
    env_path = os.environ.get("SKY_ENDPOINTS_FILE", "").strip()
    if env_path:
        return Path(env_path).expanduser()
    return Path.home() / ".config" / "sky" / "endpoints.json"


class EndpointRegistry:
    """Persistent registry of named OpenAI-compatible endpoints and their models."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path: Path = Path(path).expanduser() if path else default_endpoints_path()
        self.active_endpoint_id: str = ""
        self.active_model: str = ""
        self._endpoints: dict[str, EndpointProfile] = {}
        self.load()

    def load(self) -> None:
        self._endpoints.clear()
        self.active_endpoint_id = ""
        self.active_model = ""
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return
        if not isinstance(data, dict):
            return
        self.active_endpoint_id = str(data.get("active_endpoint_id") or "")
        self.active_model = str(data.get("active_model") or "")
        for raw_ep in data.get("endpoints") or []:
            if isinstance(raw_ep, dict) and raw_ep.get("base_url"):
                prof = EndpointProfile.from_dict(raw_ep)
                self._endpoints[prof.id] = prof
        if self.active_endpoint_id and self.active_endpoint_id not in self._endpoints:
            self.active_endpoint_id = ""
            self.active_model = ""

    def save(self) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.export_dict()
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return self.path

    def export_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "active_endpoint_id": self.active_endpoint_id,
            "active_model": self.active_model,
            "endpoints": [asdict(ep) for ep in self._endpoints.values()],
        }

    def list_endpoints(self) -> list[EndpointProfile]:
        return list(self._endpoints.values())

    def get(self, endpoint_id: str) -> EndpointProfile | None:
        return self._endpoints.get(endpoint_id)

    def upsert(self, profile: EndpointProfile, persist: bool = True) -> EndpointProfile:
        profile.id = slugify_endpoint_id(profile.id or profile.name)
        profile.base_url = normalize_base_url(profile.base_url)
        if profile.stt_base_url:
            profile.stt_base_url = normalize_base_url(profile.stt_base_url)
        profile.models = _dedupe_str_list(profile.models)
        if profile.default_model and profile.default_model not in profile.models:
            profile.models.insert(0, profile.default_model)
        if not profile.default_model and profile.models:
            profile.default_model = profile.models[0]
        profile.tags = _dedupe_str_list(profile.tags)
        self._endpoints[profile.id] = profile
        if persist:
            self.save()
        return profile

    def remove(self, endpoint_id: str) -> bool:
        if endpoint_id not in self._endpoints:
            return False
        del self._endpoints[endpoint_id]
        if self.active_endpoint_id == endpoint_id:
            self.active_endpoint_id = ""
            self.active_model = ""
        self.save()
        return True

    def add_models(self, endpoint_id: str, models: list[str]) -> EndpointProfile:
        prof = self._endpoints.get(endpoint_id)
        if prof is None:
            raise KeyError(f"Unknown endpoint '{endpoint_id}'")
        prof.models = _dedupe_str_list([*prof.models, *models])
        if not prof.default_model and prof.models:
            prof.default_model = prof.models[0]
        self.save()
        return prof

    def remove_model(self, endpoint_id: str, model: str) -> EndpointProfile:
        prof = self._endpoints.get(endpoint_id)
        if prof is None:
            raise KeyError(f"Unknown endpoint '{endpoint_id}'")
        prof.models = [m for m in prof.models if m != model]
        if prof.default_model == model:
            prof.default_model = prof.models[0] if prof.models else ""
        if self.active_endpoint_id == endpoint_id and self.active_model == model:
            self.active_model = prof.default_model
        self.save()
        return prof

    def set_active(
        self,
        endpoint_id: str,
        model: str | None = None,
        decider_model: str | None = None,
    ) -> tuple[EndpointProfile, str]:
        prof = self._endpoints.get(endpoint_id)
        if prof is None:
            raise KeyError(f"Unknown endpoint '{endpoint_id}'")
        chosen_model = (model or "").strip() or prof.default_model or (prof.models[0] if prof.models else "")
        if chosen_model and chosen_model not in prof.models:
            prof.models.append(chosen_model)
        if chosen_model and not prof.default_model:
            prof.default_model = chosen_model
        if decider_model is not None and decider_model.strip():
            prof.decider_model = decider_model.strip()
        self.active_endpoint_id = prof.id
        self.active_model = chosen_model
        self.save()
        return prof, chosen_model

    def apply_to_config(
        self,
        cfg: SkyConfig,
        endpoint_id: str,
        model: str | None = None,
    ) -> tuple[EndpointProfile, str]:
        prof = self._endpoints.get(endpoint_id)
        if prof is None:
            raise KeyError(f"Unknown endpoint '{endpoint_id}'")
        chosen_model = (
            (model or "").strip()
            or (self.active_model if self.active_endpoint_id == endpoint_id and self.active_model else "")
            or prof.default_model
            or (prof.models[0] if prof.models else "")
        )
        cfg.active_endpoint_id = prof.id
        cfg.preset = f"endpoint:{prof.id}"
        cfg.base_url = prof.base_url
        cfg.api_key = prof.resolve_api_key()
        if chosen_model:
            cfg.planner_model = chosen_model
        cfg.decider_model = prof.decider_model or "local-rules"

        if prof.decider_endpoint_id and prof.decider_endpoint_id in self._endpoints:
            dec_ep = self._endpoints[prof.decider_endpoint_id]
            cfg.decider_base_url = dec_ep.base_url
            cfg.decider_api_key = dec_ep.resolve_api_key()
        else:
            cfg.decider_base_url = ""
            cfg.decider_api_key = ""

        if prof.stt_base_url:
            cfg.stt_base_url = prof.stt_base_url
        return prof, chosen_model

    async def _probe_profile(
        self,
        client: OpenAICompatClient,
        prof: EndpointProfile,
        sync_models: bool = True,
    ) -> dict[str, Any]:
        res = await client.probe_endpoint(base_url=prof.base_url, api_key=prof.resolve_api_key())
        prof.last_status = "online" if res.ok else "offline"
        prof.last_latency_ms = round(res.latency_ms, 1)
        if res.ok and sync_models and res.models:
            prof.models = _dedupe_str_list([*prof.models, *res.models])
            if not prof.default_model:
                prof.default_model = prof.models[0]
        return {
            "id": prof.id,
            "name": prof.name,
            "base_url": prof.base_url,
            "ok": res.ok,
            "status": prof.last_status,
            "latency_ms": prof.last_latency_ms,
            "discovered_models": res.models,
            "models": prof.models,
            "error": res.error,
        }

    async def probe_endpoint(
        self,
        client: OpenAICompatClient,
        endpoint_id: str,
        sync_models: bool = True,
    ) -> dict[str, Any]:
        prof = self._endpoints.get(endpoint_id)
        if prof is None:
            raise KeyError(f"Unknown endpoint '{endpoint_id}'")
        res = await self._probe_profile(client, prof, sync_models=sync_models)
        self.save()
        return res

    async def probe_all(
        self,
        client: OpenAICompatClient,
        sync_models: bool = True,
    ) -> list[dict[str, Any]]:
        profiles = self.list_endpoints()
        if not profiles:
            return []
        results = await asyncio.gather(
            *(self._probe_profile(client, prof, sync_models=sync_models) for prof in profiles)
        )
        self.save()
        return list(results)

    async def scan_host(
        self,
        client: OpenAICompatClient,
        host: str,
        name_prefix: str = "DGX Spark",
        ports: list[int] | None = None,
        api_key: str = "EMPTY",
        tags: list[str] | None = None,
    ) -> list[EndpointProfile]:
        clean_host = _strip_host(host)
        if not clean_host:
            raise ValueError("Host cannot be empty")

        port_labels = dict(DEFAULT_SCAN_PORTS)
        target_ports = ports if ports is not None else [p for p, _ in DEFAULT_SCAN_PORTS]
        base_tags = _dedupe_str_list(tags or ["dgx-spark", "lan"])
        resolved_key = os.environ.get(api_key[1:], "") if api_key.startswith("$") and len(api_key) > 1 else api_key

        async def _check(port: int) -> tuple[int, Any]:
            url = f"http://{clean_host}:{port}/v1"
            res = await client.probe_endpoint(base_url=url, api_key=resolved_key)
            return port, res

        checks = await asyncio.gather(*(_check(p) for p in target_ports))
        discovered: list[EndpointProfile] = []
        slug_prefix = slugify_endpoint_id(name_prefix)

        for port, res in checks:
            if not res.ok:
                continue
            label = port_labels.get(port, "OpenAI API")
            ep_id = f"{slug_prefix}-{port}"
            existing = self._endpoints.get(ep_id)
            models = _dedupe_str_list([*(existing.models if existing else []), *res.models])
            default_model = (
                existing.default_model
                if existing and existing.default_model
                else (models[0] if models else "")
            )
            prof = EndpointProfile(
                id=ep_id,
                name=f"{name_prefix} ({label} :{port})",
                base_url=f"http://{clean_host}:{port}/v1",
                api_key=api_key,
                models=models,
                default_model=default_model,
                decider_model=existing.decider_model if existing else "local-rules",
                decider_endpoint_id=existing.decider_endpoint_id if existing else "",
                stt_base_url=existing.stt_base_url if existing else "",
                tags=_dedupe_str_list([*base_tags, slugify_endpoint_id(label)]),
                is_local=True,
                last_status="online",
                last_latency_ms=round(res.latency_ms, 1),
            )
            self.upsert(prof, persist=False)
            discovered.append(prof)

        if discovered:
            self.save()
        return discovered

    def import_file(self, path: Path | str) -> list[EndpointProfile]:
        src = Path(path).expanduser()
        data = json.loads(src.read_text(encoding="utf-8"))
        raw_list = data.get("endpoints", []) if isinstance(data, dict) else data
        if not isinstance(raw_list, list):
            raise ValueError("Expected JSON object with 'endpoints' list or a JSON array of endpoints")
        imported: list[EndpointProfile] = []
        for item in raw_list:
            if isinstance(item, dict) and item.get("base_url"):
                prof = EndpointProfile.from_dict(item)
                self.upsert(prof, persist=False)
                imported.append(prof)
        if isinstance(data, dict) and data.get("active_endpoint_id"):
            act_id = str(data["active_endpoint_id"])
            if act_id in self._endpoints:
                self.set_active(act_id, model=str(data.get("active_model") or "") or None)
                return imported
        self.save()
        return imported
