"""Unified configuration & presets for cloud and local OpenAI-compatible APIs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import sys
from typing import Any


@dataclass(frozen=True)
class ProviderPreset:
    name: str
    label: str
    base_url: str
    planner_model: str
    decider_model: str
    stt_base_url: str
    stt_model: str
    env_key: str
    default_api_key: str
    is_local: bool
    notes: str


PRESETS: dict[str, ProviderPreset] = {
    "openai": ProviderPreset(
        name="openai",
        label="OpenAI Cloud API",
        base_url="https://api.openai.com/v1",
        planner_model="gpt-6.1-terra",
        decider_model="gpt-4o-mini",
        stt_base_url="https://api.openai.com/v1",
        stt_model="whisper-1",
        env_key="OPENAI_API_KEY",
        default_api_key="",
        is_local=False,
        notes="Official OpenAI API (supports gpt-6.1-terra, gpt-4o, etc.).",
    ),
    "openrouter": ProviderPreset(
        name="openrouter",
        label="OpenRouter (200+ Cloud & Open-Weight Models)",
        base_url="https://openrouter.ai/api/v1",
        planner_model="qwen/qwen2.5-vl-72b-instruct",
        decider_model="meta-llama/llama-3.3-70b-instruct",
        stt_base_url="http://127.0.0.1:8178/v1",
        stt_model="whisper-1",
        env_key="OPENROUTER_API_KEY",
        default_api_key="",
        is_local=False,
        notes="OpenAI-compatible router for OpenAI, Anthropic, Gemini, Qwen-VL, etc.",
    ),
    "ollama": ProviderPreset(
        name="ollama",
        label="Ollama (Local OpenAI-Compatible Server)",
        base_url="http://127.0.0.1:11434/v1",
        planner_model="qwen2.5vl:7b",
        decider_model="local-rules",
        stt_base_url="http://127.0.0.1:8178/v1",
        stt_model="whisper-1",
        env_key="OLLAMA_API_KEY",
        default_api_key="ollama",
        is_local=True,
        notes="100% local vision + planning via Ollama (also works with qwen3-vl:2b, gemma3, llava).",
    ),
    "lmstudio": ProviderPreset(
        name="lmstudio",
        label="LM Studio (Local GGUF/MLX Server)",
        base_url="http://127.0.0.1:1234/v1",
        planner_model="qwen2.5-vl-7b-instruct",
        decider_model="local-rules",
        stt_base_url="http://127.0.0.1:8178/v1",
        stt_model="whisper-1",
        env_key="LMSTUDIO_API_KEY",
        default_api_key="lm-studio",
        is_local=True,
        notes="Local OpenAI-compatible endpoint from LM Studio desktop or `lms server start`.",
    ),
    "vllm": ProviderPreset(
        name="vllm",
        label="vLLM (Self-Hosted GPU Inference)",
        base_url="http://127.0.0.1:8000/v1",
        planner_model="Qwen/Qwen2.5-VL-7B-Instruct",
        decider_model="local-rules",
        stt_base_url="http://127.0.0.1:8178/v1",
        stt_model="whisper-1",
        env_key="VLLM_API_KEY",
        default_api_key="EMPTY",
        is_local=True,
        notes="High-throughput self-hosted OpenAI-compatible vLLM server.",
    ),
    "llamacpp": ProviderPreset(
        name="llamacpp",
        label="llama.cpp (`llama-server`)",
        base_url="http://127.0.0.1:8080/v1",
        planner_model="local-vlm",
        decider_model="local-rules",
        stt_base_url="http://127.0.0.1:8178/v1",
        stt_model="whisper-1",
        env_key="LLAMACPP_API_KEY",
        default_api_key="llamacpp",
        is_local=True,
        notes="Lightweight C/C++ local OpenAI-compatible server + whisper.cpp on port 8178.",
    ),
    "dgx-spark": ProviderPreset(
        name="dgx-spark",
        label="Nvidia DGX Spark (LAN vLLM / NIM / Ollama)",
        base_url="http://dgx-spark.local:8000/v1",
        planner_model="Qwen/Qwen2.5-VL-72B-Instruct",
        decider_model="local-rules",
        stt_base_url="http://dgx-spark.local:8178/v1",
        stt_model="whisper-1",
        env_key="DGX_SPARK_API_KEY",
        default_api_key="EMPTY",
        is_local=True,
        notes="Local-network Nvidia DGX Spark OpenAI-compatible server (vLLM, NIM, SGLang, Ollama).",
    ),
}


def detect_platform() -> str:
    """Return normalized OS identifier: 'macos', 'windows', or 'linux'."""
    if sys.platform == "darwin":
        return "macos"
    if sys.platform.startswith("win"):
        return "windows"
    return "linux"


def primary_modifier(platform_name: str | None = None) -> str:
    """Return 'command' on macOS and 'ctrl' on Windows/Linux."""
    plat = platform_name or detect_platform()
    return "command" if plat == "macos" else "ctrl"


@dataclass
class SkyConfig:
    preset: str = "ollama"
    active_endpoint_id: str = ""
    base_url: str = "http://127.0.0.1:11434/v1"
    api_key: str = "ollama"
    planner_model: str = "qwen2.5vl:7b"

    # Optional dedicated fast-decider OpenAI-compatible endpoint ("local-rules" uses 0ms code rules)
    decider_model: str = "local-rules"
    decider_base_url: str = ""
    decider_api_key: str = ""
    decider_timeout_ms: int = 900

    # OpenAI-compatible /v1/audio/transcriptions endpoint (cloud Whisper or local whisper.cpp)
    stt_base_url: str = "http://127.0.0.1:8178/v1"
    stt_api_key: str = "local"
    stt_model: str = "whisper-1"
    stt_language: str = ""

    # Execution & UX controls (mirrors and extends Skydive controls)
    mode: str = "dry-run"  # "dry-run" | "guide-only" | "live"
    action_speed: str = "balanced"  # "deliberate" | "balanced" | "fast"
    custom_instructions: str = ""
    vision_enabled: bool = True
    max_frame_width: int = 1280
    jpeg_quality: int = 75
    dhash_threshold: int = 3  # Hamming distance threshold for perceptual frame delta gating

    # Privacy & Preemption
    excluded_window_keywords: list[str] = field(
        default_factory=lambda: [
            "1password",
            "bitwarden",
            "keepass",
            "keychain access",
            "lastpass",
            "private browsing",
            "incognito",
        ]
    )
    mouse_takeover_px: int = 6
    double_esc_window_ms: int = 1000
    confirmation_timeout_s: int = 15

    @classmethod
    def from_preset(cls, preset_name: str, **overrides: Any) -> SkyConfig:
        key = preset_name.lower().strip()
        if key not in PRESETS:
            raise ValueError(
                f"Unknown preset '{preset_name}'. Available presets: {', '.join(PRESETS)}"
            )
        p = PRESETS[key]
        api_key = (
            os.environ.get("SKY_API_KEY")
            or os.environ.get(p.env_key)
            or os.environ.get("OPENAI_API_KEY")
            or p.default_api_key
        )
        cfg = cls(
            preset=p.name,
            base_url=os.environ.get("SKY_BASE_URL", p.base_url),
            api_key=api_key,
            planner_model=os.environ.get("SKY_PLANNER_MODEL", p.planner_model),
            decider_model=os.environ.get("SKY_DECIDER_MODEL", p.decider_model),
            decider_base_url=os.environ.get("SKY_DECIDER_BASE_URL", ""),
            decider_api_key=os.environ.get("SKY_DECIDER_API_KEY", ""),
            stt_base_url=os.environ.get("SKY_STT_BASE_URL", p.stt_base_url),
            stt_api_key=os.environ.get("SKY_STT_API_KEY", api_key or "local"),
            stt_model=os.environ.get("SKY_STT_MODEL", p.stt_model),
            mode=os.environ.get("SKY_MODE", "dry-run"),
            action_speed=os.environ.get("SKY_ACTION_SPEED", "balanced"),
            custom_instructions=os.environ.get("SKY_CUSTOM_INSTRUCTIONS", ""),
        )
        for k, v in overrides.items():
            if v is not None and hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg

    @classmethod
    def load(cls, path: Path | None = None) -> SkyConfig:
        target = path or (Path.home() / ".config" / "sky" / "config.json")
        preset_env = os.environ.get("SKY_PRESET", "ollama")
        cfg = cls.from_preset(preset_env if preset_env in PRESETS else "ollama")
        if target.exists():
            data = json.loads(target.read_text(encoding="utf-8"))
            if "preset" in data and data["preset"] in PRESETS:
                cfg = cls.from_preset(data["preset"])
            for k, v in data.items():
                if hasattr(cfg, k) and v is not None:
                    setattr(cfg, k, v)
        return cfg

    def save(self, path: Path | None = None) -> Path:
        target = path or (Path.home() / ".config" / "sky" / "config.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        # Never persist cloud secrets in plaintext config files
        if not PRESETS.get(self.preset, PRESETS["ollama"]).is_local:
            payload["api_key"] = ""
            payload["decider_api_key"] = ""
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    def effective_decider_url(self) -> str:
        return (self.decider_base_url or self.base_url).rstrip("/")

    def effective_decider_key(self) -> str:
        return self.decider_api_key or self.api_key

    def action_delay_seconds(self) -> float:
        return {
            "deliberate": 0.45,
            "balanced": 0.15,
            "fast": 0.02,
        }.get(self.action_speed, 0.15)

    def public_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["has_api_key"] = bool(self.api_key)
        d["api_key"] = (
            "***"
            if self.api_key
            and self.api_key not in ("ollama", "lm-studio", "EMPTY", "llamacpp", "local", "dgx", "local-test", "mock")
            else self.api_key
        )
        d["decider_api_key"] = "***" if self.decider_api_key else ""
        d["platform"] = detect_platform()
        return d
