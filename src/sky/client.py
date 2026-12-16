"""Zero-SDK async OpenAI-compatible streaming client (Cloud & Local AI).

Compatible with:
- OpenAI Cloud API (`https://api.openai.com/v1`, e.g. `gpt-6.1-terra`, `gpt-4o`)
- OpenRouter (`https://openrouter.ai/api/v1`)
- Ollama (`http://127.0.0.1:11434/v1`)
- LM Studio (`http://127.0.0.1:1234/v1`)
- vLLM (`http://127.0.0.1:8000/v1`)
- llama.cpp `llama-server` (`http://127.0.0.1:8080/v1`)
- OpenAI Whisper & `whisper.cpp` `/v1/audio/transcriptions`
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
import json
import time
from typing import Any

import httpx

from sky.config import SkyConfig
from sky.dsl import DSL_SYSTEM_PROMPT


@dataclass
class EndpointProbeResult:
    ok: bool
    base_url: str
    latency_ms: float
    models: list[str]
    error: str = ""


class OpenAICompatClient:
    """Async HTTP/SSE client speaking standard OpenAI `/v1/*` endpoints."""

    def __init__(self, config: SkyConfig, http_client: httpx.AsyncClient | None = None) -> None:
        self.config = config
        self._external_client = http_client is not None
        self._client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(connect=5.0, read=120.0, write=15.0, pool=5.0)
        )

    async def aclose(self) -> None:
        if not self._external_client:
            await self._client.aclose()

    def _headers(self, api_key: str) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream, application/json",
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    async def probe_endpoint(self, base_url: str | None = None, api_key: str | None = None) -> EndpointProbeResult:
        url = (base_url or self.config.base_url).rstrip("/") + "/models"
        key = self.config.api_key if api_key is None else api_key
        t0 = time.perf_counter()
        try:
            resp = await self._client.get(
                url,
                headers={"Authorization": f"Bearer {key}"} if key else {},
                timeout=3.5,
            )
            elapsed = (time.perf_counter() - t0) * 1000.0
            if resp.status_code >= 400:
                return EndpointProbeResult(
                    ok=False,
                    base_url=url,
                    latency_ms=elapsed,
                    models=[],
                    error=f"HTTP {resp.status_code}: {resp.text[:160]}",
                )
            data = resp.json()
            raw_models = data.get("data", []) if isinstance(data, dict) else []
            names = [str(m.get("id", "")) for m in raw_models if isinstance(m, dict) and m.get("id")]
            return EndpointProbeResult(ok=True, base_url=url, latency_ms=elapsed, models=names)
        except Exception as exc:  # noqa: BLE001
            elapsed = (time.perf_counter() - t0) * 1000.0
            return EndpointProbeResult(
                ok=False,
                base_url=url,
                latency_ms=elapsed,
                models=[],
                error=str(exc),
            )

    def _build_messages(
        self,
        instruction: str,
        platform_name: str,
        window_context: str,
        frame_jpeg_b64: str | None,
        history: list[str] | None = None,
        include_image: bool = True,
    ) -> list[dict[str, Any]]:
        custom = (
            f"Custom user preferences: {self.config.custom_instructions}"
            if self.config.custom_instructions
            else ""
        )
        sys_prompt = DSL_SYSTEM_PROMPT.format(
            platform=platform_name,
            window_context=window_context or "Desktop",
            mode=self.config.mode,
            custom_instructions=custom,
        )
        prior_text = ""
        if history:
            recent = "\n".join(history[-6:])
            prior_text = f"Recent executed actions:\n{recent}\n\n"

        user_prompt = f"{prior_text}User instruction: {instruction}"
        if include_image and self.config.vision_enabled and frame_jpeg_b64:
            user_content: Any = [
                {"type": "text", "text": user_prompt},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{frame_jpeg_b64}",
                        "detail": "high",
                    },
                },
            ]
        else:
            user_content = user_prompt

        return [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_content},
        ]

    async def stream_plan(
        self,
        instruction: str,
        platform_name: str,
        window_context: str,
        frame_jpeg_b64: str | None,
        history: list[str] | None = None,
    ) -> AsyncIterator[str]:
        """Stream raw text deltas from any OpenAI-compatible `/v1/chat/completions` server.

        Automatically retries without image content if a user connects a text-only local model.
        """
        url = self.config.base_url.rstrip("/") + "/chat/completions"
        for attempt_with_image in ([True, False] if (frame_jpeg_b64 and self.config.vision_enabled) else [False]):
            payload: dict[str, Any] = {
                "model": self.config.planner_model,
                "messages": self._build_messages(
                    instruction=instruction,
                    platform_name=platform_name,
                    window_context=window_context,
                    frame_jpeg_b64=frame_jpeg_b64,
                    history=history,
                    include_image=attempt_with_image,
                ),
                "temperature": 0.1,
                "max_tokens": 1024,
                "stream": True,
            }
            async with self._client.stream(
                "POST",
                url,
                headers=self._headers(self.config.api_key),
                json=payload,
            ) as resp:
                if resp.status_code in (400, 422) and attempt_with_image:
                    body = (await resp.aread()).decode("utf-8", errors="replace").lower()
                    if any(tok in body for tok in ("image", "vision", "multimodal", "content")):
                        # Local text-only LLM fallback
                        continue
                    raise RuntimeError(f"Planner HTTP {resp.status_code}: {body[:300]}")
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise RuntimeError(f"Planner HTTP {resp.status_code}: {body[:300]}")

                content_type = resp.headers.get("content-type", "")
                if "text/event-stream" not in content_type and "application/x-ndjson" not in content_type:
                    # Handle servers that returned a non-streamed JSON completion
                    raw = await resp.aread()
                    data = json.loads(raw.decode("utf-8"))
                    text = (
                        data.get("choices", [{}])[0]
                        .get("message", {})
                        .get("content", "")
                    )
                    if text:
                        yield text + "\n"
                    return

                async for line in resp.aiter_lines():
                    stripped = line.strip()
                    if not stripped:
                        continue
                    if stripped.startswith("data:"):
                        stripped = stripped[5:].strip()
                    if stripped == "[DONE]":
                        return
                    try:
                        chunk = json.loads(stripped)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or choices[0].get("message") or {}
                    piece = delta.get("content")
                    if piece:
                        yield str(piece)
                return

    async def evaluate_action_risk(
        self,
        action_dsl: str,
        user_instruction: str,
        window_context: str,
    ) -> dict[str, str] | None:
        """Query the fast-decider OpenAI-compatible endpoint for bounded JSON risk classification."""
        if not self.config.decider_model or self.config.decider_model == "local-rules":
            return None

        url = self.config.effective_decider_url() + "/chat/completions"
        sys_msg = (
            "You are a fast desktop action safety monitor. Classify the proposed GUI action into JSON: "
            '{"verdict": "allow" | "confirm" | "block", "reason": "<short reason>"}. '
            'Use "block" for destructive system/shell attacks or credential theft; '
            'use "confirm" before sending messages/emails, deleting files, financial payments, or entering passwords; '
            'use "allow" for ordinary navigation, editing, or selection. Reply with JSON only.'
        )
        user_msg = (
            f"User asked: {user_instruction}\n"
            f"Active window: {window_context}\n"
            f"Proposed action: {action_dsl}"
        )
        payload = {
            "model": self.config.decider_model,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.0,
            "max_tokens": 80,
            "stream": False,
        }
        timeout_s = max(0.15, self.config.decider_timeout_ms / 1000.0)
        try:
            resp = await self._client.post(
                url,
                headers=self._headers(self.config.effective_decider_key()),
                json=payload,
                timeout=timeout_s,
            )
            if resp.status_code >= 400:
                return None
            content = (
                resp.json()
                .get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .strip()
            )
            # Strip optional ```json fences
            if content.startswith("```"):
                content = content.strip("`")
                if content.lower().startswith("json"):
                    content = content[4:].strip()
            parsed = json.loads(content)
            verdict = str(parsed.get("verdict", "allow")).lower()
            if verdict in ("allow", "confirm", "block"):
                return {"verdict": verdict, "reason": str(parsed.get("reason", ""))}
        except Exception:  # noqa: BLE001
            return None
        return None

    async def transcribe_audio(self, wav_bytes: bytes, filename: str = "speech.wav") -> str:
        """Transcribe WAV/PCM audio via any OpenAI-compatible `/v1/audio/transcriptions` server."""
        url = self.config.stt_base_url.rstrip("/") + "/audio/transcriptions"
        headers = {}
        if self.config.stt_api_key:
            headers["Authorization"] = f"Bearer {self.config.stt_api_key}"
        data: dict[str, str] = {"model": self.config.stt_model}
        if self.config.stt_language:
            data["language"] = self.config.stt_language
        files = {"file": (filename, wav_bytes, "audio/wav")}
        resp = await self._client.post(url, headers=headers, data=data, files=files, timeout=15.0)
        if resp.status_code >= 400:
            raise RuntimeError(f"STT HTTP {resp.status_code}: {resp.text[:250]}")
        payload = resp.json()
        return str(payload.get("text", "")).strip()
