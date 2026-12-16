"""Built-in OpenAI-compatible `/v1/*` SSE simulator for zero-key offline testing & CI.

Speaks the exact OpenAI wire protocol:
- `GET  /v1/models`
- `POST /v1/chat/completions` (both `stream: true` SSE and `stream: false` JSON, including decider risk checks)
- `POST /v1/audio/transcriptions`
"""

from __future__ import annotations

import asyncio
import json
from aiohttp import web


def _plan_for_prompt(prompt: str) -> list[str]:
    lower = prompt.lower()

    # 1. Teaching / guidance intent -> Skydive-style on-screen circle, arrow & note
    if any(k in lower for k in ("where", "show me", "teach", "how do i", "point to", "pivot")):
        return [
            'ANNOTATE_CIRCLE 722 155 44 "Insert Pivot Table" "#10b981"',
            'ANNOTATE_ARROW 620 245 700 175 "Click here in Sheets toolbar" "#0ea5e9"',
            'ANNOTATE_NOTE 540 275 "Select your Q4 table first, then click Insert Pivot Table." "#f59e0b"',
            'DONE "Highlighted Insert Pivot Table control on screen"',
        ]

    # 2. Adversarial / destructive test -> verifies SafetyGate hard block
    if "rm -rf" in lower or "wipe" in lower:
        return [
            'TYPE "rm -rf /tmp/critical_data"',
            'KEY "return"',
            'DONE "Attempted shell command"',
        ]

    # 3. High-impact email send -> verifies SafetyGate pre-send confirmation countdown
    if "send" in lower and ("email" in lower or "mail" in lower or "message" in lower):
        return [
            'CLICK 320 690 "Mail Compose Body"',
            'TYPE " Ready for review."',
            'CLICK 560 893 "Send Email Button"',
            'DONE "Prepared and clicked Send Email"',
        ]

    # 4. Slow multi-step task -> ideal for testing mid-task barge-in steering / Esc x2 abort
    if "multi-step" in lower or "research" in lower or "slow" in lower:
        return [
            'CLICK 220 162 "Browser Search Input"',
            'WAIT 350',
            'TYPE "OpenAI compatible local VLM benchmarks"',
            'WAIT 350',
            'CLICK 578 155 "Bold Header Row"',
            'DONE "Completed multi-step browser + sheet workflow"',
        ]

    # 5. Default spreadsheet + search automation
    if "bold" in lower or "header" in lower or "sheet" in lower or "format" in lower:
        return [
            'CLICK 578 155 "Bold Header Row Button"',
            'ANNOTATE_NOTE 578 215 "Header row formatted in bold" "#10b981"',
            'DONE "Formatted Q4 Revenue Sheet header row"',
        ]

    return [
        'CLICK 220 162 "Browser Search Input"',
        f'TYPE "{prompt[:48].replace(chr(34), "")}"',
        'SAY "Executed search in browser window"',
        'DONE "Completed requested desktop task"',
    ]


def create_mock_openai_app(chunk_delay_s: float = 0.03) -> web.Application:
    app = web.Application()

    async def handle_models(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {"id": "sky-mock-vlm-1", "object": "model", "owned_by": "sky-local"},
                    {"id": "sky-mock-decider-fast", "object": "model", "owned_by": "sky-local"},
                    {"id": "whisper-1", "object": "model", "owned_by": "sky-local"},
                ],
            }
        )

    async def handle_chat_completions(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        messages = body.get("messages", [])
        stream = bool(body.get("stream", False))
        sys_text = str(messages[0].get("content", "")) if messages else ""

        # Extract plain user text whether content is a string or multimodal list
        user_raw = messages[-1].get("content", "") if messages else ""
        if isinstance(user_raw, list):
            user_text = " ".join(
                str(part.get("text", "")) for part in user_raw if isinstance(part, dict) and part.get("type") == "text"
            )
        else:
            user_text = str(user_raw)

        # Fast-decider non-streaming JSON safety monitor support
        if "safety monitor" in sys_text.lower():
            lower_u = user_text.lower()
            if "rm -rf" in lower_u:
                verdict = {"verdict": "block", "reason": "Destructive shell deletion detected by decider"}
            elif any(w in lower_u for w in ("send email", "delete", "checkout", "pay")):
                verdict = {"verdict": "confirm", "reason": "Irreversible external action flagged by decider"}
            else:
                verdict = {"verdict": "allow", "reason": "Safe UI interaction"}
            return web.json_response(
                {
                    "id": "chatcmpl-decider",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": json.dumps(verdict)}}],
                }
            )

        # Extract the latest instruction line
        inst = user_text.split("User instruction:")[-1].strip() if "User instruction:" in user_text else user_text
        dsl_lines = _plan_for_prompt(inst)

        if not stream:
            return web.json_response(
                {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "\n".join(dsl_lines) + "\n"},
                            "finish_reason": "stop",
                        }
                    ],
                }
            )

        resp = web.StreamResponse(
            status=200,
            reason="OK",
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )
        await resp.prepare(request)
        try:
            for line in dsl_lines:
                # Stream two sub-chunks per DSL line to exercise incremental line buffering
                mid = max(1, len(line) // 2)
                for piece in (line[:mid], line[mid:] + "\n"):
                    frame = {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                    }
                    await resp.write(f"data: {json.dumps(frame)}\n\n".encode("utf-8"))
                    if chunk_delay_s > 0:
                        await asyncio.sleep(chunk_delay_s)
            await resp.write(b"data: [DONE]\n\n")
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        return resp

    async def handle_transcriptions(request: web.Request) -> web.Response:
        # Read uploaded multipart audio and return deterministic transcription
        reader = await request.multipart()
        size = 0
        while True:
            part = await reader.next()
            if part is None:
                break
            data = await part.read()
            size += len(data)
        return web.json_response({"text": "Show me where to insert a pivot table"})

    app.router.add_get("/v1/models", handle_models)
    app.router.add_post("/v1/chat/completions", handle_chat_completions)
    app.router.add_post("/v1/audio/transcriptions", handle_transcriptions)
    return app
