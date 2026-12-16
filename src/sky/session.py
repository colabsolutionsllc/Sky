"""Real-time async session orchestrator with mid-utterance execution, barge-in steering,
interactive confirmation gates, and 6-clock millisecond telemetry.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
import time
from typing import Any
import uuid

from sky.capture import CapturedFrame, ScreenCapturer, VirtualDesktopCanvas
from sky.client import OpenAICompatClient
from sky.config import SkyConfig, detect_platform
from sky.dsl import Action, ActionType, StreamingDSLParser
from sky.os_driver import CrossPlatformDriver, PreemptionMonitor
from sky.reflex import ReflexRouter
from sky.safety import RiskVerdict, SafetyGate


@dataclass
class RunTelemetry:
    run_id: str
    instruction: str
    lane: str  # "reflex" | "openai-stream"
    capture_ms: float = 0.0
    reflex_ms: float = 0.0
    ttfa_ms: float = 0.0  # Time-To-First-Action
    safety_ms: float = 0.0
    dispatch_ms: float = 0.0
    total_ms: float = 0.0
    actions_executed: int = 0
    actions_blocked: int = 0
    barge_in_cancelled: bool = False
    status: str = "completed"
    details: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


EventCallback = Callable[[dict[str, Any]], Awaitable[None] | None]


class SkySession:
    """Manages a continuous or on-demand Sky desktop session."""

    def __init__(
        self,
        config: SkyConfig,
        client: OpenAICompatClient | None = None,
        force_virtual: bool = False,
    ) -> None:
        self.config = config
        self.platform = detect_platform()
        self.virtual_canvas = VirtualDesktopCanvas()
        self.client = client or OpenAICompatClient(config)
        self.capturer = ScreenCapturer(
            config=config,
            virtual_canvas=self.virtual_canvas,
            force_virtual=force_virtual,
        )
        self.preemption = PreemptionMonitor(config=config, on_preempt=self._handle_preemption)
        self.driver = CrossPlatformDriver(
            config=config,
            virtual_canvas=self.virtual_canvas,
            preemption=self.preemption,
            force_virtual=force_virtual,
        )
        self.reflex = ReflexRouter(platform_name=self.platform)
        self.safety = SafetyGate(config=config, client=self.client)

        self._subscribers: list[EventCallback] = []
        self._active_task: asyncio.Task[RunTelemetry] | None = None
        self._pending_confirmation: asyncio.Future[bool] | None = None
        self._pending_confirmation_id: str | None = None
        self._history: list[str] = []
        self.telemetry_history: list[RunTelemetry] = []
        self.last_frame: CapturedFrame | None = None

    def subscribe(self, callback: EventCallback) -> None:
        self._subscribers.append(callback)

    def unsubscribe(self, callback: EventCallback) -> None:
        if callback in self._subscribers:
            self._subscribers.remove(callback)

    async def _emit(self, event_type: str, **payload: Any) -> None:
        msg = {"type": event_type, "ts": time.time(), **payload}
        for cb in list(self._subscribers):
            try:
                res = cb(msg)
                if asyncio.iscoroutine(res):
                    await res
            except Exception:  # noqa: BLE001
                pass

    def _handle_preemption(self, reason: str) -> None:
        """Immediate synchronous abort hook invoked by double-Esc or physical mouse takeover."""
        if self._pending_confirmation and not self._pending_confirmation.done():
            self._pending_confirmation.set_result(False)
        if self._active_task and not self._active_task.done():
            self._active_task.cancel()
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self._emit("preempted", reason=reason))
        except RuntimeError:
            pass

    def stop(self, reason: str = "Stopped by user") -> None:
        self._handle_preemption(reason)

    def resolve_confirmation(self, confirmation_id: str, approved: bool) -> bool:
        if (
            self._pending_confirmation
            and not self._pending_confirmation.done()
            and (not confirmation_id or confirmation_id == self._pending_confirmation_id)
        ):
            self._pending_confirmation.set_result(approved)
            return True
        return False

    async def refresh_frame(self, force: bool = False) -> CapturedFrame:
        frame = self.capturer.capture(force=force)
        self.last_frame = frame
        if frame.changed or force:
            await self._emit(
                "frame",
                jpeg_b64=frame.jpeg_b64,
                width=frame.logical_width,
                height=frame.logical_height,
                active_window=frame.active_window,
                redacted_windows=frame.redacted_windows,
                capture_ms=round(frame.capture_ms, 2),
                dhash_distance=frame.hamming_distance,
                annotations=[a.to_dict() for a in self.driver.annotations],
            )
        return frame

    async def submit_instruction(
        self,
        instruction: str,
        auto_confirm: bool | None = None,
    ) -> RunTelemetry:
        """Submit a voice or text instruction; cancels and steers any currently running task."""
        if self._active_task and not self._active_task.done():
            self._active_task.cancel()
            try:
                await self._active_task
            except asyncio.CancelledError:
                pass

        task = asyncio.create_task(
            self._execute_instruction(instruction=instruction, auto_confirm=auto_confirm)
        )
        self._active_task = task
        return await task

    async def _await_user_confirmation(
        self,
        action: Action,
        reason: str,
        auto_confirm: bool | None,
    ) -> bool:
        if auto_confirm is not None:
            return auto_confirm

        conf_id = uuid.uuid4().hex[:8]
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[bool] = loop.create_future()
        self._pending_confirmation = fut
        self._pending_confirmation_id = conf_id

        await self._emit(
            "confirmation_required",
            confirmation_id=conf_id,
            action=action.to_dict(),
            reason=reason,
            timeout_s=self.config.confirmation_timeout_s,
        )
        try:
            approved = await asyncio.wait_for(fut, timeout=float(self.config.confirmation_timeout_s))
        except asyncio.TimeoutError:
            approved = False
        finally:
            self._pending_confirmation = None
            self._pending_confirmation_id = None

        await self._emit(
            "confirmation_resolved",
            confirmation_id=conf_id,
            approved=approved,
            dsl=action.to_dsl(),
        )
        return approved

    async def _process_single_action(
        self,
        action: Action,
        instruction: str,
        frame: CapturedFrame,
        telemetry: RunTelemetry,
        t_start: float,
        auto_confirm: bool | None,
    ) -> CapturedFrame:
        if action.kind == ActionType.STOP:
            telemetry.status = "stopped"
            await self._emit("status", state="stopped", message="Stopped immediately")
            return frame

        t_safe0 = time.perf_counter()
        decision = await self.safety.evaluate(
            action=action,
            user_instruction=instruction,
            window_context=frame.active_window,
        )
        telemetry.safety_ms += (time.perf_counter() - t_safe0) * 1000.0

        if decision.verdict == RiskVerdict.BLOCK:
            telemetry.actions_blocked += 1
            entry = {
                "dsl": action.to_dsl(),
                "verdict": "blocked",
                "reason": decision.reason,
                "tier": decision.tier,
            }
            telemetry.details.append(entry)
            await self._emit("action_blocked", **entry)
            return frame

        if decision.verdict == RiskVerdict.CONFIRM:
            approved = await self._await_user_confirmation(action, decision.reason, auto_confirm)
            if not approved:
                telemetry.actions_blocked += 1
                entry = {
                    "dsl": action.to_dsl(),
                    "verdict": "cancelled",
                    "reason": f"User declined or timed out: {decision.reason}",
                    "tier": decision.tier,
                }
                telemetry.details.append(entry)
                await self._emit("action_cancelled", **entry)
                return frame

        if telemetry.ttfa_ms == 0.0:
            telemetry.ttfa_ms = (time.perf_counter() - t_start) * 1000.0

        t_disp0 = time.perf_counter()
        outcome = self.driver.execute(action, frame)
        disp_ms = (time.perf_counter() - t_disp0) * 1000.0
        telemetry.dispatch_ms += disp_ms
        telemetry.actions_executed += 1

        if action.kind not in (ActionType.DONE, ActionType.SAY):
            self._history.append(action.to_dsl())

        detail = {
            "dsl": action.to_dsl(),
            "kind": action.kind.value,
            "source": action.source,
            "verdict": decision.verdict.value,
            "tier": decision.tier,
            "outcome": outcome,
            "dispatch_ms": round(disp_ms, 2),
        }
        telemetry.details.append(detail)

        await self._emit(
            "action_executed",
            **detail,
            annotations=[a.to_dict() for a in self.driver.annotations],
        )

        # Pace actions per user's Deliberate / Balanced / Fast cursor speed preference
        if not action.is_overlay_only() and action.kind != ActionType.WAIT:
            await asyncio.sleep(self.config.action_delay_seconds())
            frame = await self.refresh_frame(force=False)
        elif action.is_overlay_only():
            await self._emit(
                "annotations_updated",
                annotations=[a.to_dict() for a in self.driver.annotations],
            )
        return frame

    async def _execute_instruction(
        self,
        instruction: str,
        auto_confirm: bool | None = None,
    ) -> RunTelemetry:
        run_id = uuid.uuid4().hex[:8]
        t_start = time.perf_counter()
        telemetry = RunTelemetry(run_id=run_id, instruction=instruction, lane="reflex")
        await self._emit("run_started", run_id=run_id, instruction=instruction, mode=self.config.mode)

        try:
            # 1. Tier-0 Reflex Fast-Path Check (<5ms, zero frame capture if pure stop/clear)
            t_ref0 = time.perf_counter()
            reflex_actions = self.reflex.match(instruction, mode=self.config.mode)
            telemetry.reflex_ms = (time.perf_counter() - t_ref0) * 1000.0

            frame = await self.refresh_frame(force=self.last_frame is None)
            telemetry.capture_ms = frame.capture_ms

            if reflex_actions is not None:
                telemetry.lane = "reflex"
                for act in reflex_actions:
                    frame = await self._process_single_action(
                        act, instruction, frame, telemetry, t_start, auto_confirm
                    )
                    if telemetry.status == "stopped":
                        break
            else:
                # 2. Line-Streamed OpenAI-Compatible Multimodal Planner
                telemetry.lane = "openai-stream"
                parser = StreamingDSLParser(source="planner")
                async for token_chunk in self.client.stream_plan(
                    instruction=instruction,
                    platform_name=self.platform,
                    window_context=frame.active_window,
                    frame_jpeg_b64=frame.jpeg_b64,
                    history=self._history,
                ):
                    for act in parser.feed(token_chunk):
                        frame = await self._process_single_action(
                            act, instruction, frame, telemetry, t_start, auto_confirm
                        )
                        if act.kind == ActionType.DONE or telemetry.status == "stopped":
                            break

                if telemetry.status != "stopped":
                    for act in parser.flush():
                        frame = await self._process_single_action(
                            act, instruction, frame, telemetry, t_start, auto_confirm
                        )

        except asyncio.CancelledError:
            telemetry.barge_in_cancelled = True
            telemetry.status = "preempted"
            telemetry.total_ms = (time.perf_counter() - t_start) * 1000.0
            self.telemetry_history.append(telemetry)
            await self._emit("run_finished", telemetry=telemetry.to_dict())
            raise
        except Exception as exc:  # noqa: BLE001
            telemetry.status = "error"
            telemetry.details.append({"error": str(exc)})
            await self._emit("run_error", run_id=run_id, error=str(exc))

        telemetry.total_ms = (time.perf_counter() - t_start) * 1000.0
        self.telemetry_history.append(telemetry)
        await self._emit("run_finished", telemetry=telemetry.to_dict())
        return telemetry

    async def aclose(self) -> None:
        self.preemption.stop_hardware_hooks()
        await self.client.aclose()
