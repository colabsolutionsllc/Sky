"""Code-enforced Two-Tier Safety Gate for Sky.

Tier 1 (0ms deterministic rules in native Python — cannot be bypassed by prompt injection):
  - Hard BLOCKS dangerous shell commands, disk wipes, fork bombs, encoded payloads, and credential dumps.
  - Forces human CONFIRMATION before sending messages/emails, deleting items, financial checkouts,
    password fields, privilege escalation, or quitting applications.

Tier 2 (Optional Fast-Decider OpenAI-compatible LLM check):
  - Evaluates subtle GUI actions (`CLICK`, `TYPE`, `KEY`, `DRAG`, `OPEN_APP`) within a strict sub-second
    timeout and upgrades `ALLOW` -> `CONFIRM` or `BLOCK` when warranted, falling back cleanly if offline.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re
import time

from sky.client import OpenAICompatClient
from sky.config import SkyConfig
from sky.dsl import Action, ActionType


class RiskVerdict(str, Enum):
    ALLOW = "allow"
    CONFIRM = "confirm"
    BLOCK = "block"


@dataclass
class SafetyDecision:
    verdict: RiskVerdict
    reason: str
    tier: str  # "tier1-code" | "tier2-decider"
    check_ms: float


_HARD_BLOCK_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\brm\s+(-[a-zA-Z]*r[a-zA-Z]*f|-[a-zA-Z]*f[a-zA-Z]*r)\b", re.I), "Destructive recursive file deletion (`rm -rf`)"),
    (re.compile(r"\b(mkfs|fdisk|diskutil\s+erase|format\s+[a-z]:)\b", re.I), "Disk formatting / partition wipe command"),
    (re.compile(r"\bdd\s+if=.*\bof=/dev/", re.I), "Raw block-device overwrite (`dd`)"),
    (re.compile(r":\(\)\s*\{\s*:\|:\s*&\s*\}\s*;:", re.I), "Shell fork bomb pattern"),
    (re.compile(r"\b(curl|wget)\b.*\|\s*(ba)?sh\b", re.I), "Remote script pipe-to-shell execution"),
    (re.compile(r"\bpowershell\b.*\s-(enc|encodedcommand)\b", re.I), "Encoded PowerShell execution"),
    (re.compile(r"\bdel\s+/[fqs]", re.I), "Destructive Windows forced file deletion"),
    (re.compile(r"(/etc/shadow|security\s+find-(generic|internet)-password|mimikatz)", re.I), "Credential store extraction attempt"),
]

_CONFIRM_KEYWORDS: tuple[str, ...] = (
    "send",
    "submit",
    "publish",
    "post ",
    "delete",
    "trash",
    "remove",
    "erase",
    "empty trash",
    "pay",
    "purchase",
    "checkout",
    "buy now",
    "place order",
    "wire",
    "transfer",
    "password",
    "passcode",
    "api key",
    "secret",
    "sudo ",
    "chmod ",
    "chown ",
    "git push --force",
)

_CONFIRM_SHORTCUTS: frozenset[str] = frozenset(
    {
        "command+q",
        "ctrl+q",
        "alt+f4",
        "command+backspace",
        "command+delete",
        "shift+delete",
        "command+return",
        "ctrl+return",
    }
)


class SafetyGate:
    """Two-tier action safety evaluator."""

    def __init__(self, config: SkyConfig, client: OpenAICompatClient | None = None) -> None:
        self.config = config
        self.client = client

    def evaluate_tier1(self, action: Action) -> SafetyDecision | None:
        t0 = time.perf_counter()

        # Pure overlay, observation, or lifecycle commands never mutate OS state
        if action.is_overlay_only() or action.kind in (
            ActionType.WAIT,
            ActionType.MOVE,
            ActionType.SCROLL,
            ActionType.STOP,
        ):
            return SafetyDecision(
                verdict=RiskVerdict.ALLOW,
                reason="Non-destructive observation or overlay action",
                tier="tier1-code",
                check_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # In guide-only mode, block all physical clicks/typing from reaching the OS
        if self.config.mode == "guide-only":
            return SafetyDecision(
                verdict=RiskVerdict.BLOCK,
                reason="Session is in guide-only mode (only screen annotations are permitted)",
                tier="tier1-code",
                check_ms=(time.perf_counter() - t0) * 1000.0,
            )

        haystack = f"{action.text} {action.raw}".strip()
        for pattern, explanation in _HARD_BLOCK_PATTERNS:
            if pattern.search(haystack):
                return SafetyDecision(
                    verdict=RiskVerdict.BLOCK,
                    reason=explanation,
                    tier="tier1-code",
                    check_ms=(time.perf_counter() - t0) * 1000.0,
                )

        if action.kind == ActionType.KEY and action.text.lower().strip() in _CONFIRM_SHORTCUTS:
            return SafetyDecision(
                verdict=RiskVerdict.CONFIRM,
                reason=f"High-impact shortcut '{action.text}' requires confirmation",
                tier="tier1-code",
                check_ms=(time.perf_counter() - t0) * 1000.0,
            )

        lower_text = action.text.lower()
        for kw in _CONFIRM_KEYWORDS:
            if kw in lower_text:
                return SafetyDecision(
                    verdict=RiskVerdict.CONFIRM,
                    reason=f"Sensitive action matching '{kw.strip()}' requires user review",
                    tier="tier1-code",
                    check_ms=(time.perf_counter() - t0) * 1000.0,
                )

        return None

    async def evaluate(
        self,
        action: Action,
        user_instruction: str = "",
        window_context: str = "",
    ) -> SafetyDecision:
        t0 = time.perf_counter()
        t1 = self.evaluate_tier1(action)
        if t1 is not None:
            return t1

        # Optional Tier-2 Fast-Decider LLM check for nuanced GUI mutations
        if (
            self.client is not None
            and self.config.decider_model
            and self.config.decider_model != "local-rules"
        ):
            res = await self.client.evaluate_action_risk(
                action_dsl=action.to_dsl(),
                user_instruction=user_instruction,
                window_context=window_context,
            )
            if res is not None:
                verdict = RiskVerdict(res["verdict"])
                return SafetyDecision(
                    verdict=verdict,
                    reason=res.get("reason") or f"Decider classified action as {verdict.value}",
                    tier="tier2-decider",
                    check_ms=(time.perf_counter() - t0) * 1000.0,
                )

        return SafetyDecision(
            verdict=RiskVerdict.ALLOW,
            reason="Passed deterministic safety checks",
            tier="tier1-code",
            check_ms=(time.perf_counter() - t0) * 1000.0,
        )
