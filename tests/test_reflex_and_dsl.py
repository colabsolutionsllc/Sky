"""Unit tests for Tier-0 cross-platform reflex routing and streaming DSL parsing."""

from __future__ import annotations

from sky.dsl import ActionType, StreamingDSLParser, parse_dsl_line
from sky.reflex import ReflexRouter, normalize_key_combo


def test_os_modifier_normalization() -> None:
    assert normalize_key_combo("mod+t", "macos") == "command+t"
    assert normalize_key_combo("mod+t", "windows") == "ctrl+t"
    assert normalize_key_combo("mod+shift+z", "linux") == "ctrl+shift+z"


def test_reflex_os_specific_shortcuts_and_stateful_repeat() -> None:
    mac_router = ReflexRouter(platform_name="macos")
    win_router = ReflexRouter(platform_name="windows")

    mac_tab = mac_router.match("next tab")
    win_tab = win_router.match("next tab")
    assert mac_tab is not None and mac_tab[0].text == "command+shift+]"
    assert win_tab is not None and win_tab[0].text == "ctrl+tab"

    s1 = win_router.match("scroll down")
    assert s1 is not None and s1[0].kind == ActionType.SCROLL and s1[0].dy == -6

    s2 = win_router.match("again")
    assert s2 is not None and s2[0].kind == ActionType.SCROLL and s2[0].dy == -6

    s3 = win_router.match("a little more")
    assert s3 is not None and s3[0].kind == ActionType.SCROLL and s3[0].dy == -3


def test_reflex_guide_only_mode_allows_stop_and_clear_only() -> None:
    router = ReflexRouter(platform_name="linux")
    assert router.match("scroll down", mode="guide-only") is None
    stop_acts = router.match("stop", mode="guide-only")
    assert stop_acts is not None and stop_acts[0].kind == ActionType.STOP
    clr_acts = router.match("clear annotations", mode="guide-only")
    assert clr_acts is not None and clr_acts[0].kind == ActionType.CLEAR_ANNOTATIONS


def test_streaming_dsl_parser_emits_line_by_line_across_sse_chunks() -> None:
    raw_stream = (
        "```dsl\n"
        '1. CLICK 578 155 "Bold Header"\n'
        '2. ANNOTATE_CIRCLE 722 155 40 "Pivot Table" "#10b981"\n'
        'DONE "Finished"'
    )
    parser = StreamingDSLParser()
    emitted = []
    # Feed tiny 4-char slices simulating network SSE fragmentation
    for idx in range(0, len(raw_stream), 4):
        emitted.extend(parser.feed(raw_stream[idx : idx + 4]))

    # Before flush, the first two newline-terminated actions must already have emitted!
    assert len(emitted) == 2
    assert emitted[0].kind == ActionType.CLICK
    assert emitted[0].x == 578 and emitted[0].y == 155
    assert emitted[1].kind == ActionType.ANNOTATE_CIRCLE
    assert emitted[1].radius == 40

    emitted.extend(parser.flush())
    assert len(emitted) == 3
    assert emitted[2].kind == ActionType.DONE


def test_coordinate_clamping() -> None:
    act = parse_dsl_line('CLICK 1450 -30 "Out of bounds"')
    assert act is not None
    assert act.x == 1000
    assert act.y == 0
