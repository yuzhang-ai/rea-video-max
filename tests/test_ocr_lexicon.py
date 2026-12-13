"""Unit tests for narrow-scope English/proper-noun OCR lexicon & ±5s post-ASR correction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from video_rea_studio.cli import build_parser
from video_rea_studio.ocr_lexicon import (
    correct_transcript_with_ocr,
    extract_ocr_english_terms,
    write_ocr_correction_outputs,
)


def test_extract_ocr_english_terms_filters_code_paths_and_typos() -> None:
    events: list[dict[str, Any]] = [
        {"t0": 1.0, "t1": 2.0, "text": "用 Claude Code 写动画", "kind": "subtitle", "conf": 0.99},
        {"t0": 3.0, "t1": 4.0, "text": "比如说 RAG 或者 Remotion", "kind": "subtitle", "conf": 0.99},
        {"t0": 5.0, "t1": 6.0, "text": "早先我是用 Eagle 这个素材", "kind": "subtitle", "conf": 0.99},
        {"t0": 7.0, "t1": 8.0, "text": "又换成用 Git 来维护", "kind": "subtitle", "conf": 0.99},
        {"t0": 9.0, "t1": 10.0, "text": "VibeMotion", "kind": "title", "conf": 0.99},
        {"t0": 11.0, "t1": 12.0, "text": "VibeMotion", "kind": "title", "conf": 0.99},
        {"t0": 13.0, "t1": 14.0, "text": "VibeMotion", "kind": "title", "conf": 0.99},
        {"t0": 15.0, "t1": 16.0, "text": "VibaMotion", "kind": "label", "conf": 0.95},  # 1-char OCR typo
        # Noise that MUST be filtered out:
        {"t0": 17.0, "t1": 18.0, "text": "library/standards/04-motion.md", "kind": "label", "conf": 0.99},
        {"t0": 19.0, "t1": 20.0, "text": "98adab9 docs:ai-105 文字轻微抖动", "kind": "label", "conf": 0.99},
        {"t0": 21.0, "t1": 22.0, "text": '{"text":"个","start":0.96,"end":1.06}', "kind": "label", "conf": 0.99},
        {"t0": 23.0, "t1": 24.0, "text": "const borderRadius = 12px; position: absolute;", "kind": "label", "conf": 0.99},
    ]
    terms = extract_ocr_english_terms(events, max_terms=20)
    names = [str(item["term"]) for item in terms]
    for expected in ("Claude", "RAG", "Remotion", "Eagle", "Git", "VibeMotion"):
        assert expected in names
    for forbidden in ("VibaMotion", "Adab9", "borderRadius", "position", "absolute", "Librar", "Text"):
        assert forbidden not in names


def test_post_correction_english_only_time_window_and_audit_trail(tmp_path: Path) -> None:
    text_events: list[dict[str, Any]] = [
        {"t0": 10.0, "t1": 12.0, "text": "我现在做新片", "kind": "subtitle", "conf": 0.99},
        {"t0": 20.0, "t1": 22.0, "text": "比如说 RAG 或者 Remotion", "kind": "subtitle", "conf": 0.99},
        {"t0": 35.0, "t1": 37.0, "text": "早先我是用 Eagle 这个素材", "kind": "subtitle", "conf": 0.99},
        {"t0": 50.0, "t1": 52.0, "text": "又换成用 Git 来维护", "kind": "subtitle", "conf": 0.99},
        {"t0": 70.0, "t1": 74.0, "text": "Claude Code", "kind": "callout", "conf": 0.99},
        {"t0": 71.0, "t1": 74.0, "text": "Codex", "kind": "callout", "conf": 0.99},
        {"t0": 72.0, "t1": 74.0, "text": "DeepSeek Harness", "kind": "callout", "conf": 0.99},
        # Far outside ±5s window of segment at t=100s:
        {"t0": 130.0, "t1": 132.0, "text": "用的是 Claude Opus 5.5", "kind": "subtitle", "conf": 0.99},
    ]
    segments: list[dict[str, Any]] = [
        # 1) Chinese homophone ("芯片" vs "新片") MUST NOT be touched!
        {"start": 10.0, "end": 12.0, "text": "我现在做芯片"},
        # 2) In-window English error + exact match ("Remotion" protected)
        {"start": 19.5, "end": 21.5, "text": "比如说Rack或者Remotion"},
        # 3) Context-corroborated phonetic fix ("Ego" -> "Eagle")
        {"start": 34.0, "end": 36.5, "text": "早先我是用Ego这个素材管理软件"},
        # 4) Phonetic fix ("Gate" -> "Git")
        {"start": 49.0, "end": 51.0, "text": "又换成用Gate来维护"},
        # 5) Single-word + 2-word merge while protecting exact "Codex" and "AI"
        {"start": 70.5, "end": 73.5, "text": "用AI的Cloud Codex或者Deep Stick Harness都能跑"},
        # 6) Out-of-window ("Cloud" at 100s, "Claude" only appears at 130s -> >5s away!) MUST NOT change
        {"start": 100.0, "end": 102.0, "text": "我的Cloud服务在远端"},
    ]

    res = correct_transcript_with_ocr(segments, text_events, window_s=5.0)
    assert res["correction_count"] == 5

    # Chinese homophone untouched
    assert res["segments"][0]["text"] == "我现在做芯片"
    assert res["segments"][0]["ocr_corrections"] == []

    # Rack -> RAG, Remotion untouched
    assert res["segments"][1]["text"] == "比如说RAG或者Remotion"
    assert "RAG〔工具纠偏，原词：Rack〕" in res["segments"][1]["annotated_text"]

    # Ego -> Eagle
    assert res["segments"][2]["text"] == "早先我是用Eagle这个素材管理软件"
    assert "Eagle〔工具纠偏，原词：Ego〕" in res["segments"][2]["annotated_text"]

    # Gate -> Git
    assert res["segments"][3]["text"] == "又换成用Git来维护"

    # Cloud -> Claude, Deep Stick -> DeepSeek, while AI and Codex remain intact!
    assert res["segments"][4]["text"] == "用AI的Claude Codex或者DeepSeek Harness都能跑"
    assert res["segments"][4]["original_text"] == "用AI的Cloud Codex或者Deep Stick Harness都能跑"

    # Out-of-window segment untouched
    assert res["segments"][5]["text"] == "我的Cloud服务在远端"
    assert res["segments"][5]["ocr_corrections"] == []

    # Audit files written cleanly
    files = write_ocr_correction_outputs(tmp_path / "speech", res)
    for p in files.values():
        assert p.is_file()
    md = files["audit_markdown"].read_text(encoding="utf-8")
    assert "`Rack` | **`RAG`**" in md
    assert "`Deep Stick` | **`DeepSeek`**" in md


def test_cli_ocr_hotwords_and_ocr_correct_flags_parse() -> None:
    parser = build_parser()
    a1 = parser.parse_args(["asr", "runs/demo", "--ocr-hotwords", "--ocr-correct", "--ocr-window", "4.5"])
    assert a1.ocr_hotwords is True and a1.ocr_correct is True and a1.ocr_window == 4.5
    a2 = parser.parse_args(["analyze", "demo.mp4", "-o", "runs/out", "--ocr-hotwords", "--ocr-correct"])
    assert a2.ocr_hotwords is True and a2.ocr_correct is True
