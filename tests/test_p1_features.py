"""Unit tests for P1-2 fast stems, P1-3 native hotwords, P1-4 fixes, and prosody pause helper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from video_rea_studio._fw_worker import _transcribe_with_model
from video_rea_studio.analyzer import (
    build_copywriting_pack,
    clean_packaging_cues,
    is_douyin_ui_sidebar_cue,
)
from video_rea_studio.asr_runner import (
    DEFAULT_HOTWORDS,
    AsrResult,
    build_hotwords_string,
    merge_hotwords,
)
from video_rea_studio.cli import _resolve_hotwords, build_parser
from video_rea_studio.packager import render_deconstruct_html, render_deconstruct_markdown
from video_rea_studio.profiler import PipelineProfiler
from video_rea_studio.prosody_runner import attach_exact_pauses
from video_rea_studio.stems_runner import merge_fast_stems_into_breakdown
from video_rea_studio.visuals import compute_energy_scale, render_clean_audio_chart


def test_cli_stems_modes_and_hotwords_extra() -> None:
    parser = build_parser()
    args_default = parser.parse_args(["analyze", "demo.mp4", "-o", "out"])
    assert args_default.stems == "fast"
    assert _resolve_hotwords(args_default) == list(DEFAULT_HOTWORDS)

    args_bare = parser.parse_args(["analyze", "demo.mp4", "-o", "out", "--stems"])
    assert args_bare.stems == "fast"

    args_full = parser.parse_args(["analyze", "demo.mp4", "-o", "out", "--stems", "full"])
    assert args_full.stems == "full"

    args_off = parser.parse_args(["analyze", "demo.mp4", "-o", "out", "--stems", "off"])
    assert args_off.stems == "off"

    args_extra = parser.parse_args(
        ["analyze", "demo.mp4", "-o", "out", "--hotwords-extra", "Seedance,React,Eagle,Git,claude"]
    )
    hw = _resolve_hotwords(args_extra)
    assert "Seedance" in hw and "React" in hw and "Eagle" in hw and "Git" in hw
    assert sum(1 for w in hw if w.lower() == "claude") == 1


def test_merge_fast_stems_and_profiler_wall_clock() -> None:
    merged = merge_fast_stems_into_breakdown(
        {"stems": {}},
        {"ok": True, "model": "UVR-MDX-NET-Inst_HQ_3.onnx", "level_db": {"mix": -18.0, "vocals": -19.0, "music": -34.0}},
    )
    assert merged["stems"]["mode"] == "fast"
    assert merged["stems"]["effects_skipped"] is True

    prof = PipelineProfiler()
    prof.record_external("a", elapsed_seconds=10.0, device="CPU")
    prof.record_external("b", elapsed_seconds=12.0, device="CPU")
    prof.mark_wall_clock()
    d = prof.to_dict()
    assert d["stage_sum_seconds"] == 22.0
    assert d["wall_seconds"] is not None
    assert d["total_seconds"] == d["wall_seconds"]


def test_native_hotwords_passed_to_faster_whisper_transcribe(tmp_path: Path) -> None:
    captured: dict[str, Any] = {}

    class _FakeModel:
        def transcribe(self, path: str, **kwargs: Any) -> tuple[list[Any], Any]:
            captured["path"] = path
            captured["kwargs"] = kwargs
            return [], object()

    hw = merge_hotwords(["Claude", "DeepSeek"], "Seedance,React")
    hw_str = build_hotwords_string(hw)
    assert hw_str == "Claude DeepSeek Seedance React"
    _transcribe_with_model(
        _FakeModel(),
        tmp_path / "a.wav",
        "zh",
        5,
        450,
        280,
        initial_prompt="legacy",
        hotwords=hw_str,
    )
    assert captured["kwargs"]["hotwords"] == "Claude DeepSeek Seedance React"
    assert "initial_prompt" not in captured["kwargs"]


def test_avg_sentence_chars_uses_whisper_segments_when_punctuation_sparse(tmp_path: Path) -> None:
    segs = [
        {"start": i * 2.0, "end": i * 2.0 + 1.8, "text": "今天咱们聊一聊代码做动画"}
        for i in range(10)
    ]
    asr = AsrResult(
        speech_dir=tmp_path,
        wav_path=None,
        has_speech=True,
        transcript_text="\n".join(s["text"] for s in segs),
        segments=segs,
        info={"detected_language": "zh", "char_count": 120, "chars_per_minute": 300.0},
    )
    pack = build_copywriting_pack(asr)
    assert pack["sentence_unit_basis"] == "whisper_segments"
    assert pack["avg_sentence_chars"] == 12.0
    assert pack["median_sentence_chars"] == 12.0


def test_energy_scale_avoids_0db_clipping_and_renders_chart(tmp_path: Path) -> None:
    lo, hi = compute_energy_scale([-120.0, -120.0, -14.0, 4.0, 12.5, 18.2])
    assert hi > 18.2
    assert lo < -14.0
    assert lo > -100.0  # Deep silence outlier does not flatten active speech range

    pack: dict[str, Any] = {
        "audio_profile": {
            "duration": 10.0,
            "tempo_bpm": 120.0,
            "musical_key": "D minor",
            "voice_present": True,
            "sfx_count": 1,
            "energy_curve": [-120.0, -10.0, 2.0, 14.0, 18.2, 6.0, -5.0, 11.0],
            "beats": [1.0, 2.0],
            "music_segments": [[0.0, 10.0]],
            "sfx_events": [{"t": 3.0, "sync_with_visual": True}],
        },
        "copywriting_pack": {"timestamped_lines": [{"start": 1.0, "end": 4.0, "text": "测试"}]},
        "shots": [{"start": 0.0, "end": 10.0}],
        "pacing_profile": {"total_duration": 10.0},
    }
    out_png = render_clean_audio_chart(pack, tmp_path / "audio_clean.png")
    assert out_png.is_file() and out_png.stat().st_size > 2000


def test_douyin_right_sidebar_ui_filter_keeps_legitimate_text() -> None:
    assert is_douyin_ui_sidebar_cue([0.8653, 0.8054, 0.1333, 0.0911], "3684") is True
    assert is_douyin_ui_sidebar_cue([0.8681, 0.7069, 0.1306, 0.1847], "越聊/3684") is True
    assert is_douyin_ui_sidebar_cue([0.9556, 0.2167, 0.0431, 0.037], "Camo") is True
    assert is_douyin_ui_sidebar_cue([0.8042, 0.0936, 0.1152, 0.101], "Skill") is False
    assert is_douyin_ui_sidebar_cue([0.8097, 0.5148, 0.1819, 0.0468], "the engine-the model") is False

    bd = {
        "packaging": {
            "text_cues": [
                {"id": "c1", "t0": 1.0, "t1": 2.0, "text": "3684", "conf": 0.99, "bbox": [0.865, 0.805, 0.13, 0.09]},
                {"id": "c2", "t0": 1.5, "t1": 2.5, "text": "Harness", "conf": 0.98, "bbox": [0.35, 0.45, 0.20, 0.08]},
                {"id": "c3", "t0": 2.0, "t1": 3.0, "text": "Skill", "conf": 0.96, "bbox": [0.804, 0.094, 0.11, 0.10]},
            ]
        },
        "summary": {"packaging": ["文字标注：「3684」、「Harness」"]},
    }
    pkg = clean_packaging_cues(bd, filter_mobile_ui=True)
    assert pkg["ui_filtered_count"] == 1
    assert [c["text"] for c in pkg["text_cues"]] == ["Harness", "Skill"]
    assert "3684" not in pkg["summary_lines"][0]


def test_report_includes_unreviewed_warning_beat_explanation_and_homophone_note(tmp_path: Path) -> None:
    asset_pack: dict[str, Any] = {
        "provenance": {"has_agent_review": False},
        "meta": {"ocr_strategy": "studio_sampled", "stems_mode": "fast"},
        "ingest": {"original_source": "demo.mp4", "raw_width": 1920, "raw_height": 1080, "work_width": 1920, "work_height": 1080, "duration": 60.0, "fps": 30.0, "cropped": False},
        "audio_profile": {
            "voice_present": True,
            "voice_truth_note": "确认有口播",
            "music_present": True,
            "tempo_bpm": 120.0,
            "musical_key": "D minor",
            "beat_strength": 0.2,
            "bgm_wav": "audio_bgm.wav",
            "stems_mode": "fast",
            "cuts_on_beat_ratio": 0.167,
            "cuts_on_onset_ratio": 0.944,
            "sfx_count": 5,
            "sfx_synced_count": 1,
        },
        "pacing_profile": {
            "total_duration": 60.0,
            "shot_count": 6,
            "avg_shot_s": 10.0,
            "cuts_per_minute": 5.0,
            "signal_production_mix": [{"label": "code_render", "label_zh": "代码/模板渲染", "seconds": 60.0, "ratio": 1.0}],
        },
        "hook_forensics": {
            "window_3s": {"shot_count": 1, "cut_count": 0, "avg_shot_s": 3.0, "sfx_count_0_3_5s": 0},
            "bgm_entry_note": "0.0s 起音乐直接进入",
            "first_spoken_line": "测试开场",
            "first_spoken_start_s": 0.0,
            "candidate_formula": "curiosity_gap",
        },
        "copywriting_pack": {
            "has_speech": True,
            "detected_language": "zh",
            "segment_count": 5,
            "char_count": 55,
            "chars_per_minute": 55.0,
            "avg_sentence_chars": 11.0,
            "sentence_unit_basis": "whisper_segments",
            "key_latin_terms": ["Claude"],
            "full_transcript": "测试开场",
        },
        "packaging_pack": {"clean_count": 2, "noise_filtered_count": 0, "ui_filtered_count": 1, "summary_lines": []},
        "narrative_acts": [],
        "shots": [],
        "warnings": [],
    }
    md = render_deconstruct_markdown(asset_pack)
    assert "未复核，常把真人出镜误判，仅供参考" in md
    assert "切点踩节拍" in md and "切点踩强音/起音" in md and "两者相差较大说明" in md
    assert "长视频有同音错字" in md
    assert "音效未分离" in md
    assert "右侧抖音互动栏 UI 噪点 `1` 处" in md

    html_doc = render_deconstruct_html(asset_pack, storyboard_path=tmp_path / "none.jpg", audio_chart_path=tmp_path / "none.png")
    assert "未复核提醒" in html_doc
    assert "长视频有同音错字" in html_doc


def test_attach_exact_pauses() -> None:
    lines = [
        {"start": 0.5, "end": 2.0, "text": "第一句"},
        {"start": 2.75, "end": 4.0, "text": "第二句"},
        {"start": 3.9, "end": 5.0, "text": "第三句"},
    ]
    out = attach_exact_pauses(lines)
    assert out[0]["pause_before_s"] is None
    assert out[1]["pause_before_s"] == 0.75
    assert out[2]["pause_before_s"] == 0.0
