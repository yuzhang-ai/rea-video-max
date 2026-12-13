"""Unit tests for P1 v2 rhythm engine, boundary candidates, ducking, word-sync, chart, and breakdown packager."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np

from video_rea_studio.analyzer import build_copywriting_pack, count_spoken_units
from video_rea_studio.asr_runner import AsrResult
from video_rea_studio.breakdown_packager import (
    build_breakdown_tasks_v2,
    render_our_breakdown_v2_markdown,
)
from video_rea_studio.cli import build_parser
from video_rea_studio.rhythm_chart import render_rhythm_chart
from video_rea_studio.rhythm_engine import (
    compute_human_feel_appendix,
    compute_rhythm_tracks,
    compute_segment_metrics,
    deduplicate_text_events,
    detect_boundary_candidates,
    extract_visual_events,
    extract_word_timeline,
    measure_motion_speech_sync,
    measure_motion_word_sync,
    measure_music_ducking,
)


def _write_stereo_wav(path: Path, left: np.ndarray, right: np.ndarray, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stereo = np.stack([left, right], axis=1)
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_spoken_unit_counting_and_comma_clause_sentence_length(tmp_path: Path) -> None:
    assert count_spoken_units("OpenAI拿它当标题") == 6  # 1 English word + 5 CJK chars
    segs = [
        {"start": 0.0, "end": 3.0, "text": "从去年下半年开始,有一个词被反复提起"},
        {"start": 3.0, "end": 6.0, "text": "OpenAI拿它当标题,做Claude那家公司连写了好几篇"},
        {"start": 6.0, "end": 9.0, "text": "DeepSeek干脆开源了一个,连面试都开始考它"},
    ]
    asr = AsrResult(
        speech_dir=tmp_path,
        wav_path=None,
        has_speech=True,
        transcript_text="\n".join(s["text"] for s in segs),
        segments=segs,
        info={"detected_language": "zh", "char_count": 70, "chars_per_minute": 290.0},
    )
    pack = build_copywriting_pack(asr)
    assert pack["sentence_unit_basis"] == "whisper_segments"
    assert pack["sentence_count"] == 6
    assert 7.0 <= pack["avg_sentence_chars"] <= 11.5


def test_word_timeline_pauses_and_boundary_candidates() -> None:
    segs = [
        {
            "start": 0.0,
            "end": 4.0,
            "text": "最近很多人问我",
            "words": [
                {"start": 0.0, "end": 1.0, "word": "最近"},
                {"start": 1.0, "end": 2.0, "word": "很多人"},
                {"start": 2.0, "end": 3.2, "word": "问我"},
            ],
        },
        {
            "start": 4.2,
            "end": 8.0,
            "text": "所以今天聊一聊",
            "words": [
                {"start": 4.2, "end": 4.6, "word": "所以"},
                {"start": 4.6, "end": 5.5, "word": "今天聊一聊"},
            ],
        },
    ]
    words, pauses = extract_word_timeline(segs)
    assert len(words) == 5
    assert len(pauses) == 1
    assert pauses[0]["dur"] == 1.0
    assert pauses[0]["strong"] is True

    bd: dict[str, Any] = {
        "shots": [
            {"id": "shot_001", "index": 1, "start": 0.0, "end": 4.0, "duration": 4.0, "transition_in": "start", "keyframes": [{"t": 0.0, "role": "first"}]},
            {"id": "shot_002", "index": 2, "start": 4.0, "end": 12.0, "duration": 8.0, "transition_in": "wipe", "keyframes": [{"t": 4.0, "role": "first"}, {"t": 4.25, "role": "change"}]},
        ],
        "audio": {"music": {"segments": [[0.0, 12.0]], "section_changes": [4.0]}, "sfx": {"events": [{"t": 4.1, "type": "pop"}]}},
    }
    cands = detect_boundary_candidates(12.0, segs, pauses, bd)
    assert len(cands) >= 1
    assert cands[0]["signal_count"] >= 3
    assert "停顿≥0.6s" in cands[0]["signals"]
    assert "口头转场词" in cands[0]["signals"]


def test_measure_music_ducking_on_synthetic_stems(tmp_path: Path) -> None:
    sr = 16000
    t = np.linspace(0.0, 4.0, sr * 4, endpoint=False, dtype=np.float32)
    tone = np.sin(2.0 * np.pi * 440.0 * t)
    # First 2s: vocals silent, music at amp 0.20 (-17 dB); next 2s: vocals loud (amp 0.30), music ducked to 0.05 (-29 dB, ~12 dB drop)
    voc = np.where(t >= 2.0, 0.30 * tone, 0.0)
    mus = np.where(t >= 2.0, 0.05 * tone, 0.20 * tone)
    _write_stereo_wav(tmp_path / "rea" / "stems" / "vocals.wav", voc, voc, sr=sr)
    _write_stereo_wav(tmp_path / "rea" / "stems" / "music.wav", mus, mus, sr=sr)

    res = measure_music_ducking(tmp_path, {"audio": {"music": {"segments": [[0.0, 4.0]]}}})
    assert res["measured"] is True
    assert 10.0 <= float(res["ducking_db"]) <= 14.0
    assert res["window_s"] == 0.5
    assert float(res["solo_music_seconds"]) == 2.0
    assert float(res["voice_seconds"]) == 2.0
    assert res["low_sample_warning"] is True


def test_deduplicate_text_events_collapses_hud_code_and_fragments() -> None:
    raw = [
        {"t0": 0.0, "t1": 1.0, "text": "REC 00:00:00:00", "band": "top", "kind": "title", "kind_zh": "标题", "bbox": [0.04, 0.03, 0.1, 0.02], "shot": 1},
        {"t0": 2.0, "t1": 3.0, "text": "REC 00:00:02:00", "band": "top", "kind": "title", "kind_zh": "标题", "bbox": [0.04, 0.03, 0.1, 0.02], "shot": 1},
        {"t0": 2.0, "t1": 3.0, "text": "export const slamIn = (f: number) => {", "band": "middle", "kind": "label", "kind_zh": "文字标注", "bbox": [0.2, 0.4, 0.5, 0.03], "shot": 1},
        {"t0": 4.0, "t1": 5.0, "text": "核心原则一", "band": "top", "kind": "title", "kind_zh": "标题", "bbox": [0.3, 0.15, 0.2, 0.05], "shot": 2},
        {"t0": 6.0, "t1": 7.0, "text": "核心原则一", "band": "top", "kind": "title", "kind_zh": "标题", "bbox": [0.31, 0.15, 0.2, 0.05], "shot": 2},
        {"t0": 8.0, "t1": 9.0, "text": "核心原则一", "band": "top", "kind": "title", "kind_zh": "标题", "bbox": [0.31, 0.16, 0.2, 0.05], "shot": 2},
    ]
    merged, stats = deduplicate_text_events(raw)
    assert stats["raw_fragments"] == 6
    assert stats["hud_collapsed"] == 2
    assert stats["bg_code_filtered"] == 1
    assert stats["merged_count"] == 1
    assert len(merged) == 1
    assert merged[0]["t0"] == 4.0 and merged[0]["t1"] == 9.0
    assert merged[0]["merged_fragments"] == 3


def test_motion_word_sync_and_rhythm_chart_and_breakdown_md(tmp_path: Path) -> None:
    bd: dict[str, Any] = {
        "shots": [
            {
                "id": "shot_001",
                "index": 1,
                "start": 0.0,
                "end": 15.0,
                "duration": 15.0,
                "transition_in": "start",
                "keyframes": [
                    {"t": 0.0, "frame": 0, "role": "first"},
                    {"t": 2.05, "frame": 62, "role": "change"},
                    {"t": 8.10, "frame": 243, "role": "change"},
                ],
                "assets": {"first_frame": "shots/shot_001_first.jpg"},
            },
            {
                "id": "shot_002",
                "index": 2,
                "start": 15.0,
                "end": 30.0,
                "duration": 15.0,
                "transition_in": "wipe",
                "keyframes": [
                    {"t": 15.0, "frame": 450, "role": "first"},
                    {"t": 18.02, "frame": 541, "role": "change"},
                ],
                "assets": {"first_frame": "shots/shot_002_first.jpg"},
            },
        ],
        "audio": {"music": {"segments": [[0.0, 20.0]], "section_changes": [15.0]}, "sfx": {"events": [{"t": 15.0, "type": "ding"}]}},
    }
    words = [
        {"start": 2.0, "end": 2.4, "word": "核心"},
        {"start": 8.0, "end": 8.5, "word": "原理"},
        {"start": 18.0, "end": 18.4, "word": "效果"},
    ]
    segments = [
        {"start": 2.0, "end": 5.0, "text": "核心逻辑在这里"},
        {"start": 8.0, "end": 12.0, "text": "原理其实很清晰"},
        {"start": 18.0, "end": 22.0, "text": "效果可以直接复用"},
    ]
    vis = extract_visual_events(bd)
    sync = measure_motion_speech_sync(vis, words, segments, 30.0)
    assert sync["measured"] is True
    assert sync["sentence_sync"]["measured_ratio"] == 1.0
    assert sync["sentence_sync"]["random_ratio"] < 0.2
    assert sync["sentence_sync"]["lift_pct"] > 50.0
    assert sync["word_sync"]["tol_0_15s"]["measured_ratio"] == 1.0
    assert len(sync["examples"]) == 3

    # Backward-compatible wrapper still returns measured sync payload
    legacy_sync = measure_motion_word_sync(vis, words, 30.0, tolerance_s=0.15)
    assert legacy_sync["measured"] is True

    tracks = compute_rhythm_tracks(30.0, vis, words, [{"t": 7.0, "end": 8.0, "dur": 1.0, "strong": True}], bd, [{"t0": 2.0, "t1": 4.0, "text": "核心"}])
    segs_spec = [
        {"start_s": 0.0, "end_s": 15.0, "title": "开场点题", "role": "抛出主题", "persuasion": "证明值得看", "evidence": "成片画面", "transition_to_next": "划像+停顿"},
        {"start_s": 15.0, "end_s": 30.0, "title": "核心方法", "role": "讲流程", "persuasion": "展示可复用性", "evidence": "实操步骤", "transition_to_next": "收尾"},
    ]
    seg_rows, warns = compute_segment_metrics(segs_spec, 30.0, vis, words, [{"t": 7.0, "end": 8.0, "dur": 1.0}], bd, [{"t0": 2.0, "t1": 4.0, "text": "核心"}])
    assert not warns
    assert seg_rows[0]["share_label"] == "50%"
    assert seg_rows[0]["music_ratio_pct"] == 100

    png = render_rhythm_chart(tracks, seg_rows, [{"t": 8.0, "type": "新问题", "note": "抛悬念"}], tmp_path / "节奏谱.png", title="测试样本")
    assert png.is_file() and png.stat().st_size > 4000

    asset_pack: dict[str, Any] = {
        "ingest": {"original_source": "demo.mp4", "work_width": 1920, "work_height": 1080, "duration": 30.0},
        "pacing_profile": {"total_duration": 30.0, "shot_count": 2},
    }
    four_layer: dict[str, Any] = {
        "visual": {
            "review_applied": False,
            "production_mix": [{"type": "rendered", "label_zh": "代码/模板渲染", "ratio": 0.9, "seconds": 27.0}],
            "rendered_scene_count": 2,
            "glow_scene_count": 1,
            "top_grounds": ["#090907"],
            "top_palette": [{"hex": "#c1d4c7", "weight": 0.5}],
        },
        "text": {
            "total_cues": 1,
            "dedup_stats": {"raw_fragments": 3, "hud_collapsed": 1, "bg_code_filtered": 0, "merged_count": 1},
            "by_kind": {"字幕": {"count": 1, "bands": {"bottom": 1}, "fills": {"白字": 1}, "styles": []}},
            "anim_in_counts": {},
            "anim_out_counts": {},
            "has_overlays_ass": False,
        },
        "sound": {
            "duration_s": 30.0,
            "voice_ratio_pct": 60.0,
            "music_ratio_pct": 66.7,
            "music_seconds": 20.0,
            "music_ratio_basis": "按有效配乐片段总时长 20.0s ÷ 全片 30.0s 计算",
            "tempo_bpm": 120.0,
            "musical_key": "D minor",
            "sfx_count": 1,
            "sfx_by_type": {"ding": 1},
            "sfx_triggers": {"切镜": 1},
            "ducking": {
                "measured": True,
                "music_with_voice_db": -45.0,
                "music_without_voice_db": -36.5,
                "ducking_db": 8.5,
                "window_s": 0.5,
                "voice_seconds": 15.0,
                "solo_music_seconds": 5.0,
                "low_sample_warning": True,
            },
        },
        "motion": {"transitions": {"wipe": 1}, "camera_support": {"fixed": 2}, "scene_motion": {"zoom": 1, "pan": 0, "static": 1}, "speech_sync": sync},
    }
    hf = compute_human_feel_appendix([{"start": 2.0, "end": 4.0, "text": "我觉得这个核心原理不错", "prosody": {"rate": 5.0}, "pause_before_s": None}], 30.0)
    tasks = build_breakdown_tasks_v2(tmp_path, asset_pack, {"lines": []}, [], four_layer, hf)
    tasks["structure_skeleton"] = "开场点题 → 核心方法"
    tasks["segments"] = segs_spec
    tasks["rehooks"] = [{"t": 8.0, "type": "新问题", "note": "抛悬念"}]
    tasks["production_notes"]["visual_types_by_segment"] = [{"type": "暗底知识动画", "segments": "1-2段", "note": "讲原理时用"}]
    md = render_our_breakdown_v2_markdown(asset_pack, tasks, seg_rows, warns, [], four_layer, hf)
    assert "第一部分 · 节奏与结构" in md
    assert "第二部分 · 四层制作拆解" in md
    assert "附录 · 活人感可量化指标" in md
    assert "压低 `8.5 dB`" in md
    assert "仅供参考" in md
    assert "句级与字级同步（实测 vs 随机基线）" in md
    assert "开场点题 → 核心方法" in md
    # Unreviewed pixel mix should be moved to Appendix once Agent visual types are provided
    assert "未复核原始像素信号参考" in md.split("附录 · 活人感可量化指标")[1]
    assert "代码/模板渲染" not in md.split("### 2.1 画面层")[1].split("### 2.2 文本层")[0]

    parser = build_parser()
    parsed = parser.parse_args(["breakdown", str(tmp_path), "--title", "测试"])
    assert parsed.command == "breakdown" and parsed.title == "测试"
