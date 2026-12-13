"""Unit tests for analyzer, visuals, packager, OCR gating, and validate pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from video_rea_studio.analyzer import (
    analyze_all,
    clean_packaging_cues,
    compare_hook_panel,
    compute_weighted_hook_score,
    detect_repetitive_shot_descriptions,
    extract_review_tasks,
    merge_review_into_shots,
    reconcile_audio_truth,
)
from video_rea_studio.asr_runner import AsrResult, align_asr_to_shots
from video_rea_studio.cli import compute_transcript_lcs_metrics
from video_rea_studio.cli import main as cli_main
from video_rea_studio.config import resolve_chinese_font
from video_rea_studio.ingest import IngestResult
from video_rea_studio.packager import write_studio_outputs
from video_rea_studio.rea_runner import ReaRunResult, decide_ocr_enabled, decide_ocr_plan
from video_rea_studio.visuals import render_clean_audio_chart, render_clean_storyboard


def _make_asr(tmp_path: Path, *, has_speech: bool) -> AsrResult:
    speech_dir = tmp_path / "speech"
    speech_dir.mkdir(parents=True, exist_ok=True)
    if has_speech:
        segs = [
            {
                "id": 1,
                "start": 0.2,
                "end": 2.9,
                "text": "这个Harness到底是什么",
                "words": [
                    {"start": 0.2, "end": 0.6, "word": "这个"},
                    {"start": 0.6, "end": 1.3, "word": "Harness"},
                    {"start": 1.3, "end": 2.9, "word": "到底是什么"},
                ],
            }
        ]
        txt = "这个Harness到底是什么"
        (speech_dir / "transcript.txt").write_text(txt + "\n", encoding="utf-8")
        (speech_dir / "transcript_timestamped.txt").write_text("[00:00.20 -> 00:02.90] " + txt + "\n", encoding="utf-8")
        (speech_dir / "subtitles.srt").write_text("1\n00:00:00,200 --> 00:00:02,900\n" + txt + "\n", encoding="utf-8")
        (speech_dir / "segments.jsonl").write_text(json.dumps(segs[0], ensure_ascii=False) + "\n", encoding="utf-8")
        info = {"has_speech": True, "segment_count": 1, "char_count": 14, "chars_per_minute": 210.0, "detected_language": "zh"}
    else:
        segs = []
        txt = ""
        for name in ("transcript.txt", "transcript_timestamped.txt", "subtitles.srt", "segments.jsonl"):
            (speech_dir / name).write_text("", encoding="utf-8")
        info = {"has_speech": False, "segment_count": 0, "char_count": 0, "chars_per_minute": 0.0, "detected_language": "none"}
    (speech_dir / "asr_info.json").write_text(json.dumps(info), encoding="utf-8")
    return AsrResult(speech_dir=speech_dir, wav_path=None, has_speech=has_speech, transcript_text=txt, segments=segs, info=info)


def test_decide_ocr_gating() -> None:
    assert decide_ocr_plan("auto", 38.0)[0] == "native_full"
    strategy, reason = decide_ocr_plan("auto", 120.3)
    assert strategy == "studio_sampled"
    assert reason and "降采样 OCR" in reason
    assert decide_ocr_enabled("auto", 38.0)[0] is True
    assert decide_ocr_enabled("auto", 120.3)[0] is False
    assert decide_ocr_enabled("on", 120.3)[0] is True
    assert decide_ocr_plan("off", 10.0)[0] == "off"


def test_reconcile_suppresses_phantom_voice_on_instrumental() -> None:
    breakdown = {
        "source": {"duration": 60.0},
        "audio": {
            "has_audio": True,
            "duration": 60.0,
            "voice": {"present": True, "style": "singing", "f0_median_hz": 401.2},
            "music": {"present": True, "tempo_bpm": 123.0, "key": {"tonic": "F", "mode": "major"}},
            "sfx": {"events": []},
        },
    }
    asr_empty = AsrResult(Path("."), None, False, "", [], {"has_speech": False, "segment_count": 0})
    truth = reconcile_audio_truth(breakdown, asr_empty)
    assert truth["voice_present"] is False
    assert truth["voice_suppressed_false_positive"] is True
    assert truth["tempo_bpm"] == 123.0
    assert truth["musical_key"] == "F major"


def test_clean_packaging_cues_filters_debris_and_dups() -> None:
    bd = {
        "packaging": {
            "text_cues": [
                {"id": "1", "t0": 0.1, "t1": 1.0, "text": ">", "conf": 0.4, "kind_zh": "文字标注"},
                {"id": "2", "t0": 0.5, "t1": 1.5, "text": "OpenAI", "conf": 0.99, "kind_zh": "文字标注"},
                {"id": "3", "t0": 0.52, "t1": 1.5, "text": "openai", "conf": 0.98, "kind_zh": "文字标注"},
            ]
        }
    }
    pkg = clean_packaging_cues(bd)
    assert pkg["noise_filtered_count"] == 1
    assert pkg["clean_count"] == 1
    assert pkg["text_cues"][0]["text"] == "OpenAI"


def test_weighted_hook_score_and_review_merge() -> None:
    score = compute_weighted_hook_score(
        {
            "visual_impact": 90,
            "verbal_hook": 80,
            "emotional_arousal": 70,
            "info_density": 80,
            "pacing_control": 80,
        }
    )
    # 90*0.3 + 80*0.25 + 70*0.15 + 80*0.15 + 80*0.15 = 27 + 20 + 10.5 + 12 + 12 = 81.5
    assert score == 81.5

    shots = [{"id": "shot_001", "production_label": "code_render", "production_label_zh": "代码/模板渲染", "production_confidence": 0.6}]
    merged = merge_review_into_shots(
        shots,
        {
            "shots": [
                {
                    "id": "shot_001",
                    "answer": {
                        "narrative_function_tag": "权威/热点背书",
                        "description": "行业新闻网页快切",
                        "label_probs": {"screen_capture": 0.9, "code_render": 0.1},
                    },
                }
            ]
        },
    )
    assert merged[0]["narrative_function_tag"] == "权威/热点背书"
    assert merged[0]["production_label"] == "screen_capture"


def test_end_to_end_package_render_and_validate(tmp_path: Path) -> None:
    rea_dir = tmp_path / "rea"
    shots_dir = rea_dir / "shots"
    shots_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (640, 360), "#2563eb").save(shots_dir / "shot_001_first.jpg")
    Image.new("RGB", (640, 360), "#0f766e").save(shots_dir / "shot_002_first.jpg")

    ingest = IngestResult(
        original_source="demo.mp4",
        raw_video_path=tmp_path / "demo.mp4",
        working_video_path=tmp_path / "demo.mp4",
        duration=4.5,
        raw_width=1280,
        raw_height=720,
        work_width=1280,
        work_height=720,
        fps=30.0,
        has_audio=True,
        cropped=False,
        crop_rect=None,
        is_screen_recording_ui=False,
        warnings=[],
    )
    rea_run = ReaRunResult(
        rea_dir=rea_dir,
        breakdown_path=rea_dir / "breakdown.json",
        videomd_path=None,
        command=["rea-video"],
        ocr_enabled=True,
        ocr_skip_reason=None,
        elapsed_seconds=1.2,
    )
    breakdown = {
        "source": {"duration": 4.5, "width": 1280, "height": 720},
        "audio": {
            "has_audio": True,
            "duration": 4.5,
            "voice": {"present": True, "style": "speech"},
            "music": {"present": True, "segments": [[0.5, 4.5]], "tempo_bpm": 96.0, "key": {"tonic": "C", "mode": "major"}, "beats": [0.5, 1.125, 1.75]},
            "sfx": {"events": [{"t": 2.1, "type": "pop", "sync_with_visual": True, "on": {"what": "切镜"}}]},
            "cuts_on_beat_ratio": 0.5,
            "cuts_on_onset_ratio": 1.0,
            "energy_curve": [-120.0, -35.0, -14.0, -24.0],
        },
        "packaging": {"text_cues": [{"id": "t1", "t0": 0.6, "t1": 2.0, "text": "Harness", "conf": 0.99, "kind_zh": "花字"}]},
        "shots": [
            {
                "id": "shot_001",
                "index": 1,
                "start": 0.0,
                "end": 2.2,
                "duration": 2.2,
                "transition_in": "start",
                "base": {"label": "screen_capture", "label_zh": "屏幕录制/截图", "confidence": 0.85},
                "assets": {"first_frame": "shots/shot_001_first.jpg"},
            },
            {
                "id": "shot_002",
                "index": 2,
                "start": 2.2,
                "end": 4.5,
                "duration": 2.3,
                "transition_in": "cut",
                "base": {"label": "live_action", "label_zh": "实拍", "confidence": 0.91},
                "assets": {"first_frame": "shots/shot_002_first.jpg"},
            },
        ],
        "summary": {"aspects": ["剪辑：测试样片"]},
    }
    asr = _make_asr(tmp_path, has_speech=True)
    aligned = align_asr_to_shots(asr.segments, breakdown["shots"])
    assert "Harness" in aligned["shot_001"]["spoken_text"]

    pack = analyze_all(ingest, rea_run, breakdown, asr)
    review_pack = extract_review_tasks(pack)
    font = resolve_chinese_font()
    sb = render_clean_storyboard(pack, rea_dir, tmp_path / "storyboard_clean.jpg", font_path=font)
    au = render_clean_audio_chart(pack, tmp_path / "audio_clean.png", font_path=font)
    write_studio_outputs(tmp_path, pack, storyboard_path=sb, audio_chart_path=au, review_pack=review_pack)

    (rea_dir / "breakdown.json").write_text(json.dumps(breakdown, ensure_ascii=False), encoding="utf-8")
    ref_file = tmp_path / "truth.txt"
    ref_file.write_text("这个 Harness 到底是什么", encoding="utf-8")
    exit_code = cli_main(["validate", str(tmp_path), "--transcript-ref", str(ref_file)])
    assert exit_code == 0

    # Verify scalar energy_curve polyline rendered non-background cyan pixels (#38bdf8 = (56, 189, 248)).
    with Image.open(au) as chart_im:
        colors = [rgb for _, rgb in (chart_im.getcolors(maxcolors=100_000) or [])]
        assert any(isinstance(c, tuple) and c[0] < 80 and c[1] > 170 and c[2] > 230 for c in colors)

    # Verify apply-review round-trip persists Hook 5D score and methodology.
    review_pack["hook_review"] = {
        "formula_id": "curiosity_gap",
        "scores": {
            "visual_impact": 88,
            "verbal_hook": 90,
            "emotional_arousal": 80,
            "info_density": 84,
            "pacing_control": 82,
        },
        "diagnosis": "首镜直接上概念拆解与快切",
    }
    review_pack["reusable_methodology"]["core_structure_summary"] = "先抛反问再拆组件"
    review_pack["shots"][0]["answer"]["narrative_function_tag"] = "悬念/提问开篇"
    (tmp_path / "review_pack.json").write_text(json.dumps(review_pack, ensure_ascii=False), encoding="utf-8")

    assert cli_main(["apply-review", str(tmp_path)]) == 0
    md_out = (tmp_path / "deconstruct_report.md").read_text(encoding="utf-8")
    # Single-video report must separate Agent attribution and NEVER print lone composite Hook score.
    assert "85.8 / 100" not in md_out
    assert "〔Agent 判断〕" in md_out
    assert "〔工具测量〕" in md_out
    assert "先抛反问再拆组件" in md_out


def test_repetition_warning_and_hook_panel() -> None:
    shots = [{"visual_summary": "完全复制粘贴的一句模板描述"} for _ in range(5)]
    warns = detect_repetitive_shot_descriptions(shots)
    assert warns and "100%" in warns[0]

    # Hook panel requires >=3 videos
    sample = {
        "hook_forensics": {
            "window_3s": {"shot_count": 2, "cut_count": 1, "avg_shot_s": 1.5, "sfx_count_0_3_5s": 1},
            "agent_formula": "curiosity_gap",
            "agent_scores": {"visual_impact": 80, "verbal_hook": 85, "emotional_arousal": 75, "info_density": 80, "pacing_control": 82},
        }
    }
    panel = compare_hook_panel([("v1", sample), ("v2", sample), ("v3", sample)])
    assert panel["panel_size"] == 3
    assert panel["panel_mean_score"] is not None

    lcs = compute_transcript_lcs_metrics("这是Claude工具", "这是Cloud工具")
    assert lcs is not None and 0.6 <= lcs["lcs_recall"] < 1.0


def test_validate_reads_rea_breakdown_speech_lines(tmp_path: Path) -> None:
    bd = tmp_path / "breakdown.json"
    bd.write_text(json.dumps({"speech": {"lines": [{"text": "OpenAI拿它当标题"}]}}, ensure_ascii=False), encoding="utf-8")
    ref = tmp_path / "ref.txt"
    ref.write_text("OpenAI拿它当标题", encoding="utf-8")
    assert cli_main(["validate", str(tmp_path), "--hyp-transcript", str(bd), "--transcript-ref", str(ref)]) == 0


def test_signal_mix_stays_uncontaminated_after_review() -> None:
    from video_rea_studio.analyzer import _extract_shot_production

    shot = {
        "deterministic": {"probs": {"ai_video": 0.62, "live_action": 0.10}},
        "base": {"label": "live_action", "confidence": 0.90},
        "review": {"label_probs": {"live_action": 0.95, "avatar": 0.05}},
    }
    lbl, _, _, src, sig_lbl, _, sig_conf = _extract_shot_production(shot)
    assert lbl == "live_action" and src == "review"
    assert sig_lbl == "ai_video" and sig_conf == 0.62

