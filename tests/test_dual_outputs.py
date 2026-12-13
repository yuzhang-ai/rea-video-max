"""Unit tests for v2.0 dual outputs: `agent_blueprint.py` and `human_atlas.py`."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml
from PIL import Image

from video_rea_studio import agent_blueprint
from video_rea_studio.agent_blueprint import apply_v2_review, write_agent_blueprint
from video_rea_studio.human_atlas import (
    _extract_tempo_bpm,
    _normalize_av_associations,
    render_human_atlas,
    render_overview_atlas_png,
    render_rhythm_atlas_png,
)
from video_rea_studio.v2_schema import (
    HUMAN_VIDEO_ALLOWLIST,
    SCHEMA_VERSION,
    build_run_envelope,
    make_interval,
    scoped_id,
)
from video_rea_studio.v2_validator import validate_v2_video_bundle


def _build_rich_fixture(tmp_path: Path) -> dict[str, Any]:
    """Create a realistic v2.0 input bundle matching Workers A & B contracts."""
    envelope = build_run_envelope(
        run_id="demo_v2_run",
        mode="video",
        sha256="a99d119b90b71234567890abcdef",
        duration_s=60.0,
        fps=30.0,
        width=1920,
        height=1080,
        title="AI工具拆解测试样本",
        original_source="https://example.local/video/demo",
    )
    mid = envelope["media_id"]

    # Create mock source frame & sheets so relative path resolution works
    src_dir = tmp_path / "src_run"
    (src_dir / "rea" / "frames").mkdir(parents=True, exist_ok=True)
    frame_img = src_dir / "rea" / "frames" / "shot_001_first.jpg"
    Image.new("RGB", (160, 90), "#1e293b").save(frame_img)
    sheet_img = src_dir / "unique_assets_sheet.jpg"
    Image.new("RGB", (320, 180), "#0f172a").save(sheet_img)
    sb_img = src_dir / "storyboard_clean.jpg"
    Image.new("RGB", (320, 180), "#0f172a").save(sb_img)

    s1 = scoped_id(mid, "shot", 1)
    s2 = scoped_id(mid, "shot", 2)
    s3 = scoped_id(mid, "shot", 3)
    s4 = scoped_id(mid, "shot", 4)
    t1 = scoped_id(mid, "tpl", 1)
    t2 = scoped_id(mid, "tpl", 2)
    a1 = scoped_id(mid, "ast", 1)
    a2 = scoped_id(mid, "ast", 2)
    pk1 = scoped_id(mid, "peak", 1)
    pk2 = scoped_id(mid, "peak", 2)
    rc1 = scoped_id(mid, "cand", 1)
    l1 = scoped_id(mid, "line", 1)
    l2 = scoped_id(mid, "line", 2)
    l3 = scoped_id(mid, "line", 3)

    assets_manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "summary": {
            "template_count": 2,
            "total_assets": 2,
            "sfx_motif_count": 2,
            "counts_by_kind": {"embedded_asset": 1, "sticker_overlay": 1},
        },
        "template_clusters": [
            {
                "asset_id": t1,
                "display_alias": "T1_深蓝动效画布",
                "occurrence_count": 2,
                "total_duration_s": 30.0,
                "exemplar_image": "rea/frames/shot_001_first.jpg",
                "dominant_palette": ["#0f172a", "#38bdf8", "#f8fafc"],
                "production_label": "motion_graphics",
                "member_shot_ids": [s1, s3],
                "source_status": "inferred_signal",
                "rights_status": "unknown",
                "recreation_refs": ["使用矢量图形与深蓝渐变背景重建"],
            },
            {
                "asset_id": t2,
                "display_alias": "T2_实拍口播中景",
                "occurrence_count": 2,
                "total_duration_s": 30.0,
                "exemplar_image": None,
                "dominant_palette": ["#1e293b", "#10b981"],
                "production_label": "live_action",
                "member_shot_ids": [s2, s4],
                "source_status": "unknown",
                "rights_status": "unknown",
                "recreation_refs": ["固定机位口播补光实拍"],
            },
        ],
        "assets": [
            {
                "asset_id": a1,
                "display_alias": "EMB_架构图",
                "kind": "embedded_asset",
                "representation": "embedded_original",
                "occurrences": [{"shot_id": s1, "start_s": 1.0, "end_s": 6.0}],
                "source_status": "inferred_signal",
                "rights_status": "unknown",
                "provenance_guess": "自制矢量结构图",
                "source_evidence": "锐利边缘+低噪点",
                "recreation_refs": ["SVG/Figma 复刻"],
            },
            {
                "asset_id": a2,
                "display_alias": "HUD_红箭头贴纸",
                "kind": "sticker_overlay",
                "representation": "flattened_crop",
                "occurrences": [{"shot_id": s3, "start_s": 32.0, "end_s": 36.0}],
                "source_status": "unknown",
                "rights_status": "commercial_stock_suspected",
                "provenance_guess": "剪映贴纸库",
                "source_evidence": "高频常见箭头形状",
                "recreation_refs": ["用开源图标库箭头替换"],
            },
        ],
        "audio_provenance": {
            "source_status": "unknown",
            "rights_status": "platform_music_suspected",
            "voice_present": True,
            "music_ratio_pct": 75.0,
            "tempo_bpm": 122.0,
            "musical_key": "C minor",
            "stems": {"vocals": "rea/stems/vocals.wav", "music": "rea/stems/music.wav"},
        },
        "sfx_motifs": [
            {
                "motif_id": "F1",
                "label": "whoosh_pop",
                "count": 3,
                "sync_rate": 0.85,
                "timestamps": [3.0, 15.0, 30.0],
                "audio_slice": "rea/sfx/F1.wav",
            },
            {
                "motif_id": "F2",
                "label": "ding_accent",
                "count": 2,
                "sync_rate": 0.9,
                "timestamps": [22.0, 46.0],
                "audio_slice": "rea/sfx/F2.wav",
            },
        ],
        "text_motion_summary": {
            "method": "burst_track_v2",
            "coverage": 0.88,
            "total_tracks": 6,
            "coverage_pct": 88.0,
            "anim_in_counts": {"slide_up": 4, "pop": 2},
            "anim_out_counts": {"fade": 5, "cut": 1},
            "fill_counts": {"#ffffff": 4, "#38bdf8": 2},
            "tracks": [
                {"text": "核心结论前置", "t0": 0.5, "t1": 3.5, "kind_zh": "大标题", "band": "middle", "anim_in": "pop"},
                {"text": "实测对比数据", "t0": 31.0, "t1": 38.0, "kind_zh": "要点花字", "band": "top", "anim_in": "slide_up"},
            ],
        },
        "unique_assets_sheet": "unique_assets_sheet.jpg",
    }

    times = [float(i * 2) for i in range(31)]
    performance_timeline: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "shot_performances": [
            {
                "shot_id": s1,
                "index": 1,
                "interval": make_interval(0.0, 15.0),
                "frame_range": [0, 450],
                "production_label": "motion_graphics",
                "confidence": 0.91,
                "transition_in": {"type": "start", "start_s": 0.0, "end_s": 0.0, "duration_s": 0.0, "score": 1.0},
                "camera_motion": {"move": "static", "flow_median": 0.8, "kenburns_score": 0.1},
                "visual_craft": {"ground": "dark_blue", "glow": True, "face_presence": 0.0},
                "motion_events": [
                    {"event_id": scoped_id(mid, "mot", 1), "t_s": 1.2, "kind": "slide_up", "easing": "ease_out", "magnitude": 0.42}
                ],
            },
            {
                "shot_id": s2,
                "index": 2,
                "interval": make_interval(15.0, 30.0),
                "frame_range": [450, 900],
                "production_label": "live_action",
                "confidence": 0.58,  # Low confidence -> enters uncertain_shot_tasks
                "transition_in": {"type": "dissolve", "start_s": 14.8, "end_s": 15.2, "duration_s": 0.4, "score": 0.84},
                "camera_motion": {"move": "push_in", "flow_median": 2.4, "zoom_per_s": 0.02},
                "visual_craft": {"ground": "neutral", "glow": False, "face_presence": 0.92},
                "motion_events": [],
            },
            {
                "shot_id": s3,
                "index": 3,
                "interval": make_interval(30.0, 45.0),
                "frame_range": [900, 1350],
                "production_label": "motion_graphics",
                "confidence": 0.88,
                "transition_in": {"type": "wipe", "start_s": 29.9, "end_s": 30.1, "duration_s": 0.2, "score": 0.79},
                "camera_motion": {"move": "pan_right", "flow_median": 3.8, "pan_px_per_s": 28.0},
                "visual_craft": {"ground": "dark_blue", "glow": True, "face_presence": 0.0},
                "motion_events": [
                    {"event_id": scoped_id(mid, "mot", 2), "t_s": 32.1, "kind": "pop", "easing": "spring", "magnitude": 0.75}
                ],
            },
            {
                "shot_id": s4,
                "index": 4,
                "interval": make_interval(45.0, 60.0),
                "frame_range": [1350, 1800],
                "production_label": "live_action",
                "confidence": 0.86,
                "transition_in": {"type": "cut", "start_s": 45.0, "end_s": 45.0, "duration_s": 0.0, "score": 0.95},
                "camera_motion": {"move": "static", "flow_median": 0.6, "face_presence": 0.88},
                "visual_craft": {"ground": "neutral", "glow": False, "face_presence": 0.88},
                "motion_events": [],
            },
        ],
        "summary": {
            "transition_counts": {"start": 1, "dissolve": 1, "wipe": 1, "cut": 1},
            "camera_move_counts": {"static": 2, "push_in": 1, "pan_right": 1},
            "easing_counts": {"ease_out": 1, "spring": 1},
            "slide_counts": {"slide_up": 1, "pop": 1},
            "total_motion_events": 2,
        },
        "av_associations": {
            "pairs": {
                "visual_change_to_sentence_start": {
                    "relation_type": "association",
                    "method": "circular_shift",
                    "measured_rate": 0.64,
                    "baseline_mean": 0.42,
                    "excess_pct": 22.0,
                    "z_score": 3.4,
                    "sample_n": 25,
                    "statistically_elevated": True,
                    "examples": [{"t": 15.0, "cue": "关键转折"}],
                },
                "visual_change_to_word_start": {
                    "relation_type": "association",
                    "method": "circular_shift",
                    "measured_rate": 0.31,
                    "baseline_mean": 0.34,
                    "excess_pct": -3.0,
                    "z_score": -0.5,
                    "sample_n": 25,
                    "statistically_elevated": False,
                    "examples": [],
                },
                "visual_change_to_sfx": {
                    "relation_type": "association",
                    "method": "circular_shift",
                    "measured_rate": 0.55,
                    "baseline_mean": 0.25,
                    "excess_pct": 30.0,
                    "z_score": 2.9,
                    "sample_n": 10,
                    "statistically_elevated": True,
                    "examples": [{"t": 30.0, "cue": "F1"}],
                },
            }
        },
        "rhythm_tracks_v2": {
            "duration": 60.0,
            "cuts": [15.0, 30.0, 45.0],
            "visual_change_curve": [[t, 12.0 + (t % 10) * 2.5] for t in times],
            "motion_intensity_curve": [[t, 20.0 + (t % 12) * 5.0] for t in times],
            "speech_rate_curve": [[t, 240.0 + ((t * 7) % 80)] for t in times],
            "prosody_pitch_curve": [[t, None if t in (14.0, 16.0) else (165.0 + (t % 8) * 6.0)] for t in times],
            "pauses": [{"t": 14.1, "end": 15.0, "dur": 0.9, "strong": True}, {"t": 29.4, "end": 29.9, "dur": 0.5, "strong": False}],
            "audio_energy_curve": [[t, -22.0 + ((t % 6) * 1.8)] for t in times],
            "music_segments": [[0.0, 45.0]],
            "music_section_changes": [15.0, 30.0],
            "beats": [float(i) for i in range(0, 60, 2)],
            "sfx_events": [{"t": 3.0, "type": "whoosh"}, {"t": 15.0, "type": "whoosh"}, {"t": 30.0, "type": "pop"}],
            "text_density_curve": [[t, 4.0 + (t % 6) * 1.5] for t in times],
        },
        "ducking_analysis": {
            "measured": True,
            "music_with_voice_db": -26.4,
            "music_without_voice_db": -18.2,
            "ducking_db": 8.2,
            "voice_seconds": 38.0,
            "solo_music_seconds": 7.0,
            "low_sample_warning": True,
        },
        "text_motion_summary": assets_manifest["text_motion_summary"],
    }

    # Long distinctive verbatim transcript lines to test zero leakage into human/atlas.html
    secret_lines = [
        "第一段完整逐字稿独家测试口播内容绝对不允许原样整句出现在面向人类的极简图谱网页当中否则属于严重泄露。",
        "第二段完整逐字稿独家测试口播内容包含许多具体示例步骤和口语化表述仅应保留在工程目录供模型按需检索。",
        "第三段完整逐字稿独家测试口播内容总结了收尾互动话术与细节数据同样严禁被整段嵌入可视化网页源码内部。",
    ]
    structure_blueprint: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "opening_hook": {
            "window_s": 3.0,
            "visual_track": "首镜深蓝动效画布+大字标题弹出",
            "audio_track": "0.0s 起 BGM 进入，3.0s 音效卡点",
            "verbal_track": "首句提出核心悬念与反常识结论",
            "hook_shots": [s1],
            "summary": "0–3s 视觉大字+悬念提问同步入场",
        },
        "highlight_peaks": [
            {
                "event_id": pk1,
                "t": 15.2,
                "score": 2.85,
                "signals": ["视觉切镜", "语调拉升", "配乐换段"],
                "shot_id": s2,
                "label": "核心转折高光",
            },
            {
                "event_id": pk2,
                "t": 32.0,
                "score": 3.15,
                "signals": ["镜内动效峰值", "音效共振", "新花字弹出"],
                "shot_id": s3,
                "label": "数据对比爆发点",
            },
        ],
        "rehook_candidates": [
            {
                "event_id": rc1,
                "t": 30.0,
                "type": "画面大变化+亮数字",
                "score": 0.91,
                "signals": ["wipe转场", "数字爆发"],
                "cue": "中段抛出实测对比数据",
            }
        ],
        "ending_forensics": {
            "window_s": 10.0,
            "final_shot_duration_s": 15.0,
            "music_fade": True,
            "cta_signals": ["结尾收束提示"],
            "summary": "45s 后配乐停，干净口播收束",
        },
        "boundary_candidates": [
            {"t": 15.0, "time_label": "0:15", "signal_count": 3, "signals": ["停顿≥0.6s", "配乐段落变化", "dissolve转场"], "details": ["停顿0.9s"]},
            {"t": 30.0, "time_label": "0:30", "signal_count": 2, "signals": ["配乐段落变化", "wipe转场"], "details": ["镜#3"]},
        ],
        "timeline_context": [
            {"line_id": l1, "t": "0:00", "interval": make_interval(0.0, 14.0), "start_s": 0.0, "end_s": 14.0, "text": secret_lines[0], "rate": 260.0, "pause_s": 0.0},
            {"line_id": l2, "t": "0:15", "interval": make_interval(15.0, 35.0), "start_s": 15.0, "end_s": 35.0, "text": secret_lines[1], "rate": 275.0, "pause_s": 0.9},
            {"line_id": l3, "t": "0:36", "interval": make_interval(36.0, 58.0), "start_s": 36.0, "end_s": 58.0, "text": secret_lines[2], "rate": 245.0, "pause_s": 0.5},
        ],
        "human_feel_measured": {
            "has_speech": True,
            "sentence_chars": {"median": 11.0, "in_5_15_ratio": 0.78},
            "first_person_judgments": {"count": 4, "ratio": 0.35},
            "numbers": {"count": 6, "per_minute": 6.0},
            "prosody_summary": {"rate_median": 260.0, "pause_ge_0_5s_count": 2, "f0_median_hz": 178.0},
        },
        "stage2_constraints": {
            "target_speech_cpm": [240, 285],
            "sync_rule": "画面按句首切换，无需逐字卡点",
        },
        "agent_judgment": {
            "review_applied": False,
            "structure_skeleton": "",
            "segments": [],
            "rehooks": [],
            "rhythm_rules": {},
            "production_notes": {},
            "hook_review": {},
            "ending_review": {},
        },
    }

    rea_breakdown: dict[str, Any] = {
        "shots": [
            {"index": 1, "start": 0.0, "end": 15.0, "assets": {"first_frame": "rea/frames/shot_001_first.jpg"}},
            {"index": 2, "start": 15.0, "end": 30.0, "assets": {}},
            {"index": 3, "start": 30.0, "end": 45.0, "assets": {}},
            {"index": 4, "start": 45.0, "end": 60.0, "assets": {}},
        ]
    }

    return {
        "run_envelope": envelope,
        "assets_manifest": assets_manifest,
        "performance_timeline": performance_timeline,
        "structure_blueprint": structure_blueprint,
        "rea_breakdown": rea_breakdown,
        "source_run_dir": src_dir,
        "ids": {"s1": s1, "s2": s2, "s3": s3, "s4": s4, "t1": t1, "t2": t2, "pk1": pk1, "pk2": pk2, "rc1": rc1},
        "secret_lines": secret_lines,
    }


def test_write_agent_blueprint_complete_tree_and_frontmatter(tmp_path: Path) -> None:
    fx = _build_rich_fixture(tmp_path)
    out_dir = tmp_path / "bundle"

    written = write_agent_blueprint(
        out_dir,
        run_envelope=fx["run_envelope"],
        assets_manifest=fx["assets_manifest"],
        performance_timeline=fx["performance_timeline"],
        structure_blueprint=fx["structure_blueprint"],
        rea_breakdown=fx["rea_breakdown"],
        source_run_dir=fx["source_run_dir"],
    )

    expected_core = {
        "agent/INDEX.md",
        "agent/01_assets_and_provenance.md",
        "agent/02_performance_motion_rhythm.md",
        "agent/03_structure_hook_twist_ending.md",
        "agent/assets_manifest.json",
        "agent/performance_timeline.json",
        "agent/structure_blueprint.json",
        "agent/review_contract.json",
        "agent/shots/shot_001.json",
        "agent/shots/shot_002.json",
        "agent/shots/shot_003.json",
        "agent/shots/shot_004.json",
    }
    assert expected_core.issubset(set(written.keys()))
    for rel in expected_core:
        assert (out_dir / rel).is_file()

    # Validate INDEX.md YAML frontmatter + progressive-disclosure token table
    idx_text = (out_dir / "agent" / "INDEX.md").read_text(encoding="utf-8")
    m = re.match(r"^---\n(.*?)\n---\n", idx_text, flags=re.DOTALL)
    assert m is not None
    fm = yaml.safe_load(m.group(1))
    assert fm["schema_version"] == SCHEMA_VERSION
    assert fm["media_id"] == fx["run_envelope"]["media_id"]
    assert fm["shots"] == 4
    assert fm["review_applied"] is False
    assert fm["templates"] == 2
    assert fm["assets_count"] == 2
    assert fm["peaks_count"] == 2
    assert fm["rehook_candidates_count"] == 1
    assert "~Tokens" in idx_text
    assert "agent/01_assets_and_provenance.md" in idx_text
    assert "agent/shots/shot_001.json..shot_004.json" in idx_text

    # Validate Markdown reports contain tool-measured & baseline / ducking warnings
    md01 = (out_dir / "agent" / "01_assets_and_provenance.md").read_text(encoding="utf-8")
    assert "T1_深蓝动效画布" in md01
    assert "`unknown`" in md01
    assert "`F1`" in md01

    md02 = (out_dir / "agent" / "02_performance_motion_rhythm.md").read_text(encoding="utf-8")
    assert "visual_change_to_sentence_start" in md02
    assert "低样本量警告" in md02

    md03 = (out_dir / "agent" / "03_structure_hook_twist_ending.md").read_text(encoding="utf-8")
    assert "开篇三轨取证" in md03
    assert "target_speech_cpm" in md03

    # Validate per-shot exhaustive engineering card joins cross-signals
    shot1 = json.loads((out_dir / "agent" / "shots" / "shot_001.json").read_text(encoding="utf-8"))
    assert shot1["shot_id"] == fx["ids"]["s1"]
    assert shot1["linked_template_id"] == fx["ids"]["t1"]
    assert len(shot1["linked_assets"]) == 1
    assert len(shot1["overlapping_text_cues"]) == 1
    assert len(shot1["overlapping_sfx"]) == 1
    assert len(shot1["overlapping_asr_lines"]) == 1
    assert shot1["media_refs"]["first_frame"] is not None

    # Validate unified review_contract.json captures templates + low-confidence shot #2
    rc = json.loads((out_dir / "agent" / "review_contract.json").read_text(encoding="utf-8"))
    assert rc["schema_version"] == SCHEMA_VERSION
    assert len(rc["template_provenance_tasks"]) == 2
    assert len(rc["uncertain_shot_tasks"]) == 1
    assert rc["uncertain_shot_tasks"][0]["index"] == 2
    assert rc["visual_sheets"]["unique_assets_sheet"] is not None
    assert rc["visual_sheets"]["storyboard_clean"] is not None


def test_render_human_atlas_allowlist_valid_pngs_and_zero_leakage(tmp_path: Path) -> None:
    fx = _build_rich_fixture(tmp_path)
    out_dir = tmp_path / "bundle_human"

    # Write both agent and human outputs to also run full release-gate validator!
    write_agent_blueprint(
        out_dir,
        run_envelope=fx["run_envelope"],
        assets_manifest=fx["assets_manifest"],
        performance_timeline=fx["performance_timeline"],
        structure_blueprint=fx["structure_blueprint"],
        rea_breakdown=fx["rea_breakdown"],
        source_run_dir=fx["source_run_dir"],
    )
    human_out = render_human_atlas(
        out_dir,
        run_envelope=fx["run_envelope"],
        assets_manifest=fx["assets_manifest"],
        performance_timeline=fx["performance_timeline"],
        structure_blueprint=fx["structure_blueprint"],
    )

    # Strict HUMAN_VIDEO_ALLOWLIST check
    human_dir = out_dir / "human"
    actual_files = {p.name for p in human_dir.iterdir()}
    assert actual_files == set(HUMAN_VIDEO_ALLOWLIST)
    assert set(human_out.keys()) == set(HUMAN_VIDEO_ALLOWLIST)

    # Validate PNG integrity & exact dimensions
    with Image.open(human_dir / "overview_atlas.png") as ov_im:
        assert ov_im.size == (1800, 1120)
    with Image.open(human_dir / "rhythm_atlas.png") as rh_im:
        assert rh_im.size == (1800, 1260)

    # Validate self-contained HTML5: inline SVG, ZERO CDN, ZERO verbatim transcript leakage
    html_text = (human_dir / "atlas.html").read_text(encoding="utf-8")
    assert "<svg" in html_text
    assert 'src="overview_atlas.png"' in html_text
    assert 'src="rhythm_atlas.png"' in html_text
    assert not re.search(r"<(?:script|link)\b[^>]*(?:src|href)\s*=\s*['\"]https?://", html_text, re.IGNORECASE)
    for secret in fx["secret_lines"]:
        assert secret[:30] not in html_text
    # Ensure no raw shot-by-shot dump
    assert "shot_004" not in html_text

    # Write mock transcript file & run official v2 release-gate validator
    (out_dir / "speech").mkdir(parents=True, exist_ok=True)
    (out_dir / "speech" / "transcript.txt").write_text("\n".join(fx["secret_lines"]) * 2, encoding="utf-8")
    gate = validate_v2_video_bundle(out_dir)
    assert gate["valid"] is True, f"Release gate failed: {gate['errors']}"


def test_apply_v2_review_roundtrip_and_evidence_validation(tmp_path: Path) -> None:
    fx = _build_rich_fixture(tmp_path)
    out_dir = tmp_path / "bundle_review"
    ids = fx["ids"]

    write_agent_blueprint(
        out_dir,
        run_envelope=fx["run_envelope"],
        assets_manifest=fx["assets_manifest"],
        performance_timeline=fx["performance_timeline"],
        structure_blueprint=fx["structure_blueprint"],
        rea_breakdown=fx["rea_breakdown"],
        source_run_dir=fx["source_run_dir"],
    )
    render_human_atlas(
        out_dir,
        run_envelope=fx["run_envelope"],
        assets_manifest=fx["assets_manifest"],
        performance_timeline=fx["performance_timeline"],
        structure_blueprint=fx["structure_blueprint"],
    )

    # Place an existing agent/unique_assets_sheet.jpg to verify atomic commit preserves it
    sheet_live = out_dir / "agent" / "unique_assets_sheet.jpg"
    Image.new("RGB", (200, 120), "#111827").save(sheet_live)
    sheet_bytes_before = sheet_live.read_bytes()

    # Populate review_contract.json with valid evidence_ids + 1 intentional bad evidence_id
    rc_path = out_dir / "agent" / "review_contract.json"
    rc = json.loads(rc_path.read_text(encoding="utf-8"))

    rc["template_provenance_tasks"][0]["confirmed_alias"] = "主控深蓝信息图模板"
    rc["template_provenance_tasks"][0]["source_status"] = "inferred_agent"
    rc["template_provenance_tasks"][0]["rights_status"] = "owned_original"
    rc["template_provenance_tasks"][0]["recreation_note"] = "使用 React/Remotion 复刻深蓝卡片动画"

    rc["uncertain_shot_tasks"][0]["confirmed_label"] = "真人中景口播"
    rc["uncertain_shot_tasks"][0]["shot_size"] = "中景"
    rc["uncertain_shot_tasks"][0]["narrative_function_tag"] = "核心干货展开"

    rc["structure_tasks"]["structure_skeleton"] = "悬念钩子 → 机制拆解 → 数据反转 → 清晰收束"
    rc["structure_tasks"]["hook"] = {
        "hook_type": "反常识强断言",
        "mechanism": "前3秒直接抛出反直觉结论并用高对比深蓝花字定锚",
        "verdict": "开篇信息密度高，无寒暄废话",
        "evidence_ids": [ids["s1"]],
    }
    rc["structure_tasks"]["segments"] = [
        {
            "start_s": 0.0,
            "end_s": 15.0,
            "title": "反常识开篇",
            "role": "3秒立钩并界定议题",
            "persuasion": "抛出高认知落差",
            "evidence": "视觉标题+核心定义",
            "transition_to_next": "0.9s气口停顿+叠化切入",
            "evidence_ids": [ids["s1"]],
        },
        {
            "start_s": 15.0,
            "end_s": 45.0,
            "title": "机制拆解与数据反转",
            "role": "中段实证并完成注意力回收",
            "persuasion": "对照实验结果反驳旧观念",
            "evidence": "图表对比+中景口播",
            "transition_to_next": "配乐收停转入总结",
            "evidence_ids": [ids["s2"], ids["s3"], ids["pk2"]],
        },
        {
            "start_s": 45.0,
            "end_s": 60.0,
            "title": "行动收尾",
            "role": "给出可直接落地的收束动作",
            "persuasion": "浓缩为可执行清单",
            "evidence": "纯口播总结",
            "transition_to_next": "自然定帧结束",
            "evidence_ids": [ids["s4"]],
        },
    ]
    rc["structure_tasks"]["rehooks"] = [
        {
            "t": 30.0,
            "type": "亮数字",
            "note": "中段甩出实测对比数据完成反转",
            "mechanism": "wipe转场+音效F1+高对比卡片",
            "evidence_ids": [ids["s3"], ids["rc1"]],
        }
    ]
    rc["structure_tasks"]["ending"] = {
        "ending_type": "清单收束+轻行动引导",
        "cta_mechanism": "配乐撤出降低噪音突出末句",
        "verdict": "收尾利落不拖沓",
        "evidence_ids": [ids["s4"]],
    }
    rc["structure_tasks"]["rhythm_rules"] = {
        "fast_slow_alternation": "开篇与中段数据爆发加快，解释段放慢",
        "reusable_rules": [
            "按句首切画与弹字，不强求逐字卡点",
            "每30秒用数据卡片加音效完成一次再钩",
            "复用2套主模板稳定视觉识别度",
        ],
        "evidence_ids": [ids["s1"], ids["pk2"]],
    }
    rc["structure_tasks"]["effect_library"] = [
        {
            "effect_id": "EF01",
            "name": "深蓝标题弹入+Whoosh",
            "category": "packaging_text",
            "trigger": "段落开篇句首",
            "params": "pop 200ms + spring",
            "recreation_recipe": "CSS/Remotion scale(0.85->1.0) + 短瞬态音效",
            "evidence_ids": ["nonexistent_shot_999"],  # Rejected when strict_evidence=True!
        }
    ]
    rc_path.write_text(json.dumps(rc, ensure_ascii=False, indent=2), encoding="utf-8")

    # Default strict_evidence=True must raise ValueError BEFORE mutating any live file
    struct_before = (out_dir / "agent" / "structure_blueprint.json").read_bytes()
    with pytest.raises(ValueError, match="nonexistent_shot_999"):
        apply_v2_review(out_dir)
    assert (out_dir / "agent" / "structure_blueprint.json").read_bytes() == struct_before
    assert not (out_dir / ".v2_review_stage").exists()

    # Non-strict mode records warning and proceeds
    res = apply_v2_review(out_dir, strict_evidence=False)
    assert res["review_applied"] is True
    assert res["updated_templates"] == 1
    assert res["updated_shots"] == 1
    assert res["segments_count"] == 3
    assert res["rehooks_count"] == 1
    assert res["effect_library_count"] == 1
    assert any("nonexistent_shot_999" in w for w in res["warnings"])
    assert sheet_live.is_file() and sheet_live.read_bytes() == sheet_bytes_before
    assert not (out_dir / ".v2_review_stage").exists()

    # Verify agent outputs refreshed
    assets_after = json.loads((out_dir / "agent" / "assets_manifest.json").read_text(encoding="utf-8"))
    assert assets_after["template_clusters"][0]["display_alias"] == "主控深蓝信息图模板"
    assert assets_after["template_clusters"][0]["rights_status"] == "owned_original"

    shot1_after = json.loads((out_dir / "agent" / "shots" / "shot_001.json").read_text(encoding="utf-8"))
    assert shot1_after["media_refs"]["first_frame"] is not None  # Preserved across refresh!
    shot2_after = json.loads((out_dir / "agent" / "shots" / "shot_002.json").read_text(encoding="utf-8"))
    assert shot2_after["production_label"] == "真人中景口播"
    assert shot2_after["production_source"] == "agent_judgment"

    idx_after = (out_dir / "agent" / "INDEX.md").read_text(encoding="utf-8")
    assert "review_applied: true" in idx_after
    assert "悬念钩子 → 机制拆解 → 数据反转 → 清晰收束" in idx_after

    # Verify human outputs refreshed & strictly within allowlist
    human_dir = out_dir / "human"
    assert {p.name for p in human_dir.iterdir()} == set(HUMAN_VIDEO_ALLOWLIST)
    html_after = (human_dir / "atlas.html").read_text(encoding="utf-8")
    assert "Agent 已复核" in html_after
    assert "主控深蓝信息图模板" in html_after
    assert "反常识开篇" in html_after
    assert "按句首切画与弹字，不强求逐字卡点" in html_after

    # Fix the bad evidence_id and confirm clean zero-warning + strict mode + release-gate pass
    rc2 = json.loads(rc_path.read_text(encoding="utf-8"))
    rc2["structure_tasks"]["effect_library"][0]["evidence_ids"] = [ids["s1"]]
    rc_path.write_text(json.dumps(rc2, ensure_ascii=False, indent=2), encoding="utf-8")
    res2 = apply_v2_review(out_dir)
    assert res2["warnings"] == []
    assert sheet_live.is_file() and sheet_live.read_bytes() == sheet_bytes_before
    struct_after = json.loads((out_dir / "agent" / "structure_blueprint.json").read_text(encoding="utf-8"))
    assert struct_after["opening_hook"]["agent_judgment"]["reviewed"] is True
    assert struct_after["ending_forensics"]["agent_judgment"]["reviewed"] is True
    gate = validate_v2_video_bundle(out_dir)
    assert gate["valid"] is True, f"Post-review release gate failed: {gate['errors']}"


def test_minimal_unreviewed_silent_video_no_crash(tmp_path: Path) -> None:
    """Short music-only / silent unreviewed video with null F0 and empty optional sections never crashes."""
    envelope = build_run_envelope(
        run_id="silent_short",
        mode="video",
        sha256="deadbeef000011112222",
        duration_s=8.0,
        fps=24.0,
        width=1080,
        height=1920,
        title="纯画面短视频",
    )
    assets_manifest: dict[str, Any] = {
        "summary": {},
        "template_clusters": [],
        "assets": [],
        "audio_provenance": {"voice_present": False, "source_status": "unknown", "rights_status": "unknown"},
        "sfx_motifs": [],
    }
    performance_timeline: dict[str, Any] = {
        "shot_performances": [],
        "summary": {},
        "av_associations": [],
        "rhythm_tracks_v2": {
            "duration": 8.0,
            "cuts": [],
            "visual_change_curve": [[0.0, 0.0], [4.0, 6.0], [8.0, 0.0]],
            "motion_intensity_curve": [[0.0, None], [4.0, None], [8.0, None]],
            "speech_rate_curve": [[0.0, 0.0], [4.0, 0.0], [8.0, 0.0]],
            "prosody_pitch_curve": [[0.0, None], [4.0, None], [8.0, None]],
            "pauses": [],
            "audio_energy_curve": [],
            "music_segments": [],
            "music_section_changes": [],
            "beats": [],
            "sfx_events": [],
            "text_density_curve": [],
        },
        "ducking_analysis": {"measured": False, "reason": "无口播轨道"},
    }
    structure_blueprint: dict[str, Any] = {
        "opening_hook": {},
        "highlight_peaks": [],
        "rehook_candidates": [],
        "ending_forensics": {},
        "boundary_candidates": [],
        "timeline_context": [],
        "human_feel_measured": {"has_speech": False, "pitch_warning": "纯画面无口播"},
        "stage2_constraints": {},
        "agent_judgment": {"review_applied": False},
    }

    out_dir = tmp_path / "silent_bundle"
    written = write_agent_blueprint(
        out_dir,
        run_envelope=envelope,
        assets_manifest=assets_manifest,
        performance_timeline=performance_timeline,
        structure_blueprint=structure_blueprint,
        rea_breakdown={},
    )
    assert "agent/INDEX.md" in written

    human_out = render_human_atlas(
        out_dir,
        run_envelope=envelope,
        assets_manifest=assets_manifest,
        performance_timeline=performance_timeline,
        structure_blueprint=structure_blueprint,
    )
    assert set(human_out.keys()) == set(HUMAN_VIDEO_ALLOWLIST)
    assert {p.name for p in (out_dir / "human").iterdir()} == set(HUMAN_VIDEO_ALLOWLIST)

    # Also test direct calls to PNG renderers
    direct_rhythm = render_rhythm_atlas_png(
        performance_timeline["rhythm_tracks_v2"],
        [],
        [],
        [],
        tmp_path / "direct_rhythm.png",
    )
    direct_overview = render_overview_atlas_png(
        envelope,
        assets_manifest,
        performance_timeline,
        structure_blueprint,
        tmp_path / "direct_overview.png",
    )
    with Image.open(direct_rhythm) as im1:
        assert im1.size == (1800, 1260)
    with Image.open(direct_overview) as im2:
        assert im2.size == (1800, 1120)

    html_text = (out_dir / "human" / "atlas.html").read_text(encoding="utf-8")
    assert "无人声 / 无基频" in html_text
    assert "仅工具测量" in html_text


def test_apply_v2_review_dangling_hook_evidence_raises_without_mutating_live_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GPT P0 regression: dangling evidence_id in hook (or staging failure) never mutates live files."""
    fx = _build_rich_fixture(tmp_path)
    out_dir = tmp_path / "bundle_atomic_guard"

    write_agent_blueprint(
        out_dir,
        run_envelope=fx["run_envelope"],
        assets_manifest=fx["assets_manifest"],
        performance_timeline=fx["performance_timeline"],
        structure_blueprint=fx["structure_blueprint"],
        rea_breakdown=fx["rea_breakdown"],
        source_run_dir=fx["source_run_dir"],
    )
    render_human_atlas(
        out_dir,
        run_envelope=fx["run_envelope"],
        assets_manifest=fx["assets_manifest"],
        performance_timeline=fx["performance_timeline"],
        structure_blueprint=fx["structure_blueprint"],
    )

    sheet_path = out_dir / "agent" / "unique_assets_sheet.jpg"
    Image.new("RGB", (120, 80), "#0f172a").save(sheet_path)

    struct_path = out_dir / "agent" / "structure_blueprint.json"
    index_path = out_dir / "agent" / "INDEX.md"
    html_path = out_dir / "human" / "atlas.html"

    orig_struct_bytes = struct_path.read_bytes()
    orig_index_bytes = index_path.read_bytes()
    orig_html_bytes = html_path.read_bytes()

    # 1. Dangling evidence_id inside hook raises ValueError and leaves live files byte-identical
    rc_path = out_dir / "agent" / "review_contract.json"
    rc = json.loads(rc_path.read_text(encoding="utf-8"))
    rc["structure_tasks"]["hook"] = {
        "hook_type": "反常识强断言",
        "mechanism": "前3秒直接抛出结论",
        "verdict": "开篇抓人",
        "evidence_ids": ["fake:shot_999"],
    }
    rc_path.write_text(json.dumps(rc, ensure_ascii=False, indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match=r"structure_tasks\.hook->fake:shot_999"):
        apply_v2_review(out_dir)

    assert struct_path.read_bytes() == orig_struct_bytes
    assert index_path.read_bytes() == orig_index_bytes
    assert html_path.read_bytes() == orig_html_bytes
    assert not (out_dir / ".v2_review_stage").exists()
    # Ensure hook was NOT marked reviewed on disk
    struct_live = json.loads(struct_path.read_text(encoding="utf-8"))
    assert not struct_live.get("agent_judgment", {}).get("review_applied")
    assert not (struct_live.get("opening_hook") or {}).get("agent_judgment", {}).get("reviewed")

    # 2. Unscoped arbitrary string ("shot_001" instead of canonical scoped shot_id) is also rejected
    rc["structure_tasks"]["hook"]["evidence_ids"] = ["shot_001"]
    rc_path.write_text(json.dumps(rc, ensure_ascii=False, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match=r"structure_tasks\.hook->shot_001"):
        apply_v2_review(out_dir)
    assert struct_path.read_bytes() == orig_struct_bytes

    # 3. Staging failure cleans up .v2_review_stage and never corrupts live agent/ or human/
    rc["structure_tasks"]["hook"]["evidence_ids"] = [fx["ids"]["s1"]]
    rc_path.write_text(json.dumps(rc, ensure_ascii=False, indent=2), encoding="utf-8")

    def _boom(*args: Any, **kwargs: Any) -> dict[str, Path]:
        raise RuntimeError("simulated human render crash")

    monkeypatch.setattr(agent_blueprint, "render_human_atlas", _boom)
    with pytest.raises(RuntimeError, match="simulated human render crash"):
        apply_v2_review(out_dir)

    assert struct_path.read_bytes() == orig_struct_bytes
    assert index_path.read_bytes() == orig_index_bytes
    assert html_path.read_bytes() == orig_html_bytes
    assert sheet_path.is_file()
    assert not (out_dir / ".v2_review_stage").exists()


def test_human_atlas_chinese_av_labels_bpm_and_rich_cards(tmp_path: Path) -> None:
    """Verify Chinese labels for all 9 AV pairs, BPM fallbacks, rich peak/ending cards, and 2-line rules."""
    fx = _build_rich_fixture(tmp_path)
    perf = fx["performance_timeline"]
    assets = fx["assets_manifest"]
    struct = fx["structure_blueprint"]

    # Populate all 9 canonical AV pairs
    canonical_pairs = {
        "visual_change_to_sentence_start": "画面变化 × 句首",
        "visual_change_to_word_start": "画面变化 × 单字",
        "sfx_to_transition": "音效 × 转场切点",
        "sfx_to_motion_event": "音效 × 镜内动效",
        "sfx_to_text_onset": "音效 × 文字弹出",
        "sfx_to_sticker": "音效 × 贴纸出现",
        "music_beat_to_cut": "节拍 × 切镜",
        "music_beat_to_motion_event": "节拍 × 镜内动效",
        "prosody_peak_to_text_onset": "语调重音 × 文字",
    }
    perf["av_associations"] = {
        "pairs": {
            key: {
                "relation_type": "association",
                "method": "circular_shift",
                "measured_rate": 0.45,
                "baseline_mean": 0.30,
                "excess_pct": 15.0 if idx < 4 else 4.0,
                "z_score": 3.5 if idx < 4 else 1.1,
                "sample_n": 20,
                "statistically_elevated": idx < 4,
            }
            for idx, key in enumerate(canonical_pairs)
        }
    }
    normalized = _normalize_av_associations(perf["av_associations"])
    label_by_pair = {row["pair"]: row["label_zh"] for row in normalized}
    for key, expected_zh in canonical_pairs.items():
        assert label_by_pair[key] == expected_zh

    # Rich dominant_signals on Top peak + real ending_forensics schema (silent_outro)
    struct["highlight_peaks"] = [
        {
            "event_id": fx["ids"]["pk1"],
            "t": 24.0,
            "composite_z": 1.12,
            "dominant_signals": ["visual_change", "speech_rate", "sfx_burst"],
            "shot_id": fx["ids"]["s2"],
        }
    ]
    struct["ending_forensics"] = {
        "source": "tool_measured",
        "window": make_interval(45.0, 60.0),
        "music_ending_mode": "silent_outro",
        "energy_fade_db": -6.7,
        "speech_deceleration_ratio": 0.877,
        "cta_detected": True,
        "cta_markers": [
            {"source_modality": "asr", "t": 57.0, "keyword": "我是"},
            {"source_modality": "asr", "t": 58.5, "keyword": "下期"},
        ],
    }
    struct["agent_judgment"]["rhythm_rules"] = {
        "reviewed": True,
        "reusable_rules": [
            "每讲 60–90 秒纯逻辑/流程框架（低画面密度），必须马上接一个可视化演示或生活比喻拉回高峰。",
            "大段切换不要只靠硬切，至少叠加口头转场词与划像模糊转场和明显气口停顿。",
            "动效与画面切换按句子开头节奏换画面即可，不必费力逐字卡点。",
        ],
    }

    # Case 1: BPM from performance_timeline["tempo_bpm"] = 121.6 -> "122 BPM"
    assets["audio_provenance"].pop("tempo_bpm", None)
    perf["tempo_bpm"] = 121.6
    out1 = tmp_path / "atlas_bpm_perf"
    render_human_atlas(
        out1,
        run_envelope=fx["run_envelope"],
        assets_manifest=assets,
        performance_timeline=perf,
        structure_blueprint=struct,
    )
    html1 = (out1 / "human" / "atlas.html").read_text(encoding="utf-8")
    assert "122 BPM" in html1
    assert "音效 × 转场切点" in html1
    assert "画面变化 × 句首" in html1
    assert "sfx to transition" not in html1
    assert "画面+语速+音效" in html1
    assert "纯干声收尾（末尾无配乐）" in html1
    assert "语速放缓至 88%" in html1
    assert "CTA线索(我是/下期)" in html1
    with Image.open(out1 / "human" / "overview_atlas.png") as ov1:
        assert ov1.size == (1800, 1120)
    with Image.open(out1 / "human" / "rhythm_atlas.png") as rh1:
        assert rh1.size == (1800, 1260)

    # Case 2: BPM from audio_provenance.music.tempo_bpm
    perf.pop("tempo_bpm", None)
    assets["audio_provenance"]["music"] = {"tempo_bpm": 121.6}
    assert _extract_tempo_bpm(assets, perf) == pytest.approx(121.6)

    # Case 3: BPM estimated from rhythm_tracks_v2["beats"] median IBI (> 4 beats) -> "122 BPM"
    assets["audio_provenance"].pop("music", None)
    step = 60.0 / 122.0
    perf["rhythm_tracks_v2"]["beats"] = [round(i * step, 4) for i in range(12)]
    est = _extract_tempo_bpm(assets, perf)
    assert est is not None and round(est) == 122

    out3 = tmp_path / "atlas_bpm_beats"
    struct["ending_forensics"]["music_ending_mode"] = "cuts_before_end"
    render_human_atlas(
        out3,
        run_envelope=fx["run_envelope"],
        assets_manifest=assets,
        performance_timeline=perf,
        structure_blueprint=struct,
    )
    html3 = (out3 / "human" / "atlas.html").read_text(encoding="utf-8")
    assert "122 BPM" in html3
    assert "配乐提前收尾" in html3

    # Also verify "ends_with_video" mapping
    struct["ending_forensics"]["music_ending_mode"] = "ends_with_video"
    out4 = tmp_path / "atlas_ending_video"
    render_human_atlas(
        out4,
        run_envelope=fx["run_envelope"],
        assets_manifest=assets,
        performance_timeline=perf,
        structure_blueprint=struct,
    )
    html4 = (out4 / "human" / "atlas.html").read_text(encoding="utf-8")
    assert "配乐随片尾同步结束" in html4
