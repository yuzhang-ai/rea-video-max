"""Unit tests for v2.0 `performance_engine` and `structure_engine`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from video_rea_studio.performance_engine import (
    _apply_benjamini_hochberg,
    build_performance_timeline,
    compute_shift_permutation_association,
)
from video_rea_studio.structure_engine import build_structure_blueprint
from video_rea_studio.v2_schema import (
    CV_FEATURE_REGISTRY_V2,
    TRACK_REGISTRY_V2,
    build_run_envelope,
)


def _make_envelope(duration_s: float = 90.0, run_id: str = "test_run") -> dict[str, Any]:
    return build_run_envelope(
        run_id=run_id,
        mode="full",
        sha256="abcdef0123456789abcdef0123456789",
        duration_s=duration_s,
        fps=30.0,
        width=1920,
        height=1080,
        title="Synthetic Test Video",
        original_source="synthetic://test",
    )


def _make_rich_fixture(tmp_path: Path) -> dict[str, Any]:
    """Create a synthetic 90s video fixture with rich shots, scenes, SFX, speech, and OCR."""
    run_dir = tmp_path / "run_rich"
    (run_dir / "rea" / "frames").mkdir(parents=True)
    (run_dir / "rea" / "packaging").mkdir(parents=True)

    # Write frames/scenes.json
    scenes_payload = {
        "video": "clean_input.mp4",
        "every": 0.25,
        "scenes": [
            {
                "id": "scene_01",
                "shot": 2,
                "start": 2.0,
                "end": 10.0,
                "enter": "wipe",
                "motion": {"zoom": 0.012, "rotate": -0.02, "pan": [0.004, 0.0], "drift": 0.002},
                "track": [
                    [2.0, 0.50, 0.50, 0.30, 0.12],
                    [6.0, 0.52, 0.51, 0.32, 0.14],
                    [10.0, 0.55, 0.52, 0.34, 0.16],
                ],
            }
        ],
    }
    (run_dir / "rea" / "frames" / "scenes.json").write_text(
        json.dumps(scenes_payload, ensure_ascii=False), encoding="utf-8"
    )

    # Write packaging/timeline.json with stickers
    timeline_payload = {
        "text": [],
        "stickers": [
            {"id": "sticker_01", "kind": "animated_sticker", "kind_zh": "动态贴纸", "t0": 15.0, "t1": 17.0},
            {"id": "sticker_02", "kind": "static_sticker", "kind_zh": "静态贴纸", "t0": 45.0, "t1": 48.0},
        ],
        "sfx": [],
    }
    (run_dir / "rea" / "packaging" / "timeline.json").write_text(
        json.dumps(timeline_payload, ensure_ascii=False), encoding="utf-8"
    )

    # Build 12 shots spanning [0, 90]s, including a micro-cut, a wipe transition, and a freeze endcard
    shot_specs = [
        # (start, end, tr_in, tr_span, bscore, flow, dup, face_p, face_a, label, motion_events)
        (0.0, 2.0, "start", None, 0.0, 0.8, 0.0, 0.95, 0.12, "live_action", [
            {"t0": 0.4, "t1": 1.2, "box": [0.1, 0.2, 0.3, 0.15], "area": 0.045, "kind": "enter",
             "easing": "ease_out", "slide": "up", "sweep": None, "scale": "pop", "colour": "#ffffff", "crop": "shots/s1_e1.jpg"}
        ]),
        (2.0, 10.0, "wipe", {"type": "wipe", "start": 1.8, "end": 2.25, "duration": 0.45}, 0.82, 1.2, 0.02, 0.8, 0.08, "code_render", [
            {"t0": 5.0, "t1": 6.2, "box": [0.2, 0.3, 0.4, 0.2], "area": 0.08, "kind": "change",
             "easing": "ease_in_out", "slide": "left", "sweep": "lr", "scale": None, "colour": "#00ffaa", "crop": "shots/s2_e1.jpg"}
        ]),
        (10.0, 20.0, "cut", None, 0.65, 0.6, 0.05, 0.0, 0.0, "screen_capture", []),
        # High-energy peak cluster around t=30s + micro-cut at 29.5-30.5s
        (20.0, 29.5, "cut", None, 0.30, 0.5, 0.05, 0.2, 0.04, "live_action", []),
        (29.5, 30.5, "zoom", {"type": "zoom", "start": 29.4, "end": 29.7, "duration": 0.3}, 0.92, 8.5, 0.0, 0.9, 0.14, "code_render", [
            {"t0": 29.6, "t1": 30.2, "box": [0.1, 0.1, 0.8, 0.5], "area": 0.4, "kind": "enter",
             "easing": "ease_out", "slide": "up", "sweep": None, "scale": "zoom_in", "colour": "#ffaa00", "crop": "shots/s5_e1.jpg"},
            {"t0": 30.0, "t1": 30.4, "box": [0.2, 0.4, 0.5, 0.2], "area": 0.1, "kind": "change",
             "easing": "instant", "slide": None, "sweep": None, "scale": None, "colour": "#ffffff", "crop": "shots/s5_e2.jpg"},
        ]),
        (30.5, 42.0, "cut", None, 0.72, 1.0, 0.02, 0.5, 0.06, "live_action", []),
        (42.0, 54.0, "cut", None, 0.40, 0.7, 0.04, 0.4, 0.05, "screen_capture", []),
        (54.0, 62.0, "dissolve", {"type": "dissolve", "start": 53.7, "end": 54.3, "duration": 0.6}, 0.78, 1.5, 0.02, 0.6, 0.07, "code_render", [
            {"t0": 54.1, "t1": 55.0, "box": [0.3, 0.3, 0.4, 0.2], "area": 0.08, "kind": "enter",
             "easing": "ease_out", "slide": "right", "sweep": None, "scale": None, "colour": "#22ccff", "crop": "shots/s8_e1.jpg"},
        ]),
        (62.0, 74.0, "cut", None, 0.35, 0.4, 0.05, 0.8, 0.10, "live_action", []),
        (74.0, 84.0, "cut", None, 0.30, 0.3, 0.08, 0.9, 0.11, "live_action", []),
        # Final freeze endcard shot [84, 90] with dup_ratio >= 0.75
        (84.0, 90.0, "fade", {"type": "fade", "start": 83.8, "end": 84.3, "duration": 0.5}, 0.60, 0.01, 0.88, 0.0, 0.0, "static_hold", []),
    ]

    shots: list[dict[str, Any]] = []
    for idx, (s0, s1, tr_in, tr_span, bsc, flow, dup, fp, fa, lbl, m_evs) in enumerate(shot_specs, start=1):
        kfs = [{"t": s0, "frame": round(s0 * 30), "role": "first"}]
        if abs(s0 - 29.5) < 0.2:
            for dt in (0.1, 0.2, 0.4, 0.6, 0.8):
                kfs.append({"t": round(s0 + dt, 2), "frame": round((s0 + dt) * 30), "role": "change"})
        else:
            kfs.append({"t": round(s0 + 0.5 * (s1 - s0), 2), "frame": round((s0 + 0.5 * (s1 - s0)) * 30), "role": "change"})
        sh: dict[str, Any] = {
            "id": f"shot_{idx:03d}",
            "index": idx,
            "start": s0,
            "end": s1,
            "duration": round(s1 - s0, 3),
            "start_frame": round(s0 * 30),
            "end_frame": round(s1 * 30),
            "transition_in": tr_in,
            "boundary_score": bsc,
            "keyframes": kfs,
            "base": {"label": lbl, "confidence": 0.85},
            "verdict": f"verdict_{lbl}",
            "features": {
                "flow_median": flow,
                "flow_p90": flow * 2.1,
                "pan_px_per_s": 4.2,
                "pan_dir_deg": 15.0,
                "zoom_per_s": 0.005,
                "radial_zoom_per_s": 0.004,
                "net_zoom_pct": 1.2,
                "rot_deg_per_s": 0.1,
                "parallax_score": 0.25,
                "kenburns_score": 0.10,
                "local_motion_ratio": 0.35,
                "dup_ratio": dup,
                "face_presence": fp,
                "face_area": fa,
                "edge_density": 0.14,
                "axis_edge_ratio": 0.33,
                "noise_sigma": 0.22,
            },
            "aspects": {
                "camera": {
                    "measured": {"support": "fixed", "move": "push_in" if flow > 2.0 else "static", "shake": 0.12, "trajectory": "linear"},
                    "result": {"support": "fixed", "support_zh": "固定机位", "move": "push_in" if flow > 2.0 else "static"},
                },
                "framing": {"measured": {"shot_size": "特写", "center_x": 0.5}, "result": {"shot_size": "特写", "position": "居中"}},
                "lighting": {"measured": {"ratio": 1.2}, "result": {"quality": "柔光"}},
                "grade": {"measured": {"sat": 0.3}, "result": {"look": "自然"}},
                "editing": {"measured": {"bg_signature": [1.0] * 100}},
            },
            "motion": {"events": m_evs},
        }
        if tr_span is not None:
            sh["transition"] = tr_span
        shots.append(sh)

    # Energy curve: 180 bins (0.5s step) over 90s; spike around t=30s and fade out in last 3s
    energy_curve: list[float] = []
    for i in range(180):
        t = (i + 0.5) * 0.5
        if 28.0 <= t <= 32.0:
            energy_curve.append(-5.0)
        elif t >= 87.0:
            energy_curve.append(-34.0)
        elif t >= 80.0:
            energy_curve.append(-16.0)
        else:
            energy_curve.append(-15.0)

    # SFX events with motif F1 recurring 4 times near transitions/text
    sfx_events = [
        {"t": 1.85, "group": "F1", "type": "whoosh", "on": {"what": "wipe"}},
        {"t": 15.05, "group": "F2", "type": "pop", "on": {"what": "sticker"}},
        {"t": 29.55, "group": "F1", "type": "whoosh", "on": {"what": "zoom"}},
        {"t": 29.95, "group": "F1", "type": "ding", "on": {"what": "text"}},
        {"t": 53.9, "group": "F1", "type": "whoosh", "on": {"what": "dissolve"}},
        {"t": 83.9, "group": "F1", "type": "whoosh", "on": {"what": "fade"}},
    ]

    rea_breakdown = {
        "source": {"duration": 90.0, "fps": 30.0},
        "shots": shots,
        "audio": {
            "has_audio": True,
            "duration": 90.0,
            "rms_dbfs": -15.5,
            "energy_curve": energy_curve,
            "music": {
                "present": True,
                "segments": [[0.5, 76.0]],  # Silent outro in last 14s (>10s)
                "section_changes": [30.0, 54.0],
                "beats": [round(i * 0.5, 2) for i in range(1, 150)],
            },
            "sfx": {"events": sfx_events},
        },
        "packaging": {"text_cues": []},
    }

    # Prosody lines + speech segments (fast steady mid-video pace, noticeably slower ending CTA)
    lines_spec = [
        (0.2, 2.5, "你有没有想过为什么3个步骤就能让视频节奏直接翻倍呢？", 6.2, 155.0, 8.0, None),
        (2.7, 7.0, "我亲测了十几种方案，先带大家完整看一遍整体架构和实测指标。", 5.8, 148.0, 7.2, 0.2),
        (7.2, 14.0, "接下来我们逐层拆解最关键的第一层画面调度和剪辑密度安排。", 5.5, 145.0, 6.8, 0.2),
        (14.3, 21.0, "正常流程在这里保持匀速推进，让观众可以稳稳吸收前面的铺垫。", 5.4, 144.0, 6.5, 0.3),
        (21.2, 28.5, "表面上看一切参数都很顺滑，好像只要套用模板就能直接出片了。", 5.2, 142.0, 6.0, 0.2),
        # Re-hook twist + highlight peak at t=29.5s: long pause 1.0s + lexical pivot + high rate & pitch!
        (29.5, 32.0, "但是没想到90%的人都在这一步直接翻车了！", 9.6, 210.0, 14.5, 1.0),
        (32.3, 41.0, "所以我们必须把底层转场参数和音效卡点先做一次系统校准。", 5.6, 149.0, 7.0, 0.3),
        (41.4, 52.5, "实操时保留稳定语速，别急着切太快，确保每句台词都有明确视觉锚点。", 5.5, 146.0, 6.9, 0.4),
        # Second twist around t=54.0s: pause 1.5s + question + non-cut dissolve
        (54.0, 58.0, "为什么同样模型效果差3倍？其实核心秘密全在节奏结构里。", 8.2, 185.0, 12.0, 1.5),
        (58.3, 68.0, "我觉得最稳妥的做法是先把这些高频动效全部沉淀成可复用模板库。", 5.6, 147.0, 7.1, 0.3),
        (68.4, 76.0, "后面每个新项目都能直接调用这套标准规范，省下大量返工时间。", 5.4, 145.0, 6.8, 0.4),
        # Ending CTA window [76.5, 90]: sparse, slower sign-off + 6.5s freeze tail
        (78.5, 83.5, "我是主播，开源链接在主页，点赞关注下期见！", 4.1, 138.0, 6.0, 2.5),
    ]

    prosody_lines: list[dict[str, Any]] = []
    speech_segments: list[dict[str, Any]] = []
    for s0, s1, txt, rate, f0, rng_st, pb in lines_spec:
        prosody_lines.append(
            {
                "start": s0,
                "end": s1,
                "text": txt,
                "prosody": {"rate": rate, "f0_hz": f0, "range_st": rng_st, "level_rel": 3.5 if rate > 8.5 else 0.0},
                "pause_before_s": pb,
            }
        )
        # Synthesize word timestamps inside segment
        n_words = max(1, min(6, len(txt) // 3))
        step = (s1 - s0) / n_words
        words = [
            {"start": round(s0 + k * step, 3), "end": round(s0 + (k + 1) * step, 3), "word": txt[k * 3 : (k + 1) * 3]}
            for k in range(n_words)
            if txt[k * 3 : (k + 1) * 3]
        ]
        speech_segments.append({"start": s0, "end": s1, "text": txt, "words": words})

    text_events = [
        {"t0": 0.3, "t1": 2.4, "text": "3步提速翻倍指南", "kind": "title", "kind_zh": "大标题", "bbox": [0.1, 0.15, 0.8, 0.12]},
        {"t0": 29.6, "t1": 32.0, "text": "90%的人在这里翻车", "kind": "callout", "kind_zh": "强调标注", "bbox": [0.15, 0.4, 0.7, 0.10]},
        {"t0": 29.8, "t1": 31.8, "text": "关键反转点", "kind": "label", "kind_zh": "文字标注", "bbox": [0.2, 0.55, 0.5, 0.08]},
        {"t0": 54.05, "t1": 57.0, "text": "效果差3倍的原因", "kind": "title", "kind_zh": "大标题", "bbox": [0.1, 0.2, 0.75, 0.11]},
        {"t0": 84.5, "t1": 89.5, "text": "点击主页获取开源链接", "kind": "cta", "kind_zh": "结尾引导", "bbox": [0.1, 0.7, 0.8, 0.09]},
    ]

    return {
        "run_dir": run_dir,
        "envelope": _make_envelope(90.0, "run_rich"),
        "rea_breakdown": rea_breakdown,
        "speech_segments": speech_segments,
        "prosody_data": {"ok": True, "pitch_measured": True, "lines": prosody_lines},
        "text_events": text_events,
    }


def test_per_shot_forensics_transitions_cv_features_and_scenes(tmp_path: Path) -> None:
    fx = _make_rich_fixture(tmp_path)
    text_motion_report = {
        "tracks": [{"id": "t1"}, {"id": "t2"}],
        "anim_in_counts": {"slide_up": 2},
        "summary": {"dominant_entry": "slide_up"},
    }
    perf = build_performance_timeline(
        fx["run_dir"],
        fx["rea_breakdown"],
        run_envelope=fx["envelope"],
        speech_segments=fx["speech_segments"],
        prosody_data=fx["prosody_data"],
        text_events=fx["text_events"],
        text_motion_report=text_motion_report,
        seed=42,
    )

    shots = perf["shot_performances"]
    assert len(shots) == 11
    media_id = fx["envelope"]["media_id"]
    assert shots[0]["shot_id"] == f"{media_id}:shot_001"
    assert shots[0]["frame_range"] == [0, 60]
    assert shots[0]["production_label"] == "live_action"
    assert shots[0]["confidence"] == 0.85

    # Exact transition span on shot 2 (wipe 1.8 -> 2.25)
    tr2 = shots[1]["transition_in"]
    assert tr2["type"] == "wipe"
    assert tr2["interval"]["start_s"] == 1.8
    assert tr2["interval"]["end_s"] == 2.25
    assert tr2["interval"]["duration_s"] == 0.45
    assert tr2["boundary_score"] == 0.82
    assert tr2["method"] == "rea_transition_span"

    # All 17 CV features extracted cleanly
    cv2 = shots[1]["camera_motion"]["cv_features"]
    assert set(cv2.keys()) == set(CV_FEATURE_REGISTRY_V2.keys())
    assert cv2["flow_median"] == 1.2
    assert cv2["face_presence"] == 0.8

    # Visual craft extracts framing/lighting/grade without large editing signatures
    assert shots[0]["visual_craft"]["framing"]["result"]["shot_size"] == "特写"
    assert shots[0]["visual_craft"]["lighting"]["result"]["quality"] == "柔光"
    assert shots[0]["visual_craft"]["grade"]["result"]["look"] == "自然"

    # Intra-shot motion events & aggregates
    assert perf["total_motion_events"] == 5
    assert shots[0]["motion_events"][0]["event_id"] == f"{media_id}:mot_001"
    assert shots[0]["motion_events"][0]["easing"] == "ease_out"
    assert shots[0]["motion_events"][0]["slide"] == "up"
    assert perf["easing_counts"]["ease_out"] == 3
    assert perf["slide_counts"]["up"] == 2
    assert perf["transition_counts"]["wipe"] == 1
    assert perf["transition_duration_stats"]["count_non_zero"] == 4
    assert perf["transition_duration_stats"]["min_s"] == 0.3

    # Linked frames/scenes.json
    assert len(shots[1]["linked_scenes"]) == 1
    sc = shots[1]["linked_scenes"][0]
    assert sc["enter"] == "wipe"
    assert sc["motion"]["zoom"] == 0.012
    assert sc["track_summary"]["sample_count"] == 3
    assert sc["track_summary"]["area_delta"] == 0.04

    # Text motion summary preserved
    assert perf["text_motion_summary"]["available"] is True
    assert perf["text_motion_summary"]["track_count"] == 2
    assert perf["track_registry"] == TRACK_REGISTRY_V2
    assert perf["feature_registry"] == CV_FEATURE_REGISTRY_V2


def test_circular_shift_permutation_planted_vs_independent() -> None:
    duration_s = 120.0
    # 1. Planted synchronized events: 20 source events land within ±0.04s of 20 target events
    rng = np.random.default_rng(123)
    target_times = sorted(float(x) for x in np.linspace(4.0, 114.0, 20))
    planted_sources = [round(t + float(rng.uniform(-0.04, 0.04)), 3) for t in target_times]

    res_sync = compute_shift_permutation_association(
        planted_sources,
        target_times,
        duration_s=duration_s,
        window_s=0.20,
        n_perm=200,
        seed=42,
    )
    assert res_sync["relation_type"] == "association"
    assert res_sync["method"] == "circular_shift_permutation"
    assert res_sync["sample_n"] == 20
    assert res_sync["measured_hits"] == 20
    assert res_sync["measured_rate"] == 1.0
    assert res_sync["excess_pct"] > 50.0
    assert res_sync["z_score"] >= 1.96
    assert res_sync["p_empirical"] < 0.05
    assert res_sync["statistically_elevated"] is True
    assert 1 <= len(res_sync["examples"]) <= 5

    # 2. Independent / uniform random events: excess should stay near 0 and NOT elevated
    indep_targets = sorted(float(x) for x in rng.uniform(1.0, 119.0, 30))
    indep_sources = sorted(float(x) for x in rng.uniform(1.0, 119.0, 30))
    res_indep = compute_shift_permutation_association(
        indep_sources,
        indep_targets,
        duration_s=duration_s,
        window_s=0.20,
        n_perm=200,
        seed=42,
    )
    assert abs(res_indep["excess_pct"]) < 12.0
    assert res_indep["statistically_elevated"] is False


def test_av_associations_all_9_pairs_and_sfx_motifs(tmp_path: Path) -> None:
    fx = _make_rich_fixture(tmp_path)
    perf = build_performance_timeline(
        fx["run_dir"],
        fx["rea_breakdown"],
        run_envelope=fx["envelope"],
        speech_segments=fx["speech_segments"],
        prosody_data=fx["prosody_data"],
        text_events=fx["text_events"],
        seed=42,
    )
    av = perf["av_associations"]
    assert av["relation_type"] == "association"
    expected_pairs = {
        "sfx_to_transition",
        "sfx_to_motion_event",
        "sfx_to_text_onset",
        "sfx_to_sticker",
        "music_beat_to_cut",
        "music_beat_to_motion_event",
        "visual_change_to_sentence_start",
        "visual_change_to_word_start",
        "prosody_peak_to_text_onset",
    }
    assert set(av["pairs"].keys()) == expected_pairs
    assert av["multiple_testing_correction"] == "benjamini_hochberg_fdr"
    for name, pair in av["pairs"].items():
        assert pair["relation_type"] == "association", name
        assert pair["method"] == "circular_shift_permutation", name
        assert "p_adjusted" in pair and 0.0 <= float(pair["p_adjusted"]) <= 1.0, name
        if float(pair["p_empirical"]) > 0.05 or float(pair["p_adjusted"]) > 0.05:
            assert pair["statistically_elevated"] is False, name

    # SFX transitions were planted right on transitions for 4 of 6 SFX events
    assert av["pairs"]["sfx_to_transition"]["measured_hits"] >= 4
    assert av["pairs"]["sfx_to_transition"]["excess_pct"] > 30.0
    assert av["pairs"]["sfx_to_transition"]["p_adjusted"] <= 0.05
    assert av["pairs"]["sfx_to_transition"]["statistically_elevated"] is True

    # Per-SFX-motif reuse associations: F1 has 5 events (>= 3)
    motifs = av["sfx_motif_associations"]
    assert len(motifs) == 1
    assert motifs[0]["group"] == "F1"
    assert motifs[0]["count"] == 5
    assert motifs[0]["primary_visual_association"] == "transition"


def test_permutation_p_value_gate_and_full_circle_short_video() -> None:
    # 1. Skewed sparse case where z_score >= 1.96 and excess_pct >= 5.0,
    #    yet empirical p_empirical > 0.05 -> MUST NEVER be statistically_elevated!
    res_skewed = compute_shift_permutation_association(
        [1.0, 3.0, 5.0, 7.0, 9.0],
        [1.0],
        duration_s=10.0,
        window_s=0.15,
        n_perm=500,
        seed=42,
    )
    assert res_skewed["sample_n"] == 5
    assert res_skewed["measured_hits"] == 1
    assert res_skewed["excess_pct"] >= 5.0
    assert res_skewed["z_score"] >= 1.96
    assert res_skewed["p_empirical"] > 0.05
    assert res_skewed["statistically_elevated"] is False

    # 2. Full [0, duration_s) circular shift domain on a 10s video:
    #    identical source & target with ±0.25s window covers 0.50s / 10.0s = 5% of the circle,
    #    so unbiased empirical p-value stays near ~0.05 (not biased down to 1/(n_perm+1)).
    pts = [2.0, 4.0, 6.0, 8.0, 9.0]
    res_short = compute_shift_permutation_association(
        pts,
        pts,
        duration_s=10.0,
        window_s=0.25,
        n_perm=2000,
        seed=7,
    )
    assert res_short["measured_rate"] == 1.0
    assert 0.025 <= res_short["p_empirical"] <= 0.085
    assert "p_adjusted" in res_short


def test_benjamini_hochberg_fdr_gating_and_top_level_tempo_bpm(tmp_path: Path) -> None:
    # Verify exact BH step-up FDR correction and 4-way gate on synthetic pairs
    pairs = [
        {"sample_n": 10, "target_n": 10, "excess_pct": 40.0, "z_score": 4.2, "p_raw": 0.003, "p_empirical": 0.003},
        {"sample_n": 10, "target_n": 10, "excess_pct": 25.0, "z_score": 2.5, "p_raw": 0.030, "p_empirical": 0.030},
        {"sample_n": 10, "target_n": 10, "excess_pct": 8.0, "z_score": 1.1, "p_raw": 0.400, "p_empirical": 0.400},
        {"sample_n": 10, "target_n": 10, "excess_pct": 2.0, "z_score": 0.4, "p_raw": 0.600, "p_empirical": 0.600},
        {"sample_n": 10, "target_n": 10, "excess_pct": -1.0, "z_score": -0.2, "p_raw": 0.800, "p_empirical": 0.800},
        # Untested (sample_n < 5) excluded from BH m=5 family size
        {"sample_n": 2, "target_n": 5, "excess_pct": 60.0, "z_score": 5.0, "p_raw": 0.005, "p_empirical": 0.005},
    ]
    tested_m = _apply_benjamini_hochberg(pairs)
    assert tested_m == 5
    # Rank 1: 0.003 * 5 / 1 = 0.015 <= 0.05 -> elevated
    assert pairs[0]["p_adjusted"] == 0.015
    assert pairs[0]["statistically_elevated"] is True
    # Rank 2: raw p=0.030 <= 0.05, but BH adjusted 0.030 * 5 / 2 = 0.075 > 0.05 -> NOT elevated!
    assert pairs[1]["p_adjusted"] == 0.075
    assert pairs[1]["statistically_elevated"] is False
    assert pairs[2]["p_adjusted"] == 0.6667
    assert pairs[2]["statistically_elevated"] is False
    # Untested pair still carries p_adjusted and is NEVER elevated
    assert pairs[5]["p_adjusted"] == 0.005
    assert pairs[5]["statistically_elevated"] is False

    # Verify top-level performance_timeline["tempo_bpm"] reading from audio.tempo_bpm & fallback audio.music.tempo_bpm
    fx = _make_rich_fixture(tmp_path)
    fx["rea_breakdown"]["audio"]["tempo_bpm"] = 126.44
    perf_direct = build_performance_timeline(
        fx["run_dir"],
        fx["rea_breakdown"],
        run_envelope=fx["envelope"],
        speech_segments=fx["speech_segments"],
        prosody_data=fx["prosody_data"],
        text_events=fx["text_events"],
        seed=42,
    )
    assert perf_direct["tempo_bpm"] == 126.4

    del fx["rea_breakdown"]["audio"]["tempo_bpm"]
    fx["rea_breakdown"]["audio"]["music"]["tempo_bpm"] = 118.52
    perf_nested = build_performance_timeline(
        fx["run_dir"],
        fx["rea_breakdown"],
        run_envelope=fx["envelope"],
        speech_segments=fx["speech_segments"],
        prosody_data=fx["prosody_data"],
        text_events=fx["text_events"],
        seed=42,
    )
    assert perf_nested["tempo_bpm"] == 118.5

    del fx["rea_breakdown"]["audio"]["music"]["tempo_bpm"]
    perf_none = build_performance_timeline(
        fx["run_dir"],
        fx["rea_breakdown"],
        run_envelope=fx["envelope"],
        speech_segments=fx["speech_segments"],
        prosody_data=fx["prosody_data"],
        text_events=fx["text_events"],
        seed=42,
    )
    assert perf_none["tempo_bpm"] is None


def test_rhythm_tracks_v2_short_long_and_silent_music_only(tmp_path: Path) -> None:
    fx = _make_rich_fixture(tmp_path)
    perf_short = build_performance_timeline(
        fx["run_dir"],
        fx["rea_breakdown"],
        run_envelope=fx["envelope"],
        speech_segments=fx["speech_segments"],
        prosody_data=fx["prosody_data"],
        text_events=fx["text_events"],
    )
    rt = perf_short["rhythm_tracks_v2"]
    assert rt["step_s"] == 0.5
    for key in (
        "duration",
        "cuts",
        "visual_change_curve",
        "motion_intensity_curve",
        "speech_rate_curve",
        "prosody_pitch_curve",
        "pauses",
        "audio_energy_curve",
        "music_segments",
        "music_section_changes",
        "beats",
        "sfx_events",
        "text_density_curve",
    ):
        assert key in rt
    assert len(rt["sfx_events"]) == 6
    assert set(rt["sfx_events"][0].keys()) == {"t", "group", "type", "on"}
    assert any(pt[1] is not None for pt in rt["prosody_pitch_curve"])

    # Long video (>120s) uses 2.0s step
    long_env = _make_envelope(200.0, "run_long")
    long_bd = {
        "source": {"duration": 200.0, "fps": 30.0},
        "shots": [{"id": "shot_001", "index": 1, "start": 0.0, "end": 200.0, "duration": 200.0}],
        "audio": {"has_audio": True, "duration": 200.0, "music": {"segments": [[0.0, 200.0]], "beats": [1.0, 2.0]}},
    }
    perf_long = build_performance_timeline(
        tmp_path / "run_long",
        long_bd,
        run_envelope=long_env,
        speech_segments=[],
        prosody_data=None,
        text_events=[],
    )
    rt_long = perf_long["rhythm_tracks_v2"]
    assert rt_long["step_s"] == 2.0
    # Music-only video: prosody_pitch_curve has all None, speech_rate_curve all 0.0, no crash!
    assert all(pt[1] is None for pt in rt_long["prosody_pitch_curve"])
    assert all(pt[1] == 0.0 for pt in rt_long["speech_rate_curve"])
    assert all(pt[1] is None for pt in rt_long["motion_intensity_curve"])

    # Completely silent no-audio video edge case
    silent_bd = {
        "source": {"duration": 25.0, "fps": 30.0},
        "shots": [{"id": "shot_001", "index": 1, "start": 0.0, "end": 25.0, "duration": 25.0}],
        "audio": {"has_audio": False, "duration": 25.0},
    }
    perf_silent = build_performance_timeline(
        tmp_path / "run_silent",
        silent_bd,
        run_envelope=_make_envelope(25.0, "run_silent"),
        speech_segments=[],
        prosody_data=None,
        text_events=[],
    )
    assert all(pt[1] is None for pt in perf_silent["rhythm_tracks_v2"]["audio_energy_curve"])
    assert all(pt[1] is None for pt in perf_silent["rhythm_tracks_v2"]["prosody_pitch_curve"])


def test_structure_blueprint_hook_peaks_rehooks_ending_and_fusion(tmp_path: Path) -> None:
    fx = _make_rich_fixture(tmp_path)
    perf = build_performance_timeline(
        fx["run_dir"],
        fx["rea_breakdown"],
        run_envelope=fx["envelope"],
        speech_segments=fx["speech_segments"],
        prosody_data=fx["prosody_data"],
        text_events=fx["text_events"],
    )

    existing_review_pack = {
        "hook_review": {
            "formula_id": "curiosity_gap",
            "scores": {"visual_impact": 85, "verbal_hook": 90},
            "diagnosis": "首句设问+大标题同步入场，留存抓手清晰。",
        }
    }
    existing_tasks = {
        "structure_skeleton": "设问开场 → 拆解铺垫 → 反转揭秘 → 开源收尾",
        "segments": [
            {"start_s": 0.0, "end_s": 29.5, "title": "开场与铺垫", "role": "设问引出", "persuasion": "建立好奇", "evidence": "真人+标题", "transition_to_next": "停顿反转"},
            {"start_s": 29.5, "end_s": 76.0, "title": "核心反转与方法", "role": "给解法", "persuasion": "用数据证伪", "evidence": "动效卡片", "transition_to_next": "配乐收口"},
            {"start_s": 76.0, "end_s": 90.0, "title": "总结与CTA", "role": "行动引导", "persuasion": "开源福利", "evidence": "定帧尾卡", "transition_to_next": "完结"},
        ],
        "rehooks": [
            {"t": 29.5, "type": "反转", "note": "抛出 90% 翻车数据"},
            {"t": 54.0, "type": "新问题", "note": "追问 3 倍效果差距"},
        ],
        "rhythm_rules": {"fast_slow_alternation": "每 25 秒给一次强视觉加速", "reusable_rules": ["句首切画面"]},
        "production_notes": {"text_fx_layers": "白字加微弱投影"},
    }

    bp = build_structure_blueprint(
        fx["run_dir"],
        fx["rea_breakdown"],
        run_envelope=fx["envelope"],
        speech_segments=fx["speech_segments"],
        prosody_data=fx["prosody_data"],
        text_events=fx["text_events"],
        performance=perf,
        existing_breakdown_tasks=existing_tasks,
        existing_review_pack=existing_review_pack,
    )

    # 1. Opening Hook Forensics
    hook = bp["opening_hook"]
    assert hook["visual_track"]["shots_0_3s"] == 2
    assert hook["visual_track"]["avg_face_presence_0_3s"] is not None
    assert hook["visual_track"]["avg_face_presence_0_3s"] > 0.8
    assert hook["visual_track"]["opening_text_count_0_3s"] == 1
    assert hook["visual_track"]["max_text_height_ratio_0_15s"] == 0.12
    assert hook["audio_track"]["music_start_s"] == 0.5
    assert hook["audio_track"]["first_speech_onset_s"] == 0.2
    assert hook["content_track"]["has_question"] is True
    assert hook["content_track"]["has_number"] is True
    assert hook["content_track"]["has_direct_address"] is True
    assert len(hook["content_track"]["first_sentence"]["snippet"]) <= 24
    assert hook["agent_judgment"]["reviewed"] is True
    assert hook["agent_judgment"]["formula_id"] == "curiosity_gap"
    assert len(hook["evidence_ids"]) > 0

    # 2. Highlight Peaks: planted surge at t=30s must be detected
    peaks = bp["highlight_peaks"]
    assert len(peaks) >= 1
    assert any(27.0 <= float(pk["t"]) <= 33.0 for pk in peaks)
    peak_30 = next(pk for pk in peaks if 27.0 <= float(pk["t"]) <= 33.0)
    assert peak_30["source"] == "tool_measured"
    assert peak_30["event_id"].startswith(f"{fx['envelope']['media_id']}:peak_")
    assert peak_30["composite_z"] > 1.0
    assert len(peak_30["dominant_signals"]) >= 2
    assert peak_30["shot_id"] is not None
    assert peak_30["line_id"] is not None

    # 3. Re-hook Candidates: planted twists at ~29.5s and ~54.0s detected & deduplicated >= 8s
    cands = bp["rehook_candidates"]
    assert len(cands) >= 2
    assert any(abs(float(c["t"]) - 29.5) <= 1.0 for c in cands)
    assert any(abs(float(c["t"]) - 54.0) <= 1.0 for c in cands)
    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            assert abs(float(cands[i]["t"]) - float(cands[j]["t"])) >= 8.0
    cand_29 = next(c for c in cands if abs(float(c["t"]) - 29.5) <= 1.0)
    assert cand_29["signal_count"] >= 4
    assert "lexical_pivot" in cand_29["signals"]
    assert "pre_line_pause" in cand_29["signals"]
    assert "micro_cut" in cand_29["signals"]
    assert cand_29["suggested_category"] in ("亮数字", "反转")

    # 4. Ending Forensics
    end_f = bp["ending_forensics"]
    assert end_f["music_ending_mode"] == "silent_outro"
    assert end_f["music_tail_gap_s"] == 14.0
    assert end_f["energy_fade_db"] is not None and end_f["energy_fade_db"] < -5.0
    assert end_f["freeze_endcard_detected"] is True
    assert end_f["final_pause_s"] == 6.5
    assert end_f["speech_deceleration_ratio"] is not None and end_f["speech_deceleration_ratio"] < 1.0
    cta_kws = {m["keyword"] for m in end_f["cta_markers"]}
    assert {"关注", "点赞", "开源", "链接"} <= cta_kws
    assert any(m["source_modality"] == "ocr" for m in end_f["cta_markers"])
    assert any(m["source_modality"] == "asr" for m in end_f["cta_markers"])

    # 5. Enriched Timeline Context
    tl = bp["timeline_context"]
    assert len(tl) == 12
    assert tl[0]["line_id"] == f"{fx['envelope']['media_id']}:line_001"
    assert tl[0]["shot_ids"]
    assert tl[0]["production_labels"]
    assert tl[0]["music_active"] is True
    assert tl[0]["motion_event_count"] >= 1
    assert len(tl[5]["on_screen_texts"]) >= 2
    assert len(tl[5]["sfx_groups"]) >= 1
    assert tl[-1]["music_active"] is False

    # 6. Fusion & Stage-2 Constraints
    assert bp["structure_skeleton"]["source"] == "agent_judgment"
    assert bp["structure_skeleton"]["reviewed"] is True
    assert len(bp["segments"]) == 3
    assert bp["segments"][0]["source"] == "agent_judgment"
    assert bp["segments"][0]["measured"]["source"] == "tool_measured"
    assert len(bp["segments"][0]["evidence_ids"]) > 0
    assert len(bp["rehooks"]) == 2
    assert bp["rehooks"][0]["source"] == "agent_judgment"
    assert len(bp["rehooks"][0]["evidence_ids"]) > 0

    s2 = bp["stage2_constraints"]
    assert s2["source"] == "tool_measured"
    assert s2["target_clause_chars_median"] is not None and s2["target_clause_chars_median"] > 0
    assert s2["target_clause_chars_iqr"] is not None and len(s2["target_clause_chars_iqr"]) == 2
    assert s2["target_cpm_range"] is not None and s2["target_cpm_range"][0] <= s2["target_cpm_range"][1]
    assert s2["bgm_duty_cycle_pct"] == 83.9
    assert s2["rehook_interval_target_s"] == 24.5
    assert s2["first_person_ratio"] > 0.0
    assert s2["numbers_per_min"] > 0.0


def test_ending_modes_and_standalone_music_only_blueprint(tmp_path: Path) -> None:
    # Mode 1: cuts_before_end (music stops 4s before end)
    env = _make_envelope(40.0, "run_cuts_before")
    bd_cuts = {
        "source": {"duration": 40.0, "fps": 30.0},
        "shots": [
            {"id": "shot_001", "index": 1, "start": 0.0, "end": 40.0, "duration": 40.0, "features": {"dup_ratio": 0.1}}
        ],
        "audio": {"has_audio": True, "duration": 40.0, "music": {"segments": [[0.0, 36.0]]}},
    }
    bp_cuts = build_structure_blueprint(
        tmp_path / "run_cuts_before",
        bd_cuts,
        run_envelope=env,
        speech_segments=[],
        prosody_data=None,
        text_events=[],
        performance=None,  # Verify standalone auto-computes performance cleanly
    )
    assert bp_cuts["ending_forensics"]["music_ending_mode"] == "cuts_before_end"
    assert bp_cuts["ending_forensics"]["music_tail_gap_s"] == 4.0
    assert bp_cuts["ending_forensics"]["freeze_endcard_detected"] is False
    assert bp_cuts["opening_hook"]["content_track"]["first_sentence"] is None
    assert bp_cuts["timeline_context"] == []
    assert bp_cuts["stage2_constraints"]["target_clause_chars_median"] is None

    # Mode 2: ends_with_video (music stops within 1s of end)
    bd_full = {
        "source": {"duration": 40.0, "fps": 30.0},
        "shots": [{"id": "shot_001", "index": 1, "start": 0.0, "end": 40.0, "duration": 40.0}],
        "audio": {"has_audio": True, "duration": 40.0, "music": {"segments": [[0.0, 39.5]]}},
    }
    bp_full = build_structure_blueprint(
        tmp_path / "run_full_music",
        bd_full,
        run_envelope=_make_envelope(40.0, "run_full_music"),
        speech_segments=[],
        prosody_data=None,
        text_events=[],
    )
    assert bp_full["ending_forensics"]["music_ending_mode"] == "ends_with_video"
    assert bp_full["ending_forensics"]["music_tail_gap_s"] == 0.5
