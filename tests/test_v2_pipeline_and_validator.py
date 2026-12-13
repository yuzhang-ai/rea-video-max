"""Integration tests for v2_pipeline, v2_validator release gates, and v2 CLI commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from video_rea_studio.cli import build_parser
from video_rea_studio.v2_pipeline import build_v2_account_bundle, build_v2_video_bundle
from video_rea_studio.v2_validator import (
    compare_v2_vs_rea_video,
    validate_v2_account_bundle,
    validate_v2_video_bundle,
)


def _create_synthetic_source_run(run_dir: Path) -> Path:
    (run_dir / "rea" / "frames").mkdir(parents=True, exist_ok=True)
    (run_dir / "rea" / "shots").mkdir(parents=True, exist_ok=True)
    (run_dir / "rea" / "video").mkdir(parents=True, exist_ok=True)
    (run_dir / "speech").mkdir(parents=True, exist_ok=True)

    breakdown: dict[str, Any] = {
        "schema": "rea_video.breakdown.v1",
        "source": {
            "filename": "demo.mp4",
            "sha256_head": "abcdef1234567890",
            "width": 1920,
            "height": 1080,
            "fps": 30.0,
            "duration": 30.0,
            "has_audio": True,
        },
        "video_context": {"transcoded": True, "platform": "douyin"},
        "audio": {
            "has_audio": True,
            "duration": 30.0,
            "tempo_bpm": 120.0,
            "voice": {"present": True, "style": "speech", "segments": [[0.2, 29.0]]},
            "music": {
                "present": True,
                "segments": [[0.0, 20.0]],
                "beats": [0.5, 1.0, 1.5, 2.0, 5.0, 10.0, 15.0],
                "section_changes": [10.0],
                "key": "D minor",
            },
            "sfx": [{"t": 5.0, "type": "pop", "on": "cut"}, {"t": 15.0, "type": "ding", "on": "cut"}],
            "energy_curve": [-20.0] * 60,
        },
        "audio_plan": {
            "sfx_groups": [
                {"id": "F1", "type": "pop", "count": 2, "times": [5.0, 15.0], "clip": "sfx/sfx_01.wav"}
            ]
        },
        "sound_sources": {
            "music": {"source": "unknown", "leaning": "existing_library", "probs": {"existing_library": 0.6}},
            "voice": {"source": "unknown", "leaning": "human_recording", "probs": {"human_recording": 0.7}},
            "sfx": {"source": "library_editor", "leaning": "library_editor", "probs": {"library_editor": 0.8}},
        },
        "packaging": {
            "text_cues": [
                {"t0": 0.5, "t1": 3.0, "text": "核心标题", "role": "title", "bbox": [0.1, 0.1, 0.8, 0.12]},
                {"t0": 15.2, "t1": 18.0, "text": "关键数字 49 个", "role": "huazi", "bbox": [0.2, 0.4, 0.6, 0.15]},
            ],
            "stickers": [
                {
                    "id": "sticker_01",
                    "kind": "static_sticker",
                    "kind_zh": "静态贴纸",
                    "t0": 5.0,
                    "t1": 8.0,
                    "bbox": [0.7, 0.1, 0.2, 0.2],
                    "animated": False,
                }
            ],
            "sfx_anchored": [],
        },
        "shots": [
            {
                "id": "shot_001",
                "index": 1,
                "start": 0.0,
                "end": 5.0,
                "duration": 5.0,
                "start_frame": 0,
                "end_frame": 150,
                "transition_in": "start",
                "transition": {"type": "start", "start": 0.0, "end": 0.0, "duration": 0.0},
                "boundary_score": 0.0,
                "keyframes": [{"t": 0.0, "frame": 0, "role": "first"}, {"t": 2.0, "frame": 60, "role": "change"}],
                "base": {"label": "live_action", "probs": {"live_action": 0.9}},
                "features": {"flow_median": 1.2, "face_presence": 0.9, "face_area": 0.22, "dup_ratio": 0.05},
                "aspects": {
                    "camera": {"support": "fixed", "move": "static"},
                    "editing": {"measured": {"bg_signature": [0.2] * 54}},
                },
                "motion": {
                    "fps": 15.0,
                    "events": [
                        {"t0": 1.5, "t1": 4.0, "box": [0.1, 0.2, 0.3, 0.2], "area": 0.06, "kind": "appear", "easing": "ease_out", "slide": "up"}
                    ],
                    "static": [],
                },
                "embedded_assets": [],
            },
            {
                "id": "shot_002",
                "index": 2,
                "start": 5.0,
                "end": 15.0,
                "duration": 10.0,
                "start_frame": 150,
                "end_frame": 450,
                "transition_in": "wipe",
                "transition": {"type": "wipe", "start": 4.85, "end": 5.15, "duration": 0.3},
                "boundary_score": 0.78,
                "keyframes": [{"t": 5.0, "frame": 150, "role": "first"}, {"t": 10.0, "frame": 300, "role": "change"}],
                "base": {"label": "code_render", "probs": {"code_render": 0.92}},
                "features": {"flow_median": 2.4, "face_presence": 0.0, "dup_ratio": 0.1},
                "aspects": {
                    "camera": {"support": "fixed", "move": "zoom_in"},
                    "editing": {"measured": {"bg_signature": [0.8] * 54}},
                },
                "motion": {"fps": 15.0, "events": [], "static": []},
                "embedded_assets": [
                    {"kind": "video_clip", "kind_zh": "嵌入视频", "bbox": [0.3, 0.2, 0.4, 0.4], "area": 0.16, "moving": True}
                ],
            },
            {
                "id": "shot_003",
                "index": 3,
                "start": 15.0,
                "end": 30.0,
                "duration": 15.0,
                "start_frame": 450,
                "end_frame": 900,
                "transition_in": "cut",
                "transition": {"type": "cut", "start": 15.0, "end": 15.0, "duration": 0.0},
                "boundary_score": 0.62,
                "keyframes": [{"t": 15.0, "frame": 450, "role": "first"}, {"t": 22.0, "frame": 660, "role": "change"}],
                "base": {"label": "code_render", "probs": {"code_render": 0.95}},
                "features": {"flow_median": 1.0, "face_presence": 0.0, "dup_ratio": 0.8},
                "aspects": {
                    "camera": {"support": "fixed", "move": "static"},
                    "editing": {"measured": {"bg_signature": [0.8] * 54}},
                },
                "motion": {"fps": 15.0, "events": [], "static": []},
                "embedded_assets": [],
            },
        ],
    }
    (run_dir / "rea" / "breakdown.json").write_text(json.dumps(breakdown, ensure_ascii=False), encoding="utf-8")
    (run_dir / "rea" / "video" / "content.md").write_text("未开看图", encoding="utf-8")
    (run_dir / "rea" / "report.html").write_text("<html><body>rea</body></html>", encoding="utf-8")

    asset_pack = {
        "schema": "video-rea-studio.asset_pack.v1",
        "ingest": {
            "original_source": "demo.mp4",
            "duration": 30.0,
            "fps": 30.0,
            "raw_width": 1920,
            "raw_height": 1080,
            "work_width": 1920,
            "work_height": 1080,
            "cropped": False,
        },
        "pacing_profile": {"total_duration": 30.0, "shot_count": 3},
        "audio_profile": {"voice_present": True, "tempo_bpm": 120.0},
        "copywriting_pack": {"has_speech": True, "char_count": 60},
        "packaging_pack": {"text_cues": breakdown["packaging"]["text_cues"]},
        "shots": breakdown["shots"],
    }
    (run_dir / "asset_pack.json").write_text(json.dumps(asset_pack, ensure_ascii=False), encoding="utf-8")

    segs = [
        {"start": 0.2, "end": 4.5, "text": "为什么大多数AI视频看起来都很假？", "words": [{"start": 0.2, "end": 1.0, "word": "为什么"}]},
        {"start": 5.2, "end": 14.5, "text": "但是其实只要拆透四层结构就能做出49个复用效果。", "words": [{"start": 5.2, "end": 6.0, "word": "但是"}]},
        {"start": 15.5, "end": 28.0, "text": "我是主播，记得点赞关注，我们下期视频再见拜拜。", "words": [{"start": 15.5, "end": 16.5, "word": "我是"}]},
    ]
    with (run_dir / "speech" / "segments.jsonl").open("w", encoding="utf-8") as fh:
        for s in segs:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    (run_dir / "speech" / "transcript.txt").write_text("\n".join(s["text"] for s in segs), encoding="utf-8")
    return run_dir


def test_v2_video_bundle_end_to_end_and_readonly_source(tmp_path: Path) -> None:
    src = _create_synthetic_source_run(tmp_path / "src_run")
    before_files = sorted(p.relative_to(src).as_posix() for p in src.rglob("*"))
    out = tmp_path / "v2_out"

    res = build_v2_video_bundle(src, out_dir=out, title="合成测试片", track_text_motion=False)
    assert res["validation"]["valid"] is True, res["validation"]["errors"]
    assert (out / "human" / "atlas.html").is_file()
    assert (out / "human" / "overview_atlas.png").is_file()
    assert (out / "human" / "rhythm_atlas.png").is_file()
    assert (out / "agent" / "INDEX.md").is_file()
    assert (out / "agent" / "shots" / "shot_001.json").is_file()

    # Source run must remain untouched
    after_files = sorted(p.relative_to(src).as_posix() for p in src.rglob("*"))
    assert before_files == after_files

    cmp_res = compare_v2_vs_rea_video(out, src / "rea")
    assert cmp_res["human_experience"]["v2_rhythm_tracks"] == 10
    assert cmp_res["dimension_1_assets_and_provenance"]["v2_template_clusters"] >= 1
    assert cmp_res["dimension_3_structure"]["v2_has_ending_forensics"] is True


def test_v2_validator_catches_human_allowlist_transcript_leak_and_dangling_ids(tmp_path: Path) -> None:
    src = _create_synthetic_source_run(tmp_path / "src_run")
    out = tmp_path / "v2_out"
    build_v2_video_bundle(src, out_dir=out, title="校验测试", track_text_motion=False)

    # 1. Inject disallowed file into human/
    (out / "human" / "shot_dump.json").write_text("{}", encoding="utf-8")
    v1 = validate_v2_video_bundle(out, source_run_dir=src)
    assert not v1["valid"]
    assert any("HUMAN_VIDEO_ALLOWLIST" in e for e in v1["errors"])
    (out / "human" / "shot_dump.json").unlink()

    # 2. Inject dangling evidence ID into structure_blueprint.json
    sb_path = out / "agent" / "structure_blueprint.json"
    sb = json.loads(sb_path.read_text(encoding="utf-8"))
    sb["segments"] = [
        {"segment_id": "seg_1", "title": "测试段", "interval": {"start_s": 0.0, "end_s": 5.0, "start_us": 0, "end_us": 5_000_000}, "evidence_ids": ["nonexistent:shot_999"]}
    ]
    sb_path.write_text(json.dumps(sb, ensure_ascii=False), encoding="utf-8")
    v2 = validate_v2_video_bundle(out, source_run_dir=src)
    assert not v2["valid"]
    assert any("Dangling evidence_ids" in e for e in v2["errors"])

    # 3. Inject verbatim long transcript leak into human/atlas.html
    long_tr = "这是一个非常长的口播逐字稿测试段落用来验证防泄露机制是否工作正常。" * 15
    (src / "speech" / "transcript.txt").write_text(long_tr, encoding="utf-8")
    html_p = out / "human" / "atlas.html"
    html_p.write_text(html_p.read_text(encoding="utf-8") + f"<!-- {long_tr} -->", encoding="utf-8")
    v3 = validate_v2_video_bundle(out, source_run_dir=src)
    assert any("transcript leakage" in e.lower() for e in v3["errors"])


def test_v2_account_bundle_and_validator_gates(tmp_path: Path) -> None:
    runs_root = tmp_path / "creator_runs"
    r1 = _create_synthetic_source_run(runs_root / "vid_01")
    r2 = _create_synthetic_source_run(runs_root / "vid_02")
    (r1 / "platform_meta.json").write_text(
        json.dumps({"video_id": "vid_01", "title": "爆款教程 49 个效果 #AI动画", "likes": 50000, "collects": 12000, "comments": 800, "duration_s": 30.0}, ensure_ascii=False),
        encoding="utf-8",
    )
    (r2 / "platform_meta.json").write_text(
        json.dumps({"video_id": "vid_02", "title": "日常记录 #AI动画", "likes": 12000, "collects": 1500, "comments": 120, "duration_s": 30.0}, ensure_ascii=False),
        encoding="utf-8",
    )

    acc_out = tmp_path / "acc_out"
    res = build_v2_account_bundle(str(runs_root), out_dir=acc_out, account_name="测试博主")
    assert res["validation"]["valid"] is True, res["validation"]["errors"]
    assert res["catalog_count"] == 2
    assert res["analyzed_count"] == 2
    assert (acc_out / "human" / "account_atlas.html").is_file()
    assert (acc_out / "human" / "account_dna.png").is_file()
    assert (acc_out / "agent" / "ACCOUNT_INDEX.md").is_file()

    # Corrupt a DNA pattern by removing counterexamples and verify validator rejects it
    dna_p = acc_out / "agent" / "account_dna.json"
    dna = json.loads(dna_p.read_text(encoding="utf-8"))
    dna["dna_patterns"] = [{"pattern_id": "p1", "support_n": 3, "eligible_n": 2, "video_refs": ["vid_01"]}]
    dna_p.write_text(json.dumps(dna, ensure_ascii=False), encoding="utf-8")
    v_bad = validate_v2_account_bundle(acc_out)
    assert not v_bad["valid"]
    assert any("counterexamples" in e for e in v_bad["errors"])
    assert any("invalid denominator" in e for e in v_bad["errors"])


def test_v2_cli_subcommands_parse() -> None:
    parser = build_parser()
    ns1 = parser.parse_args(["v2-build", "runs/demo", "-o", "runs/v2_demo", "--no-text-motion"])
    assert ns1.command == "v2-build"
    assert ns1.no_text_motion is True

    ns2 = parser.parse_args(["v2-apply-review", "runs/v2_demo"])
    assert ns2.command == "v2-apply-review"

    ns3 = parser.parse_args(["account", "runs/creator", "-o", "runs/acc_out", "--top-k", "3", "--median-k", "2"])
    assert ns3.command == "account"
    assert ns3.top_k == 3

    ns4 = parser.parse_args(["validate", "runs/v2_demo", "--mode", "video_v2"])
    assert ns4.mode == "video_v2"


def test_p0_validator_rejects_empty_core_jsons_and_hook_dangling_and_escaped_leak(tmp_path: Path) -> None:
    import html as html_mod

    import pytest

    from video_rea_studio.v2_pipeline import _safe_sample_subdir

    src = _create_synthetic_source_run(tmp_path / "src_run")
    out = tmp_path / "v2_out"
    build_v2_video_bundle(src, out_dir=out, title="安全回归", track_text_motion=False)

    # 1. Read-only source child rejection before mkdir
    with pytest.raises(ValueError, match="read-only source_run_dir"):
        build_v2_video_bundle(src, out_dir=src / "nested_v2", track_text_motion=False)

    # 2. Malicious video_id traversal hashed cleanly inside videos root
    videos_root = tmp_path / "acc" / "videos"
    safe_dir = _safe_sample_subdir(videos_root, tmp_path / "acc", "../../escape_me", 1)
    assert safe_dir.parent == videos_root.resolve()
    assert safe_dir.name.startswith("vid_")

    # 3. HTML-entity-escaped transcript leak caught even without explicit source_run_dir
    long_tr = '这段测试逐字稿包含<特殊符号>&"引号"用来验证转义逃逸会被拦截。' * 12
    (src / "speech" / "transcript.txt").write_text(long_tr, encoding="utf-8")
    html_p = out / "human" / "atlas.html"
    orig_html = html_p.read_text(encoding="utf-8")
    html_p.write_text(orig_html + f"<div hidden>{html_mod.escape(long_tr)}</div>", encoding="utf-8")
    v_esc = validate_v2_video_bundle(out)  # note: source_run_dir auto-resolved!
    assert v_esc["transcript_leak_check_status"] == "checked"
    assert any("transcript leakage" in e.lower() for e in v_esc["errors"])
    html_p.write_text(orig_html, encoding="utf-8")

    # 4. Dangling evidence_id in opening_hook.agent_judgment is rejected
    sb_p = out / "agent" / "structure_blueprint.json"
    sb = json.loads(sb_p.read_text(encoding="utf-8"))
    sb["opening_hook"]["agent_judgment"]["evidence_ids"] = ["fake:shot_999"]
    sb_p.write_text(json.dumps(sb, ensure_ascii=False), encoding="utf-8")
    v_hook = validate_v2_video_bundle(out)
    assert not v_hook["valid"]
    assert any("opening_hook.agent_judgment->fake:shot_999" in e for e in v_hook["errors"])

    # 5. All-empty {} core JSONs are strictly rejected
    for name in ("assets_manifest.json", "performance_timeline.json", "structure_blueprint.json", "review_contract.json"):
        (out / "agent" / name).write_text("{}", encoding="utf-8")
    v_empty = validate_v2_video_bundle(out)
    assert not v_empty["valid"]
    assert any("Core JSON missing, invalid, or empty" in e for e in v_empty["errors"])
