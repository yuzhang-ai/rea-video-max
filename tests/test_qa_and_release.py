"""Unit tests for `qa_engine.py`, `release_packager.py`, `validate_manifest.py`, and CLI wiring."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image

from video_rea_studio.cli import build_parser
from video_rea_studio.qa_engine import (
    analyze_motion_series,
    compute_shot_static_breakdown,
    detect_black_frame_or_tile,
    evaluate_qa_checks,
    measure_bg_temporal_shimmer,
    parse_ebur128_output,
    render_qa_markdown,
    summarize_black_scan,
)
from video_rea_studio.release_packager import (
    build_bilibili_chapters,
    collect_asset_attributions,
    export_spoken_script,
    package_release,
    truncate_chapter_title,
)


def test_parse_ebur128_output() -> None:
    sample = """
[Parsed_ebur128_0 @ 0x1] t: 10.0 I: -18.0 LUFS LRA: 4.0 LU
Summary:
  Integrated loudness:
    I:         -14.5 LUFS
    Threshold: -24.5 LUFS
  Loudness range:
    LRA:         2.8 LU
  True peak:
    Peak:       -1.7 dBFS
"""
    res = parse_ebur128_output(sample)
    assert res["integrated_lufs"] == -14.5
    assert res["lra_lu"] == 2.8
    assert res["true_peak_dbfs"] == -1.7


def test_analyze_motion_series_and_shot_breakdown() -> None:
    # 2fps => 0.5s per step. Run of 4 static pairs at index 2..6 => 2.0s span [1.0, 3.0]
    mads = [1.2, 0.8, 0.1, 0.2, 0.05, 0.3, 1.5, 0.2, 0.2, 2.0]
    summary = analyze_motion_series(mads, motion_fps=2.0)
    assert summary["pairs_measured"] == 10
    assert summary["static_ratio_mad_lt_035_pct"] == 60.0
    assert summary["max_static_run_s_lt_035"] == 2.0
    assert summary["longest_static_span_s"] == [1.0, 3.0]

    timeline = {
        "fps": 30,
        "shots": [
            {"shot": "1-1", "startFrame": 0, "endFrame": 90},    # 0..3s -> idx 0..6 (4/6 static)
            {"shot": "1-2", "startFrame": 90, "endFrame": 150},  # 3..5s -> idx 6..10 (2/4 static)
        ],
    }
    ranking = compute_shot_static_breakdown(mads, 2.0, timeline)
    assert len(ranking) == 2
    assert ranking[0]["shot"] == "1-1"
    assert ranking[0]["static_ratio_mad_lt_035_pct"] > ranking[1]["static_ratio_mad_lt_035_pct"]


def test_measure_bg_temporal_shimmer_catches_bc58_noise() -> None:
    rng = np.random.default_rng(42)
    # 1. Clean static backdrop with an animated foreground card in the middle -> shimmer ~ 0.0
    clean_frames: list[np.ndarray] = []
    for step in range(5):
        img = np.full((120, 160), 220.0, dtype=np.float32)
        x0 = 20 + step * 8
        img[40:70, x0 : x0 + 30] = 40.0
        clean_frames.append(img)
    clean_res = measure_bg_temporal_shimmer(clean_frames)
    assert clean_res["pairs_evaluated"] == 4
    assert clean_res["bg_shimmer_mad_median"] <= 0.1

    # 2. BC-58 animated procedural grain jittering flat pixels every frame -> shimmer > 1.5
    noisy_frames = [
        np.clip(200.0 + rng.normal(0.0, 4.5, size=(120, 160)), 0, 255).astype(np.float32)
        for _ in range(5)
    ]
    noisy_res = measure_bg_temporal_shimmer(noisy_frames, flat_grad_thresh=20.0)
    assert noisy_res["pairs_evaluated"] == 4
    assert noisy_res["bg_shimmer_mad_median"] > 1.5


def test_detect_black_frame_or_tile_and_brief_buffer_runs() -> None:
    pure_black = np.zeros((90, 160), dtype=np.float32)
    assert detect_black_frame_or_tile(pure_black) == (True, False)

    # Normal warm paper frame
    bright = np.full((90, 160), 235.0, dtype=np.float32)
    assert detect_black_frame_or_tile(bright) == (False, False)

    # Normal dark editorial UI (dim everywhere, not pure black corruption)
    dark_ui = np.full((90, 160), 22.0, dtype=np.float32)
    assert detect_black_frame_or_tile(dark_ui) == (False, False)

    # Corrupted right-half black tile next to bright left half
    broken = np.full((90, 160), 220.0, dtype=np.float32)
    broken[:, 80:] = 0.0
    assert detect_black_frame_or_tile(broken) == (False, True)

    # 2-frame intentional cut buffer at 25fps (0.08s) vs 5-frame anomalous black drop (0.20s)
    blk_flags = [False, True, True, False, False, True, True, True, True, True, False]
    tile_flags = [False] * len(blk_flags)
    strict_sum = summarize_black_scan(blk_flags, tile_flags, scan_fps=25.0, allow_brief_black_s=0.0)
    assert strict_sum["pure_black_count"] == 7
    assert strict_sum["brief_black_buffer_runs"] == 0

    tol_sum = summarize_black_scan(blk_flags, tile_flags, scan_fps=25.0, allow_brief_black_s=0.10)
    assert tol_sum["brief_black_buffer_runs"] == 1
    assert tol_sum["pure_black_count"] == 5


def test_evaluate_qa_checks_bc58_and_diagnostic_separation() -> None:
    streams = {
        "video_codec": "h264",
        "pix_fmt": "yuv420p",
        "width": 1920,
        "height": 1080,
        "fps": 30.0,
        "video_duration_s": 100.0,
        "file_mib": 50.0,
        "audio_codec": "aac",
        "sample_rate": 48000,
        "channels": 2,
        "audio_duration_s": 100.01,
        "av_delta_s": 0.01,
    }
    loudness = {"integrated_lufs": -14.5, "true_peak_dbfs": -1.7, "lra_lu": 2.8}
    # High static ratio (62%) MUST NOT fail hard gates (BC-58 fix)
    motion = {
        "bg_shimmer_mad_median": 0.22,
        "static_ratio_mad_lt_035_pct": 62.0,
        "static_ratio_mad_lt_050_pct": 68.0,
        "max_static_run_s_lt_035": 5.5,
        "longest_static_span_s": [10.0, 15.5],
        "top_static_runs": [{"start_s": 10.0, "end_s": 15.5, "duration_s": 5.5}],
    }
    black = {"black_fps": 30.0, "sampled_frames": 3000, "pure_black_count": 0, "half_black_tile_count": 0}
    checks = evaluate_qa_checks(streams, loudness, motion, black)
    hard_checks = [c for c in checks if c["gate_level"] == "hard"]
    diag_checks = [c for c in checks if c["gate_level"] == "diagnostic"]
    assert all(c["within_bound"] for c in hard_checks)
    assert any(c["metric"] == "static_ratio_mad_lt_035_pct" for c in diag_checks)

    md = render_qa_markdown(
        {
            "video_path": "demo.mp4",
            "streams": streams,
            "loudness": loudness,
            "motion": motion,
            "black_scan": black,
            "checks": checks,
            "shot_static_ranking": [],
            "ending_voice_gaps": None,
            "mobile_boards": [],
        }
    )
    assert "〔工具测量〕" in md
    assert "-14.5 LUFS" in md
    assert "BC-58" in md

    # BC-58 animated shimmer > 1.5 MUST fail hard gate
    bad_shimmer = dict(motion, bg_shimmer_mad_median=2.8)
    shimmer_checks = evaluate_qa_checks(streams, loudness, bad_shimmer, black)
    shimmer_row = next(c for c in shimmer_checks if c["metric"] == "bg_shimmer_mad_median")
    assert shimmer_row["gate_level"] == "hard"
    assert shimmer_row["within_bound"] is False

    # B5 true peak > -1.5 dBFS MUST fail hard gate
    hot_tp = dict(loudness, true_peak_dbfs=-1.2)
    tp_checks = evaluate_qa_checks(streams, hot_tp, motion, black)
    tp_row = next(c for c in tp_checks if c["metric"] == "true_peak_dbfs")
    assert tp_row["within_bound"] is False

    # Trigger pure black exceedance check
    bad_black = dict(black, pure_black_count=2)
    bad_checks = evaluate_qa_checks(streams, loudness, motion, bad_black)
    assert not all(c["within_bound"] for c in bad_checks if c["gate_level"] == "hard")

    # allow_dark_split demotes half_black_tiles to diagnostic
    split_black = dict(black, half_black_tile_count=5)
    split_checks = evaluate_qa_checks(streams, loudness, motion, split_black, allow_dark_split=True)
    tile_row = next(c for c in split_checks if c["metric"] == "half_black_tiles")
    assert tile_row["gate_level"] == "diagnostic"
    assert tile_row["within_bound"] is True


def test_bilibili_chapters_and_release_packager_with_attributions(tmp_path: Path) -> None:
    assert len(truncate_chapter_title("这是一个特别特别长超过十八个字的章节标题测试", max_chars=18)) <= 18

    timeline = {
        "fps": 30,
        "totalSeconds": 65.0,
        "shots": [
            {"shot": "1-1", "startFrame": 0, "endFrame": 90},     # 0s
            {"shot": "1-2", "startFrame": 90, "endFrame": 600},   # 3s (<5s from 1-1 => skipped)
            {"shot": "2-1", "startFrame": 600, "endFrame": 1350}, # 20s
            {"shot": "3-1", "startFrame": 1350, "endFrame": 1950},# 45s
        ],
        "lines": [
            {"i": 1, "shot": "1-1", "startFrame": 0, "endFrame": 80, "sub": "开场第一句测试。"},
            {"i": 2, "shot": "1-2", "startFrame": 95, "endFrame": 550, "sub": "紧接第二句测试。"},
            {"i": 3, "shot": "2-1", "startFrame": 610, "endFrame": 1300, "sub": "这是一句超过十八个字用于测试章节截断保护的口播内容。"},
            {"i": 4, "shot": "3-1", "startFrame": 1360, "endFrame": 1900, "sub": "结尾总结。"},
        ],
    }

    chap = build_bilibili_chapters(timeline, max_chars=18, min_gap_s=5.0)
    assert chap["skipped_too_close"] == ["1-2"]
    assert [e["timestamp"] for e in chap["entries"]] == ["00:00", "00:20", "00:45"]
    assert all(e["char_len"] <= 18 for e in chap["entries"])

    script_out = export_spoken_script(timeline, tmp_path / "script.txt")
    assert "[2-1 · 00:20]" in script_out.read_text(encoding="utf-8")

    # Asset manifest with CC BY 2.0 + CC0 entries
    asset_manifest = tmp_path / "manifest.json"
    asset_manifest.write_text(
        json.dumps(
            {
                "assets": [
                    {
                        "id": "photo_pcb",
                        "name": "Dark PCB Photo",
                        "license": "CC BY 2.0 (quapan / Wikimedia Commons)",
                        "attribution_text": '"Labyrinthine circuit board lines" by quapan, CC BY 2.0',
                    },
                    {
                        "id": "tex_paper",
                        "name": "Paper Texture",
                        "license": "CC0 1.0 Universal",
                    },
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    credits = collect_asset_attributions(asset_manifest)
    assert len(credits) == 1
    assert credits[0]["id"] == "photo_pcb"

    # End-to-end non-destructive release packaging
    src_video = tmp_path / "demo_30fps.mp4"
    src_video.write_bytes(b"fake-mp4-bytes-1234567890")
    tl_file = tmp_path / "timeline.json"
    tl_file.write_text(json.dumps(timeline, ensure_ascii=False), encoding="utf-8")
    covers_dir = tmp_path / "covers"
    covers_dir.mkdir()
    (covers_dir / "cover_16x9.png").write_bytes(b"png1")
    (covers_dir / "cover_3x4.jpg").write_bytes(b"jpg2")
    pub_md = tmp_path / "publish.md"
    pub_md.write_text("# Publish\n", encoding="utf-8")

    release_dir = tmp_path / "release_out"
    manifest = package_release(
        src_video,
        tl_file,
        release_dir,
        covers_dir=covers_dir,
        publish_md=pub_md,
        asset_manifest=asset_manifest,
        used_asset_ids=["photo_pcb", "tex_paper"],
    )
    assert manifest["video"]["bytes"] == len(b"fake-mp4-bytes-1234567890")
    assert sorted(manifest["covers"]) == ["cover_16x9.png", "cover_3x4.jpg"]
    assert manifest["attributions_file"] == "attributions.txt"
    assert "quapan" in (release_dir / "attributions.txt").read_text(encoding="utf-8")
    assert (release_dir / "demo_30fps.mp4").read_bytes() == src_video.read_bytes()
    assert (release_dir / "bilibili_chapters.txt").is_file()
    assert (release_dir / "口播定稿全稿.txt").is_file()
    assert (release_dir / "release_manifest.json").is_file()


def test_validate_manifest_script(tmp_path: Path) -> None:
    script_path = Path(__file__).resolve().parent.parent / "studio_kit" / "assets" / "validate_manifest.py"
    spec = importlib.util.spec_from_file_location("validate_manifest", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    img_ok = tmp_path / "desk.png"
    Image.new("RGB", (2048, 1152), (30, 30, 36)).save(img_ok)
    img_inflated = tmp_path / "chip.png"
    Image.new("RGBA", (2048, 2048), (0, 0, 0, 0)).save(img_inflated)

    mf = tmp_path / "manifest.json"
    mf.write_text(
        json.dumps(
            {
                "assets": [
                    {
                        "id": "desk_2k",
                        "relative_path": "desk.png",
                        "dimensions_px": [2048, 1152],
                        "native_source_px": [2048, 1152],
                        "max_display_px": [1920, 1080],
                        "license": "CC BY 2.0",
                    },
                    {
                        "id": "chip_inflated",
                        "relative_path": "chip.png",
                        "dimensions_px": [2048, 2048],
                        "native_source_px": [1024, 1024],
                        "native_cutout_px": [831, 831],
                        "max_display_px": [540, 540],
                        "license": "AI generated",
                    },
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    report = mod.validate_manifest(mf)
    assert report["valid"] is True
    assert report["warning_count"] == 1
    assert len(report["attributions"]) == 1


def test_cli_registers_qa_check_and_release_pack() -> None:
    parser = build_parser()
    ns_qa = parser.parse_args(
        ["qa-check", "demo.mp4", "-o", "out", "--boards", "--strict", "--allow-dark-split", "--allow-brief-black-s", "0.1"]
    )
    assert ns_qa.command == "qa-check"
    assert ns_qa.boards is True
    assert ns_qa.strict is True
    assert ns_qa.allow_dark_split is True
    assert ns_qa.allow_brief_black_s == 0.1

    ns_rel = parser.parse_args(
        [
            "release-pack",
            "demo.mp4",
            "--timeline",
            "tl.json",
            "-o",
            "rel",
            "--asset-manifest",
            "manifest.json",
            "--used-assets",
            "a,b",
            "--max-chapter-chars",
            "16",
        ]
    )
    assert ns_rel.command == "release-pack"
    assert ns_rel.asset_manifest == "manifest.json"
    assert ns_rel.used_assets == "a,b"
    assert ns_rel.max_chapter_chars == 16

    ns_ep = parser.parse_args(["evidence-pack", "demo.mp4", "-o", "ep_out", "--start-s", "1.5", "--end-s", "6.0"])
    assert ns_ep.command == "evidence-pack"
    assert ns_ep.start_s == 1.5
    assert ns_ep.end_s == 6.0

    ns_mp = parser.parse_args(["motion-profile", "demo.mp4", "-o", "mp_out", "--sample-fps", "10"])
    assert ns_mp.command == "motion-profile"
    assert ns_mp.sample_fps == 10.0

    ns_ag = parser.parse_args(["audio-gate", "--sfx-dir", "sfx", "--strict"])
    assert ns_ag.command == "audio-gate"
    assert ns_ag.strict is True
