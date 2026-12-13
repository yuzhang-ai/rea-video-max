"""Unit tests for `craft_forensics.py` (G1/G2/G3/G8) and `rea-studio craft-scan` CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from video_rea_studio.cli import build_parser
from video_rea_studio.craft_forensics import (
    _load_shot_windows,
    detect_rail_stations,
    detect_sub_beat_events,
    estimate_camera_motion_series,
    measure_visual_scale_and_bleed,
    render_craft_markdown,
)


def test_g1_detect_sub_beat_events() -> None:
    rng = np.random.default_rng(7)
    base = rng.normal(30.0, 2.0, (150, 320)).astype(np.float32)
    frames = [base.copy() for _ in range(16)]
    # At index 4 (rel 1.0s @ 4fps): bright card pops in top_left
    for i in range(4, 16):
        frames[i][10:65, 10:95] = 220.0
    # At index 10 (rel 2.5s @ 4fps): bright card pops in bottom_right
    for i in range(10, 16):
        frames[i][80:140, 220:310] = 230.0

    evs = detect_sub_beat_events(frames, sample_fps=4.0, shot_start_s=10.0, native_fps=25.0)
    assert len(evs) == 2
    assert evs[0]["column"] == "left"
    assert abs(evs[0]["rel_s"] - 1.0) <= 0.01
    assert evs[0]["enter_frame_native"] == 25
    assert evs[0]["native_fps"] == 25.0
    assert evs[1]["column"] == "right"
    assert abs(evs[1]["rel_s"] - 2.5) <= 0.01

    # Early <0.35s sub-beat entry is no longer discarded
    early_frames = [base.copy() for _ in range(8)]
    for i in range(1, 8):
        early_frames[i][10:65, 10:95] = 225.0
    early_evs = detect_sub_beat_events(early_frames, sample_fps=4.0, shot_start_s=0.0, native_fps=25.0)
    assert len(early_evs) == 1
    assert abs(early_evs[0]["rel_s"] - 0.25) <= 0.01


def test_g2_camera_pan_and_dolly_estimation() -> None:
    # Build a rich textured synthetic canvas and shift it left by 6px/frame => camera pans RIGHT
    rng = np.random.default_rng(42)
    big = rng.uniform(20.0, 235.0, (180, 460)).astype(np.float32)
    # Add large sharp blocks so FFT phase correlation locks cleanly
    for x in range(20, 420, 40):
        big[25:145, x : x + 18] = 240.0
    frames_pan = [big[:, i * 6 : i * 6 + 320].copy() for i in range(10)]
    res_pan = estimate_camera_motion_series(frames_pan, sample_fps=4.0)
    assert res_pan["camera_mode"] == "pan_right"
    assert res_pan["total_pan_x_px_1080p"] > 200.0

    # Synthetic zoom-in on a non-periodic textured scene (scale grows 3%/frame => ~12%/sec @ 4fps)
    h, w = 160, 320
    base_scene = rng.uniform(30.0, 220.0, (h * 2, w * 2)).astype(np.float32)
    # Add distinctive landmarks in all 4 quadrants so phase correlation locks unambiguously
    base_scene[70:120, 110:170] = 250.0
    base_scene[70:120, 450:520] = 15.0
    base_scene[200:255, 100:180] = 20.0
    base_scene[205:260, 440:510] = 245.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    frames_zoom = []
    for k in range(8):
        s = 1.0 + 0.03 * k
        sx = np.clip(np.round((xx - w / 2.0) / s + w), 0, w * 2 - 1).astype(np.int32)
        sy = np.clip(np.round((yy - h / 2.0) / s + h), 0, h * 2 - 1).astype(np.int32)
        frames_zoom.append(base_scene[sy, sx])
    res_zoom = estimate_camera_motion_series(frames_zoom, sample_fps=4.0)
    assert res_zoom["camera_mode"] == "dolly_in"
    assert res_zoom["median_scale_rate_pct_per_sec"] > 4.0


def test_g3_detect_rail_stations() -> None:
    # 4fps (0.25s/step): dwell 4 steps -> pan right 4 steps (600px/s -> 600px) -> dwell 4 -> pan right 4 -> dwell 4
    pan_x = [0.0] * 4 + [600.0] * 4 + [0.0] * 4 + [520.0] * 4 + [0.0] * 4
    pan_y = [0.0] * len(pan_x)
    rail = detect_rail_stations(pan_x, pan_y, sample_fps=4.0, shot_start_s=22.4)
    assert rail["is_infinite_canvas_rail"] is True
    assert rail["axis"] == "horizontal"
    assert rail["station_count"] == 3
    assert rail["rail_stations"][0]["pan_direction"] == "right"


def test_g8_visual_scale_bleed_and_texture() -> None:
    # Flat dark frame with huge foreground bleeding off left edge
    img = np.full((360, 640, 3), 20, dtype=np.uint8)
    img[60:240, 0:460] = (240, 230, 180)
    m_flat = measure_visual_scale_and_bleed(img)
    assert "left" in m_flat["edge_bleed_sides"]
    assert m_flat["foreground_bbox_width_pct"] > 65.0
    assert m_flat["bg_texture_class"] == "clean_matte"

    # Textured paper background (grain std > 3) with centered small box
    rng = np.random.default_rng(99)
    paper = np.clip(235.0 + rng.normal(0.0, 5.0, (360, 640, 3)), 0, 255).astype(np.uint8)
    paper[140:200, 260:380] = (30, 30, 40)
    m_tex = measure_visual_scale_and_bleed(paper)
    assert m_tex["edge_bleed_sides"] == []
    assert m_tex["bg_texture_class"] in ("subtle_texture", "rich_texture")

    # Vignetted / CRT-bordered canvas: dark outer bezel must NOT inflate interior foreground ratio
    vig = np.full((360, 640, 3), 220, dtype=np.uint8)
    vig[:12, :, :] = 5
    vig[-12:, :, :] = 5
    vig[:, :16, :] = 5
    vig[:, -16:, :] = 5
    vig[110:190, 240:400] = (20, 30, 180)
    m_vig = measure_visual_scale_and_bleed(vig)
    assert m_vig["foreground_area_pct"] < 25.0

    md = render_craft_markdown(
        {
            "video_path": "demo.mp4",
            "summary": {
                "shots_analyzed": 1,
                "total_sub_beat_events": 0,
                "rail_shots_count": 0,
                "edge_bleed_shots_count": 1,
                "clean_matte_bg_shots_count": 1,
                "median_bbox_width_pct": 70.0,
                "median_fg_area_pct": 30.0,
                "median_hero_height_px_1080p": 140,
                "median_bg_texture_std": 0.0,
            },
            "shots": [
                {
                    "shot": "1-1",
                    "start_s": 0.0,
                    "end_s": 3.0,
                    "sub_beat_events": [],
                    "camera_motion": {"camera_mode": "dolly_out", "median_scale_rate_pct_per_sec": -8.0, "total_pan_x_px_1080p": 0.0},
                    "rail_detection": {"is_infinite_canvas_rail": False, "axis": None, "station_count": 0, "rail_stations": []},
                    "scale_and_bleed": m_flat,
                }
            ],
        }
    )
    assert "〔工具测量〕" in md
    assert "dolly_out" in md


def test_cli_registers_craft_scan() -> None:
    parser = build_parser()
    ns = parser.parse_args(["craft-scan", "demo.mp4", "--shots", "bd.json", "--clip-offset", "10.0", "-o", "out"])
    assert ns.command == "craft-scan"
    assert ns.clip_offset == 10.0


def test_load_shot_windows_keeps_rapid_flash_cuts_and_native_fps(tmp_path: Path) -> None:
    bd = tmp_path / "shots.json"
    bd.write_text(
        json.dumps(
            {
                "shots": [
                    {"id": "s1", "startFrame": 0, "endFrame": 30},
                    {"id": "s2_flash", "startFrame": 30, "endFrame": 35},  # 0.20s @ 25fps
                    {"id": "s3_tiny", "startFrame": 35, "endFrame": 37},   # 0.08s @ 25fps (<0.15s)
                ]
            }
        ),
        encoding="utf-8",
    )
    wins = _load_shot_windows(bd, duration_s=4.0, native_fps=25.0)
    ids = [w["shot"] for w in wins]
    assert "s1" in ids
    assert "s2_flash" in ids
    assert "s3_tiny" not in ids
    s2 = next(w for w in wins if w["shot"] == "s2_flash")
    assert abs(s2["duration_s"] - 0.20) < 0.01
