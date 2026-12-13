"""Comprehensive unit & integration tests for Track A:
- `ingest.py` native FPS lock, VFR guard, and duplicate-frame cadence detector
- `evidence_pack.py` interior-ROI cut refinement, optical telemetry (DoF, scanline FFT, grain, BC-58, BC-64),
  cyan-ruler / ±4f cut / steady-triplet (+2.6x gamma) renderers, and end-to-end FFmpeg build
- `motion_profile.py` static / camera / local-moving / local-fade / cut classification
- `visuals.py` & `agent_blueprint.py` steady interior thumbnail preference & `sample_triplets_sec`
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from video_rea_studio.agent_blueprint import write_agent_blueprint
from video_rea_studio.config import discover_toolchain
from video_rea_studio.evidence_pack import (
    build_evidence_pack,
    detect_interior_cuts,
    measure_dof_edge_center_ratio,
    measure_flat_grain_std,
    measure_post_cut_2f_mad,
    measure_scanline_fft,
    measure_temporal_bg_shimmer_mad,
    render_cut_boundary_strip,
    render_entrance_ruler_strip,
    render_steady_triplet_strip,
)
from video_rea_studio.ingest import (
    analyze_duplicate_frame_cadence,
    detect_duplicate_frame_cadence,
    probe_video,
)
from video_rea_studio.motion_profile import analyze_motion_frames, analyze_motion_profile
from video_rea_studio.v2_schema import SCHEMA_VERSION, build_run_envelope, make_interval, scoped_id
from video_rea_studio.visuals import compute_sample_triplets_sec, select_shot_thumbnail


def _write_rgb_mp4(frames_rgb: list[np.ndarray], out_path: Path, *, fps: int, ffmpeg_bin: str) -> Path:
    """Encode an exact sequence of RGB uint8 numpy frames into a clean H.264 MP4 via FFmpeg."""
    h, w, _ = frames_rgb[0].shape
    cmd = [
        ffmpeg_bin,
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "14",
        "-pix_fmt",
        "yuv420p",
        str(out_path),
    ]
    payload = b"".join(f.astype(np.uint8).tobytes() for f in frames_rgb)
    subprocess.run(cmd, input=payload, check=True)
    return out_path


# ---------------------------------------------------------------------------
# 1. Duplicate-frame cadence & native FPS lock (`ingest.py`)
# ---------------------------------------------------------------------------
def test_duplicate_frame_cadence_detects_25_to_30_pulldown_and_ignores_static() -> None:
    rng = np.random.default_rng(11)
    # 25->30fps cadence: 5 distinct moving frames + 1 repeated frame (cycle=6, dup ratio ~16.7%)
    pulldown_frames: list[np.ndarray] = []
    cur = rng.uniform(40, 200, (90, 160)).astype(np.uint8)
    for i in range(96):
        if i % 6 == 5:
            pulldown_frames.append(cur.copy())
        else:
            cur = np.roll(cur, shift=3, axis=1)
            pulldown_frames.append(cur.copy())

    res_pd = analyze_duplicate_frame_cadence(pulldown_frames)
    assert res_pd["pulldown_suspected"] is True
    assert res_pd["steady_cadence"] is True
    assert res_pd["duplicate_ratio"] > 0.10
    assert res_pd["median_cadence_period"] == 6.0
    assert res_pd["pulldown_warning"] is not None

    # Clean native moving video: zero duplicates
    clean_frames = [np.roll(cur, shift=i * 2, axis=1).copy() for i in range(60)]
    res_clean = analyze_duplicate_frame_cadence(clean_frames)
    assert res_clean["pulldown_suspected"] is False
    assert res_clean["pulldown_warning"] is None

    # Purely static slide: all-duplicate sequence with gap==1 must NOT trigger pulldown false positive
    static_frames = [cur.copy() for _ in range(50)]
    res_static = analyze_duplicate_frame_cadence(static_frames)
    assert res_static["pulldown_suspected"] is False
    assert res_static["pulldown_warning"] is None


def test_probe_video_and_ffmpeg_pulldown_reencode_detection(tmp_path: Path) -> None:
    tc = discover_toolchain()
    assert tc.ffmpeg and tc.ffprobe

    # Structured scrolling 25fps source (smooth gradient + sharp geometric bars, realistic for H.264)
    yy, xx = np.mgrid[0:180, 0:320].astype(np.float32)
    base = np.zeros((180, 320, 3), dtype=np.uint8)
    base[:, :, 0] = np.clip(40 + 0.5 * xx, 0, 255).astype(np.uint8)
    base[:, :, 1] = np.clip(60 + 0.7 * yy, 0, 255).astype(np.uint8)
    base[:, :, 2] = 140
    for bx in range(20, 300, 56):
        base[35:145, bx : bx + 22] = (235, 220, 90)
    src_frames = [np.roll(base, shift=i * 5, axis=1) for i in range(50)]
    src_25 = _write_rgb_mp4(src_frames, tmp_path / "src_25fps.mp4", fps=25, ffmpeg_bin=tc.ffmpeg)

    meta = probe_video(src_25, tc.ffprobe)
    assert meta["fps"] == 25.0
    assert meta["r_frame_rate_fps"] == 25.0
    assert meta["avg_frame_rate_fps"] == 25.0
    assert meta["fps_vfr_delta"] == 0.0
    assert meta["vfr_or_rate_mismatch"] is False

    cad_native = detect_duplicate_frame_cadence(src_25, tc.ffmpeg, max_frames=50)
    assert cad_native["pulldown_suspected"] is False

    # Re-encode 25fps -> 30fps (triggers periodic duplicated frames!)
    reenc_30 = tmp_path / "reenc_30fps.mp4"
    subprocess.run(
        [
            tc.ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(src_25),
            "-vf",
            "fps=30",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            str(reenc_30),
        ],
        check=True,
    )
    cad_30 = detect_duplicate_frame_cadence(reenc_30, tc.ffmpeg, max_frames=60)
    assert cad_30["duplicate_ratio"] > 0.10
    assert cad_30["pulldown_suspected"] is True
    assert cad_30["pulldown_warning"] is not None


# ---------------------------------------------------------------------------
# 2. Interior-ROI cut refinement & optical telemetry (`evidence_pack.py`)
# ---------------------------------------------------------------------------
def test_detect_interior_cuts_catches_5_frame_flash_under_constant_border() -> None:
    # 75% outer border stays constant dark CRT bezel; center 50%x50% flashes sharply for 5 frames (f=15..19).
    h, w = 180, 320
    y0, y1 = h // 4, (3 * h) // 4
    x0, x1 = w // 4, (3 * w) // 4

    frame_a = np.full((h, w), 14, dtype=np.uint8)
    frame_a[y0:y1, x0:x1] = 45

    frame_b = np.full((h, w), 14, dtype=np.uint8)
    # 44-level jump inside center ROI -> roi_mad = 44.0, while full_mad = 44 * 0.25 = 11.0 (<14 full threshold!)
    frame_b[y0:y1, x0:x1] = 89

    seq = [frame_a.copy() for _ in range(15)] + [frame_b.copy() for _ in range(5)] + [frame_a.copy() for _ in range(15)]
    cuts = detect_interior_cuts(seq, native_fps=25.0, min_shot_frames=3)
    cut_frames = [c["frame_idx"] for c in cuts]
    assert cut_frames == [15, 20]
    assert all(c["source"] == "interior_roi" for c in cuts)
    assert all(c["roi_mad"] > 40.0 and c["full_mad"] < 14.0 for c in cuts)

    # Merging with existing cuts avoids duplicates and retains newly found interior flash cuts
    merged = detect_interior_cuts(seq, native_fps=25.0, existing_cuts_f=[15], min_shot_frames=3)
    assert [c["frame_idx"] for c in merged] == [15, 20]
    assert merged[0]["source"] == "provided"
    assert merged[1]["source"] == "interior_roi"


def test_measure_scanline_fft_detects_known_pitch_and_rejects_flat() -> None:
    h, w = 360, 640
    y = np.arange(h, dtype=np.float32)[:, None]
    # Exact 4.0px CRT scanlines + slow vertical lighting ramp
    ramp = np.linspace(100.0, 140.0, h, dtype=np.float32)[:, None]
    crt = np.clip(ramp + 12.0 * np.sin(2.0 * np.pi * y / 4.0), 0, 255)
    crt_img = np.broadcast_to(crt, (h, w)).astype(np.uint8)

    res_crt = measure_scanline_fft(crt_img)
    assert res_crt["scanline_detected"] is True
    assert res_crt["scanline_pitch_px"] is not None
    assert abs(res_crt["scanline_pitch_px"] - 4.0) <= 0.2
    assert 15.0 <= res_crt["scanline_mod_pct"] <= 25.0
    assert res_crt["scanline_peak_snr"] >= 20.0

    # Flat matte image with slight isotropic noise -> no scanlines
    rng = np.random.default_rng(77)
    clean = np.clip(120.0 + rng.normal(0.0, 1.0, (h, w)), 0, 255).astype(np.uint8)
    res_clean = measure_scanline_fft(clean)
    assert res_clean["scanline_detected"] is False
    assert res_clean["scanline_pitch_px"] is None


def test_measure_dof_edge_center_ratio_grain_shimmer_and_post_cut_2f() -> None:
    h, w = 240, 320
    # Shallow DoF: crisp checkerboard in center, flat/blurred outer ring
    shallow = np.full((h, w), 100, dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    checker = (((yy // 3) + (xx // 3)) % 2) * 180 + 30
    shallow[72:168, 96:224] = checker[72:168, 96:224].astype(np.uint8)
    dof_shallow = measure_dof_edge_center_ratio(shallow)
    assert dof_shallow["dof_edge_over_center_ratio"] < 0.15

    # Uniformly sharp frame
    sharp = checker.astype(np.uint8)
    dof_sharp = measure_dof_edge_center_ratio(sharp)
    assert 0.7 <= dof_sharp["dof_edge_over_center_ratio"] <= 1.3

    # Grain vs clean matte
    rng = np.random.default_rng(5)
    clean_matte = np.full((180, 320), 60, dtype=np.uint8)
    grainy = np.clip(60.0 + rng.normal(0.0, 6.0, (180, 320)), 0, 255).astype(np.uint8)
    assert measure_flat_grain_std(clean_matte) < 0.2
    assert measure_flat_grain_std(grainy) > 4.0

    # BC-58 temporal background shimmer
    grainy2 = np.clip(60.0 + rng.normal(0.0, 6.0, (180, 320)), 0, 255).astype(np.uint8)
    assert measure_temporal_bg_shimmer_mad(clean_matte, clean_matte) < 0.05
    assert measure_temporal_bg_shimmer_mad(grainy, grainy2) > 4.0

    # BC-64 post-cut 2f MAD
    f0 = np.full((120, 160), 50, dtype=np.uint8)
    f1 = np.full((120, 160), 70, dtype=np.uint8)
    f2 = np.full((120, 160), 90, dtype=np.uint8)
    assert measure_post_cut_2f_mad([f0, f1, f2]) == 20.0
    assert measure_post_cut_2f_mad([f0]) is None


def test_cyan_ruler_cut_boundary_and_gamma_triplet_renderers(tmp_path: Path) -> None:
    dark_frame = np.full((180, 320, 3), 18, dtype=np.uint8)
    bright_frame = np.full((180, 320, 3), 160, dtype=np.uint8)

    # 1. Entrance ruler strip must render cyan 1/4-grid & horizontal ruler pixels
    ent_path = tmp_path / "shot_01_0_15f_ruler.jpg"
    ent_items = [(off, off, off / 25.0, dark_frame) for off in (0, 2, 4, 6, 8, 10, 12, 15)]
    render_entrance_ruler_strip(ent_items, ent_path, shot_label="shot_01")
    assert ent_path.is_file()
    with Image.open(ent_path) as im:
        arr = np.asarray(im.convert("RGB"))
        cyan_pixels = int(((arr[:, :, 0] < 50) & (arr[:, :, 1] > 180) & (arr[:, :, 2] > 200)).sum())
        assert cyan_pixels > 500

    # 2. Cut boundary strip ±4f renders crimson cut divider
    cut_path = tmp_path / "cut_01_pm4f.jpg"
    cut_items = [
        (off, 20 + off, (20 + off) / 25.0, dark_frame if off < 0 else bright_frame)
        for off in (-4, -2, -1, 0, 1, 2, 4)
    ]
    render_cut_boundary_strip(cut_items, cut_path, cut_label="cut_01", cut_frame=20, pre_luma=18.0, post_luma=160.0)
    assert cut_path.is_file()
    with Image.open(cut_path) as im_c:
        arr_c = np.asarray(im_c.convert("RGB"))
        crimson_pixels = int(((arr_c[:, :, 0] > 200) & (arr_c[:, :, 1] < 95) & (arr_c[:, :, 2] < 120)).sum())
        assert crimson_pixels > 200

    # 3. Steady triplet adds 2.6x gamma-boosted dark crop panel ONLY when mean luma < 50
    trip_dark = tmp_path / "shot_dark_20_50_80.jpg"
    trip_items_dark = [("20%", 2, 0.08, dark_frame), ("50%", 5, 0.20, dark_frame), ("80%", 8, 0.32, dark_frame)]
    _, boosted_dark = render_steady_triplet_strip(trip_items_dark, trip_dark, shot_label="shot_dark", shot_mean_luma=18.0)
    assert boosted_dark is True

    trip_bright = tmp_path / "shot_bright_20_50_80.jpg"
    trip_items_bright = [("20%", 2, 0.08, bright_frame), ("50%", 5, 0.20, bright_frame), ("80%", 8, 0.32, bright_frame)]
    _, boosted_bright = render_steady_triplet_strip(trip_items_bright, trip_bright, shot_label="shot_bright", shot_mean_luma=160.0)
    assert boosted_bright is False

    with Image.open(trip_dark) as im_d, Image.open(trip_bright) as im_b:
        assert im_d.width > im_b.width  # 4 panels vs 3 panels
        arr_d = np.asarray(im_d.convert("RGB"))
        # Rightmost gamma-boosted panel must be significantly brighter than panel 1
        panel_w = im_d.width // 4
        p1_mean = float(arr_d[65:260, 20 : panel_w - 20].mean())
        p4_mean = float(arr_d[65:260, im_d.width - panel_w + 20 : im_d.width - 20].mean())
        assert p4_mean > p1_mean * 2.5


def test_build_evidence_pack_end_to_end_native_25fps_and_flash_cut(tmp_path: Path) -> None:
    tc = discover_toolchain()
    assert tc.ffmpeg and tc.ffprobe

    h, w = 180, 320
    y0, y1 = h // 4, (3 * h) // 4
    x0, x1 = w // 4, (3 * w) // 4

    # Shot 1 (f0..19): constant dark CRT bezel + mid-gray interior
    s1 = np.full((h, w, 3), 16, dtype=np.uint8)
    s1[y0:y1, x0:x1] = (140, 140, 145)
    # Shot 2 (f20..24, 5 frames = 0.20s rapid flash!): constant bezel + bright interior
    s2 = np.full((h, w, 3), 16, dtype=np.uint8)
    s2[y0:y1, x0:x1] = (230, 220, 190)
    # Shot 3 (f25..49): very dark scene (mean luma ~ 22 < 50 -> triggers 2.6x gamma dark crop)
    s3 = np.full((h, w, 3), 22, dtype=np.uint8)
    s3[y0:y1, x0:x1] = (28, 32, 36)

    frames = [s1] * 20 + [s2] * 5 + [s3] * 25
    mp4 = _write_rgb_mp4(frames, tmp_path / "flash_25fps.mp4", fps=25, ffmpeg_bin=tc.ffmpeg)

    out_dir = tmp_path / "evidence_out"
    pack = build_evidence_pack(mp4, out_dir, toolchain=tc)

    assert (out_dir / "evidence_pack.json").is_file()
    assert (out_dir / "evidence_pack.md").is_file()
    assert pack["video_probe"]["r_frame_rate_fps"] == 25.0
    assert pack["window"]["frames_decoded"] == 50
    assert len(pack["cuts"]) == 2
    assert [c["frame_idx"] for c in pack["cuts"]] == [20, 25]
    assert len(pack["shots"]) == 3
    assert pack["shots"][1]["duration_f"] == 5  # 0.20s rapid flash preserved!
    assert pack["shots"][2]["gamma_dark_crop_rendered"] is True

    # Verify rendered strip files exist on disk
    for rel in pack["artifacts"]["entrance_strips"]:
        assert (out_dir / rel).is_file()
    for rel in pack["artifacts"]["cut_strips"]:
        assert (out_dir / rel).is_file()
    for rel in pack["artifacts"]["steady_triplets"]:
        assert (out_dir / rel).is_file()

    # Markdown cleanliness check (〔工具测量〕 present, zero banned hype words)
    md = (out_dir / "evidence_pack.md").read_text(encoding="utf-8")
    assert "〔工具测量〕" in md
    for banned in ("彻底", "100%", "可放行", "可直接首发"):
        assert banned not in md


# ---------------------------------------------------------------------------
# 3. Motion Profile diagnostic (`motion_profile.py`)
# ---------------------------------------------------------------------------
def test_motion_profile_numpy_backend_classifies_all_regimes() -> None:
    rng = np.random.default_rng(101)
    h, w = 180, 320
    # Spatially correlated scene (smooth background gradient + crisp geometric cards)
    yy, xx = np.mgrid[0 : h + 40, 0 : w + 80].astype(np.float32)
    canvas = 65.0 + 35.0 * np.sin(xx / 18.0) * np.cos(yy / 16.0) + 0.15 * xx
    for y in range(12, h + 16, 36):
        for x in range(14, w + 50, 48):
            canvas[y : y + 18, x : x + 22] = 225.0 if ((x // 48) + (y // 36)) % 2 == 0 else 25.0
    base = np.clip(canvas[:h, :w], 0, 255).astype(np.uint8)

    # 1. Static pair
    r_static = analyze_motion_frames([(0.0, base), (0.067, base.copy())], backend="numpy")
    assert r_static["backend"] == "numpy_block_phase"
    assert r_static["rows"][0]["cls"] == "static"

    # 2. Pure global camera pan (4px horizontal shift across whole frame)
    panned = canvas[:h, 4 : w + 4].astype(np.uint8)
    r_cam = analyze_motion_frames([(0.0, base), (0.067, panned)], backend="numpy")
    row_cam = r_cam["rows"][0]
    assert row_cam["cls"] == "camera"
    assert row_cam["span"] is True
    assert row_cam["trans"] >= 2.5

    # 3. Local in-place fade (region brightens by +45 with zero translation -> fade > moving)
    faded = base.copy()
    faded[30:95, 80:170] = np.clip(faded[30:95, 80:170].astype(np.int32) + 45, 0, 255).astype(np.uint8)
    r_fade = analyze_motion_frames([(0.0, base), (0.067, faded)], backend="numpy")
    row_fade = r_fade["rows"][0]
    assert row_fade["cls"] == "local"
    assert row_fade["fade"] > row_fade["moving"]

    # 4. Local moving element (textured card slides 6px right while rest of scene stays static)
    local_p = base.copy()
    local_c = base.copy()
    patch = rng.integers(20, 240, (48, 48), dtype=np.uint8)
    patch[8:40, 8:40] = 245
    local_p[40:88, 100:148] = patch
    local_c[40:88, 106:154] = patch
    r_local = analyze_motion_frames([(0.0, local_p), (0.067, local_c)], backend="numpy")
    row_local = r_local["rows"][0]
    assert row_local["cls"] == "local"
    assert row_local["moving"] > 0.0

    # 5. Hard cut (inverted full frame)
    cut_f = (255 - base).astype(np.uint8)
    r_cut = analyze_motion_frames([(0.0, base), (0.067, cut_f)], backend="numpy")
    assert r_cut["rows"][0]["cls"] == "cut"


def test_analyze_motion_profile_end_to_end_ffmpeg(tmp_path: Path) -> None:
    tc = discover_toolchain()
    assert tc.ffmpeg
    yy, xx = np.mgrid[0:180, 0:320].astype(np.float32)
    base = np.zeros((180, 320, 3), dtype=np.uint8)
    base[:, :, 0] = np.clip(70 + 40 * np.sin(xx / 16.0), 0, 255).astype(np.uint8)
    base[:, :, 1] = np.clip(80 + 40 * np.cos(yy / 14.0), 0, 255).astype(np.uint8)
    base[:, :, 2] = 130
    for y in range(18, 150, 42):
        for x in range(20, 290, 56):
            base[y : y + 20, x : x + 24] = (230, 225, 210)
    frames = [base] * 10 + [np.roll(base, shift=i * 3, axis=1) for i in range(1, 11)]
    mp4 = _write_rgb_mp4(frames, tmp_path / "motion_demo.mp4", fps=15, ffmpeg_bin=tc.ffmpeg)

    out_json = tmp_path / "motion_out.json"
    res = analyze_motion_profile(mp4, sample_fps=15.0, out_path=out_json, ffmpeg_bin=tc.ffmpeg)
    assert out_json.is_file()
    assert res["frames_analyzed"] >= 15
    assert res["summary"]["static_count"] >= 4
    assert res["summary"]["camera_count"] >= 4


# ---------------------------------------------------------------------------
# 4. Steady interior thumbnail preference & `sample_triplets_sec`
# ---------------------------------------------------------------------------
def test_visuals_and_blueprint_prefer_steady_frame_over_dissolve_first_frame(tmp_path: Path) -> None:
    # Helper checks
    assert compute_sample_triplets_sec(10.0, 20.0) == [12.0, 15.0, 18.0]

    rea_dir = tmp_path / "rea"
    (rea_dir / "frames").mkdir(parents=True)
    for name in ("s1_first.jpg", "s1_mid.jpg", "s1_steady.jpg"):
        Image.new("RGB", (160, 90), "#1e293b").save(rea_dir / "frames" / name)

    # Prefer steady_frame > mid_frame > first_frame
    assert (
        select_shot_thumbnail(
            {"assets": {"first_frame": "frames/s1_first.jpg", "mid_frame": "frames/s1_mid.jpg", "steady_frame": "frames/s1_steady.jpg"}},
            rea_dir,
        )
        == "frames/s1_steady.jpg"
    )
    assert (
        select_shot_thumbnail(
            {"assets": {"first_frame": "frames/s1_first.jpg", "mid_frame": "frames/s1_mid.jpg"}},
            rea_dir,
        )
        == "frames/s1_mid.jpg"
    )
    assert (
        select_shot_thumbnail(
            {"assets": {"first_frame": "frames/s1_first.jpg"}},
            rea_dir,
        )
        == "frames/s1_first.jpg"
    )

    # Verify agent_blueprint review_contract prefers steady_frame / mid_frame & exposes sample_triplets_sec
    src_dir = tmp_path / "src_run"
    (src_dir / "rea" / "frames").mkdir(parents=True)
    Image.new("RGB", (160, 90), "#111827").save(src_dir / "rea" / "frames" / "s1_first.jpg")
    Image.new("RGB", (160, 90), "#2563eb").save(src_dir / "rea" / "frames" / "s1_mid.jpg")

    env = build_run_envelope(
        run_id="dissolve_guard_test",
        mode="video",
        sha256="1234567890abcdef1234",
        duration_s=10.0,
        fps=25.0,
        width=1920,
        height=1080,
        title="Dissolve Guard Test",
    )
    mid = env["media_id"]
    s1 = scoped_id(mid, "shot", 1)
    assets_manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "summary": {},
        "template_clusters": [],
        "assets": [],
        "audio_provenance": {"voice_present": False, "source_status": "unknown", "rights_status": "unknown"},
        "sfx_motifs": [],
    }
    perf: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "shot_performances": [
            {
                "shot_id": s1,
                "index": 1,
                "interval": make_interval(0.0, 10.0),
                "production_label": "motion_graphics",
                "confidence": 0.55,  # low confidence -> enters uncertain_shot_tasks
                "transition_in": {"type": "dissolve", "start_s": 0.0, "end_s": 0.4, "duration_s": 0.4},
                "camera_motion": {"move": "static"},
                "visual_craft": {},
                "motion_events": [],
            }
        ],
        "summary": {},
        "av_associations": {},
        "rhythm_tracks_v2": {"duration": 10.0, "cuts": []},
        "ducking_analysis": {"measured": False},
    }
    struct: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "opening_hook": {},
        "highlight_peaks": [],
        "rehook_candidates": [],
        "ending_forensics": {},
        "boundary_candidates": [],
        "timeline_context": [],
        "human_feel_measured": {"has_speech": False},
        "stage2_constraints": {},
        "agent_judgment": {"review_applied": False},
    }
    rea_bd = {
        "shots": [
            {
                "index": 1,
                "start": 0.0,
                "end": 10.0,
                "assets": {
                    "first_frame": "rea/frames/s1_first.jpg",
                    "mid_frame": "rea/frames/s1_mid.jpg",
                },
            }
        ]
    }

    out_dir = tmp_path / "bp_out"
    write_agent_blueprint(
        out_dir,
        run_envelope=env,
        assets_manifest=assets_manifest,
        performance_timeline=perf,
        structure_blueprint=struct,
        rea_breakdown=rea_bd,
        source_run_dir=src_dir,
    )
    rc = json.loads((out_dir / "agent" / "review_contract.json").read_text(encoding="utf-8"))
    task = rc["uncertain_shot_tasks"][0]
    assert task["frame_ref"] is not None and task["frame_ref"].endswith("s1_mid.jpg")
    assert task["sample_triplets_sec"] == [2.0, 5.0, 8.0]

    shot_card = json.loads((out_dir / "agent" / "shots" / "shot_001.json").read_text(encoding="utf-8"))
    assert shot_card["sample_triplets_sec"] == [2.0, 5.0, 8.0]
    assert shot_card["media_refs"]["preferred_frame"].endswith("s1_mid.jpg")
