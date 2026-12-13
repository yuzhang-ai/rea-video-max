"""Unit tests for v2.0 assets_engine and text_motion_tracker modules."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from video_rea_studio.assets_engine import (
    build_assets_manifest,
    cluster_visual_templates,
    compute_image_phash,
    hamming_distance,
)
from video_rea_studio.text_motion_tracker import (
    classify_burst_animation,
    extract_color_and_contrast,
    merge_burst_windows,
    normalize_bbox,
    select_priority_events,
    track_text_animations,
)
from video_rea_studio.v2_schema import SCHEMA_VERSION, build_run_envelope


def _save_pattern_image(path: Path, *, mode: str = "stripes_h", color: tuple[int, int, int] = (230, 80, 40), jitter: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = 64, 96
    arr = np.full((h, w, 3), 24, dtype=np.uint8)
    if mode == "stripes_h":
        for r in range(8, h - 8, 8):
            arr[r : r + 4, 8 : w - 8] = color
        if jitter:
            arr[8, 8] = np.clip(np.asarray(color, dtype=np.int32) + jitter, 0, 255).astype(np.uint8)
    elif mode == "diagonal":
        for y in range(h):
            for x in range(w):
                if (x + y) % 16 < 6:
                    arr[y, x] = color
    elif mode == "solid":
        arr[:, :] = color
    elif mode == "checker":
        for y in range(h):
            for x in range(w):
                if ((x // 12) + (y // 12)) % 2 == 0:
                    arr[y, x] = color
    Image.fromarray(arr, mode="RGB").save(path, quality=95)


def _save_rgba_layer(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((64, 96, 4), dtype=np.uint8)
    arr[12:52, 20:76] = (60, 210, 180, 220)
    Image.fromarray(arr, mode="RGBA").save(path)


def test_template_clustering_bg_signature_cosine_and_masked_sentinels(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_tpl"
    _save_pattern_image(run_dir / "rea" / "shots" / "shot_001_first.jpg", mode="stripes_h")
    _save_pattern_image(run_dir / "rea" / "shots" / "shot_003_first.jpg", mode="diagonal")

    # 54-dim RGB bg_signature with -1.0 masked cells (mirroring rea-video convention)
    sig_a1 = [180.0, 170.0, 110.0] * 12 + [-1.0, -1.0, -1.0] * 6
    sig_a2 = [184.0, 168.0, 112.0] * 12 + [-1.0, -1.0, -1.0] * 6
    sig_a3 = [176.0, 172.0, 108.0] * 12 + [180.0, 170.0, 110.0] * 6
    sig_b1 = [20.0, 30.0, 220.0] * 12 + [-1.0, -1.0, -1.0] * 6

    shots = [
        {
            "index": 1,
            "start": 0.0,
            "end": 2.0,
            "duration": 2.0,
            "base": {"label": "code_render"},
            "aspects": {"editing": {"bg_signature": sig_a1}},
            "assets": {"first_frame": "shots/shot_001_first.jpg"},
            "replication": {"rule": "R01", "route": ["code.remotion"]},
        },
        {
            "index": 2,
            "start": 2.0,
            "end": 5.0,
            "duration": 3.0,
            "base": {"label": "code_render"},
            "aspects": {"editing": {"measured": {"bg_signature": sig_a2}}},
        },
        {
            "index": 3,
            "start": 5.0,
            "end": 7.5,
            "duration": 2.5,
            "base": {"label": "live_action"},
            "aspects": {"editing": {"bg_signature": sig_b1}},
            "assets": {"first_frame": "shots/shot_003_first.jpg"},
        },
        {
            "index": 4,
            "start": 7.5,
            "end": 9.0,
            "duration": 1.5,
            "base": {"label": "code_render"},
            "aspects": {"editing": {"measured": {"bg_signature": sig_a3}}},
        },
    ]

    clusters = cluster_visual_templates(shots, media_id="m_1234567890ab", run_dir=run_dir)
    assert len(clusters) == 2

    t1, t2 = clusters[0], clusters[1]
    assert t1["display_alias"] == "T1"
    assert t1["asset_id"] == "m_1234567890ab:tpl_001"
    assert t1["kind"] == "visual_template"
    assert t1["representation"] == "template_cluster"
    assert t1["occurrence_count"] == 3
    assert t1["member_shot_ids"] == [
        "m_1234567890ab:shot_001",
        "m_1234567890ab:shot_002",
        "m_1234567890ab:shot_004",
    ]
    assert t1["total_duration_s"] == 6.5
    assert t1["exemplar_shot_index"] == 1  # only member with existing image on disk
    assert t1["exemplar_image"] == "rea/shots/shot_001_first.jpg"
    assert t1["production_label"] == "code_render"
    assert t1["rights_status"] == "unknown"
    assert t1["recreation_refs"]["route"] == ["code.remotion"]

    assert t2["display_alias"] == "T2"
    assert t2["occurrence_count"] == 1
    assert t2["member_shot_ids"] == ["m_1234567890ab:shot_003"]


def test_template_clustering_fallback_without_bg_signature(tmp_path: Path) -> None:
    shots = [
        {"index": 1, "start": 0.0, "end": 2.0, "base": {"label": "screen_capture"}, "ground": "#112233"},
        {"index": 2, "start": 2.0, "end": 4.0, "base": {"label": "screen_capture"}, "ground": "#112233"},
        {"index": 3, "start": 4.0, "end": 6.0, "base": {"label": "live_action"}, "ground": "#aabbcc"},
    ]
    clusters = cluster_visual_templates(shots, media_id="m_abcdef123456", run_dir=tmp_path)
    assert len(clusters) == 2
    assert clusters[0]["occurrence_count"] == 2
    assert clusters[0]["clustering_method"] == "fallback_label_ground"
    assert clusters[0]["dominant_palette"] == ["#112233"]
    assert clusters[1]["production_label"] == "live_action"


def test_full_asset_bom_phash_dedup_and_honest_audio_provenance(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_full"
    # Create synthetic images on disk
    _save_pattern_image(run_dir / "rea" / "shots" / "shot_001_first.jpg", mode="stripes_h")
    _save_pattern_image(run_dir / "rea" / "packaging" / "sticker_01.jpg", mode="checker", color=(250, 200, 40))
    _save_pattern_image(run_dir / "rea" / "shots" / "el_a1.jpg", mode="stripes_h", color=(90, 200, 250), jitter=0)
    _save_pattern_image(run_dir / "rea" / "shots" / "el_a2.jpg", mode="stripes_h", color=(90, 200, 250), jitter=2)
    _save_pattern_image(run_dir / "rea" / "shots" / "el_b1.jpg", mode="diagonal", color=(240, 60, 160))
    # Two distinct solid-color crops must NOT collide in pHash dedup
    _save_pattern_image(run_dir / "rea" / "shots" / "st_red.jpg", mode="solid", color=(220, 20, 20))
    _save_pattern_image(run_dir / "rea" / "shots" / "st_blue.jpg", mode="solid", color=(20, 20, 220))
    _save_rgba_layer(run_dir / "rea" / "frames" / "scene_01_layer.png")

    # Audio files
    (run_dir / "audio_bgm.wav").write_bytes(b"RIFF")
    (run_dir / "rea" / "stems").mkdir(parents=True, exist_ok=True)
    (run_dir / "rea" / "stems" / "vocals.wav").write_bytes(b"RIFF")
    (run_dir / "rea" / "sfx").mkdir(parents=True, exist_ok=True)
    (run_dir / "rea" / "sfx" / "sfx_01.wav").write_bytes(b"RIFF")

    # Verify pHash behavior directly first
    h1 = compute_image_phash(run_dir / "rea" / "shots" / "el_a1.jpg")
    h2 = compute_image_phash(run_dir / "rea" / "shots" / "el_a2.jpg")
    h3 = compute_image_phash(run_dir / "rea" / "shots" / "el_b1.jpg")
    assert h1 is not None and h2 is not None and h3 is not None
    assert hamming_distance(h1[0], h2[0]) <= 6
    assert hamming_distance(h1[0], h3[0]) > 6

    # Write scenes.json
    scenes_payload = {
        "video": "clean_input.mp4",
        "scenes": [
            {
                "id": "scene_01",
                "shot": 1,
                "start": 0.0,
                "end": 3.0,
                "frames": {"layer": "frames/scene_01_layer.png"},
                "measure": {
                    "ground": "#101012",
                    "glow": {"colour": "#444455", "centre": [0.5, 0.5], "radius": 0.2},
                    "colours": [{"hex": "#3cd2b4", "share": 0.6}],
                    "pieces": 12,
                    "cover": 0.22,
                },
                "motion": {"zoom": 0.01, "pan": [0.0, 0.0]},
            }
        ],
    }
    (run_dir / "rea" / "frames" / "scenes.json").write_text(
        json.dumps(scenes_payload, ensure_ascii=False), encoding="utf-8"
    )

    breakdown: dict[str, Any] = {
        "video_context": {"transcoded": True, "platform": ["Douyin/TikTok"], "fps": 30.0},
        "provenance": {"container": "mp4", "encoder": "Lavf58.76.100", "aigc": None},
        "shots": [
            {
                "index": 1,
                "start": 0.0,
                "end": 4.0,
                "base": {"label": "code_render"},
                "assets": {"first_frame": "shots/shot_001_first.jpg"},
                "embedded_assets": [
                    {
                        "kind": "video_clip",
                        "kind_zh": "嵌入视频片段",
                        "bbox": [0.2, 0.2, 0.4, 0.4],
                        "area": 0.16,
                        "moving": True,
                        "evidence": "photo texture detected",
                        "real_material": None,
                    }
                ],
                "motion": {
                    "events": [
                        {
                            "t0": 0.5,
                            "t1": 1.0,
                            "box": [0.1, 0.1, 0.2, 0.2],
                            "colour": "#5ac8fa",
                            "kind": "appear",
                            "easing": "ease_out",
                            "slide": "up",
                            "sweep": None,
                            "scale": None,
                            "crop": "shots/el_a1.jpg",
                        },
                        {
                            "t0": 2.0,
                            "t1": 2.5,
                            "box": [0.1, 0.1, 0.2, 0.2],
                            "colour": "#5ac8fa",
                            "kind": "appear",
                            "easing": "ease_out",
                            "slide": "up",
                            "sweep": None,
                            "scale": None,
                            "crop": "shots/el_a2.jpg",
                        },
                        {
                            "t0": 3.0,
                            "t1": 3.5,
                            "box": [0.6, 0.2, 0.2, 0.2],
                            "colour": "#f03ca0",
                            "kind": "change",
                            "easing": "instant",
                            "slide": None,
                            "sweep": None,
                            "scale": None,
                            "crop": "shots/el_b1.jpg",
                        },
                    ],
                    "static": [
                        {"box": [0.0, 0.0, 0.1, 0.1], "shape": "block", "colour": "#dc1414", "crop": "shots/st_red.jpg"},
                        {"box": [0.8, 0.0, 0.1, 0.1], "shape": "block", "colour": "#1414dc", "crop": "shots/st_blue.jpg"},
                    ],
                },
            }
        ],
        "packaging": {
            "stickers": [
                {
                    "id": "sticker_01",
                    "kind": "animated_sticker",
                    "kind_zh": "动态贴纸/GIF",
                    "t0": 1.0,
                    "t1": 2.2,
                    "bbox": [0.75, 0.2, 0.15, 0.2],
                    "animated": True,
                    "looping": False,
                    "crosses_cut": False,
                    "persistent": False,
                    "in_picture": False,
                    "in_picture_why": None,
                    "image": "packaging/sticker_01.jpg",
                }
            ],
            "sfx_anchored": [
                {"t": 1.02, "type": "pop", "anchor": "动态贴纸/GIF出现"},
            ],
        },
        "global_layers": {"boxes": [{"id": "watermark_01", "bbox": [0.82, 0.02, 0.15, 0.05]}]},
        "audio_plan": {
            "sfx_groups": [
                {"id": "F1", "type": "pop", "count": 2, "times": [1.0, 3.5], "clip": "sfx/sfx_01.wav"}
            ]
        },
        "stems": {"vocals": "vocals.wav", "music": "music.wav", "level_db": {"vocals": -16.2, "music": -32.4}},
        "sound_sources": {
            "music": {
                "source": "unknown",
                "leaning": "existing_library",
                "probs": {"existing_library": 0.6, "ai_generated": 0.4},
                "evidence": ["weak prior"],
                "how_to_confirm": ["use audio fingerprinting"],
            },
            "voice": {
                "source": "unknown",
                "leaning": "human_recording",
                "probs": {"human_recording": 0.55, "tts": 0.45},
                "evidence": [],
                "how_to_confirm": ["listen for breath dynamics"],
            },
            "sfx": {"source": "library_editor", "leaning": "library_editor", "probs": {"library_editor": 0.8}},
        },
    }

    text_events = [
        {"t0": 0.2, "t1": 2.0, "text": "核心标题", "role": "标题", "band": "top", "fill": "#ffffff", "style_zh": "白字 28px"},
        {"t0": 2.1, "t1": 3.8, "text": "字幕说明", "role": "字幕", "band": "bottom", "fill": "#facc15"},
    ]
    envelope = build_run_envelope(run_id="run_full", mode="video", sha256="a99d119b90b7cc", duration_s=4.0)
    out_dir = run_dir / "out"

    manifest = build_assets_manifest(
        run_dir,
        breakdown,
        run_envelope=envelope,
        text_events=text_events,
        output_dir=out_dir,
    )

    assert manifest["schema_version"] == SCHEMA_VERSION
    assert manifest["summary"]["transcoded"] is True
    assert manifest["summary"]["transcode_warning"] is not None
    assert manifest["summary"]["phash_dedup_saved"] == 1

    assets = manifest["assets"]
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for a in assets:
        by_kind.setdefault(a["kind"], []).append(a)

    # Motion elements deduplicated from 3 -> 2 (el_a1+el_a2 merged, el_b1 separate)
    assert len(by_kind["motion_element"]) == 2
    counts = sorted(a["occurrence_count"] for a in by_kind["motion_element"])
    assert counts == [1, 2]

    # Solid-color red vs blue static graphics kept separate
    assert len(by_kind["static_graphic"]) == 2

    # Embedded asset, sticker + global box, RGBA layer, SFX motif, audio tracks, text styles all present
    assert len(by_kind["embedded_asset"]) == 1
    assert len(by_kind["sticker_overlay"]) == 2
    assert len(by_kind["rgba_layer_scene"]) == 1
    assert by_kind["rgba_layer_scene"][0]["representation"] == "estimated_alpha_cutout"

    assert len(manifest["sfx_motifs"]) == 1
    sfx = manifest["sfx_motifs"][0]
    assert sfx["representation"] == "audio_stem_or_slice"
    assert sfx["trigger_labels"] == ["动态贴纸/GIF出现"]
    assert sfx["clip"] == "rea/sfx/sfx_01.wav"

    # Strict honesty check on unknown audio provenance & rights
    music_prov = manifest["audio_provenance"]["music"]
    assert music_prov["source"] == "unknown"
    assert music_prov["source_status"] == "inferred_signal"
    assert music_prov["rights_status"] == "unknown"
    assert music_prov["how_to_confirm"] == ["use audio fingerprinting"]
    for aud in by_kind["audio_track"]:
        assert aud["rights_status"] == "unknown"
        assert aud["source_status"] != "verified_metadata"

    # Contact sheet generated and valid JPEG
    assert manifest["unique_assets_sheet"] == "out/unique_assets_sheet.jpg"
    sheet_path = out_dir / "unique_assets_sheet.jpg"
    assert sheet_path.is_file()
    with Image.open(sheet_path) as im:
        assert im.width >= 680 and im.height >= 200


def test_unique_assets_sheet_none_when_no_images_and_empty_breakdown(tmp_path: Path) -> None:
    env = build_run_envelope(run_id="empty_run", mode="video", sha256="deadbeef001122", duration_s=0.0)
    manifest = build_assets_manifest(tmp_path, {}, run_envelope=env, output_dir=tmp_path / "out")
    assert manifest["schema_version"] == SCHEMA_VERSION
    assert manifest["summary"]["template_count"] == 0
    assert manifest["summary"]["total_assets"] == 0
    assert manifest["unique_assets_sheet"] is None


def test_assets_engine_preserves_untracked_ocr_events_and_merges_tracks(tmp_path: Path) -> None:
    env = build_run_envelope(run_id="run_partial_tracks", mode="video", sha256="a1b2c3d4e5f600", duration_s=10.0)
    text_events = [
        {
            "t0": 1.0,
            "t1": 3.0,
            "text": "主标题文本",
            "role": "title",
            "band": "top",
            "bbox": [0.2, 0.1, 0.6, 0.12],
        },
        {
            "t0": 3.5,
            "t1": 5.2,
            "text": "底部未追踪字幕",
            "role": "subtitle",
            "band": "bottom",
            "bbox": [0.1, 0.82, 0.8, 0.08],
            "fill": "#facc15",
        },
    ]
    text_tracks = [
        {
            "id": f"{env['media_id']}:txt_001",
            "text": "主标题文本",
            "role": "title",
            "interval": {"start_s": 1.0, "end_s": 3.0, "duration_s": 2.0},
            "bbox": [0.2, 0.1, 0.6, 0.12],
            "anim_in": "pop_scale",
            "anim_out": "fade",
            "fg_hex": "#ffffff",
            "bg_hex": "#111827",
            "tracked": True,
            "decoded": True,
            "classified": True,
            "method": "ffmpeg_burst_12fps_numpy",
        }
    ]
    manifest = build_assets_manifest(
        tmp_path,
        {},
        run_envelope=env,
        text_events=text_events,
        text_tracks=text_tracks,
        output_dir=None,
    )

    text_assets = [a for a in manifest["assets"] if a["kind"] == "text_style_asset"]
    roles_in_assets = {a["layer_role"] for a in text_assets}
    assert len(text_assets) == 2
    assert roles_in_assets == {"title", "subtitle"}

    title_asset = next(a for a in text_assets if a["layer_role"] == "title")
    subtitle_asset = next(a for a in text_assets if a["layer_role"] == "subtitle")
    assert title_asset["anim_in_counts"] == {"pop_scale": 1}
    assert title_asset["anim_out_counts"] == {"fade": 1}
    assert "#ffffff" in title_asset["sample_colors"]
    assert "#111827" in title_asset["sample_colors"]
    assert subtitle_asset["occurrence_count"] == 1
    assert "#facc15" in subtitle_asset["sample_colors"]

    tm = manifest["text_motion_summary"]
    assert tm["total_text_events"] == 2
    assert tm["role_counts"] == {"title": 1, "subtitle": 1}
    assert tm["tracked_count"] == 1
    assert tm["classified_count"] == 1
    assert tm["coverage"] == 0.5
    assert tm["classified_coverage"] == 0.5
    assert tm["method"] == "ffmpeg_burst_12fps_numpy"


# ---------------------------------------------------------------------------
# text_motion_tracker.py tests
# ---------------------------------------------------------------------------


def test_normalize_bbox_variants() -> None:
    assert normalize_bbox([0.1, 0.2, 0.5, 0.2]) == (0.1, 0.2, 0.5, 0.2)
    # Normalized xyxy where x1 + x2 > 1.02 automatically converts
    assert normalize_bbox([0.6, 0.7, 0.9, 0.9]) == (0.6, 0.7, 0.3, 0.2)
    assert normalize_bbox({"x1": 0.1, "y1": 0.2, "x2": 0.5, "y2": 0.4}) == (0.1, 0.2, 0.4, 0.2)
    # Pixel xywh & pixel xyxy
    assert normalize_bbox([64, 72, 160, 36], frame_w=640, frame_h=360) == (0.1, 0.2, 0.25, 0.1)
    assert normalize_bbox([400, 200, 600, 300], frame_w=640, frame_h=360) == (0.625, 0.5556, 0.3125, 0.2778)
    # Explicit bbox_format respected BEFORE heuristic inference
    assert normalize_bbox([0.1, 0.2, 0.3, 0.4], bbox_format="xyxy") == (0.1, 0.2, 0.2, 0.2)
    assert normalize_bbox([0.6, 0.7, 0.5, 0.4], bbox_format="xywh") == (0.6, 0.7, 0.4, 0.3)
    assert normalize_bbox([0.5, 0.5, 0.4, 0.2], bbox_format="cxcywh") == (0.3, 0.4, 0.4, 0.2)
    assert normalize_bbox([64, 72, 160, 36], frame_w=640, frame_h=360, bbox_format="px_xywh") == (
        0.1,
        0.2,
        0.25,
        0.1,
    )
    assert normalize_bbox([64, 72, 192, 144], frame_w=640, frame_h=360, bbox_format="px_xyxy") == (
        0.1,
        0.2,
        0.2,
        0.2,
    )
    # Invalid / degenerate
    assert normalize_bbox([100, 100, 50, 20], frame_w=0, frame_h=0) is None
    assert normalize_bbox([64, 72, 160, 36], frame_w=0, frame_h=0, bbox_format="px_xywh") is None
    assert normalize_bbox([0.1, 0.1, 0.001, 0.001]) is None
    assert normalize_bbox(None) is None


def test_select_priority_events_budget_tiers() -> None:
    events: list[dict[str, Any]] = []
    # 5 title events mid-video
    for i in range(5):
        events.append({"t0": 60.0 + i * 10, "t1": 62.0 + i * 10, "text": f"标题{i}", "role": "标题"})
    # 4 opening/ending events
    events.append({"t0": 1.0, "t1": 3.0, "text": "开场字幕", "role": "字幕"})
    events.append({"t0": 292.0, "t1": 296.0, "text": "结尾CTA", "role": "字幕"})
    # 2 very long mid-video labels
    events.append({"t0": 120.0, "t1": 145.0, "text": "超长标注A", "role": "label"})
    events.append({"t0": 160.0, "t1": 182.0, "text": "超长标注B", "role": "label"})
    # 40 short subtitles
    for i in range(40):
        events.append({"t0": 20.0 + i * 5.0, "t1": 21.0 + i * 5.0, "text": f"短字幕{i}", "role": "字幕"})

    selected = select_priority_events(events, duration_s=300.0, max_tracks=15)
    assert len(selected) == 15
    texts = {e["text"] for e in selected}
    for i in range(5):
        assert f"标题{i}" in texts
    assert "开场字幕" in texts
    assert "结尾CTA" in texts
    assert "超长标注A" in texts
    assert "超长标注B" in texts


def test_merge_burst_windows() -> None:
    raw = [(0.0, 1.0), (0.8, 1.8), (2.0, 2.8), (10.0, 11.0), (10.5, 11.5)]
    merged = merge_burst_windows(raw, merge_gap_s=0.35, max_span_s=6.0)
    assert merged == [(0.0, 2.8), (10.0, 11.5)]

    # Verify max_span_s splitting
    chain = [(float(i), float(i) + 1.2) for i in range(10)]
    split = merge_burst_windows(chain, merge_gap_s=0.35, max_span_s=4.0)
    assert all((b - a) <= 4.0 + 1e-6 for a, b in split)
    assert len(split) >= 3


def _make_synthetic_burst(anim: str, *, n_frames: int = 12, h: int = 180, w: int = 320) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    """Render deterministic synthetic RGB burst frames for each animation type."""
    bg = np.full((n_frames, h, w, 3), (18, 22, 32), dtype=np.uint8)
    ts = np.arange(n_frames, dtype=np.float64) / 12.0
    # Final text box: centered horizontal bar [x=0.25..0.75, y=0.40..0.55] -> x0=80, x1=240, y0=72, y1=99
    bx0, bx1, by0, by1 = 80, 240, 72, 99
    bbox_norm = (bx0 / w, by0 / h, (bx1 - bx0) / w, (by1 - by0) / h)
    fg_col = np.array([245, 245, 250], dtype=np.float32)
    bg_col = np.array([18, 22, 32], dtype=np.float32)

    def _draw_text_glyphs(canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int, alpha: float = 1.0) -> None:
        cx0, cx1 = max(0, x0), min(w, x1)
        cy0, cy1 = max(0, y0), min(h, y1)
        if cx1 <= cx0 or cy1 <= cy0:
            return
        # Draw crisp multi-bar pseudo-text pattern inside rectangle
        patch = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
        blended = (1.0 - alpha) * bg_col + alpha * fg_col
        ph, pw = cy1 - cy0, cx1 - cx0
        mask = np.zeros((ph, pw), dtype=bool)
        mask[max(0, ph // 5) : max(1, ph - ph // 5), :] = True
        for col_start in range(0, pw, max(6, pw // 10)):
            mask[:, col_start : min(pw, col_start + 2)] = False
        patch[mask] = blended
        canvas[cy0:cy1, cx0:cx1] = np.clip(patch, 0, 255).astype(np.uint8)

    if anim == "instant":
        for t in range(6, n_frames):
            _draw_text_glyphs(bg[t], bx0, by0, bx1, by1, alpha=1.0)
    elif anim == "fade":
        alphas = [0.0, 0.0, 0.15, 0.32, 0.50, 0.68, 0.85, 1.0, 1.0, 1.0, 1.0, 1.0]
        for t, a in enumerate(alphas[:n_frames]):
            if a > 0:
                _draw_text_glyphs(bg[t], bx0, by0, bx1, by1, alpha=a)
    elif anim == "pop_scale":
        scales = [0.0, 0.0, 0.30, 0.50, 0.70, 0.88, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        cx, cy = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
        bw, bh = bx1 - bx0, by1 - by0
        for t, s in enumerate(scales[:n_frames]):
            if s > 0:
                x0 = round(cx - bw * s / 2.0)
                x1 = round(cx + bw * s / 2.0)
                y0 = round(cy - bh * s / 2.0)
                y1 = round(cy + bh * s / 2.0)
                _draw_text_glyphs(bg[t], x0, y0, x1, y1, alpha=1.0)
    elif anim == "slide_up":
        offsets = [None, None, 22, 16, 11, 6, 2, 0, 0, 0, 0, 0]
        for t, dy in enumerate(offsets[:n_frames]):
            if dy is not None:
                _draw_text_glyphs(bg[t], bx0, by0 + dy, bx1, by1 + dy, alpha=1.0)
    elif anim == "slide_right":
        offsets = [None, None, -54, -40, -26, -13, -4, 0, 0, 0, 0, 0]
        for t, dx in enumerate(offsets[:n_frames]):
            if dx is not None:
                _draw_text_glyphs(bg[t], bx0 + dx, by0, bx1 + dx, by1, alpha=1.0)
    elif anim == "wipe_reveal":
        fracs = [0.0, 0.0, 0.22, 0.42, 0.62, 0.82, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        bw = bx1 - bx0
        for t, fr in enumerate(fracs[:n_frames]):
            if fr > 0:
                _draw_text_glyphs(bg[t], bx0, by0, bx0 + round(bw * fr), by1, alpha=1.0)
    return bg, ts, bbox_norm


@pytest.mark.parametrize("expected_anim", ["instant", "fade", "pop_scale", "slide_up", "slide_right", "wipe_reveal"])
def test_classify_burst_animation_synthetic(expected_anim: str) -> None:
    frames, ts, bbox = _make_synthetic_burst(expected_anim)
    res = classify_burst_animation(frames, ts, bbox_norm=bbox, phase="in", target_t=0.5)
    assert res["anim"] == expected_anim
    assert res["confidence"] >= 0.55
    assert res["bounds"][1] >= res["bounds"][0]

    fg_hex, bg_hex, cr = extract_color_and_contrast(
        frames,
        bbox,
        present_frame_idx=int(res["present_frame_idx"]),
        bg_frame_idx=int(res["bg_frame_idx"]),
    )
    assert fg_hex.startswith("#") and bg_hex.startswith("#")
    assert cr >= 12.0


def test_classify_burst_animation_exit_slide_direction_symmetry() -> None:
    # Reverse a slide_up enter sequence -> text moves DOWN out of box during exit!
    frames_in, ts, bbox = _make_synthetic_burst("slide_up")
    frames_out = frames_in[::-1].copy()
    res = classify_burst_animation(frames_out, ts, bbox_norm=bbox, phase="out", target_t=0.5)
    assert res["anim"] == "slide_down"
    assert res["confidence"] >= 0.60


def test_track_text_animations_missing_video_graceful(tmp_path: Path) -> None:
    events = [
        {"t0": 1.0, "t1": 3.0, "text": "测试标题", "role": "标题", "bbox": [0.2, 0.2, 0.5, 0.1]},
        {"t0": 4.0, "t1": 6.0, "text": "测试字幕", "role": "字幕", "bbox": [0.2, 0.8, 0.6, 0.08]},
    ]
    res = track_text_animations(
        tmp_path / "does_not_exist.mp4",
        events,
        media_id="m_112233445566",
        duration_s=10.0,
    )
    assert res["schema_version"] == SCHEMA_VERSION
    assert res["status"] == "skipped_no_video"
    assert res["method"] == "ffmpeg_burst_12fps_numpy"
    assert res["eligible_count"] == 2
    assert res["tracked_count"] == 0
    assert res["coverage"] == 0.0
    assert len(res["tracks"]) == 2
    for tr in res["tracks"]:
        assert tr["tracked"] is False
        assert tr["anim_in"] == "unknown"
        assert tr["anim_out"] == "unknown"
        assert tr["status"] == "skipped_no_video"
    assert len(res["warnings"]) >= 1


def test_track_text_animations_real_tiny_ffmpeg_video(tmp_path: Path) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        pytest.skip("ffmpeg not installed in test environment")

    # Synthesize a 3.0s 12fps 320x180 MP4 with 2 animated overlays:
    # 1) t=0.6..1.5s: instant in & instant out
    # 2) t=1.8..2.6s: fade in & fade out
    fps = 12
    n_frames = 36
    h, w = 180, 320
    vid_frames = np.full((n_frames, h, w, 3), (16, 20, 30), dtype=np.uint8)

    # Box 1: top [x=80..240, y=30..56] -> instant frames 7..18 (t=0.583..1.50)
    for t in range(7, 18):
        vid_frames[t, 34:52, 86:234] = (245, 245, 245)

    # Box 2: bottom [x=80..240, y=120..146] -> fade in frames 19..24, hold 25..28, fade out 29..33
    fade_curve = {19: 0.2, 20: 0.4, 21: 0.6, 22: 0.8, 23: 1.0, 24: 1.0, 25: 1.0, 26: 1.0, 27: 1.0, 28: 1.0, 29: 0.75, 30: 0.5, 31: 0.25}
    for t, alpha in fade_curve.items():
        col = np.clip((1.0 - alpha) * np.array([16, 20, 30]) + alpha * np.array([250, 220, 60]), 0, 255).astype(np.uint8)
        vid_frames[t, 124:142, 86:234] = col

    mp4_path = tmp_path / "synthetic_text.mp4"
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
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
            "pipe:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            str(mp4_path),
        ],
        input=vid_frames.tobytes(),
        capture_output=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0 or not mp4_path.is_file():
        pytest.skip(f"ffmpeg libx264 encoding unavailable: {proc.stderr.decode('utf-8', 'replace')}")

    text_events = [
        {"t0": 0.58, "t1": 1.50, "text": "瞬出标题", "role": "标题", "bbox": [80 / w, 30 / h, 160 / w, 26 / h]},
        {"t0": 1.85, "t1": 2.55, "text": "淡入花字", "role": "花字", "bbox": [80 / w, 120 / h, 160 / w, 26 / h]},
    ]
    res = track_text_animations(
        mp4_path,
        text_events,
        media_id="m_fedcba654321",
        duration_s=3.0,
        ffmpeg=ffmpeg_bin,
        burst_fps=12.0,
        window_s=0.45,
    )

    assert res["status"] == "ok"
    assert res["eligible_count"] == 2
    assert res["tracked_count"] == 2
    assert res["coverage"] == 1.0
    assert len(res["tracks"]) == 2

    tr0, tr1 = res["tracks"]
    assert tr0["tracked"] is True
    assert tr0["anim_in"] == "instant"
    assert tr0["contrast_ratio"] is not None and tr0["contrast_ratio"] >= 10.0

    assert tr1["tracked"] is True
    assert tr1["anim_in"] == "fade"
    assert tr1["contrast_ratio"] is not None and tr1["contrast_ratio"] >= 8.0


def test_classify_burst_rejects_uniform_brightness_jump_and_off_target_transitions() -> None:
    n_frames, h, w = 12, 180, 320
    ts = np.arange(n_frames, dtype=np.float64) / 12.0
    bbox = (0.25, 0.40, 0.50, 0.15)

    # 1. Uniform full-frame brightness jump with NO text -> must be unknown (NOT instant!)
    uniform_frames = np.full((n_frames, h, w, 3), 24, dtype=np.uint8)
    uniform_frames[6:] = 205
    res_uniform = classify_burst_animation(
        uniform_frames,
        ts,
        bbox_norm=bbox,
        phase="in",
        target_t=0.5,
        window_s=0.45,
    )
    assert res_uniform["anim"] == "unknown"
    assert res_uniform["confidence"] == 0.0

    # 2. Textured background + uniform brightness shift (+70 everywhere, NO text) -> unknown
    tex_frames = np.zeros((n_frames, h, w, 3), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            v = 60 if ((x // 8) + (y // 8)) % 2 == 0 else 25
            tex_frames[:, y, x] = v
    tex_frames[6:] = np.clip(tex_frames[6:].astype(np.int32) + 75, 0, 255).astype(np.uint8)
    res_tex = classify_burst_animation(
        tex_frames,
        ts,
        bbox_norm=bbox,
        phase="in",
        target_t=0.5,
        window_s=0.45,
    )
    assert res_tex["anim"] == "unknown"
    assert res_tex["confidence"] == 0.0

    # 3. Genuine text transition far outside ±window_s of target_t -> rejected as unknown
    frames_inst, ts_inst, bbox_inst = _make_synthetic_burst("instant")
    res_off_target = classify_burst_animation(
        frames_inst,
        ts_inst,
        bbox_norm=bbox_inst,
        phase="in",
        target_t=1.20,
        window_s=0.30,
    )
    assert res_off_target["anim"] == "unknown"
    assert res_off_target["confidence"] == 0.0

    # 4. Unrelated brief border flash before real instant text does NOT corrupt classification
    frames_flash = frames_inst.copy()
    frames_flash[1, 0:20, 0:60] = (240, 240, 240)  # localized border flash at t=0.083s
    res_flash = classify_burst_animation(
        frames_flash,
        ts_inst,
        bbox_norm=bbox_inst,
        phase="in",
        target_t=0.5,
        window_s=0.45,
    )
    assert res_flash["anim"] == "instant"
    assert res_flash["confidence"] >= 0.65


def test_track_text_animations_distinguishes_decoded_vs_classified_coverage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """1 crisp text event + 1 uniform brightness jump -> decoded_coverage=1.0, classified_coverage=0.5."""
    dummy_mp4 = tmp_path / "dummy.mp4"
    dummy_mp4.write_bytes(b"fake")

    fps = 12.0
    n_frames = 36
    h, w = 180, 320
    vid = np.full((n_frames, h, w, 3), (18, 22, 32), dtype=np.uint8)

    # Event 1 (t=0.58..1.25 -> frames 7..15): crisp multi-bar text inside top bbox
    for t in range(7, 15):
        vid[t, 34:52, 86:234] = (245, 245, 245)

    # Event 2 (t=2.0..2.7 -> frames 24..32): uniform full-frame brightness jump ONLY (no text!)
    vid[24:32] = (180, 180, 180)

    ts_full = np.arange(n_frames, dtype=np.float64) / fps

    monkeypatch.setattr("video_rea_studio.text_motion_tracker._resolve_ffmpeg_bin", lambda _: "ffmpeg")
    monkeypatch.setattr("video_rea_studio.text_motion_tracker._probe_video_dimensions", lambda _p, _f: (w, h))

    def _fake_decode(
        _video_path: Path,
        _ffmpeg_bin: str,
        *,
        span_start: float,
        span_end: float,
        burst_fps: float,
        decode_w: int,
        decode_h: int,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        del burst_fps, decode_w, decode_h
        mask = (ts_full >= span_start - 0.04) & (ts_full <= span_end + 0.04)
        return vid[mask].copy(), ts_full[mask].copy()

    monkeypatch.setattr("video_rea_studio.text_motion_tracker._decode_span_rgb24", _fake_decode)

    text_events = [
        {"t0": 0.58, "t1": 1.25, "text": "真实瞬出标题", "role": "标题", "bbox": [80 / w, 30 / h, 160 / w, 26 / h]},
        {"t0": 2.00, "t1": 2.66, "text": "误报纯亮度跳变", "role": "字幕", "bbox": [80 / w, 120 / h, 160 / w, 26 / h]},
    ]
    res = track_text_animations(
        dummy_mp4,
        text_events,
        media_id="m_decode_vs_cls",
        duration_s=3.0,
        burst_fps=12.0,
        window_s=0.45,
    )

    assert res["status"] == "ok"
    assert res["eligible_count"] == 2
    assert res["decoded_count"] == 2
    assert res["decoded_coverage"] == 1.0
    assert res["classified_count"] == 1
    assert res["classified_coverage"] == 0.5
    assert res["tracked_count"] == 1
    assert res["coverage"] == 0.5

    tr_good, tr_flat = res["tracks"]
    assert tr_good["decoded"] is True
    assert tr_good["classified"] is True
    assert tr_good["tracked"] is True
    assert tr_good["anim_in"] == "instant"

    assert tr_flat["decoded"] is True
    assert tr_flat["classified"] is False
    assert tr_flat["tracked"] is False
    assert tr_flat["status"] == "decoded_unclassified"
    assert tr_flat["anim_in"] == "unknown"
    assert tr_flat["anim_out"] == "unknown"
    assert tr_flat["confidence"] == 0.0
