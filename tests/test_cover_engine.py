"""Unit tests for Video Cover / Thumbnail Forensics Engine (`video_rea_studio.cover_engine`)."""

from __future__ import annotations

import contextlib
import io
import re
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from video_rea_studio.cover_engine import (
    analyze_account_covers,
    analyze_cover_image,
    download_cover_image,
    render_account_cover_markdown,
    safe_cover_filename,
)
from video_rea_studio.v2_schema import SCHEMA_VERSION


def _make_dark_high_contrast_cover(path: Path, *, size: tuple[int, int] = (540, 960)) -> Path:
    """Create a synthetic 9:16 dark-bg cover with bright high-saturation upper title bars."""
    img = Image.new("RGB", size, (12, 18, 34))
    draw = ImageDraw.Draw(img)
    w, h = size
    # Bright neon yellow & vivid cyan geometric title blocks concentrated in the upper third.
    draw.rectangle([int(w * 0.08), int(h * 0.06), int(w * 0.92), int(h * 0.16)], fill=(250, 210, 15))
    draw.rectangle([int(w * 0.12), int(h * 0.19), int(w * 0.88), int(h * 0.27)], fill=(15, 225, 245))
    # High-frequency internal stripes in upper third to generate strong edge gradient energy.
    for x in range(int(w * 0.10), int(w * 0.90), 16):
        draw.rectangle([x, int(h * 0.08), x + 6, int(h * 0.14)], fill=(15, 18, 30))
        draw.rectangle([x, int(h * 0.20), x + 6, int(h * 0.26)], fill=(255, 45, 95))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="JPEG", quality=95)
    return path


def _make_bright_low_contrast_cover(path: Path, *, size: tuple[int, int] = (960, 540)) -> Path:
    """Create a synthetic 16:9 bright pastel low-contrast cover."""
    img = Image.new("RGB", size, (232, 236, 242))
    draw = ImageDraw.Draw(img)
    w, h = size
    draw.rectangle([int(w * 0.15), int(h * 0.35), int(w * 0.85), int(h * 0.65)], fill=(214, 220, 228))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="JPEG", quality=95)
    return path


def _make_mid_square_cover(path: Path, *, size: tuple[int, int] = (400, 400)) -> Path:
    """Create a synthetic 1:1 mid-tone cover."""
    img = Image.new("RGB", size, (125, 130, 138))
    draw = ImageDraw.Draw(img)
    draw.rectangle([100, 140, 300, 260], fill=(150, 140, 120))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="JPEG", quality=95)
    return path


def test_analyze_cover_image_dark_vs_bright_and_square(tmp_path: Path) -> None:
    dark_path = _make_dark_high_contrast_cover(tmp_path / "dark_viral.jpg")
    bright_path = _make_bright_low_contrast_cover(tmp_path / "bright_base.jpg")
    mid_path = _make_mid_square_cover(tmp_path / "mid_sq.jpg")

    dark = analyze_cover_image(
        dark_path,
        video_id="v_dark",
        title="暗底高反差爆款封面",
        cover_url="https://p3.douyinpic.com/dark.jpg",
        outlier_score=4.2,
        performance_tier="viral_outlier",
    )
    bright = analyze_cover_image(
        bright_path,
        video_id="v_bright",
        title="亮底低反差基线封面",
        outlier_score=1.0,
        performance_tier="baseline",
    )
    mid = analyze_cover_image(mid_path, video_id="v_mid", title="方图中调封面")

    # Geometry checks
    assert dark["width"] == 540 and dark["height"] == 960
    assert dark["orientation"] == "vertical_9_16"
    assert bright["orientation"] == "landscape_16_9"
    assert mid["orientation"] == "square_1_1"

    # Theme, luma, contrast, saturation, accent pop
    assert dark["theme"] == "dark_bg"
    assert dark["luma_mean"] < 92.0
    assert dark["luma_contrast"] >= 110.0
    assert dark["accent_pop_ratio"] >= 0.08
    assert dark["saturation_mean"] > bright["saturation_mean"]

    assert bright["theme"] == "light_bg"
    assert bright["luma_mean"] > 165.0
    assert bright["luma_contrast"] < 40.0
    assert bright["accent_pop_ratio"] < 0.02

    assert mid["theme"] == "mid_tone"
    assert 92.0 <= mid["luma_mean"] <= 165.0

    # Composition & energy bands
    assert dark["focal_zone"] == "upper_third"
    assert 0.0 <= dark["focal_point"]["x"] <= 1.0
    assert 0.0 <= dark["focal_point"]["y"] < (1.0 / 3.0)
    assert dark["upper_text_band_energy"] > dark["center_text_band_energy"]
    assert dark["visual_clutter"] > bright["visual_clutter"]
    assert 0.0 <= dark["visual_clutter"] <= 100.0

    # Palette schema
    assert 1 <= len(dark["dominant_palette"]) <= 4
    for swatch in dark["dominant_palette"]:
        assert re.match(r"^#[0-9a-f]{6}$", swatch["hex"])
        assert 0.0 < swatch["share"] <= 1.0

    # Strict provenance & empty agent_judgment slot
    assert dark["source"] == "tool_measured"
    assert dark["rights_status"] == "unknown"
    assert "/" in dark["local_path"] or dark["local_path"].endswith("dark_viral.jpg")
    assert "\\" not in dark["local_path"]
    assert dark["agent_judgment"] == {
        "source": "agent_judgment",
        "reviewed": False,
        "has_human_face": None,
        "cover_text_verbatim": "",
        "cover_formula": "",
        "ctr_hook_mechanism": "",
        "visual_hierarchy_note": "",
    }


def test_analyze_cover_vs_first_frame_similarity(tmp_path: Path) -> None:
    cover_dark = _make_dark_high_contrast_cover(tmp_path / "cover.jpg")
    first_same = _make_dark_high_contrast_cover(tmp_path / "first_same.jpg")
    first_diff = _make_bright_low_contrast_cover(tmp_path / "first_diff.jpg")

    same_res = analyze_cover_image(cover_dark, first_frame_path=first_same, video_id="v_same")
    assert same_res["cover_vs_first_frame_sim"] is not None
    assert same_res["cover_vs_first_frame_sim"] >= 0.98
    assert same_res["is_custom_cover_likely"] is False
    assert same_res["custom_cover_inference_label"] == "〔工具测量 · 相似度推断〕"
    assert same_res["cover_vs_first_frame_chance_baseline"] == 0.0

    diff_res = analyze_cover_image(cover_dark, first_frame_path=first_diff, video_id="v_diff")
    assert diff_res["cover_vs_first_frame_sim"] is not None
    assert diff_res["cover_vs_first_frame_sim"] < 0.78
    assert diff_res["is_custom_cover_likely"] is True
    assert diff_res["custom_cover_inference_label"] == "〔工具测量 · 相似度推断〕"

    no_ff = analyze_cover_image(cover_dark, first_frame_path=None, video_id="v_none")
    assert no_ff["cover_vs_first_frame_sim"] is None
    assert no_ff["is_custom_cover_likely"] is None


def test_safe_cover_filename_traversal_safety() -> None:
    dangerous_inputs = [
        "../../evil",
        "..\\..\\Windows\\System32\\cmd.exe",
        "/etc/passwd",
        "https://p3-pc-sign.douyinpic.com/tos-cn-i-0813/abc?x=1&y=2",
        "",
    ]
    for raw in dangerous_inputs:
        name = safe_cover_filename(raw)
        assert re.match(r"^cov_[0-9a-f]{12}\.jpg$", name), f"Unsafe filename produced: {name}"
        assert "/" not in name and "\\" not in name and ".." not in name
    assert safe_cover_filename("../../evil") == safe_cover_filename("../../evil")
    assert safe_cover_filename("../../evil") != safe_cover_filename("../../other")


def test_download_cover_image_direct_cdn_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Prepare valid PNG bytes in memory (with RGBA transparency to verify clean RGB JPEG conversion).
    buf = io.BytesIO()
    Image.new("RGBA", (320, 180), (20, 160, 220, 200)).save(buf, format="PNG")
    valid_png = buf.getvalue()

    captured: dict[str, Any] = {}

    class _FakeResp:
        status = 200

        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def read(self, _n: int = -1) -> bytes:
            return self._payload

    class _FakeOpener:
        def __init__(self, payload: bytes | Exception) -> None:
            self._payload = payload

        @contextlib.contextmanager
        def open(self, req: urllib.request.Request, timeout: float = 12.0) -> Iterator[_FakeResp]:
            captured["url"] = req.full_url
            captured["referer"] = req.get_header("Referer")
            captured["user_agent"] = req.get_header("User-agent")
            captured["timeout"] = timeout
            if isinstance(self._payload, Exception):
                raise self._payload
            yield _FakeResp(self._payload)

    def _make_builder(payload: bytes | Exception) -> Any:
        def _fake_build_opener(*handlers: Any) -> _FakeOpener:
            captured["handlers"] = handlers
            return _FakeOpener(payload)

        return _fake_build_opener

    # 1. Domestic Douyin CDN bypasses proxy & sets Douyin referer.
    monkeypatch.setattr(urllib.request, "build_opener", _make_builder(valid_png))
    out_dy = tmp_path / "dy_cover.jpg"
    res = download_cover_image("https://p3-pc-sign.douyinpic.com/tos-cn/a.webp", out_dy)
    assert res == out_dy and out_dy.is_file()
    assert captured["referer"] == "https://www.douyin.com/"
    assert any(
        isinstance(h, urllib.request.ProxyHandler) and getattr(h, "proxies", None) == {}
        for h in captured["handlers"]
    )
    with Image.open(out_dy) as saved:
        assert saved.format == "JPEG"
        assert saved.size == (320, 180)

    # 2. Protocol-relative Bilibili CDN URL gets https:, proxy bypass, and Bilibili referer.
    out_bili = tmp_path / "bili_cover.jpg"
    res_b = download_cover_image("//i0.hdslb.com/bfs/archive/xyz.png", out_bili)
    assert res_b == out_bili and out_bili.is_file()
    assert captured["url"].startswith("https://i0.hdslb.com/")
    assert captured["referer"] == "https://www.bilibili.com/"
    assert any(
        isinstance(h, urllib.request.ProxyHandler) and getattr(h, "proxies", None) == {}
        for h in captured["handlers"]
    )

    # 3. Corrupt payload fails verification and returns None cleanly.
    monkeypatch.setattr(urllib.request, "build_opener", _make_builder(b"not-a-valid-image"))
    bad_path = tmp_path / "corrupt.jpg"
    assert download_cover_image("https://p3.douyinpic.com/bad.jpg", bad_path) is None
    assert not bad_path.exists()

    # 4. Network error returns None cleanly.
    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        _make_builder(urllib.error.URLError("timeout")),
    )
    assert download_cover_image("https://p3.douyinpic.com/err.jpg", tmp_path / "err.jpg") is None

    # 5. Non-HTTP scheme rejected cleanly.
    assert download_cover_image("file:///etc/passwd", tmp_path / "ssrf.jpg") is None


def test_analyze_account_covers_offline_wall_sheet_dna_and_markdown(tmp_path: Path) -> None:
    assets_dir = tmp_path / "fixtures"
    v1 = _make_dark_high_contrast_cover(assets_dir / "v1.jpg")
    v2 = _make_dark_high_contrast_cover(assets_dir / "v2.jpg")
    v3 = _make_dark_high_contrast_cover(assets_dir / "v3.jpg")
    a1 = _make_dark_high_contrast_cover(assets_dir / "a1.jpg")
    b1 = _make_bright_low_contrast_cover(assets_dir / "b1.jpg")
    b2 = _make_bright_low_contrast_cover(assets_dir / "b2.jpg")

    # Run dir for v1 with a different first frame (triggers custom cover detection).
    v1_run = tmp_path / "run_v1"
    _make_bright_low_contrast_cover(v1_run / "rea" / "shots" / "shot_001_first.jpg")

    # Run dir for b3 with NO local_cover_path (triggers first_frame_fallback).
    b3_run = tmp_path / "run_b3"
    _make_bright_low_contrast_cover(b3_run / "rea" / "shots" / "shot_001_first.jpg")

    catalog: dict[str, Any] = {
        "platform": "douyin",
        "account": {"nickname": "测试AI硬核拆解号"},
        "items": [
            {
                "video_id": "vid_v1",
                "title": "3步用Claude搭全自动AI工作流",
                "outlier_score": 5.50,
                "performance_tier": "viral_outlier",
                "local_cover_path": str(v1),
                "local_run_dir": str(v1_run),
            },
            {
                "video_id": "vid_v2",
                "title": "开源神器爆改剪辑流程实测",
                "outlier_score": 3.20,
                "performance_tier": "viral_outlier",
                "local_cover_path": str(v2),
            },
            {
                "video_id": "vid_v3",
                "title": "零代码5分钟复刻百万爆款模板",
                "outlier_score": 2.40,
                "performance_tier": "viral_outlier",
                "local_cover_path": str(v3),
            },
            {
                "video_id": "vid_a1",
                "title": "高频剪辑节奏参数公开",
                "outlier_score": 1.38,
                "performance_tier": "above_median",
                "local_cover_path": str(a1),
            },
            {
                "video_id": "vid_b1",
                "title": "日常工具更新简报 | 第12期",
                "outlier_score": 1.00,
                "performance_tier": "baseline",
                "local_cover_path": str(b1),
            },
            {
                "video_id": "vid_b2",
                "title": "普通配置记录",
                "outlier_score": 0.92,
                "performance_tier": "baseline",
                "local_cover_path": str(b2),
            },
            {
                "video_id": "vid_b3",
                "title": "首帧回退基线视频",
                "outlier_score": 0.85,
                "performance_tier": "baseline",
                "local_run_dir": str(b3_run),
            },
            {
                "video_id": "vid_missing",
                "title": "无本地封面且离线跳过",
                "outlier_score": 0.45,
                "performance_tier": "underperform",
                "cover_url": "https://p3.douyinpic.com/offline_skip.jpg",
            },
        ],
    }

    out_dir = tmp_path / "account_out"
    manifest = analyze_account_covers(catalog, out_dir=out_dir, max_covers=24, download=False)

    assert manifest["schema_version"] == SCHEMA_VERSION
    assert manifest["source"] == "tool_measured"
    assert manifest["eligible_count"] == 8
    assert manifest["analyzed_count"] == 7
    assert manifest["downloaded_count"] == 0
    assert manifest["fallback_count"] == 1
    assert manifest["failed_count"] == 1
    assert manifest["warnings"]

    # Cover wall sheet created & exact 1800px editorial width
    assert manifest["cover_wall_sheet"] == "agent/cover_wall_sheet.jpg"
    wall_path = out_dir / "agent" / "cover_wall_sheet.jpg"
    assert wall_path.is_file()
    with Image.open(wall_path) as wall_img:
        assert wall_img.width == 1800
        assert wall_img.height >= 400

    # Verify fallback item did NOT tautologically run cover-vs-first-frame check, while v1 DID.
    by_id = {it["video_id"]: it for it in manifest["items"]}
    assert by_id["vid_b3"]["cover_source"] == "first_frame_fallback"
    assert by_id["vid_b3"]["cover_vs_first_frame_sim"] is None
    assert by_id["vid_v1"]["is_custom_cover_likely"] is True

    # Summary distributions
    summary = manifest["summary"]
    assert summary["orientation_counts"]["vertical_9_16"] == 4
    assert summary["orientation_counts"]["landscape_16_9"] == 3
    assert summary["theme_counts"]["dark_bg"] == 4
    assert summary["theme_counts"]["light_bg"] == 3
    assert summary["shared_palette"]
    assert summary["custom_cover_tested_n"] == 1
    assert summary["custom_cover_likely_n"] == 1

    # Viral vs Baseline cohort comparison
    cohort = manifest["cohort_comparison"]
    assert cohort["cohort_split_mode"] == "viral_outlier_vs_baseline"
    assert cohort["viral_n"] == 3
    assert cohort["baseline_n"] == 3
    assert cohort["luma_contrast"]["viral_median"] > cohort["luma_contrast"]["baseline_median"]
    assert cohort["accent_pop_ratio"]["viral_median"] > cohort["accent_pop_ratio"]["baseline_median"]
    assert cohort["dark_bg_ratio"]["viral_ratio"] == 1.0
    assert cohort["dark_bg_ratio"]["baseline_ratio"] == 0.0
    assert cohort["dark_bg_ratio"]["delta"] == 1.0

    # Canonical dna_patterns contract
    patterns = manifest["dna_patterns"]
    assert len(patterns) >= 5
    for p in patterns:
        assert p["dimension"] == "cover"
        assert p["source"] == "tool_measured"
        assert p["eligible_n"] > 0
        assert 0 <= p["support_n"] <= p["eligible_n"]
        assert len(p["video_refs"]) == p["support_n"]
        assert isinstance(p["counterexamples"], list)
        for ce in p["counterexamples"]:
            assert {"video_id", "title", "why_exception"} <= set(ce.keys())

    # Theme pattern must carry light-bg baseline items as counterexamples.
    theme_pat = next(p for p in patterns if p["pattern_id"] == "dna_cover_theme")
    assert theme_pat["support_n"] == 4 and theme_pat["eligible_n"] == 7
    assert len(theme_pat["counterexamples"]) == 3

    # Markdown rendering (unreviewed state)
    md = render_account_cover_markdown(manifest, account_nickname="测试AI硬核拆解号")
    assert "〔工具测量〕" in md
    assert "〔Agent 看图判断待填" in md
    assert "agent/cover_wall_sheet.jpg" in md
    assert "爆款组 vs 基线组封面视觉参数对照表" in md
    assert "跨片封面 DNA 规律与反例表" in md
    assert "逐条封面参数清单" in md
    assert "`vid_v1`" in md and "`vid_b1`" in md
    assert "4/7" in md
    # Pipe characters inside titles must be escaped cleanly.
    assert "日常工具更新简报 \\| 第12期" in md

    # Markdown rendering with one Agent-reviewed item renders both filled & pending sections cleanly.
    manifest["items"][0]["agent_judgment"].update(
        {
            "reviewed": True,
            "has_human_face": False,
            "cover_text_verbatim": "3步搭全自动AI工作流",
            "cover_formula": "暗底荧光黄大字 + 架构流程图",
            "ctr_hook_mechanism": "低门槛数字承诺 + 高价值结果",
            "visual_hierarchy_note": "先看顶部大字，再扫底部界面对比",
        }
    )
    md_reviewed = render_account_cover_markdown(manifest, account_nickname="测试AI硬核拆解号")
    assert "已复核封面" in md_reviewed
    assert "暗底荧光黄大字 + 架构流程图" in md_reviewed


def test_analyze_account_covers_empty_and_prioritized_selection_balance(tmp_path: Path) -> None:
    # 1. Empty catalog handled defensively without crashes or empty wall sheet.
    empty_out = tmp_path / "empty_out"
    empty_manifest = analyze_account_covers({"items": []}, out_dir=empty_out, download=False)
    assert empty_manifest["analyzed_count"] == 0
    assert empty_manifest["cover_wall_sheet"] is None
    assert empty_manifest["dna_patterns"] == []
    empty_md = render_account_cover_markdown(empty_manifest)
    assert "作品封面与点击欲取证手册" in empty_md

    # 2. Prioritized selection balances viral hits + baseline/underperform controls under tight cap.
    dark = _make_dark_high_contrast_cover(tmp_path / "shared_dark.jpg")
    bright = _make_bright_low_contrast_cover(tmp_path / "shared_bright.jpg")
    items: list[dict[str, Any]] = []
    for i in range(6):
        items.append(
            {
                "video_id": f"viral_{i}",
                "title": f"爆款 {i}",
                "outlier_score": 4.0 - i * 0.2,
                "performance_tier": "viral_outlier",
                "local_cover_path": str(dark),
            }
        )
    for i in range(6):
        items.append(
            {
                "video_id": f"above_{i}",
                "title": f"高于中位 {i}",
                "outlier_score": 1.6 - i * 0.05,
                "performance_tier": "above_median",
                "local_cover_path": str(dark),
            }
        )
    for i in range(6):
        items.append(
            {
                "video_id": f"base_{i}",
                "title": f"基线 {i}",
                "outlier_score": 1.0 + i * 0.02,
                "performance_tier": "baseline",
                "local_cover_path": str(bright),
            }
        )
    for i in range(4):
        items.append(
            {
                "video_id": f"under_{i}",
                "title": f"低于基线 {i}",
                "outlier_score": 0.4 - i * 0.05,
                "performance_tier": "underperform",
                "local_cover_path": str(bright),
            }
        )

    capped = analyze_account_covers(
        {"items": items},
        out_dir=tmp_path / "capped_out",
        max_covers=8,
        download=False,
    )
    assert capped["eligible_count"] == 8
    assert capped["analyzed_count"] == 8
    tiers = [it["performance_tier"] for it in capped["items"]]
    assert "viral_outlier" in tiers
    assert "baseline" in tiers
    assert "underperform" in tiers
    # First card in contact sheet order is the highest-performing viral hit.
    assert capped["items"][0]["video_id"] == "viral_0"
