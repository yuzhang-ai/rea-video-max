"""Unit tests for Worker D's Account Deconstruction (拆账号) scraper, engine, and dual-output renderer."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml
from PIL import Image

from video_rea_studio.account_engine import (
    _extract_rehook_interval,
    aggregate_account_dna,
    build_sampling_plan,
    load_analyzed_run_summary,
    write_account_outputs,
)
from video_rea_studio.account_scraper import (
    compute_catalog_metrics,
    detect_account_platform,
    scrape_account_catalog,
)
from video_rea_studio.v2_schema import HUMAN_ACCOUNT_ALLOWLIST, SCHEMA_VERSION

# =============================================================================
# 1. Platform Detection
# =============================================================================


def test_detect_account_platform_all_modes(tmp_path: Path) -> None:
    d = tmp_path / "runs_folder"
    d.mkdir()
    m = tmp_path / "catalog.json"
    m.write_text("[]", encoding="utf-8")
    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("hello", encoding="utf-8")

    assert detect_account_platform("https://www.douyin.com/user/MS4wLjABAAAA123") == "douyin"
    assert detect_account_platform("https://v.douyin.com/example123/") == "douyin"
    assert detect_account_platform("https://space.bilibili.com/12345678/video") == "bilibili"
    assert detect_account_platform("https://b23.tv/abcXYZ") == "bilibili"
    assert detect_account_platform(str(d)) == "local_dir"
    assert detect_account_platform(str(m)) == "manifest_json"

    for invalid in (
        "",
        "   ",
        "https://www.youtube.com/@creator",
        "https://example.com/user/1",
        "ftp://douyin.com/user/1",
        str(bad_file),
        str(tmp_path / "does_not_exist"),
    ):
        with pytest.raises(ValueError):
            detect_account_platform(invalid)


# =============================================================================
# 2. Catalog Metric Enrichment
# =============================================================================


def test_compute_catalog_metrics_full_and_missing() -> None:
    raw_items: list[dict[str, Any]] = [
        {
            "video_id": "v1",
            "title": "3步搞定AI动画流程全公开 #AI动画 #VibeMotion",
            "desc": "实操演示 #Remotion #AI动画",
            "duration_s": 25.0,
            "likes": 5000,
            "views": 100000,
            "collects": 2500,
            "comments": 250,
            "shares": 300,
            "publish_time": "2026-01-10T10:00:00Z",
        },
        {
            "video_id": "v2",
            "title": "日常更新测试 #AI动画",
            "duration_s": 45.0,
            "likes": 1500,
            "collects": 300,
            "comments": 30,
            "publish_time": "2026-01-05T10:00:00Z",
        },
        {
            "video_id": "v3",
            "title": "中位基准片",
            "duration_s": 120.0,
            "likes": 1000,
            "collects": 200,
            "comments": 50,
            "publish_time": "2026-01-01T10:00:00Z",
        },
        {
            "video_id": "v4",
            "title": "冷门测试",
            "duration_s": 250.0,
            "likes": 400,
            "publish_time": "2025-12-28T10:00:00Z",
        },
        {
            "video_id": "v5",
            "title": "无点赞只有播放的B站长片",
            "duration_s": 500.0,
            "likes": None,
            "views": 900,
            "publish_time": None,
        },
        {
            "video_id": "v6",
            "title": "完全缺失指标",
            "duration_s": None,
            "likes": None,
            "views": None,
        },
    ]

    enriched = compute_catalog_metrics(raw_items, as_of_iso="2026-01-20T00:00:00Z")
    by_id = {it["video_id"]: it for it in enriched}

    # Account metric basis = "likes" (4 items with positive likes >= 3).
    # Primary values = [5000, 1500, 1000, 400] -> sorted [400, 1000, 1500, 5000] -> median = 1250.
    assert all(it["engagement_basis"] == "likes" for it in enriched)
    assert by_id["v1"]["engagement_primary"] == 5000
    assert by_id["v1"]["outlier_score"] == 4.0
    assert by_id["v1"]["performance_tier"] == "viral_outlier"
    assert by_id["v1"]["collect_to_like_ratio"] == 0.5
    assert by_id["v1"]["comment_to_like_ratio"] == 0.05
    assert by_id["v1"]["duration_bucket"] == "<30s"
    assert by_id["v1"]["hashtags"] == ["#AI动画", "#VibeMotion", "#Remotion"]
    assert by_id["v1"]["missing_fields"] == []

    assert by_id["v2"]["outlier_score"] == 1.2
    assert by_id["v2"]["performance_tier"] == "above_median"
    assert by_id["v2"]["duration_bucket"] == "30s-1m"

    assert by_id["v3"]["outlier_score"] == 0.8
    assert by_id["v3"]["performance_tier"] == "baseline"
    assert by_id["v3"]["duration_bucket"] == "1m-3m"

    assert by_id["v4"]["outlier_score"] == 0.32
    assert by_id["v4"]["performance_tier"] == "underperform"
    assert by_id["v4"]["duration_bucket"] == "3m-7m"

    # Strictly never fall back to views when account basis is likes
    assert by_id["v5"]["engagement_primary"] is None
    assert by_id["v5"]["engagement_basis"] == "likes"
    assert by_id["v5"]["outlier_score"] is None
    assert by_id["v5"]["performance_tier"] == "unscored"
    assert by_id["v5"]["duration_bucket"] == ">7m"
    assert by_id["v5"]["collect_to_like_ratio"] is None
    assert "likes" in by_id["v5"]["missing_fields"]
    assert "publish_time" in by_id["v5"]["missing_fields"]

    # Missing all metrics
    assert by_id["v6"]["engagement_primary"] is None
    assert by_id["v6"]["engagement_basis"] == "likes"
    assert by_id["v6"]["outlier_score"] is None
    assert by_id["v6"]["performance_tier"] == "unscored"
    assert by_id["v6"]["duration_bucket"] == "unknown"
    assert set(by_id["v6"]["missing_fields"]) >= {"views", "likes", "duration_s", "publish_time"}


def test_compute_catalog_metrics_small_and_zero_median() -> None:
    # Fewer than 3 scored items -> outlier_score must remain None
    two_items = compute_catalog_metrics([{"video_id": "a", "likes": 100}, {"video_id": "b", "likes": 300}])
    assert all(it["outlier_score"] is None and it["performance_tier"] == "unscored" for it in two_items)

    # Zero median -> no division by zero, all unscored
    zero_med = compute_catalog_metrics(
        [
            {"video_id": "a", "likes": 0, "collects": 5},
            {"video_id": "b", "likes": 0},
            {"video_id": "c", "likes": 0},
            {"video_id": "d", "likes": 10},
        ]
    )
    assert all(it["outlier_score"] is None for it in zero_med)
    assert zero_med[0]["collect_to_like_ratio"] is None


# =============================================================================
# 3. Synthetic Fixtures & Scraping (local_dir + manifest_json + Douyin guard)
# =============================================================================


def _create_v2_run_dir(
    parent: Path,
    name: str,
    *,
    video_id: str,
    title: str,
    duration_s: float,
    likes: int,
    publish_time: str,
    cuts_per_min: float,
    cpm: float,
    bgm_ratio: float,
    sync_excess: float | None,
    hook_formula: str,
    ending_mode: str,
    prod_label: str,
    palette: list[str],
    effects: list[str],
    rehook_interval_s: float | None = 42.0,
) -> Path:
    rdir = parent / name
    (rdir / "agent").mkdir(parents=True, exist_ok=True)

    (rdir / "platform_meta.json").write_text(
        json.dumps(
            {
                "video_id": video_id,
                "title": title,
                "duration_s": duration_s,
                "likes": likes,
                "collects": round(likes * 0.4),
                "comments": round(likes * 0.05),
                "publish_time": publish_time,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (rdir / "agent" / "structure_blueprint.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "media_id": video_id,
                "title": title,
                "duration_s": duration_s,
                "structure_skeleton": "点题 → 案例 → 拆解 → 边界 → 收束",
                "segments": [{"title": f"段{i}"} for i in range(1, 6)],
                "rehook_interval_s": rehook_interval_s,
                "hook": {"agent_formula": hook_formula, "window_3s": {"cut_count": 3}},
                "ending_mode": ending_mode,
                "reviewed": True,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (rdir / "agent" / "performance_timeline.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "media_id": video_id,
                "duration_s": duration_s,
                "summary": {
                    "cuts_per_min": cuts_per_min,
                    "visual_change_per_min": round(cuts_per_min * 2.2, 1),
                    "cpm": cpm,
                    "bgm_ratio": bgm_ratio,
                    "bpm": 120.0,
                    "musical_key": "C minor",
                    "sentence_sync_excess_pct": sync_excess,
                    "transitions": {"cut": 20, "wipe": 6, "zoom": 3},
                    "sfx_by_type": {"whoosh": 5, "pop": 4},
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (rdir / "agent" / "assets_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "media_id": video_id,
                "dominant_production_label": prod_label,
                "production_source": "agent_review",
                "template_count": 12,
                "top_palette": palette,
                "effect_names": effects,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return rdir


def _create_v1_run_dir(
    parent: Path,
    name: str,
    *,
    video_id: str,
    title: str,
    duration_s: float,
    likes: int,
    publish_time: str,
) -> Path:
    rdir = parent / name
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "platform_meta.json").write_text(
        json.dumps(
            {
                "video_id": video_id,
                "title": title,
                "duration_s": duration_s,
                "likes": likes,
                "collects": round(likes * 0.25),
                "comments": round(likes * 0.04),
                "publish_time": publish_time,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (rdir / "asset_pack.json").write_text(
        json.dumps(
            {
                "schema": "video-rea-studio.asset_pack.v1",
                "provenance": {"has_agent_review": True},
                "ingest": {"duration": duration_s, "original_source": f"https://www.douyin.com/video/{video_id}"},
                "pacing_profile": {
                    "total_duration": duration_s,
                    "cuts_per_minute": 11.5,
                    "reviewed_production_mix": [{"label": "code_render", "label_zh": "代码/模板渲染", "ratio": 0.72, "seconds": 140.0}],
                },
                "audio_profile": {
                    "duration": duration_s,
                    "voice_present": True,
                    "music_ratio": 0.36,
                    "tempo_bpm": 118.0,
                    "musical_key": "A minor",
                    "music_segments": [[2.0, duration_s * 0.80]],
                    "rea_raw_voice": {"segments": [[1.0, duration_s - 1.0]]},
                },
                "hook_forensics": {
                    "agent_formula": "problem_agitate_solve",
                    "window_3s": {"cut_count": 2},
                },
                "copywriting_pack": {"has_speech": True, "chars_per_minute": 325.0},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (rdir / "breakdown_tasks.json").write_text(
        json.dumps(
            {
                "meta": {"title": title, "duration_s": duration_s},
                "structure_skeleton": "痛点 → 演示 → 成本 → 署名",
                "segments": [{"title": f"S{i}"} for i in range(1, 5)],
                "rehooks": [{"t": 35.0, "type": "亮数字"}, {"t": 80.0, "type": "讲故事"}, {"t": 130.0, "type": "比喻"}],
                "four_layer_measured": {
                    "visual": {
                        "review_applied": True,
                        "rendered_scene_count": 9,
                        "top_palette": [{"hex": "#0b0b09", "weight": 0.55}, {"hex": "#fbbf24", "weight": 0.15}],
                    },
                    "sound": {"music_ratio_pct": 36.0, "sfx_by_type": {"whoosh": 6, "hit": 2}},
                    "motion": {
                        "transitions": {"cut": 18, "wipe": 5},
                        "speech_sync": {"sentence_sync": {"lift_pct": 11.4}},
                    },
                },
                "production_notes": {
                    "effect_library_entries": [
                        {"name": "3D 透视爆炸图层栈"},
                        {"name": "逐行聚光灯文档窗"},
                    ]
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return rdir


def test_scrape_local_dir_mixed_v1_v2_and_manifest_json(tmp_path: Path) -> None:
    acc_dir = tmp_path / "creator_account"
    acc_dir.mkdir()
    (acc_dir / "account_meta.json").write_text(
        json.dumps({"id": "acc_lab", "nickname": "测试AI实验室", "followers": "12.5万", "bio": "AI动效与代码动画"}),
        encoding="utf-8",
    )
    _create_v2_run_dir(
        acc_dir,
        "run_v2_viral",
        video_id="vid_001",
        title="Vibe Motion｜3步AI写代码做动画流程全公开 #AI动画 #Remotion",
        duration_s=520.0,
        likes=24000,
        publish_time="2026-03-10T10:00:00Z",
        cuts_per_min=14.2,
        cpm=335.0,
        bgm_ratio=0.38,
        sync_excess=11.7,
        hook_formula="problem_agitate_solve",
        ending_mode="dry_voice_no_bgm",
        prod_label="code_render",
        palette=["#090907", "#fbf9f4", "#fbbf24"],
        effects=["3D 透视爆炸图层栈", "胶片色散微光主标题"],
    )
    _create_v1_run_dir(
        acc_dir,
        "run_v1_base",
        video_id="vid_002",
        title="Blender MCP 实测：全自动搭3D场景教程 #AI动画 #Blender",
        duration_s=185.0,
        likes=4200,
        publish_time="2026-03-01T10:00:00Z",
    )
    _create_v2_run_dir(
        acc_dir,
        "run_v2_low",
        video_id="vid_003",
        title="随便聊聊近期工具更新",
        duration_s=75.0,
        likes=3800,
        publish_time="2026-02-20T10:00:00Z",
        cuts_per_min=7.5,
        cpm=280.0,
        bgm_ratio=0.72,
        sync_excess=1.2,
        hook_formula="curiosity_gap",
        ending_mode="bgm_full_outro",
        prod_label="live_action",
        palette=["#1e293b", "#38bdf8"],
        effects=["倾斜纸感手机私信卡"],
        rehook_interval_s=70.0,
    )
    # Dummy raw video file alongside runs — must not crash even if invalid mp4
    (acc_dir / "unprocessed_clip.mp4").write_bytes(b"not_a_real_mp4")

    cat = scrape_account_catalog(str(acc_dir), max_videos=20)
    assert cat["schema_version"] == SCHEMA_VERSION
    assert cat["platform"] == "local_dir"
    assert cat["account"]["nickname"] == "测试AI实验室"
    assert cat["account"]["followers"] == 125_000
    assert cat["coverage"]["fetched_count"] == 4
    assert cat["coverage"]["metrics_coverage_ratio"] == 0.75
    by_id = {it["video_id"]: it for it in cat["items"]}
    assert by_id["vid_001"]["performance_tier"] == "viral_outlier"
    assert by_id["vid_002"]["performance_tier"] == "baseline"
    assert by_id["unprocessed_clip"]["performance_tier"] == "unscored"

    # Also test manifest_json with douyin-open-cli / Douyin aweme_list shape
    manifest = tmp_path / "douyin_export.json"
    manifest.write_text(
        json.dumps(
            {
                "user": {"sec_uid": "MS4w_test", "nickname": "测试创作者", "follower_count": 50000, "aweme_count": 10},
                "aweme_list": [
                    {
                        "aweme_id": "71001",
                        "desc": "5分钟看懂AI工具对比 #AI工具",
                        "create_time": 1767225600,
                        "video": {"duration": 180000, "cover": {"url_list": ["https://img.example/1.jpg"]}},
                        "statistics": {"digg_count": 9000, "comment_count": 300, "collect_count": 3600, "share_count": 400, "play_count": 0},
                    },
                    {
                        "aweme_id": "71002",
                        "desc": "日常实测流程全公开 #AI工具",
                        "create_time": 1767571200,
                        "video": {"duration": 95000},
                        "statistics": {"digg_count": 2000, "comment_count": 40, "collect_count": 500, "share_count": 20, "play_count": 0},
                    },
                    {
                        "aweme_id": "71003",
                        "desc": "为什么总翻车？避坑指南 #避坑",
                        "create_time": 1767916800,
                        "video": {"duration": 45000},
                        "statistics": {"digg_count": 1800, "comment_count": 50, "collect_count": 400, "share_count": 15, "play_count": 0},
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    mcat = scrape_account_catalog(str(manifest), max_videos=10)
    assert mcat["platform"] == "manifest_json"
    assert mcat["account"]["nickname"] == "测试创作者"
    assert mcat["coverage"]["is_partial"] is True  # aweme_count=10 > 3 fetched
    assert mcat["items"][0]["duration_s"] == 180.0
    assert mcat["items"][0]["views"] is None  # Douyin hidden play_count=0 normalized to None
    assert mcat["items"][0]["outlier_score"] == 4.5


def test_douyin_missing_session_clear_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    empty_profile = tmp_path / "empty_profile"
    empty_profile.mkdir()
    missing_cookies = tmp_path / "douyin_cookies.txt"

    monkeypatch.setattr("video_rea_studio.account_scraper.default_profile_dir", lambda _p="douyin": empty_profile)
    monkeypatch.setattr("video_rea_studio.account_scraper.default_cookies_path", lambda _p="douyin": missing_cookies)

    with pytest.raises(RuntimeError, match="rea-studio login douyin"):
        scrape_account_catalog("https://www.douyin.com/user/MS4wLjABAAAA_test", max_videos=5)


# =============================================================================
# 4. Stratified Sampling Plan
# =============================================================================


def test_build_sampling_plan_stratified_and_offline_fallback() -> None:
    raw = [
        {"video_id": "v1", "title": "爆款1", "likes": 8000, "duration_s": 120.0, "publish_time": "2026-01-01T00:00:00Z"},
        {"video_id": "v2", "title": "爆款2", "likes": 6000, "duration_s": 140.0, "publish_time": "2026-01-05T00:00:00Z"},
        {"video_id": "v3", "title": "爆款3", "likes": 4500, "duration_s": 150.0, "publish_time": "2026-01-08T00:00:00Z"},
        {"video_id": "v4", "title": "中位1", "likes": 1000, "duration_s": 110.0, "publish_time": "2026-01-10T00:00:00Z"},
        {"video_id": "v5", "title": "中位2", "likes": 1050, "duration_s": 130.0, "publish_time": "2026-01-12T00:00:00Z"},
        {"video_id": "v6", "title": "低表现", "likes": 400, "duration_s": 500.0, "publish_time": "2026-01-15T00:00:00Z"},
        {"video_id": "v7", "title": "最新片", "likes": 900, "duration_s": 25.0, "publish_time": "2026-02-01T00:00:00Z"},
        {"video_id": "v8", "title": "普通片", "likes": 850, "duration_s": 240.0, "publish_time": "2026-01-20T00:00:00Z"},
    ]
    catalog = {
        "platform": "manifest_json",
        "coverage": {"fetched_count": len(raw), "is_partial": False},
        "items": compute_catalog_metrics(raw),
    }

    plan = build_sampling_plan(catalog, top_k=3, median_k=2, recent_k=1, diversity_k=1)
    selected = plan["selected"]
    ids = [s["video_id"] for s in selected]
    assert len(ids) == len(set(ids)) == 7  # zero duplicates
    reasons = [s["selection_reason"] for s in selected]
    assert reasons.count("top_outlier") == 3
    assert reasons.count("median_baseline") == 2
    assert reasons.count("recent_latest") == 1
    assert reasons.count("format_diversity") == 1
    # Newest video (v7) picked as recent_latest; diversity picks an unrepresented long bucket (>7m or 3m-7m)
    recent_pick = next(s for s in selected if s["selection_reason"] == "recent_latest")
    assert recent_pick["video_id"] == "v7"
    div_pick = next(s for s in selected if s["selection_reason"] == "format_diversity")
    assert div_pick["duration_bucket"] in (">7m", "3m-7m")
    assert "分母" in plan["sampling_bias_note"]

    # Offline fallback (no likes/views at all)
    offline_cat = {
        "platform": "local_dir",
        "coverage": {"fetched_count": 5, "is_partial": False},
        "items": compute_catalog_metrics(
            [
                {"video_id": f"o{i}", "title": f"离线视频{i}", "duration_s": d}
                for i, d in enumerate([20.0, 45.0, 120.0, 260.0, 480.0], start=1)
            ]
        ),
    }
    off_plan = build_sampling_plan(offline_cat, top_k=2, median_k=1, recent_k=1, diversity_k=1)
    assert off_plan["strategy"] == "offline_diversity_fallback"
    assert off_plan["selected_count"] == 5
    assert len({s["video_id"] for s in off_plan["selected"]}) == 5
    assert "离线" in off_plan["sampling_bias_note"] or "缺失公开互动指标" in off_plan["sampling_bias_note"]


# =============================================================================
# 5. Deep DNA Aggregation, Denominators, Counterexamples & Dual Output
# =============================================================================


def test_load_aggregate_and_write_account_outputs(tmp_path: Path) -> None:
    src_dir = tmp_path / "src_account"
    src_dir.mkdir()
    (src_dir / "account_meta.json").write_text(
        json.dumps({"id": "acc_demo", "nickname": "测试动效实验室", "followers": 88000}),
        encoding="utf-8",
    )

    r1 = _create_v2_run_dir(
        src_dir,
        "run_01",
        video_id="vid_01",
        title="Vibe Motion｜3步AI写代码做动画流程全公开 #AI动画 #Remotion",
        duration_s=480.0,
        likes=22000,
        publish_time="2026-03-20T10:00:00Z",
        cuts_per_min=13.5,
        cpm=332.0,
        bgm_ratio=0.36,
        sync_excess=11.7,
        hook_formula="problem_agitate_solve",
        ending_mode="dry_voice_no_bgm",
        prod_label="code_render",
        palette=["#090907", "#fbf9f4", "#fbbf24"],
        effects=["3D 透视爆炸图层栈", "胶片色散微光主标题"],
        rehook_interval_s=43.0,
    )
    r2 = _create_v2_run_dir(
        src_dir,
        "run_02",
        video_id="vid_02",
        title="Claude Code 实测：5分钟搭自动化流程全公开 #AI动画 #Claude",
        duration_s=300.0,
        likes=14000,
        publish_time="2026-03-14T10:00:00Z",
        cuts_per_min=14.8,
        cpm=340.0,
        bgm_ratio=0.40,
        sync_excess=9.2,
        hook_formula="problem_agitate_solve",
        ending_mode="dry_voice_no_bgm",
        prod_label="code_render",
        palette=["#0a0a08", "#fbf9f4", "#38bdf8"],
        effects=["3D 透视爆炸图层栈", "逐行聚光灯文档窗"],
        rehook_interval_s=38.0,
    )
    r3 = _create_v1_run_dir(
        src_dir,
        "run_03",
        video_id="vid_03",
        title="Blender MCP 工具对比实测教程 #AI动画 #Blender",
        duration_s=190.0,
        likes=4200,
        publish_time="2026-03-08T10:00:00Z",
    )
    # Intentional counterexample: different ending, different visual route, different palette, low sync
    r4 = _create_v2_run_dir(
        src_dir,
        "run_04",
        video_id="vid_04",
        title="随手聊聊最近踩过的坑？ #避坑",
        duration_s=90.0,
        likes=3800,
        publish_time="2026-03-01T10:00:00Z",
        cuts_per_min=5.2,
        cpm=250.0,
        bgm_ratio=0.80,
        sync_excess=0.8,
        hook_formula="curiosity_gap",
        ending_mode="bgm_full_outro",
        prod_label="live_action",
        palette=["#1e3a5f", "#f43f5e"],
        effects=["倾斜纸感手机私信卡"],
        rehook_interval_s=88.0,
    )
    # Extra catalog-only item so median sits cleanly near ~4200 and vid_01/vid_02 are viral (>=2.0x)
    _create_v2_run_dir(
        src_dir,
        "run_05",
        video_id="vid_05",
        title="日常更新记录 #AI动画",
        duration_s=110.0,
        likes=3500,
        publish_time="2026-02-22T10:00:00Z",
        cuts_per_min=9.0,
        cpm=300.0,
        bgm_ratio=0.50,
        sync_excess=5.0,
        hook_formula="visual_showcase",
        ending_mode="dry_voice_no_bgm",
        prod_label="code_render",
        palette=["#090907"],
        effects=["3D 透视爆炸图层栈"],
    )

    catalog = scrape_account_catalog(str(src_dir), max_videos=20)
    plan = build_sampling_plan(catalog, top_k=2, median_k=1, recent_k=1, diversity_k=0)

    cat_by_id = {it["video_id"]: it for it in catalog["items"]}
    analyzed = [
        load_analyzed_run_summary(rdir, catalog_item=cat_by_id[vid])
        for vid, rdir in (("vid_01", r1), ("vid_02", r2), ("vid_03", r3), ("vid_04", r4))
    ]

    # Verify v1 & v2 loader contract keys
    expected_summary_keys = {
        "video_id",
        "run_dir",
        "title",
        "duration_s",
        "outlier_score",
        "performance_tier",
        "cuts_per_min",
        "visual_change_per_min",
        "cpm",
        "bgm_ratio",
        "bpm",
        "musical_key",
        "sentence_sync_excess_pct",
        "hook_formula",
        "hook_0_3s_cuts",
        "structure_skeleton",
        "segment_count",
        "rehook_interval_s",
        "ending_mode",
        "dominant_production_label",
        "template_count",
        "top_palette",
        "top_transitions",
        "top_sfx_types",
        "effect_names",
    }
    for row in analyzed:
        assert expected_summary_keys <= set(row.keys())
        assert 0.0 <= float(row["bgm_ratio"]) <= 1.0

    # Specifically verify v1 run parsed accurately
    v1_row = next(r for r in analyzed if r["video_id"] == "vid_03")
    assert v1_row["schema_format"] == "v1"
    assert v1_row["ending_mode"] == "dry_voice_no_bgm"
    assert v1_row["sentence_sync_excess_pct"] == 11.4
    assert "3D 透视爆炸图层栈" in v1_row["effect_names"]

    dna = aggregate_account_dna(catalog, analyzed, sampling_plan=plan)
    assert dna["denominators"]["catalog_total"] == 5
    assert dna["denominators"]["analyzed_total"] == 4
    assert dna["denominators"]["cohort_split_mode"] == "viral_outlier_vs_baseline"
    assert dna["catalog_analytics"]["posting_cadence"]["median_days_between_posts"] == 6.5

    # Verify every DNA pattern adheres to strict denominator + counterexample contract
    patterns = dna["dna_patterns"]
    assert len(patterns) >= 5
    for pat in patterns:
        assert set(pat.keys()) >= {
            "pattern_id",
            "dimension",
            "title",
            "rule",
            "support_n",
            "eligible_n",
            "support_rate",
            "video_refs",
            "counterexamples",
            "source",
        }
        assert pat["dimension"] in {"structure", "hook", "rhythm", "visual_asset", "audio", "topic"}
        assert pat["source"] in {"tool_measured", "hybrid"}
        assert pat["eligible_n"] >= pat["support_n"] >= 0
        if pat["eligible_n"] > 0:
            assert pat["support_rate"] == round(pat["support_n"] / pat["eligible_n"], 3)
        for ce in pat["counterexamples"]:
            assert set(ce.keys()) >= {"video_id", "title", "why_exception"}

    # Verify vid_04 is explicitly tracked as a counterexample in ending_mode & production_route & sync!
    end_pat = next(p for p in patterns if p["pattern_id"] == "dna_audio_ending_mode")
    assert end_pat["support_n"] == 3 and end_pat["eligible_n"] == 4
    assert [c["video_id"] for c in end_pat["counterexamples"]] == ["vid_04"]

    sync_pat = next(p for p in patterns if p["pattern_id"] == "dna_audio_sentence_sync_vs_chance")
    assert sync_pat["support_n"] == 3 and sync_pat["eligible_n"] == 4
    assert "随机" in sync_pat["rule"]
    assert [c["video_id"] for c in sync_pat["counterexamples"]] == ["vid_04"]

    # Verify small-sample warning when analyzed_count < 3
    dna_small = aggregate_account_dna(catalog, analyzed[:2], sampling_plan=plan)
    assert any("小样本" in w and "< 3" in w for w in dna_small["limitations"])

    # Write dual outputs and assert strict HUMAN_ACCOUNT_ALLOWLIST + valid PNG + zero-CDN HTML + full agent/
    out_dir = tmp_path / "account_out"
    written = write_account_outputs(out_dir, catalog=catalog, sampling_plan=plan, account_dna=dna)

    human_dir = out_dir / "human"
    human_names = {p.name for p in human_dir.iterdir()}
    assert human_names == HUMAN_ACCOUNT_ALLOWLIST

    png_path = written["human_dna_png"]
    assert png_path.is_file()
    with Image.open(png_path) as im:
        assert im.size == (1800, 1120)

    html_text = written["human_atlas_html"].read_text(encoding="utf-8")
    assert "<svg" in html_text
    assert 'src="account_dna.png"' in html_text
    assert "<details class=\"dna-card\"" in html_text
    assert "vid_04" in html_text
    # Zero external CDN links in tags or CSS
    assert not re.search(r"<(?:script|link)\b[^>]*(?:src|href)=[\"']https?://", html_text, re.IGNORECASE)
    assert "@import" not in html_text
    assert "cdn." not in html_text.lower()

    # Verify full agent/ playbook artifacts & parseable YAML frontmatter in ACCOUNT_INDEX.md
    agent_dir = out_dir / "agent"
    expected_agent_files = {
        "ACCOUNT_INDEX.md",
        "account_catalog.json",
        "sampling_plan.json",
        "account_dna.json",
        "01_account_positioning_and_hits.md",
        "02_reusable_style_and_assets_dna.md",
        "03_viral_structure_and_playbook.md",
    }
    assert expected_agent_files <= {p.name for p in agent_dir.iterdir()}

    idx_text = written["agent_index_md"].read_text(encoding="utf-8")
    fm_match = re.match(r"^---\n(.*?)\n---\n", idx_text, re.DOTALL)
    assert fm_match is not None
    fm_data = yaml.safe_load(fm_match.group(1))
    assert fm_data["schema_version"] == SCHEMA_VERSION
    assert fm_data["catalog_total"] == 5
    assert fm_data["analyzed_total"] == 4

    playbook_text = written["agent_03_playbook_md"].read_text(encoding="utf-8")
    assert "反例样本" in playbook_text
    assert "vid_04" in playbook_text


def test_empty_and_music_only_offline_account_never_crashes(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_acc"
    empty_dir.mkdir()
    cat = scrape_account_catalog(str(empty_dir))
    assert cat["items"] == []
    assert cat["warnings"]

    plan = build_sampling_plan(cat)
    assert plan["selected"] == []

    # Also test a music-only unreviewed run (cpm=0, no speech sync, no review)
    music_run = tmp_path / "music_only"
    music_run.mkdir()
    (music_run / "asset_pack.json").write_text(
        json.dumps(
            {
                "provenance": {"has_agent_review": False},
                "ingest": {"duration": 22.0},
                "pacing_profile": {"total_duration": 22.0, "cuts_per_minute": 24.0},
                "audio_profile": {"duration": 22.0, "voice_present": False, "music_ratio": 0.95, "tempo_bpm": 128.0, "music_segments": [[0.0, 22.0]]},
                "copywriting_pack": {"has_speech": False, "chars_per_minute": 0.0},
            }
        ),
        encoding="utf-8",
    )
    summary = load_analyzed_run_summary(music_run)
    assert summary["cpm"] == 0.0
    assert summary["sentence_sync_excess_pct"] is None
    assert summary["ending_mode"] == "bgm_full_outro"
    assert summary["has_agent_review"] is False

    dna = aggregate_account_dna(cat, [summary], sampling_plan=plan)
    assert any("小样本" in lim for lim in dna["limitations"])

    out_dir = tmp_path / "empty_out"
    written = write_account_outputs(out_dir, catalog=cat, sampling_plan=plan, account_dna=dna)
    assert {p.name for p in (out_dir / "human").iterdir()} == HUMAN_ACCOUNT_ALLOWLIST
    with Image.open(written["human_dna_png"]) as im:
        assert im.size == (1800, 1120)


# =============================================================================
# 6. Regression Tests (GPT Code Review P1 Fixes)
# =============================================================================


def test_utf8_bom_json_manifest_parses_cleanly(tmp_path: Path) -> None:
    """Fix 1: Windows PowerShell UTF-8 BOM JSON manifests parse without error."""
    manifest = tmp_path / "bom_manifest.json"
    payload = {
        "account": {"id": "acc_bom", "nickname": "BOM测试账号", "followers": 12000},
        "items": [
            {"video_id": "b1", "title": "BOM测试1", "likes": 1000, "duration_s": 60.0},
            {"video_id": "b2", "title": "BOM测试2", "likes": 500, "duration_s": 90.0},
            {"video_id": "b3", "title": "BOM测试3", "likes": 400, "duration_s": 120.0},
        ],
    }
    manifest.write_bytes(json.dumps(payload, ensure_ascii=False).encode("utf-8-sig"))
    assert manifest.read_bytes().startswith(b"\xef\xbb\xbf")

    cat = scrape_account_catalog(str(manifest), max_videos=10)
    assert cat["platform"] == "manifest_json"
    assert cat["account"]["nickname"] == "BOM测试账号"
    assert cat["engagement_basis"] == "likes"
    assert cat["coverage"]["engagement_basis"] == "likes"
    assert len(cat["items"]) == 3
    assert cat["items"][0]["outlier_score"] == 2.0


def test_single_consistent_engagement_metric_no_cross_unit_inflation(tmp_path: Path) -> None:
    """Fix 2: Never mix likes and views into the same median/outlier denominator."""
    # Exact GPT P1 scenario: 2 videos with likes (100, 120) + 1 video with views=10000 only.
    mixed_small = compute_catalog_metrics(
        [
            {"video_id": "v1", "title": "视频1", "likes": 100},
            {"video_id": "v2", "title": "视频2", "likes": 120},
            {"video_id": "v3", "title": "仅播放视频", "likes": None, "views": 10000},
        ]
    )
    by_id_small = {it["video_id"]: it for it in mixed_small}
    assert all(it["engagement_basis"] == "likes" for it in mixed_small)
    assert by_id_small["v3"]["engagement_primary"] is None
    assert by_id_small["v3"]["outlier_score"] is None
    assert by_id_small["v3"]["performance_tier"] == "unscored"
    # Fewer than 3 likes-scored videos -> all unscored, never 83.33x
    assert by_id_small["v1"]["outlier_score"] is None
    assert by_id_small["v2"]["outlier_score"] is None

    # 3 videos with likes + 1 views-only video -> views-only stays unscored (never 83.33x)
    mixed_four = compute_catalog_metrics(
        [
            {"video_id": "v1", "title": "视频1", "likes": 100},
            {"video_id": "v2", "title": "视频2", "likes": 120},
            {"video_id": "v3", "title": "视频3", "likes": 140},
            {"video_id": "v4", "title": "仅播放视频", "likes": None, "views": 10000},
        ]
    )
    by_id_four = {it["video_id"]: it for it in mixed_four}
    assert all(it["engagement_basis"] == "likes" for it in mixed_four)
    assert by_id_four["v2"]["outlier_score"] == 1.0
    assert by_id_four["v4"]["engagement_primary"] is None
    assert by_id_four["v4"]["outlier_score"] is None
    assert by_id_four["v4"]["performance_tier"] == "unscored"

    # Views-dominant catalog (1 likes vs 4 views) -> canonical basis is "views"
    views_manifest = tmp_path / "views_dominant.json"
    views_manifest.write_text(
        json.dumps(
            {
                "account": {"id": "bili_1", "nickname": "B站测试"},
                "items": [
                    {"video_id": "a1", "likes": 50, "views": 1000},
                    {"video_id": "a2", "views": 2000},
                    {"video_id": "a3", "views": 3000},
                    {"video_id": "a4", "views": 9000},
                    {"video_id": "a5", "likes": 500, "views": None},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    vcat = scrape_account_catalog(str(views_manifest))
    assert vcat["engagement_basis"] == "views"
    assert vcat["coverage"]["engagement_basis"] == "views"
    v_by_id = {it["video_id"]: it for it in vcat["items"]}
    assert all(it["engagement_basis"] == "views" for it in vcat["items"])
    # Median views of [1000, 2000, 3000, 9000] = 2500 -> a4 = 3.6x
    assert v_by_id["a4"]["outlier_score"] == 3.6
    # a5 has likes=500 but missing views -> stays unscored under canonical views basis
    assert v_by_id["a5"]["engagement_primary"] is None
    assert v_by_id["a5"]["outlier_score"] is None
    assert v_by_id["a5"]["performance_tier"] == "unscored"


def test_rehook_interval_median_adjacent_gap_and_edge_cases() -> None:
    """Fix 4: Rehook interval uses median adjacent gap of valid sorted deduplicated timestamps."""
    # Exact GPT P1 scenario: 3 rehooks at 10s, 12s, 14s in a 90s video -> 2.0s (NOT 30.0s!)
    assert _extract_rehook_interval([{"t": 10.0}, {"t": 12.0}, {"t": 14.0}], 90.0) == 2.0
    assert _extract_rehook_interval([14.0, 10.0, 12.0], 90.0) == 2.0

    # Fewer than 2 distinct timestamps -> None (never fabricate duration / 1)
    assert _extract_rehook_interval([{"t": 10.0}], 90.0) is None
    assert _extract_rehook_interval([], 90.0) is None
    assert _extract_rehook_interval([10.0, 10.03, 10.05], 90.0) is None

    # Out-of-bounds, negative, NaN/Inf, and near-duplicate (<= 0.05s) timestamps filtered cleanly
    assert (
        _extract_rehook_interval(
            [-2.0, float("nan"), float("inf"), 10.0, 10.04, 16.0, 26.0, 120.0],
            90.0,
        )
        == 8.0
    )

    # Missing duration still works for valid non-negative timestamps
    assert _extract_rehook_interval([{"timestamp_s": 5.0}, {"start_s": 15.0}, {"t": 30.0}], None) == 12.5


def test_load_analyzed_run_summary_real_v2_schema_reviewed_and_unreviewed(tmp_path: Path) -> None:
    """Fix 3: Real v2 JSON layout (matching v2_sample_run schema) parses accurately."""
    # 1) Reviewed v2 run matching v2_sample_run schema
    rev_run = tmp_path / "v2_reviewed"
    (rev_run / "agent").mkdir(parents=True)
    (rev_run / "agent" / "performance_timeline.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "media_id": "m_a99d119b90b7",
                "run_envelope": {
                    "run_id": "v2_reviewed",
                    "media_id": "m_a99d119b90b7",
                    "title": "实测v2长视频",
                    "duration_s": 120.0,
                },
                "shot_performances": [
                    {
                        "shot_id": "m_a99d119b90b7:shot_001",
                        "interval": {"start_s": 0.0, "end_s": 40.0, "duration_s": 40.0},
                        "production_label": "ai_video",
                    },
                    {
                        "shot_id": "m_a99d119b90b7:shot_002",
                        "interval": {"start_s": 40.0, "end_s": 120.0, "duration_s": 80.0},
                        "production_label": "code_render",
                    },
                ],
                "transition_counts": {"start": 1, "jump": 12, "cut": 8, "wipe": 4},
                "av_associations": {
                    "relation_type": "association",
                    "pairs": {
                        "visual_change_to_sentence_start": {
                            "sample_n": 200,
                            "target_n": 80,
                            "measured_rate": 0.425,
                            "baseline_mean": 0.300,
                            "excess_pct": 12.5,
                        }
                    },
                },
                "rhythm_tracks_v2": {
                    "duration": 120.0,
                    "cuts": [1.8, 12.0, 24.0, 40.0, 60.0, 90.0],
                    "visual_change_curve": [[0.0, 60.0], [2.0, 90.0], [4.0, 60.0]],
                    "speech_rate_curve": [[0.0, 320.0], [2.0, 340.0]],
                    "music_segments": [[0.0, 48.0]],
                    "beats": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
                    "sfx_events": [{"t": 5.0, "type": "whoosh"}, {"t": 10.0, "type": "pop"}],
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (rev_run / "agent" / "structure_blueprint.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "media_id": "m_a99d119b90b7",
                "run_envelope": {"title": "实测v2长视频", "duration_s": 120.0},
                "opening_hook": {
                    "windows": {"0_3s": {"start_s": 0.0, "end_s": 3.0, "duration_s": 3.0}},
                    "visual_track": {"cuts_0_3s": 2, "shots_0_3s": 3},
                    "agent_judgment": {"reviewed": True, "formula_id": "authority_stack"},
                },
                "ending_forensics": {"music_ending_mode": "silent_outro"},
                "timeline_context": [
                    {"interval": {"start_s": 114.0, "end_s": 119.0}, "text": "感谢观看"}
                ],
                "human_feel": {"has_speech": True},
                "structure_skeleton": {
                    "source": "agent_judgment",
                    "reviewed": True,
                    "value": "点题 → 拆解 → 收尾",
                    "evidence_ids": ["s1"],
                },
                "segments": [{"title": "段1"}, {"title": "段2"}],
                "rehooks": [{"t": 10.0}, {"t": 12.0}, {"t": 14.0}],
                "rhythm_rules": {"reviewed": True},
                "production_notes": {
                    "reviewed": True,
                    "effect_library_entries": [{"name": "3D 透视爆炸图层栈"}],
                },
                "stage2_constraints": {"bgm_duty_cycle_pct": 40.0},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (rev_run / "agent" / "assets_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "media_id": "m_a99d119b90b7",
                "summary": {"template_count": 2},
                "template_clusters": [
                    {
                        "total_duration_s": 80.0,
                        "production_label": "code_render",
                        "dominant_palette": ["#090907", "#fbf9f4"],
                    }
                ],
                "sfx_motifs": [{"sfx_type": "whoosh", "occurrence_count": 5}],
                "audio_provenance": {"music": {"source": "unknown"}},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    s_rev = load_analyzed_run_summary(rev_run)
    assert s_rev["title"] == "实测v2长视频"
    assert s_rev["duration_s"] == 120.0
    assert s_rev["sentence_sync_excess_pct"] == 12.5
    assert s_rev["hook_0_3s_cuts"] == 2
    assert s_rev["hook_formula"] == "authority_stack"
    assert s_rev["visual_change_per_min"] == 70.0
    assert s_rev["cuts_per_min"] == 3.0
    assert s_rev["cpm"] == 330.0
    assert s_rev["bgm_ratio"] == 0.4
    assert s_rev["bpm"] == 120.0
    assert s_rev["rehook_interval_s"] == 2.0
    assert s_rev["structure_skeleton"] == "点题 → 拆解 → 收尾"
    assert s_rev["ending_mode"] == "dry_voice_no_bgm"
    assert s_rev["dominant_production_label"] == "code_render"
    assert s_rev["top_transitions"][:2] == ["jump", "cut"]
    assert s_rev["top_sfx_types"] == ["whoosh"]
    assert s_rev["top_palette"] == ["#090907", "#fbf9f4"]
    assert s_rev["effect_names"] == ["3D 透视爆炸图层栈"]
    assert s_rev["has_agent_review"] is True

    # 2) Unreviewed v2 run with dict structure_skeleton={"reviewed": False, "value": ""}
    unrev_run = tmp_path / "v2_unreviewed"
    (unrev_run / "agent").mkdir(parents=True)
    (unrev_run / "rea").mkdir(parents=True)
    (unrev_run / "rea" / "breakdown.json").write_text(
        json.dumps(
            {
                "audio": {
                    "duration": 90.0,
                    "tempo_bpm": 124.5,
                    "music": {"key": {"tonic": "D", "mode": "minor"}},
                }
            }
        ),
        encoding="utf-8",
    )
    (unrev_run / "agent" / "performance_timeline.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "media_id": "m_unrev",
                "run_envelope": {"title": "未复核v2", "duration_s": 90.0},
                "av_associations": {
                    "pairs": {
                        "visual_change_to_sentence_start": {
                            "sample_n": 50,
                            "target_n": 0,
                            "excess_pct": 0.0,
                        }
                    }
                },
                "rhythm_tracks_v2": {
                    "duration": 90.0,
                    "cuts": [1.0, 2.5, 10.0],
                    "visual_change_curve": [[0.0, 30.0], [2.0, 50.0]],
                    "speech_rate_curve": [[0.0, 0.0], [2.0, 0.0]],
                    "music_segments": [[0.0, 90.0]],
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (unrev_run / "agent" / "structure_blueprint.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "media_id": "m_unrev",
                "run_envelope": {"title": "未复核v2", "duration_s": 90.0},
                "opening_hook": {
                    "windows": {"0_3s": {"start_s": 0.0, "end_s": 3.0, "cut_count": 2}},
                    "visual_track": {},
                    "agent_judgment": {"reviewed": False, "formula_id": None},
                },
                "ending_forensics": {"music_ending_mode": "ends_with_video"},
                "structure_skeleton": {
                    "source": "agent_judgment",
                    "reviewed": False,
                    "value": "",
                    "evidence_ids": [],
                },
                "segments": [],
                "rehooks": [],
                "rhythm_rules": {"reviewed": False},
                "production_notes": {"reviewed": False, "effect_library_entries": []},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    s_unrev = load_analyzed_run_summary(unrev_run)
    assert s_unrev["has_agent_review"] is False
    assert s_unrev["structure_skeleton"] == ""
    assert s_unrev["hook_0_3s_cuts"] == 2
    assert s_unrev["visual_change_per_min"] == 40.0
    assert s_unrev["bpm"] == 124.5
    assert s_unrev["musical_key"] == "D minor"
    assert s_unrev["sentence_sync_excess_pct"] is None
    assert s_unrev["rehook_interval_s"] is None
    assert s_unrev["ending_mode"] == "bgm_full_outro"
