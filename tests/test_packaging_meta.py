"""Unit tests for packaging_meta (Title, Description, Hashtags, and Packaging CTR markdown)."""

from __future__ import annotations

from video_rea_studio.packaging_meta import (
    analyze_account_titles_and_descriptions,
    analyze_title_and_description,
    render_single_video_packaging_md,
    split_title_desc_hashtags,
)


def test_split_title_desc_hashtags_douyin_and_explicit() -> None:
    s1 = split_title_desc_hashtags(
        raw_title="",
        raw_desc="设计外包3000块？我写了个自动化脚本半小时就跑完了！官方平台已收录 #效率工具 #AI新星计划 @测试账号",
    )
    assert "3000块" in s1["main_title"]
    assert "官方平台" in s1["description_body"]
    assert s1["hashtags"] == ["#效率工具", "#AI新星计划"]
    assert s1["mentions"] == ["@测试账号"]

    s2 = split_title_desc_hashtags(
        raw_title="独立标题",
        raw_desc="这是详细简介内容，包含开源链接与说明 #开源 #AI",
    )
    assert s2["title_source"] == "explicit_title"
    assert s2["main_title"] == "独立标题"
    assert "详细简介内容" in s2["description_body"]


def test_analyze_title_desc_and_account_aggregation() -> None:
    single = analyze_title_and_description(
        raw_desc="设计外包3000块？我写了个自动化脚本半小时就跑完了！官方平台联系收录了 #效率工具 #AI新星计划",
        opening_speech_text="你还在花3000块找人外包吗？我最近写了个自动化脚本半小时搞定。",
        video_id="v1",
        outlier_score=5.5,
        performance_tier="viral_outlier",
    )
    assert single["title"]["has_price_anchor"] is True
    assert single["title"]["has_question"] is True
    assert "价格/成本锚点" in single["title"]["formulas"]
    assert single["title"]["opening_speech_overlap"] is not None
    assert single["title"]["opening_speech_overlap"] > 0.3
    assert single["hashtags"]["has_campaign_tag"] is True

    catalog = {
        "items": [
            {
                "video_id": "v1",
                "title": "设计外包3000块？我写了个自动化脚本半小时就跑完了！官方收录了 #AI新星计划 #效率",
                "desc": "设计外包3000块？我写了个自动化脚本半小时就跑完了！官方收录了 #AI新星计划 #效率",
                "outlier_score": 5.5,
                "performance_tier": "viral_outlier",
            },
            {
                "video_id": "v2",
                "title": "日常记录工作 #日常",
                "desc": "日常记录工作 #日常",
                "outlier_score": 0.9,
                "performance_tier": "baseline",
            },
        ]
    }
    agg = analyze_account_titles_and_descriptions(catalog)
    assert agg["analyzed_count"] == 2
    assert agg["summary"]["campaign_tag_count"] == 1
    assert agg["cohort_comparison"]["viral_outlier"]["price_anchor_rate"] == 1.0
    assert agg["cohort_comparison"]["baseline"]["price_anchor_rate"] == 0.0
    assert all("counterexamples" in p and "support_n" in p for p in agg["dna_patterns"])

    md = render_single_video_packaging_md(single, {"width": 1080, "height": 1440, "orientation": "vertical_9_16", "theme": "dark_bg", "accent_pop_ratio": 0.15})
    assert "视频题目（Title）" in md
    assert "视频简介与话题标签" in md
    assert "作品封面" in md
