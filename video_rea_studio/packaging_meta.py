"""Packaging & Discovery Triad Forensics: Cover + Title (题目) + Description/Hashtags (简介与话题)."""

from __future__ import annotations

import re
import statistics
from collections import Counter
from typing import Any

from .v2_schema import SCHEMA_VERSION, utc_now_iso

_HASHTAG_RE = re.compile(r"#([^\s#]+)")
_MENTION_RE = re.compile(r"@([^\s@#]+)")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?(?:[%万亿千百块元小时分钟天秒倍kKwW]|个|步|招|款|次)?")
_PRICE_ANCHOR_RE = re.compile(r"(?:\d+(?:\.\d+)?\s*(?:块|元|万|千|刀|美元|\$|¥)|免费|白嫖|0成本|零成本)")
_QUESTION_RE = re.compile(r"[？?]|为什么|怎么|到底|真的|是不是|凭什么|吗[？?！!]?$")
_EXCLAMATION_RE = re.compile(r"[！!]|疯了|炸裂|卧槽|离谱|太强|绝了|震惊|独家|突发|重磅")
_AUTHORITY_RE = re.compile(
    r"(?:诺奖|谷歌|Google|OpenAI|微软|华为|字节|豆包|官方|大厂|清华|北大|MIT|院士|创始人|CEO|高通|英伟达|NVIDIA|Claude|GPT)",
    re.IGNORECASE,
)
_TUTORIAL_RE = re.compile(r"(?:教程|教你|手把手|全流程|全公开|保姆级|实操|指南|怎么用|拆解|搭建|搓了个|做完)")
_CTA_DESC_RE = re.compile(r"(?:评论区|置顶|主页|链接|获取|领取|开源|GitHub|同名|私信|关注|点赞|收藏|合集|上架|就叫)", re.IGNORECASE)
_CAMPAIGN_TAG_RE = re.compile(r"(?:计划|大赛|挑战赛|扶持|首发|同行|创作者大会|抖音里的人|官方|活动)")


def split_title_desc_hashtags(
    *,
    raw_title: str = "",
    raw_desc: str = "",
) -> dict[str, Any]:
    """Deterministically separate Video Title (题目), Description body (简介正文), Hashtags, and Mentions."""
    title_in = str(raw_title or "").strip()
    desc_in = str(raw_desc or "").strip()
    combined = desc_in or title_in

    hashtags: list[str] = []
    seen_tags: set[str] = set()
    for src in (title_in, desc_in):
        for m in _HASHTAG_RE.finditer(src):
            tag = "#" + m.group(1).strip()
            if tag.lower() not in seen_tags:
                seen_tags.add(tag.lower())
                hashtags.append(tag)

    mentions: list[str] = []
    seen_m: set[str] = set()
    for src in (title_in, desc_in):
        for m in _MENTION_RE.finditer(src):
            men = "@" + m.group(1).strip()
            if men.lower() not in seen_m:
                seen_m.add(men.lower())
                mentions.append(men)

    # Strip hashtags from body text to measure pure copy cleanly
    clean_desc = _HASHTAG_RE.sub("", combined).strip()
    clean_desc = re.sub(r"\s{2,}", " ", clean_desc).strip()

    clean_title_input = _HASHTAG_RE.sub("", title_in).strip()
    clean_title_input = re.sub(r"\s{2,}", " ", clean_title_input).strip()

    # Determine distinct main title vs description body:
    # 1) If explicit title differs from desc (e.g. Bilibili or Douyin item_title + desc), keep both distinct.
    # 2) If title == desc (common on Douyin), split on newline or first strong sentence boundary when long.
    title_source = "explicit_title"
    if clean_title_input and clean_desc and clean_title_input != clean_desc:
        main_title = clean_title_input
        desc_body = clean_desc
    else:
        base_text = clean_title_input or clean_desc
        title_source = "derived_from_desc"
        if "\n" in base_text:
            parts = [p.strip() for p in base_text.splitlines() if p.strip()]
            main_title = parts[0] if parts else base_text
            desc_body = "\n".join(parts[1:]) if len(parts) > 1 else ""
        else:
            # Split long Douyin caption into headline hook (<=42 chars at punctuation/space) + rest as description
            if len(base_text) > 36:
                m_split = re.search(r"[？?！!。]\s*", base_text[10:])
                if m_split and (10 + m_split.end()) <= 48:
                    cut = 10 + m_split.end()
                    main_title = base_text[:cut].strip()
                    desc_body = base_text[cut:].strip()
                else:
                    main_title = base_text
                    desc_body = ""
            else:
                main_title = base_text
                desc_body = ""

    return {
        "main_title": main_title,
        "description_body": desc_body,
        "full_caption_no_tags": clean_desc,
        "raw_title": title_in,
        "raw_desc": desc_in,
        "title_source": title_source,
        "hashtags": hashtags,
        "mentions": mentions,
    }


def classify_hashtag_roles(hashtags: list[str]) -> dict[str, list[str]]:
    """Classify hashtags into official campaign tags vs topic/product tags."""
    campaign: list[str] = []
    topic_or_tool: list[str] = []
    for tag in hashtags:
        if _CAMPAIGN_TAG_RE.search(tag):
            campaign.append(tag)
        else:
            topic_or_tool.append(tag)
    return {
        "campaign_traffic_tags": campaign,
        "topic_and_tool_tags": topic_or_tool,
    }


def analyze_title_and_description(
    *,
    raw_title: str = "",
    raw_desc: str = "",
    opening_speech_text: str = "",
    video_id: str = "",
    outlier_score: float | None = None,
    performance_tier: str = "unscored",
) -> dict[str, Any]:
    """Deterministic `〔工具测量〕` forensics on video Title (题目), Description (简介), and Hashtags."""
    split = split_title_desc_hashtags(raw_title=raw_title, raw_desc=raw_desc)
    main_title = str(split["main_title"])
    desc_body = str(split["description_body"])
    full_no_tags = str(split["full_caption_no_tags"])
    hashtags = list(split["hashtags"])
    mentions = list(split["mentions"])
    tag_roles = classify_hashtag_roles(hashtags)

    numbers = _NUMBER_RE.findall(full_no_tags)
    title_formulas: list[str] = []
    if _PRICE_ANCHOR_RE.search(full_no_tags):
        title_formulas.append("价格/成本锚点")
    if _QUESTION_RE.search(main_title):
        title_formulas.append("痛点反问/悬念")
    if numbers:
        title_formulas.append("数字量化")
    if _AUTHORITY_RE.search(full_no_tags):
        title_formulas.append("大厂/权威背书")
    if _TUTORIAL_RE.search(full_no_tags):
        title_formulas.append("实操/教程交付")
    if _EXCLAMATION_RE.search(main_title):
        title_formulas.append("强情绪惊叹")
    if not title_formulas:
        title_formulas.append("直述/叙事型")

    cta_matches = list(dict.fromkeys(_CTA_DESC_RE.findall(full_no_tags)))

    # Measure title-to-opening-speech keyword echo (2+ char CJK/ASCII tokens)
    title_opening_overlap: float | None = None
    if opening_speech_text.strip() and main_title:
        toks = set(re.findall(r"[A-Za-z0-9]{2,}|[\u4e00-\u9fff]{2}", main_title.lower()))
        if toks:
            op_low = opening_speech_text.lower()
            hits = sum(1 for tk in toks if tk in op_low)
            title_opening_overlap = round(hits / len(toks), 3)

    return {
        "schema_version": SCHEMA_VERSION,
        "source": "tool_measured",
        "video_id": video_id,
        "outlier_score": outlier_score,
        "performance_tier": performance_tier,
        "title": {
            "text": main_title,
            "char_count": len(main_title),
            "source_mode": split["title_source"],
            "has_question": bool(_QUESTION_RE.search(main_title)),
            "has_exclamation": bool(_EXCLAMATION_RE.search(main_title)),
            "has_number": bool(_NUMBER_RE.search(main_title)),
            "has_price_anchor": bool(_PRICE_ANCHOR_RE.search(main_title)),
            "has_authority_entity": bool(_AUTHORITY_RE.search(main_title)),
            "formulas": title_formulas,
            "opening_speech_overlap": title_opening_overlap,
        },
        "description": {
            "body_text": desc_body,
            "full_caption_no_tags": full_no_tags,
            "raw_desc": split["raw_desc"],
            "body_char_count": len(desc_body),
            "full_char_count": len(full_no_tags),
            "has_extended_description": len(desc_body) >= 12,
            "numbers_found": numbers[:12],
            "cta_or_conversion_cues": cta_matches,
            "has_cta_or_resource_cue": len(cta_matches) > 0,
            "mentions": mentions,
        },
        "hashtags": {
            "count": len(hashtags),
            "all": hashtags,
            "campaign_traffic_tags": tag_roles["campaign_traffic_tags"],
            "topic_and_tool_tags": tag_roles["topic_and_tool_tags"],
            "has_campaign_tag": len(tag_roles["campaign_traffic_tags"]) > 0,
        },
        "agent_judgment": {
            "source": "agent_judgment",
            "reviewed": False,
            "click_psychology_hook": "",
            "title_cover_synergy": "",
            "description_conversion_role": "",
            "reusable_title_template": "",
        },
    }


def analyze_account_titles_and_descriptions(catalog: dict[str, Any]) -> dict[str, Any]:
    """Aggregate Title (题目), Description (简介), and Hashtag strategy across an account catalog."""
    items = list(catalog.get("items") or [])
    records: list[dict[str, Any]] = []
    for it in items:
        rec = analyze_title_and_description(
            raw_title=str(it.get("title") or ""),
            raw_desc=str(it.get("desc") or it.get("description") or ""),
            video_id=str(it.get("video_id") or ""),
            outlier_score=it.get("outlier_score"),
            performance_tier=str(it.get("performance_tier") or "unscored"),
        )
        records.append(rec)

    n = len(records)
    if n == 0:
        return {
            "schema_version": SCHEMA_VERSION,
            "generated_at": utc_now_iso(),
            "source": "tool_measured",
            "analyzed_count": 0,
            "summary": {},
            "cohort_comparison": {},
            "formula_stats": [],
            "dna_patterns": [],
            "items": [],
        }

    title_lens = [int(r["title"]["char_count"]) for r in records]
    desc_lens = [int(r["description"]["full_char_count"]) for r in records]
    tag_counts = [int(r["hashtags"]["count"]) for r in records]
    ext_desc_cnt = sum(1 for r in records if r["description"]["has_extended_description"])
    cta_desc_cnt = sum(1 for r in records if r["description"]["has_cta_or_resource_cue"])
    campaign_tag_cnt = sum(1 for r in records if r["hashtags"]["has_campaign_tag"])

    # Formula lift statistics
    formula_hits: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        for f_name in rec["title"]["formulas"]:
            formula_hits.setdefault(f_name, []).append(rec)

    formula_stats: list[dict[str, Any]] = []
    for f_name, grp in sorted(formula_hits.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        scored = [float(r["outlier_score"]) for r in grp if r.get("outlier_score") is not None]
        mean_out = round(sum(scored) / len(scored), 2) if scored else None
        viral_n = sum(1 for r in grp if r.get("performance_tier") == "viral_outlier")
        formula_stats.append(
            {
                "formula": f_name,
                "count": len(grp),
                "eligible_n": n,
                "share": round(len(grp) / n, 3),
                "scored_n": len(scored),
                "mean_outlier_score": mean_out,
                "lift_vs_median": round(mean_out - 1.0, 2) if mean_out is not None else None,
                "viral_count": viral_n,
            }
        )

    # Cohort comparison: viral_outlier vs baseline
    viral_recs = [r for r in records if r.get("performance_tier") == "viral_outlier"]
    base_recs = [r for r in records if r.get("performance_tier") in ("baseline", "underperform")]

    def _cohort_stats(grp: list[dict[str, Any]]) -> dict[str, Any]:
        if not grp:
            return {"count": 0}
        return {
            "count": len(grp),
            "median_title_chars": round(statistics.median(r["title"]["char_count"] for r in grp), 1),
            "median_caption_chars": round(statistics.median(r["description"]["full_char_count"] for r in grp), 1),
            "median_hashtag_count": round(statistics.median(r["hashtags"]["count"] for r in grp), 1),
            "extended_desc_rate": round(
                sum(1 for r in grp if r["description"]["has_extended_description"]) / len(grp), 3
            ),
            "cta_cue_rate": round(
                sum(1 for r in grp if r["description"]["has_cta_or_resource_cue"]) / len(grp), 3
            ),
            "campaign_tag_rate": round(
                sum(1 for r in grp if r["hashtags"]["has_campaign_tag"]) / len(grp), 3
            ),
            "price_anchor_rate": round(
                sum(1 for r in grp if r["title"]["has_price_anchor"]) / len(grp), 3
            ),
            "authority_rate": round(
                sum(1 for r in grp if r["title"]["has_authority_entity"]) / len(grp), 3
            ),
        }

    # Campaign vs topic top tags
    campaign_counter: Counter[str] = Counter()
    topic_counter: Counter[str] = Counter()
    for r in records:
        for t in r["hashtags"]["campaign_traffic_tags"]:
            campaign_counter[t] += 1
        for t in r["hashtags"]["topic_and_tool_tags"]:
            topic_counter[t] += 1

    # DNA patterns with strict denominator + counterexamples
    dna_patterns: list[dict[str, Any]] = []
    if campaign_tag_cnt > 0:
        sup_refs = [r["video_id"] for r in records if r["hashtags"]["has_campaign_tag"]]
        cex = [
            {
                "video_id": r["video_id"],
                "title": r["title"]["text"][:36],
                "why_exception": "未使用官方活动/流量计划标签",
            }
            for r in records
            if not r["hashtags"]["has_campaign_tag"]
        ][:5]
        dna_patterns.append(
            {
                "pattern_id": "dna_packaging_campaign_tags",
                "dimension": "packaging_desc",
                "title": "简介挂官方流量计划标签",
                "rule": f"{campaign_tag_cnt}/{n} 条作品在简介中挂载官方流量扶持标签（如 {', '.join(k for k, _ in campaign_counter.most_common(2))}）。",
                "support_n": campaign_tag_cnt,
                "eligible_n": n,
                "support_rate": round(campaign_tag_cnt / n, 3),
                "video_refs": sup_refs[:12],
                "counterexamples": cex,
                "source": "tool_measured",
            }
        )

    if ext_desc_cnt > 0:
        sup_refs = [r["video_id"] for r in records if r["description"]["has_extended_description"]]
        cex = [
            {
                "video_id": r["video_id"],
                "title": r["title"]["text"][:36],
                "why_exception": "仅使用单句短标题，无延展简介说明",
            }
            for r in records
            if not r["description"]["has_extended_description"]
        ][:5]
        dna_patterns.append(
            {
                "pattern_id": "dna_packaging_extended_desc",
                "dimension": "packaging_desc",
                "title": "主标题 + 补充简介双层文案结构",
                "rule": f"{ext_desc_cnt}/{n} 条作品在主标题之外附带补充简介/资源指引（含 CTA/资源线索 {cta_desc_cnt}/{n} 条）。",
                "support_n": ext_desc_cnt,
                "eligible_n": n,
                "support_rate": round(ext_desc_cnt / n, 3),
                "video_refs": sup_refs[:12],
                "counterexamples": cex,
                "source": "tool_measured",
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": utc_now_iso(),
        "source": "tool_measured",
        "analyzed_count": n,
        "summary": {
            "median_title_chars": round(statistics.median(title_lens), 1),
            "median_caption_chars": round(statistics.median(desc_lens), 1),
            "median_hashtag_count": round(statistics.median(tag_counts), 1),
            "extended_desc_count": ext_desc_cnt,
            "extended_desc_rate": round(ext_desc_cnt / n, 3),
            "cta_cue_count": cta_desc_cnt,
            "cta_cue_rate": round(cta_desc_cnt / n, 3),
            "campaign_tag_count": campaign_tag_cnt,
            "campaign_tag_rate": round(campaign_tag_cnt / n, 3),
            "top_campaign_tags": [{"tag": k, "count": v} for k, v in campaign_counter.most_common(6)],
            "top_topic_tags": [{"tag": k, "count": v} for k, v in topic_counter.most_common(8)],
        },
        "cohort_comparison": {
            "viral_outlier": _cohort_stats(viral_recs),
            "baseline": _cohort_stats(base_recs),
        },
        "formula_stats": formula_stats,
        "dna_patterns": dna_patterns,
        "items": records,
    }


def render_single_video_packaging_md(
    title_desc: dict[str, Any],
    cover_analysis: dict[str, Any] | None = None,
    *,
    platform_meta: dict[str, Any] | None = None,
) -> str:
    """Render Agent-facing `agent/00_packaging_cover_title_desc.md` for a single video."""
    t_obj = title_desc.get("title") or {}
    d_obj = title_desc.get("description") or {}
    h_obj = title_desc.get("hashtags") or {}
    pm = platform_meta or {}

    lines = [
        "# 00 · 包装与点击三件套（作品封面 · 题目 · 简介与话题）",
        "",
        "> **来源隔离**：本文件严格标注 **`〔工具测量〕`** 与 **`〔Agent 判断〕`**；完整原文简介仅作结构分析与话题拆解参考，二创请用自己的话重构。",
        "",
        "## 1. 视频题目（Title）〔工具测量〕",
        f"- **主标题**：`{t_obj.get('text') or '(未提供)'}`（字数 `{t_obj.get('char_count', 0)}`，提取口径 `{t_obj.get('source_mode', '-')}`）",
        f"- **命中标题公式**：`{' / '.join(t_obj.get('formulas') or [])}`",
        f"- **钩子要素**：反问=`{t_obj.get('has_question')}` ｜ 惊叹=`{t_obj.get('has_exclamation')}` ｜ 数字=`{t_obj.get('has_number')}` ｜ 价格锚点=`{t_obj.get('has_price_anchor')}` ｜ 权威实体=`{t_obj.get('has_authority_entity')}`",
        f"- **标题与前 15s 口播关键词呼应率**：`{t_obj.get('opening_speech_overlap') if t_obj.get('opening_speech_overlap') is not None else '未测'}`",
        "",
        "## 2. 视频简介与话题标签（Description & Hashtags）〔工具测量〕",
        f"- **补充简介正文**：`{d_obj.get('body_text') or '（无独立补充简介，单标题直出）'}`（字数 `{d_obj.get('body_char_count', 0)}`，去标签总字数 `{d_obj.get('full_char_count', 0)}`）",
        f"- **简介转化 / 资源线索词**：`{', '.join(d_obj.get('cta_or_conversion_cues') or []) or '无'}`",
        f"- **数字锚点**：`{', '.join(d_obj.get('numbers_found') or []) or '无'}`",
        f"- **@提及账号**：`{', '.join(d_obj.get('mentions') or []) or '无'}`",
        f"- **话题标签（共 `{h_obj.get('count', 0)}` 个）**：",
        f"  - 官方流量计划标签：`{' '.join(h_obj.get('campaign_traffic_tags') or []) or '无'}`",
        f"  - 垂类 / 工具精准标签：`{' '.join(h_obj.get('topic_and_tool_tags') or []) or '无'}`",
    ]

    if pm:
        lines.extend(
            [
                "",
                "## 3. 平台互动与官方音乐元信息〔工具测量〕",
                f"- **作者**：`{pm.get('author_nickname') or '-'}` ｜ **发布时间**：`{pm.get('publish_time') or '-'}`",
                f"- **互动数据**：赞 `{pm.get('likes', '-')}` ｜ 藏 `{pm.get('collects', '-')}` ｜ 评 `{pm.get('comments', '-')}` ｜ 转 `{pm.get('shares', '-')}`",
                f"- **官方音频标**：`{pm.get('music_title') or '未知'}`（作者：`{pm.get('music_author') or '未知'}`）",
            ]
        )

    lines.extend(["", "## 4. 作品封面（Cover / Thumbnail）〔工具测量〕"])
    if isinstance(cover_analysis, dict) and cover_analysis:
        pal = ", ".join(
            f"`{p.get('hex')}` ({round(float(p.get('share', 0.0)) * 100)}%)"
            for p in (cover_analysis.get("dominant_palette") or [])[:4]
        )
        fp = cover_analysis.get("focal_point") or {}
        sim = cover_analysis.get("cover_vs_first_frame_sim")
        lines.extend(
            [
                f"- **本地封面图**：`{cover_analysis.get('local_path') or '-'}`（来源 `{cover_analysis.get('cover_source') or 'cover_url'}`，版权状态 `{cover_analysis.get('rights_status', 'unknown')}`）",
                f"- **画幅与构图**：`{cover_analysis.get('width', 0)}×{cover_analysis.get('height', 0)}`（`{cover_analysis.get('orientation', '-')}`）｜ 视觉重心 `({fp.get('x', '-')}, {fp.get('y', '-')})`（`{cover_analysis.get('focal_zone', '-')}`）｜ 视觉复杂度 `{cover_analysis.get('visual_clutter', '-')}`",
                f"- **色彩与吸睛度**：底色主题 `{cover_analysis.get('theme', '-')}` ｜ 均值亮度 `{cover_analysis.get('luma_mean', '-')}` ｜ 明暗对比度 `{cover_analysis.get('luma_contrast', '-')}` ｜ 饱和度 `{cover_analysis.get('saturation_mean', '-')}` ｜ 高饱和撞色占比 `{round(float(cover_analysis.get('accent_pop_ratio') or 0.0) * 100, 1)}%`",
                f"- **主色板**：{pal or '未测'}",
                f"- **封面 vs 首帧相似度**：`{sim if sim is not None else '未对比'}`（推断定制封面：`{cover_analysis.get('is_custom_cover_likely')}`）",
            ]
        )
    else:
        lines.append("- 当前未提供独立封面图或封面链接（可传 `--cover` 或从平台抓取自动附带）。")

    lines.extend(
        [
            "",
            "## 5. 包装点击归因〔Agent 判断〕",
            "- 若已完成多模态看图复核，请结合封面图 + 题目 + 简介填写 `agent/review_contract.json` 中的封面大字、人物表情、图文互补性与可复刻标题模板。",
            "",
        ]
    )
    return "\n".join(lines)


def render_account_title_desc_section_md(title_desc_agg: dict[str, Any]) -> str:
    """Render concise Markdown section for account-level Title & Description (题目与简介) forensics."""
    s = title_desc_agg.get("summary") or {}
    cc = title_desc_agg.get("cohort_comparison") or {}
    v = cc.get("viral_outlier") or {}
    b = cc.get("baseline") or {}
    lines = [
        "## 题目与简介包装策略〔工具测量〕",
        f"- **样本量**：`{title_desc_agg.get('analyzed_count', 0)}` 条 ｜ 主标题中位字数 `{s.get('median_title_chars', '-')}` 字 ｜ 去标签简介中位字数 `{s.get('median_caption_chars', '-')}` 字 ｜ 中位话题数 `{s.get('median_hashtag_count', '-')}` 个",
        f"- **双层简介占比**：`{s.get('extended_desc_count', 0)}/{title_desc_agg.get('analyzed_count', 0)}`（`{round(float(s.get('extended_desc_rate') or 0.0) * 100, 1)}%`）｜ **含转化/资源指引线索**：`{s.get('cta_cue_count', 0)}/{title_desc_agg.get('analyzed_count', 0)}` ｜ **挂官方流量计划标签**：`{s.get('campaign_tag_count', 0)}/{title_desc_agg.get('analyzed_count', 0)}`",
        "",
        "| 包装维度〔工具测量〕 | 爆款组 (`n=" + str(v.get("count", 0)) + "`) | 基线组 (`n=" + str(b.get("count", 0)) + "`) |",
        "| --- | ---: | ---: |",
        f"| 主标题中位字数 | {v.get('median_title_chars', '-')} | {b.get('median_title_chars', '-')} |",
        f"| 去标签简介中位字数 | {v.get('median_caption_chars', '-')} | {b.get('median_caption_chars', '-')} |",
        f"| 中位话题标签数 | {v.get('median_hashtag_count', '-')} | {b.get('median_hashtag_count', '-')} |",
        f"| 含补充简介占比 | {round(float(v.get('extended_desc_rate') or 0.0) * 100, 1) if v.get('count') else '-'}% | {round(float(b.get('extended_desc_rate') or 0.0) * 100, 1) if b.get('count') else '-'}% |",
        f"| 含资源/CTA 线索占比 | {round(float(v.get('cta_cue_rate') or 0.0) * 100, 1) if v.get('count') else '-'}% | {round(float(b.get('cta_cue_rate') or 0.0) * 100, 1) if b.get('count') else '-'}% |",
        f"| 价格/成本锚点占比 | {round(float(v.get('price_anchor_rate') or 0.0) * 100, 1) if v.get('count') else '-'}% | {round(float(b.get('price_anchor_rate') or 0.0) * 100, 1) if b.get('count') else '-'}% |",
        f"| 权威/大厂实体占比 | {round(float(v.get('authority_rate') or 0.0) * 100, 1) if v.get('count') else '-'}% | {round(float(b.get('authority_rate') or 0.0) * 100, 1) if b.get('count') else '-'}% |",
        "",
        "### 标题公式命中与离群溢价〔工具测量〕",
        "| 标题公式 | 命中/分母 | 占比 | 均离群倍率 | 溢价 | 爆款数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for fs in title_desc_agg.get("formula_stats") or []:
        mo = f"{fs['mean_outlier_score']:.2f}x" if fs.get("mean_outlier_score") is not None else "-"
        lf = f"{fs['lift_vs_median']:+.2f}x" if fs.get("lift_vs_median") is not None else "-"
        lines.append(
            f"| {fs['formula']} | {fs['count']}/{fs['eligible_n']} | {round(fs['share'] * 100, 1)}% | {mo} | {lf} | {fs['viral_count']} |"
        )
    lines.append("")
    return "\n".join(lines)
