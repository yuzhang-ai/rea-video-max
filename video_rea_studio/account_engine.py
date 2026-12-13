"""Account Deconstruction (拆账号) sampling, cross-video DNA synthesis, and dual-output rendering.

Strictly enforces:
- Provenance separation (`〔工具测量〕` vs `〔Agent 判断〕` vs `〔混合〕`),
- Explicit denominators (`support_n / eligible_n`) and counterexample tracking on every DNA rule,
- Random/chance baseline references on every sync/alignment claim,
- Strict `HUMAN_ACCOUNT_ALLOWLIST` compliance in `out_dir/human/`.
"""

from __future__ import annotations

import contextlib
import html
import json
import math
import re
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from video_rea_studio.analyzer import HOOK_FORMULAS, PRODUCTION_LABEL_ZH
from video_rea_studio.config import resolve_chinese_font
from video_rea_studio.v2_schema import (
    HUMAN_ACCOUNT_ALLOWLIST,
    SCHEMA_VERSION,
    utc_now_iso,
)
from video_rea_studio.visuals import load_font

_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_DURATION_BUCKET_ORDER: tuple[str, ...] = ("<30s", "30s-1m", "1m-3m", "3m-7m", ">7m", "unknown")

_TITLE_FORMULA_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "数字量化",
        re.compile(
            r"(?:\d+(?:\.\d+)?\s*(?:步|个|条|分钟|秒|小时|天|万|亿|%|倍|款|种|套|大|层|元|块|k|K|x|X)|"
            r"TOP\s*\d+|前\d+|第\d+|[一二三四五六七八九十]+(?:步|招|个|大|层|分钟|小时))",
            re.IGNORECASE,
        ),
    ),
    (
        "流程全公开/教程",
        re.compile(
            r"(?:全公开|教程|流程|手把手|保姆级|实操|攻略|指南|工作流|workflow|从\s*0\s*到\s*1|"
            r"怎么[做用写拍剪]|如何[做用写拍剪]|拆解|源码|搭建|上手)",
            re.IGNORECASE,
        ),
    ),
    (
        "痛点反问/避坑",
        re.compile(
            r"(?:\?|？|为什么|凭什么|别再|千万别|踩坑|避坑|翻车|痛点|到底|真的吗|居然|竟然|还在用|后悔|坑)",
            re.IGNORECASE,
        ),
    ),
    (
        "工具/AI对比",
        re.compile(
            r"(?:\bAI\b|Agent|Claude|GPT|DeepSeek|Gemini|Blender|MCP|Remotion|Cursor|Codex|"
            r"工具|神器|对比|测评|横评|开源|模型|插件|写代码|自动化|Skill)",
            re.IGNORECASE,
        ),
    ),
    (
        "结果展示/实测",
        re.compile(
            r"(?:实测|亲测|效果|做出来|搞定|成品|案例|震撼|丝滑|全自动|一键|直接[做生出]|爆改|重做)",
            re.IGNORECASE,
        ),
    ),
)

_HOOK_FORMULA_ZH: dict[str, str] = {
    str(item["id"]): str(item["name_zh"]) for item in HOOK_FORMULAS
}

_ENDING_MODE_ZH: dict[str, str] = {
    "dry_voice_no_bgm": "纯干声去 BGM 收口",
    "bgm_full_outro": "BGM 全程托底收口",
    "bgm_partial_or_fade": "BGM 渐弱/半段收口",
    "pure_speech_no_bgm": "全程纯口播无 BGM",
    "music_off_or_silent": "纯画面/静默收口",
    "unknown": "未知收口模式",
}

_DIMENSION_ZH: dict[str, str] = {
    "structure": "结构",
    "hook": "钩子",
    "rhythm": "节奏",
    "visual_asset": "视觉资产",
    "audio": "声音",
    "topic": "选题",
}

_DIMENSION_COLOR: dict[str, str] = {
    "structure": "#a78bfa",
    "hook": "#f59e0b",
    "rhythm": "#38bdf8",
    "visual_asset": "#f43f5e",
    "audio": "#10b981",
    "topic": "#eab308",
}

_TIER_COLOR: dict[str, str] = {
    "viral_outlier": "#f43f5e",
    "above_median": "#a78bfa",
    "baseline": "#38bdf8",
    "underperform": "#64748b",
    "unscored": "#94a3b8",
}

_TIER_ZH: dict[str, str] = {
    "viral_outlier": "爆款 ≥2.0x",
    "above_median": "高于中位",
    "baseline": "中位基线",
    "underperform": "低于基线",
    "unscored": "无指标",
}


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _safe_int(val: Any) -> int | None:
    f = _safe_float(val)
    return round(f) if f is not None else None


def _safe_read_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {}


def _fmt_duration(seconds: float | None) -> str:
    if seconds is None or seconds <= 0:
        return "-"
    sec = round(float(seconds))
    if sec < 60:
        return f"{sec}s"
    m, s = divmod(sec, 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


def _as_dict(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


def _as_list(val: Any) -> list[Any]:
    return val if isinstance(val, list) else []


def _fmt_compact_int(val: float | None) -> str:
    if val is None:
        return "-"
    n = float(val)
    if n >= 100_000_000:
        return f"{n / 100_000_000:.1f}亿"
    if n >= 10_000:
        return f"{n / 10_000:.1f}万"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return f"{round(n)}"


def _normalize_hex(val: Any) -> str | None:
    s = str(val or "").strip().lower()
    if not s:
        return None
    if not s.startswith("#") and len(s) == 6:
        s = f"#{s}"
    return s if _HEX_COLOR_RE.match(s) else None


def _hex_to_rgb(hx: str) -> tuple[int, int, int]:
    h = hx.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _median_or_none(vals: list[float]) -> float | None:
    clean = [float(v) for v in vals if math.isfinite(float(v))]
    if not clean:
        return None
    return round(float(statistics.median(clean)), 2)


def _mean_or_none(vals: list[float]) -> float | None:
    clean = [float(v) for v in vals if math.isfinite(float(v))]
    if not clean:
        return None
    return round(sum(clean) / len(clean), 2)


def _parse_iso_dt(iso_str: Any) -> datetime | None:
    s = str(iso_str or "").strip()
    if not s:
        return None
    with contextlib.suppress(ValueError):
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    return None


def _classify_title_formulas(title: str) -> list[str]:
    clean = str(title or "").strip()
    if not clean:
        return []
    matched = [name for name, pat in _TITLE_FORMULA_RULES if pat.search(clean)]
    return matched if matched else ["其他/叙事型"]


# =============================================================================
# 1. Cost-Aware Stratified Sampling Plan
# =============================================================================


def build_sampling_plan(
    catalog: dict[str, Any],
    *,
    top_k: int = 3,
    median_k: int = 2,
    recent_k: int = 1,
    diversity_k: int = 1,
) -> dict[str, Any]:
    """Select a deduplicated, cost-aware sample combining outliers, median controls, recent, and diversity."""
    items = [it for it in (catalog.get("items") or []) if isinstance(it, dict)]
    coverage = _as_dict(catalog.get("coverage"))
    total_n = len(items)
    top_k = max(0, int(top_k))
    median_k = max(0, int(median_k))
    recent_k = max(0, int(recent_k))
    diversity_k = max(0, int(diversity_k))
    budget = top_k + median_k + recent_k + diversity_k

    scored_items = [it for it in items if _safe_float(it.get("outlier_score")) is not None]
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()

    def _vid(item: dict[str, Any], fallback_idx: int = 0) -> str:
        return str(item.get("video_id") or f"vid_{fallback_idx + 1:03d}")

    def _add(item: dict[str, Any], reason: str, rationale: str) -> bool:
        vid = _vid(item)
        if vid in selected_ids:
            return False
        selected_ids.add(vid)
        selected.append(
            {
                "rank": len(selected) + 1,
                "video_id": vid,
                "title": str(item.get("title") or vid),
                "url": item.get("url"),
                "local_run_dir": item.get("local_run_dir"),
                "local_video_path": item.get("local_video_path"),
                "duration_s": _safe_float(item.get("duration_s")),
                "duration_bucket": str(item.get("duration_bucket") or "unknown"),
                "publish_time": item.get("publish_time"),
                "engagement_primary": _safe_int(item.get("engagement_primary")),
                "outlier_score": _safe_float(item.get("outlier_score")),
                "performance_tier": str(item.get("performance_tier") or "unscored"),
                "selection_reason": reason,
                "rationale": rationale,
            }
        )
        return True

    if scored_items:
        # 1) Top outlier hits
        by_outlier = sorted(
            scored_items,
            key=lambda it: (
                -float(it["outlier_score"]),
                -(_safe_float(it.get("engagement_primary")) or 0.0),
                _vid(it),
            ),
        )
        added = 0
        for it in by_outlier:
            if added >= top_k:
                break
            score = float(it["outlier_score"])
            if _add(
                it,
                "top_outlier",
                f"爆款/高表现样本（离群倍率 {score:.2f}x，用于提取峰值增长机制）",
            ):
                added += 1

        # 2) Median baseline controls (closest to 1.0x)
        by_median = sorted(
            scored_items,
            key=lambda it: (
                abs(float(it["outlier_score"]) - 1.0),
                -(_safe_float(it.get("duration_s")) or 0.0),
                _vid(it),
            ),
        )
        added = 0
        for it in by_median:
            if added >= median_k:
                break
            score = float(it["outlier_score"])
            if _add(
                it,
                "median_baseline",
                f"中位对照组（离群倍率 {score:.2f}x，最接近账号常态 1.0x，用于反证爆款差异）",
            ):
                added += 1

        # 3) Recent latest video
        dated = [
            (dt, it)
            for it in items
            if _vid(it) not in selected_ids and (dt := _parse_iso_dt(it.get("publish_time"))) is not None
        ]
        dated.sort(key=lambda pair: (pair[0], _vid(pair[1])), reverse=True)
        added = 0
        for dt, it in dated:
            if added >= recent_k:
                break
            if _add(
                it,
                "recent_latest",
                f"最新发布样本（{dt.strftime('%Y-%m-%d')}，用于观察账号近期画风与选题演进）",
            ):
                added += 1

        # 4) Underrepresented duration_bucket diversity
        added = 0
        while added < diversity_k:
            remaining = [it for it in items if _vid(it) not in selected_ids]
            if not remaining:
                break
            bucket_counts: dict[str, int] = {}
            for s in selected:
                b = str(s["duration_bucket"])
                bucket_counts[b] = bucket_counts.get(b, 0) + 1
            remaining.sort(
                key=lambda it: (
                    1 if str(it.get("duration_bucket") or "unknown") == "unknown" else 0,
                    bucket_counts.get(str(it.get("duration_bucket") or "unknown"), 0),
                    -(_safe_float(it.get("outlier_score")) or 0.0),
                    _vid(it),
                )
            )
            chosen = remaining[0]
            bkt = str(chosen.get("duration_bucket") or "unknown")
            if _add(
                chosen,
                "format_diversity",
                f"时长结构补充样本（补齐 `{bkt}` 区间覆盖，避免单一时长偏差）",
            ):
                added += 1
        strategy = "stratified_outlier_control"
    else:
        # Offline / unscored fallback: preserve recent + duration/order diversity without duplicates.
        strategy = "offline_diversity_fallback"
        target_total = min(total_n, budget)
        dated = [
            (dt, it)
            for it in items
            if (dt := _parse_iso_dt(it.get("publish_time"))) is not None
        ]
        dated.sort(key=lambda pair: (pair[0], _vid(pair[1])), reverse=True)
        for dt, it in dated[:recent_k]:
            if len(selected) < target_total:
                _add(it, "recent_latest", f"离线目录最新样本（{dt.strftime('%Y-%m-%d')}）")

        # Spread across distinct duration_buckets first
        seen_buckets = {s["duration_bucket"] for s in selected}
        known_by_bucket: dict[str, list[dict[str, Any]]] = {}
        for it in items:
            if _vid(it) in selected_ids:
                continue
            bkt = str(it.get("duration_bucket") or "unknown")
            known_by_bucket.setdefault(bkt, []).append(it)

        for bkt in _DURATION_BUCKET_ORDER:
            if len(selected) >= target_total:
                break
            cands = known_by_bucket.get(bkt) or []
            if cands and bkt not in seen_buckets:
                _add(
                    cands[0],
                    "format_diversity",
                    f"离线无互动指标降级抽样：优先覆盖 `{bkt}` 时长档位",
                )
                seen_buckets.add(bkt)

        # Fill remaining budget using quantile spacing by duration (or catalog order if unknown)
        remaining = [it for it in items if _vid(it) not in selected_ids]
        if remaining and len(selected) < target_total:
            remaining.sort(
                key=lambda it: (
                    _safe_float(it.get("duration_s")) is None,
                    _safe_float(it.get("duration_s")) or 0.0,
                    _vid(it),
                )
            )
            need = target_total - len(selected)
            if need >= len(remaining):
                picks = remaining
            else:
                idxs = sorted(
                    {
                        round(i * (len(remaining) - 1) / max(1, need - 1))
                        if need > 1
                        else len(remaining) // 2
                        for i in range(need)
                    }
                )
                picks = [remaining[i] for i in idxs]
            for it in picks:
                _add(
                    it,
                    "format_diversity",
                    "离线无互动指标降级抽样：按时长分位/目录顺序均匀覆盖",
                )

    reason_counts: dict[str, int] = {}
    for row in selected:
        r = str(row["selection_reason"])
        reason_counts[r] = reason_counts.get(r, 0) + 1

    partial_note = (
        "目录本身为非全量快照（is_partial=true），"
        if coverage.get("is_partial")
        else ""
    )
    if scored_items:
        sampling_bias_note = (
            f"分母与抽样偏差说明〔工具测量〕：{partial_note}本次从 {total_n} 条目录样本"
            f"（其中 {len(scored_items)} 条具备可比互动指标）中按分层策略抽取 {len(selected)}/{total_n} 条进行深度拆解"
            f"（爆款 {reason_counts.get('top_outlier', 0)} + 中位对照 {reason_counts.get('median_baseline', 0)} "
            f"+ 近期 {reason_counts.get('recent_latest', 0)} + 时长补样 {reason_counts.get('format_diversity', 0)}）。"
            "该抽样刻意放大了高离群爆款比例以做对照组对比，因此深度样本均值不可直接等同于账号全量自然均值，"
            "解读规律时务必结合「支持率分母」与「爆款 vs 中位分拆数据」。"
        )
    else:
        sampling_bias_note = (
            f"分母与抽样偏差说明〔工具测量〕：{partial_note}目录共 {total_n} 条样本，均缺失公开互动指标"
            f"（offline/unscored），已降级按时长档位与顺序均匀抽取 {len(selected)}/{total_n} 条。"
            "因缺乏点赞/播放对照数据，本次抽样仅用于沉淀账号视觉与节奏共性，无法区分爆款与常态差异。"
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": utc_now_iso(),
        "strategy": strategy,
        "catalog_size": total_n,
        "scored_catalog_size": len(scored_items),
        "selected_count": len(selected),
        "targets": {
            "top_k": top_k,
            "median_k": median_k,
            "recent_k": recent_k,
            "diversity_k": diversity_k,
        },
        "reason_counts": reason_counts,
        "selected": selected,
        "sampling_bias_note": sampling_bias_note,
    }


# =============================================================================
# 2. Single-Video Run DNA Loader (v2 agent/*.json + v1 asset_pack/breakdown_tasks)
# =============================================================================


def _infer_ending_mode(
    duration_s: float | None,
    bgm_ratio: float | None,
    music_segments: list[Any],
    has_speech: bool,
    voice_segments: list[Any],
) -> str:
    if duration_s is None or duration_s <= 0:
        return "unknown"
    tail_len = min(max(5.0, duration_s * 0.10), 20.0)
    tail_start = max(0.0, duration_s - tail_len)

    def _seg_bounds(seg: Any) -> tuple[float | None, float | None]:
        if isinstance(seg, (list, tuple)) and len(seg) >= 2:
            return _safe_float(seg[0]), _safe_float(seg[1])
        if isinstance(seg, dict):
            iv = _as_dict(seg.get("interval"))
            a = _safe_float(
                seg.get("start_s")
                if seg.get("start_s") is not None
                else seg.get("start")
                if seg.get("start") is not None
                else iv.get("start_s")
            )
            b = _safe_float(
                seg.get("end_s")
                if seg.get("end_s") is not None
                else seg.get("end")
                if seg.get("end") is not None
                else iv.get("end_s")
            )
            return a, b
        return None, None

    tail_music = 0.0
    for seg in music_segments:
        a, b = _seg_bounds(seg)
        if a is not None and b is not None and b > a:
            tail_music += max(0.0, min(duration_s, b) - max(tail_start, a))
    tail_music_ratio = tail_music / max(0.1, tail_len)

    tail_voice = 0.0
    for seg in voice_segments:
        a, b = _seg_bounds(seg)
        if a is not None and b is not None and b > a:
            tail_voice += max(0.0, min(duration_s, b) - max(tail_start, a))

    voice_in_tail = tail_voice >= 0.8 or (has_speech and not voice_segments)
    if bgm_ratio is not None and bgm_ratio < 0.03 and tail_music_ratio < 0.05:
        return "pure_speech_no_bgm" if has_speech else "music_off_or_silent"
    if music_segments:
        if voice_in_tail and tail_music_ratio < 0.15 and (bgm_ratio is None or bgm_ratio >= 0.08):
            return "dry_voice_no_bgm"
        if tail_music_ratio >= 0.55:
            return "bgm_full_outro"
        if tail_music_ratio > 0.05:
            return "bgm_partial_or_fade"
        return "dry_voice_no_bgm" if voice_in_tail else "music_off_or_silent"
    if bgm_ratio is not None and bgm_ratio >= 0.5:
        return "bgm_full_outro"
    return "unknown"


def _extract_palette_hexes(raw_palette: Any) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    if not isinstance(raw_palette, list):
        return out
    for item in raw_palette:
        hx = _normalize_hex(item.get("hex") if isinstance(item, dict) else item)
        if hx and hx not in seen:
            seen.add(hx)
            out.append(hx)
    return out[:8]


def _top_keys_from_counts(counts: Any, *, exclude: set[str] | None = None, limit: int = 5) -> list[str]:
    excl = exclude or set()
    if isinstance(counts, list):
        out: list[str] = []
        for item in counts:
            val = str(item.get("type") or item.get("name") or item if isinstance(item, dict) else item).strip()
            if val and val not in excl and val not in out:
                out.append(val)
        return out[:limit]
    if isinstance(counts, dict):
        pairs = [
            (str(k).strip(), _safe_float(v) or 0.0)
            for k, v in counts.items()
            if str(k).strip() and str(k).strip() not in excl and (_safe_float(v) or 0.0) > 0
        ]
        pairs.sort(key=lambda kv: (-kv[1], kv[0]))
        return [k for k, _ in pairs[:limit]]
    return []


def _extract_curve_values(curve: Any) -> list[float]:
    if not isinstance(curve, list):
        return []
    out: list[float] = []
    for pt in curve:
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            val = _safe_float(pt[1])
        elif isinstance(pt, dict):
            val = _safe_float(pt.get("value") if pt.get("value") is not None else pt.get("y"))
        else:
            val = _safe_float(pt)
        if val is not None:
            out.append(val)
    return out


def _estimate_bpm_from_beats(beats: Any) -> float | None:
    if not isinstance(beats, list) or len(beats) < 4:
        return None
    ts = sorted(v for raw in beats if (v := _safe_float(raw)) is not None and v >= 0.0)
    if len(ts) < 4:
        return None
    gaps = [ts[i + 1] - ts[i] for i in range(len(ts) - 1) if 0.2 <= (ts[i + 1] - ts[i]) <= 2.0]
    if len(gaps) < 3:
        return None
    med_gap = float(statistics.median(gaps))
    if med_gap <= 0.0:
        return None
    return round(60.0 / med_gap, 1)


def _format_musical_key(val: Any) -> str | None:
    if isinstance(val, dict):
        tonic = str(val.get("tonic") or val.get("key") or "").strip()
        mode = str(val.get("mode") or "").strip()
        combined = f"{tonic} {mode}".strip()
        return combined or None
    s = str(val or "").strip()
    return s or None


def _music_ratio_from_segments(music_segments: list[Any], duration_s: float | None) -> float | None:
    if duration_s is None or duration_s <= 0.0 or not isinstance(music_segments, list):
        return None
    spans: list[tuple[float, float]] = []
    for seg in music_segments:
        a: float | None = None
        b: float | None = None
        if isinstance(seg, (list, tuple)) and len(seg) >= 2:
            a, b = _safe_float(seg[0]), _safe_float(seg[1])
        elif isinstance(seg, dict):
            a = _safe_float(seg.get("start_s") if seg.get("start_s") is not None else seg.get("start"))
            b = _safe_float(seg.get("end_s") if seg.get("end_s") is not None else seg.get("end"))
        if a is not None and b is not None and b > a:
            lo = max(0.0, min(duration_s, a))
            hi = max(0.0, min(duration_s, b))
            if hi > lo:
                spans.append((lo, hi))
    if not spans:
        return 0.0
    spans.sort()
    merged_dur = 0.0
    cur_a, cur_b = spans[0]
    for a, b in spans[1:]:
        if a <= cur_b:
            cur_b = max(cur_b, b)
        else:
            merged_dur += cur_b - cur_a
            cur_a, cur_b = a, b
    merged_dur += cur_b - cur_a
    return round(max(0.0, min(1.0, merged_dur / duration_s)), 3)


def _normalize_v2_ending_mode(
    raw_mode: str,
    *,
    has_speech: bool,
    bgm_ratio: float | None,
) -> str:
    mode = raw_mode.strip()
    if mode in _ENDING_MODE_ZH:
        return mode
    if mode == "ends_with_video":
        return "bgm_full_outro"
    if mode == "cuts_before_end":
        return "dry_voice_no_bgm" if has_speech else "bgm_partial_or_fade"
    if mode == "silent_outro":
        if bgm_ratio is not None and bgm_ratio < 0.03:
            return "pure_speech_no_bgm" if has_speech else "music_off_or_silent"
        return "dry_voice_no_bgm" if has_speech else "music_off_or_silent"
    return mode or "unknown"


def _extract_rehook_interval(
    rehooks: list[Any],
    duration_s: float | None,
    explicit_interval: Any = None,
) -> float | None:
    exp = _safe_float(explicit_interval)
    if exp is not None and exp > 0:
        return round(exp, 1)
    if not rehooks:
        return None
    dur_limit = _safe_float(duration_s)
    if dur_limit is not None and dur_limit <= 0.0:
        dur_limit = None
    ts: list[float] = []
    for rh in rehooks:
        if isinstance(rh, dict):
            raw_t = (
                rh.get("t")
                if rh.get("t") is not None
                else rh.get("timestamp_s")
                if rh.get("timestamp_s") is not None
                else rh.get("start_s")
            )
            t = _safe_float(raw_t)
        else:
            t = _safe_float(rh)
        if t is None or t < 0.0:
            continue
        if dur_limit is not None and t > dur_limit:
            continue
        ts.append(t)
    if len(ts) < 2:
        return None
    ts.sort()
    dedup: list[float] = [ts[0]]
    for val in ts[1:]:
        if (val - dedup[-1]) > (0.05 + 1e-9):
            dedup.append(val)
    if len(dedup) < 2:
        return None
    deltas = [dedup[i + 1] - dedup[i] for i in range(len(dedup) - 1)]
    return round(float(statistics.median(deltas)), 1)


def load_analyzed_run_summary(
    run_dir: Path,
    *,
    catalog_item: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Read a completed v2 (`agent/*.json`) and/or v1 (`asset_pack.json` + `breakdown_tasks.json`) run."""
    rdir = Path(run_dir).expanduser()
    agent_dir = rdir / "agent"
    v2_struct = _safe_read_json_dict(agent_dir / "structure_blueprint.json")
    v2_perf = _safe_read_json_dict(agent_dir / "performance_timeline.json")
    v2_assets = _safe_read_json_dict(agent_dir / "assets_manifest.json")
    v1_pack = _safe_read_json_dict(rdir / "asset_pack.json")
    v1_tasks = _safe_read_json_dict(rdir / "breakdown_tasks.json")
    pmeta = _safe_read_json_dict(rdir / "platform_meta.json")
    scenes_data = _safe_read_json_dict(rdir / "rea" / "frames" / "scenes.json")
    rea_breakdown = _safe_read_json_dict(rdir / "rea" / "breakdown.json")
    cat = catalog_item if isinstance(catalog_item, dict) else {}

    has_v2 = bool(v2_struct or v2_perf or v2_assets)
    has_v1 = bool(v1_pack or v1_tasks)
    schema_format = "mixed" if (has_v2 and has_v1) else ("v2" if has_v2 else ("v1" if has_v1 else "minimal"))

    v2_env = (
        _as_dict(v2_struct.get("run_envelope"))
        or _as_dict(v2_perf.get("run_envelope"))
        or _as_dict(v2_assets.get("run_envelope"))
    )
    v2_assets_run = _as_dict(v2_assets.get("run"))
    v2_assets_sum = _as_dict(v2_assets.get("summary"))
    v2_audio_prov = _as_dict(v2_assets.get("audio_provenance"))
    v2_audio_music = _as_dict(v2_audio_prov.get("music"))
    v2_perf_sum = (
        _as_dict(v2_perf.get("summary"))
        or _as_dict(v2_perf.get("metrics"))
        or _as_dict(v2_perf.get("global_metrics"))
    )
    v2_rhythm = _as_dict(v2_perf.get("rhythm_tracks_v2"))
    v2_tracks = _as_dict(v2_perf.get("tracks"))
    v2_av_pairs = _as_dict(_as_dict(v2_perf.get("av_associations")).get("pairs"))
    v2_open_hook = _as_dict(v2_struct.get("opening_hook"))
    v2_open_hook_vis = _as_dict(v2_open_hook.get("visual_track"))
    v2_open_hook_aj = _as_dict(v2_open_hook.get("agent_judgment"))
    v2_open_hook_win3 = _as_dict(_as_dict(v2_open_hook.get("windows")).get("0_3s"))
    v2_end_forensics = _as_dict(v2_struct.get("ending_forensics"))
    v2_stage2 = _as_dict(v2_struct.get("stage2_constraints"))
    v2_human_feel = _as_dict(v2_struct.get("human_feel"))
    v2_rhythm_rules = _as_dict(v2_struct.get("rhythm_rules"))
    v2_prod_notes = _as_dict(v2_struct.get("production_notes"))
    v2_struct_aj = _as_dict(v2_struct.get("agent_judgment"))

    rea_audio = _as_dict(rea_breakdown.get("audio"))
    rea_music = _as_dict(rea_audio.get("music"))

    v1_ingest = _as_dict(v1_pack.get("ingest"))
    v1_pacing = _as_dict(v1_pack.get("pacing_profile"))
    v1_audio = _as_dict(v1_pack.get("audio_profile"))
    v1_hook = _as_dict(v1_pack.get("hook_forensics"))
    v1_copy = _as_dict(v1_pack.get("copywriting_pack"))
    v1_prov = _as_dict(v1_pack.get("provenance"))
    v1_tmeta = _as_dict(v1_tasks.get("meta"))
    v1_four = _as_dict(v1_tasks.get("four_layer_measured"))
    v1_four_vis = _as_dict(v1_four.get("visual"))
    v1_four_snd = _as_dict(v1_four.get("sound"))
    v1_four_mot = _as_dict(v1_four.get("motion"))
    v1_pnotes = _as_dict(v1_tasks.get("production_notes"))

    video_id = str(
        cat.get("video_id")
        or pmeta.get("video_id")
        or v2_struct.get("media_id")
        or v2_perf.get("media_id")
        or v2_assets.get("media_id")
        or v2_env.get("media_id")
        or v2_assets_run.get("media_id")
        or rdir.name
    ).strip()

    title = str(
        cat.get("title")
        or pmeta.get("title")
        or v2_struct.get("title")
        or v2_perf.get("title")
        or v2_assets.get("title")
        or v2_env.get("title")
        or v2_assets_run.get("title")
        or v1_tmeta.get("title")
        or rdir.name
    ).strip()

    duration_s = _safe_float(
        v2_perf.get("duration_s")
        or v2_struct.get("duration_s")
        or v2_assets.get("duration_s")
        or v2_env.get("duration_s")
        or v2_rhythm.get("duration")
        or v2_assets_run.get("duration_s")
        or v1_tmeta.get("duration_s")
        or v1_pacing.get("total_duration")
        or v1_audio.get("duration")
        or v1_ingest.get("duration")
        or rea_audio.get("duration")
        or cat.get("duration_s")
    )

    outlier_score = _safe_float(cat.get("outlier_score"))
    performance_tier = str(cat.get("performance_tier") or "unscored")

    # Pacing metrics
    cuts_per_min = _safe_float(
        v2_perf_sum.get("cuts_per_min")
        if v2_perf_sum.get("cuts_per_min") is not None
        else v2_perf_sum.get("cuts_per_minute")
        if v2_perf_sum.get("cuts_per_minute") is not None
        else v2_perf.get("cuts_per_min")
        if v2_perf.get("cuts_per_min") is not None
        else v1_pacing.get("cuts_per_minute")
    )
    if cuts_per_min is None and duration_s is not None and duration_s > 0.0:
        if isinstance(v2_rhythm.get("cuts"), list):
            cuts_per_min = len(v2_rhythm["cuts"]) / (duration_s / 60.0)
        elif isinstance(v2_perf.get("shot_performances"), list) and v2_perf["shot_performances"]:
            cuts_per_min = max(0, len(v2_perf["shot_performances"]) - 1) / (duration_s / 60.0)
    if cuts_per_min is not None:
        cuts_per_min = round(cuts_per_min, 1)

    visual_change_per_min = _safe_float(
        v2_perf_sum.get("visual_change_per_min")
        if v2_perf_sum.get("visual_change_per_min") is not None
        else v2_perf_sum.get("visual_changes_per_min")
        if v2_perf_sum.get("visual_changes_per_min") is not None
        else v2_perf.get("visual_change_per_min")
    )
    if visual_change_per_min is None:
        v_curve = (
            v2_rhythm.get("visual_change_curve")
            or v2_tracks.get("visual_change_curve")
            or v2_perf.get("visual_change_curve")
        )
        clean_v = _extract_curve_values(v_curve)
        if clean_v:
            visual_change_per_min = round(sum(clean_v) / len(clean_v), 1)
    if visual_change_per_min is None and cuts_per_min is not None:
        visual_change_per_min = cuts_per_min
    elif visual_change_per_min is not None:
        visual_change_per_min = round(visual_change_per_min, 1)

    cpm = _safe_float(
        v2_perf_sum.get("cpm")
        if v2_perf_sum.get("cpm") is not None
        else v2_perf_sum.get("chars_per_min")
        if v2_perf_sum.get("chars_per_min") is not None
        else v2_perf_sum.get("chars_per_minute")
        if v2_perf_sum.get("chars_per_minute") is not None
        else v2_perf.get("cpm")
        if v2_perf.get("cpm") is not None
        else v1_copy.get("chars_per_minute")
    )
    if cpm is None:
        sr_vals = _extract_curve_values(v2_rhythm.get("speech_rate_curve"))
        if sr_vals:
            cpm = sum(sr_vals) / len(sr_vals)
        elif isinstance(v2_stage2.get("target_cpm_range"), list) and len(v2_stage2["target_cpm_range"]) >= 2:
            lo_c = _safe_float(v2_stage2["target_cpm_range"][0])
            hi_c = _safe_float(v2_stage2["target_cpm_range"][1])
            if lo_c is not None and hi_c is not None:
                cpm = (lo_c + hi_c) / 2.0
    if cpm is not None:
        cpm = round(cpm, 1)

    # Audio metrics
    raw_bgm = (
        v2_perf_sum.get("bgm_ratio")
        if v2_perf_sum.get("bgm_ratio") is not None
        else v2_perf_sum.get("music_ratio")
        if v2_perf_sum.get("music_ratio") is not None
        else v2_perf_sum.get("music_ratio_pct")
        if v2_perf_sum.get("music_ratio_pct") is not None
        else v2_perf.get("bgm_ratio")
        if v2_perf.get("bgm_ratio") is not None
        else v2_stage2.get("bgm_duty_cycle_pct")
        if v2_stage2.get("bgm_duty_cycle_pct") is not None
        else v1_four_snd.get("music_ratio_pct")
        if v1_four_snd.get("music_ratio_pct") is not None
        else v1_audio.get("music_ratio")
        if v1_audio.get("music_ratio") is not None
        else rea_music.get("ratio")
    )
    bgm_ratio = _safe_float(raw_bgm)
    if bgm_ratio is not None:
        if bgm_ratio > 1.0:
            bgm_ratio = bgm_ratio / 100.0
        bgm_ratio = round(max(0.0, min(1.0, bgm_ratio)), 3)
    elif isinstance(v2_rhythm.get("music_segments"), list):
        bgm_ratio = _music_ratio_from_segments(v2_rhythm["music_segments"], duration_s)

    bpm: float | None = None
    for bpm_cand in (
        v2_perf_sum.get("bpm"),
        v2_perf_sum.get("tempo_bpm"),
        v2_perf.get("bpm"),
        v2_perf.get("tempo_bpm"),
        v2_audio_prov.get("tempo_bpm"),
        v2_audio_prov.get("bpm"),
        v2_audio_music.get("tempo_bpm"),
        v2_audio_music.get("bpm"),
        v2_rhythm.get("tempo_bpm"),
        v2_rhythm.get("bpm"),
        v1_four_snd.get("tempo_bpm"),
        v1_audio.get("tempo_bpm"),
        rea_audio.get("tempo_bpm"),
        rea_music.get("tempo_bpm"),
    ):
        val = _safe_float(bpm_cand)
        if val is not None and val > 0.0:
            bpm = round(val, 1)
            break
    if bpm is None:
        bpm = _estimate_bpm_from_beats(v2_rhythm.get("beats"))

    musical_key: str | None = None
    for key_cand in (
        v2_perf_sum.get("musical_key"),
        v2_perf.get("musical_key"),
        v2_audio_prov.get("musical_key"),
        v2_audio_music.get("musical_key"),
        v2_audio_music.get("key"),
        v1_four_snd.get("musical_key"),
        v1_audio.get("musical_key"),
        rea_music.get("key"),
    ):
        formatted_key = _format_musical_key(key_cand)
        if formatted_key:
            musical_key = formatted_key
            break

    # Sentence sync excess over random chance baseline
    v2_sent_pair = _as_dict(v2_av_pairs.get("visual_change_to_sentence_start"))
    _sent_sample_n = _safe_int(v2_sent_pair.get("sample_n"))
    _sent_target_n = _safe_int(v2_sent_pair.get("target_n"))
    v2_sent_pair_excess = (
        v2_sent_pair.get("excess_pct")
        if (_sent_sample_n is None or _sent_sample_n > 0)
        and (_sent_target_n is None or _sent_target_n > 0)
        else None
    )

    sync_excess: float | None = None
    for cand in (
        v2_perf_sum.get("sentence_sync_excess_pct"),
        v2_perf.get("sentence_sync_excess_pct"),
        v2_sent_pair_excess,
        ((v2_perf.get("speech_sync") or {}).get("sentence_sync") or {}).get("lift_pct")
        if isinstance(v2_perf.get("speech_sync"), dict)
        else None,
        ((v2_perf.get("alignment_sync") or {}).get("sentence_sync") or {}).get("lift_pct")
        if isinstance(v2_perf.get("alignment_sync"), dict)
        else None,
        ((v2_perf.get("sync_metrics") or {}).get("sentence_sync") or {}).get("excess_pct")
        if isinstance(v2_perf.get("sync_metrics"), dict)
        else None,
        ((v1_four_mot.get("speech_sync") or {}).get("sentence_sync") or {}).get("lift_pct")
        if isinstance(v1_four_mot.get("speech_sync"), dict)
        else None,
    ):
        val = _safe_float(cand)
        if val is not None:
            sync_excess = round(val, 1)
            break

    # Hook & structure metrics
    v2_hook = _as_dict(v2_struct.get("hook"))
    v2_hook_w3 = _as_dict(v2_hook.get("window_3s"))
    v1_hook_w3 = _as_dict(v1_hook.get("window_3s"))
    v2_hook_review = _as_dict(v2_struct_aj.get("hook_review"))

    hook_formula_agent = (
        v2_open_hook_aj.get("formula_id")
        or v2_hook_review.get("formula_id")
        or v2_hook.get("agent_formula")
        or v2_struct.get("hook_formula")
        or v1_hook.get("agent_formula")
    )
    hook_formula_cand = v2_hook.get("candidate_formula") or v1_hook.get("candidate_formula")
    hook_formula_raw = hook_formula_agent or v2_hook.get("formula") or hook_formula_cand
    hook_formula = str(hook_formula_raw).strip() if hook_formula_raw else None

    hook_0_3s_cuts = _safe_int(
        v2_open_hook_vis.get("cuts_0_3s")
        if v2_open_hook_vis.get("cuts_0_3s") is not None
        else v2_open_hook_win3.get("cuts_0_3s")
        if v2_open_hook_win3.get("cuts_0_3s") is not None
        else v2_open_hook_win3.get("cut_count")
        if v2_open_hook_win3.get("cut_count") is not None
        else v2_hook.get("cuts_0_3s")
        if v2_hook.get("cuts_0_3s") is not None
        else v2_hook_w3.get("cut_count")
        if v2_hook_w3.get("cut_count") is not None
        else v2_struct.get("hook_0_3s_cuts")
        if v2_struct.get("hook_0_3s_cuts") is not None
        else v1_hook_w3.get("cut_count")
    )
    if hook_0_3s_cuts is None and isinstance(v2_rhythm.get("cuts"), list):
        w3_end = _safe_float(v2_open_hook_win3.get("end_s"))
        if w3_end is None or w3_end <= 0.0:
            w3_end = 3.0
        hook_0_3s_cuts = sum(
            1 for c in v2_rhythm["cuts"] if (fc := _safe_float(c)) is not None and 0.0 <= fc <= w3_end
        )

    raw_skel: Any = (
        v2_struct_aj.get("structure_skeleton")
        if v2_struct_aj.get("structure_skeleton") is not None
        else v2_struct.get("structure_skeleton")
        if v2_struct.get("structure_skeleton") is not None
        else v2_struct.get("skeleton")
        if v2_struct.get("skeleton") is not None
        else v1_tasks.get("structure_skeleton")
    )
    skel_reviewed = False
    if isinstance(raw_skel, dict):
        skel_reviewed = bool(raw_skel.get("reviewed"))
        structure_skeleton = str(raw_skel.get("value") or "").strip()
    else:
        structure_skeleton = str(raw_skel or "").strip()

    raw_segments: list[Any] = (
        _as_list(v2_struct_aj.get("segments"))
        or _as_list(v2_struct.get("segments"))
        or _as_list(v1_tasks.get("segments"))
    )
    segment_count = len(raw_segments)

    raw_rehooks: list[Any] = (
        _as_list(v2_struct_aj.get("rehooks"))
        or _as_list(v2_struct.get("rehooks"))
        or _as_list(v1_tasks.get("rehooks"))
    )
    v2_rh_sum = _as_dict(v2_struct.get("rehook_summary"))
    rehook_interval_s = _extract_rehook_interval(
        raw_rehooks,
        duration_s,
        explicit_interval=(
            v2_struct.get("rehook_interval_s")
            or v2_struct.get("rehook_cadence_s")
            or v2_rh_sum.get("avg_interval_s")
            or v2_rh_sum.get("median_interval_s")
        ),
    )

    # Ending mode
    v2_ending_obj = _as_dict(v2_struct.get("ending"))
    explicit_ending = (
        v2_struct.get("ending_mode")
        or v2_ending_obj.get("mode")
        or v2_perf_sum.get("ending_mode")
        or v2_perf.get("ending_mode")
    )
    has_speech = bool(
        v1_copy.get("has_speech")
        or v1_audio.get("voice_present")
        or v2_human_feel.get("has_speech")
        or (cpm is not None and cpm > 0.0)
    )
    if explicit_ending and str(explicit_ending).strip():
        ending_mode = str(explicit_ending).strip()
    else:
        music_segs = list(v1_audio.get("music_segments") or [])
        if not music_segs and isinstance(v2_rhythm.get("music_segments"), list):
            music_segs = list(v2_rhythm["music_segments"])
        if not music_segs and isinstance(v2_tracks.get("music_and_beats"), dict):
            mb = v2_tracks["music_and_beats"]
            music_segs = list(mb.get("music_segments") or mb.get("segments") or [])
        voice_segs = list((v1_audio.get("rea_raw_voice") or {}).get("segments") or [])
        if not voice_segs:
            voice_segs = list(v1_copy.get("timestamped_lines") or [])
        if not voice_segs and isinstance(v2_struct.get("timeline_context"), list):
            voice_segs = list(v2_struct["timeline_context"])
        inferred_end = _infer_ending_mode(duration_s, bgm_ratio, music_segs, has_speech, voice_segs)
        if inferred_end != "unknown":
            ending_mode = inferred_end
        elif v2_end_forensics.get("music_ending_mode"):
            ending_mode = _normalize_v2_ending_mode(
                str(v2_end_forensics["music_ending_mode"]),
                has_speech=has_speech,
                bgm_ratio=bgm_ratio,
            )
        else:
            ending_mode = "unknown"

    # Dominant production label + provenance
    dominant_label: str | None = None
    prod_source = "unknown"
    if v2_assets.get("dominant_production_label"):
        dominant_label = str(v2_assets["dominant_production_label"]).strip()
        prod_source = str(v2_assets.get("production_source") or "tool_signal")
    else:
        mix_candidates = (
            v2_assets.get("production_mix")
            or v1_four_vis.get("production_mix")
            or (v1_pacing.get("reviewed_production_mix") if v1_prov.get("has_agent_review") else None)
            or v1_pacing.get("signal_production_mix")
            or []
        )
        if isinstance(mix_candidates, list) and mix_candidates:
            best_mix = max(
                (m for m in mix_candidates if isinstance(m, dict)),
                key=lambda m: _safe_float(m.get("ratio") or m.get("seconds") or 0.0) or 0.0,
                default=None,
            )
            if best_mix:
                dominant_label = str(
                    best_mix.get("label") or best_mix.get("label_zh") or ""
                ).strip() or None
                prod_source = (
                    "agent_review"
                    if (v1_prov.get("has_agent_review") or v1_four_vis.get("review_applied"))
                    else "tool_signal"
                )
    if dominant_label is None and isinstance(v2_perf.get("shot_performances"), list):
        label_dur: dict[str, float] = {}
        for sp in v2_perf["shot_performances"]:
            if not isinstance(sp, dict):
                continue
            lbl = str(sp.get("production_label") or "").strip()
            if not lbl or lbl == "unknown":
                continue
            iv = _as_dict(sp.get("interval"))
            dur_w = _safe_float(iv.get("duration_s")) or 1.0
            label_dur[lbl] = label_dur.get(lbl, 0.0) + max(0.01, dur_w)
        if label_dur:
            dominant_label = max(label_dur.items(), key=lambda kv: (kv[1], kv[0]))[0]
            prod_source = "agent_review" if v2_assets.get("review_applied") else "tool_signal"
    if dominant_label is None and isinstance(v2_assets.get("template_clusters"), list):
        tpl_dur: dict[str, float] = {}
        for tc in v2_assets["template_clusters"]:
            if not isinstance(tc, dict):
                continue
            lbl = str(tc.get("production_label") or "").strip()
            if not lbl or lbl == "unknown":
                continue
            dur_w = (
                _safe_float(tc.get("total_duration_s"))
                or _safe_float(tc.get("occurrence_count"))
                or 1.0
            )
            tpl_dur[lbl] = tpl_dur.get(lbl, 0.0) + max(0.01, dur_w)
        if tpl_dur:
            dominant_label = max(tpl_dur.items(), key=lambda kv: (kv[1], kv[0]))[0]
            prod_source = "agent_review" if v2_assets.get("review_applied") else "tool_signal"

    # Template count
    template_count_raw = (
        v2_assets.get("template_count")
        if v2_assets.get("template_count") is not None
        else v2_assets_sum.get("template_count")
        if v2_assets_sum.get("template_count") is not None
        else len(v2_assets["template_clusters"])
        if isinstance(v2_assets.get("template_clusters"), list)
        else len(v2_assets["templates"])
        if isinstance(v2_assets.get("templates"), list)
        else v1_four_vis.get("rendered_scene_count")
        if v1_four_vis.get("rendered_scene_count") is not None
        else len(scenes_data.get("scenes") or [])
        if isinstance(scenes_data.get("scenes"), list) and scenes_data.get("scenes")
        else 0
    )
    template_count = max(0, _safe_int(template_count_raw) or 0)

    # Palette
    top_palette = (
        _extract_palette_hexes(v2_assets.get("top_palette"))
        or _extract_palette_hexes(v2_assets.get("palette"))
        or _extract_palette_hexes(v2_assets.get("color_palette"))
        or _extract_palette_hexes(v1_four_vis.get("top_palette"))
    )
    if not top_palette and isinstance(v2_assets.get("template_clusters"), list):
        pal_weights: dict[str, float] = {}
        for tc in v2_assets["template_clusters"]:
            if not isinstance(tc, dict):
                continue
            base_w = (
                _safe_float(tc.get("total_duration_s"))
                or _safe_float(tc.get("occurrence_count"))
                or 1.0
            )
            raw_dom = tc.get("dominant_palette") or _as_dict(tc.get("recreation_refs")).get(
                "dominant_palette"
            )
            for rank_i, pal_hx in enumerate(_extract_palette_hexes(raw_dom)):
                pal_weights[pal_hx] = pal_weights.get(pal_hx, 0.0) + max(0.1, base_w) / (rank_i + 1)
        if pal_weights:
            top_palette = [k for k, _ in sorted(pal_weights.items(), key=lambda kv: (-kv[1], kv[0]))[:8]]
    if not top_palette and isinstance(scenes_data.get("scenes"), list):
        weights: dict[str, float] = {}
        for sc in scenes_data["scenes"]:
            meas = sc.get("measure") if isinstance(sc, dict) else None
            if not isinstance(meas, dict):
                continue
            for col in meas.get("colours") or []:
                if isinstance(col, dict):
                    hx = _normalize_hex(col.get("hex"))
                    if hx:
                        weights[hx] = weights.get(hx, 0.0) + (_safe_float(col.get("share")) or 0.1)
        top_palette = [k for k, _ in sorted(weights.items(), key=lambda kv: -kv[1])[:8]]

    # Transitions
    top_transitions = (
        _top_keys_from_counts(v2_assets.get("top_transitions"), exclude={"start"})
        or _top_keys_from_counts(v2_perf_sum.get("transitions"), exclude={"start"})
        or _top_keys_from_counts(v2_perf.get("transition_counts"), exclude={"start"})
        or _top_keys_from_counts(v1_four_mot.get("transitions"), exclude={"start"})
    )
    if not top_transitions and isinstance(v1_pack.get("shots"), list):
        tr_counts: dict[str, int] = {}
        for sh in v1_pack["shots"]:
            if isinstance(sh, dict):
                tr = str(sh.get("transition_in") or "cut").strip()
                if tr and tr != "start":
                    tr_counts[tr] = tr_counts.get(tr, 0) + 1
        top_transitions = _top_keys_from_counts(tr_counts, exclude={"start"})

    # SFX types
    top_sfx_types = (
        _top_keys_from_counts(v2_assets.get("top_sfx_types"))
        or _top_keys_from_counts(v2_assets.get("sfx_by_type"))
        or _top_keys_from_counts(v2_perf_sum.get("sfx_by_type"))
        or _top_keys_from_counts(v1_four_snd.get("sfx_by_type"))
    )
    if not top_sfx_types and isinstance(v2_assets.get("sfx_motifs"), list):
        motif_counts: dict[str, int] = {}
        for mf in v2_assets["sfx_motifs"]:
            if isinstance(mf, dict):
                st = str(mf.get("sfx_type") or mf.get("type") or "").strip()
                if st:
                    occ = _safe_int(
                        mf.get("occurrence_count")
                        if mf.get("occurrence_count") is not None
                        else mf.get("count")
                    )
                    motif_counts[st] = motif_counts.get(st, 0) + max(1, occ or 1)
        top_sfx_types = _top_keys_from_counts(motif_counts)
    if not top_sfx_types and isinstance(v2_rhythm.get("sfx_events"), list):
        r_sfx_counts: dict[str, int] = {}
        for ev in v2_rhythm["sfx_events"]:
            if isinstance(ev, dict):
                st = str(ev.get("type") or "").strip()
                if st:
                    r_sfx_counts[st] = r_sfx_counts.get(st, 0) + 1
        top_sfx_types = _top_keys_from_counts(r_sfx_counts)
    if not top_sfx_types and isinstance(v1_audio.get("sfx_events"), list):
        sfx_counts: dict[str, int] = {}
        for ev in v1_audio["sfx_events"]:
            if isinstance(ev, dict):
                st = str(ev.get("type") or "").strip()
                if st:
                    sfx_counts[st] = sfx_counts.get(st, 0) + 1
        top_sfx_types = _top_keys_from_counts(sfx_counts)

    # Effect names
    effect_names: list[str] = []
    seen_eff: set[str] = set()
    raw_effects = (
        v2_assets.get("effect_names")
        or v2_assets.get("effect_library")
        or v2_assets.get("effects")
        or v2_struct_aj.get("effect_library")
        or v2_prod_notes.get("effect_library_entries")
        or v1_pnotes.get("effect_library_entries")
        or []
    )
    if isinstance(raw_effects, list):
        for eff in raw_effects:
            name = (
                str(eff.get("name") or eff.get("title") or eff.get("label") or "").strip()
                if isinstance(eff, dict)
                else str(eff or "").strip()
            )
            if name and name not in seen_eff:
                seen_eff.add(name)
                effect_names.append(name)

    v2_end_aj = _as_dict(v2_end_forensics.get("agent_judgment"))
    v2_end_review = _as_dict(v2_struct_aj.get("ending_review"))
    has_agent_review = bool(
        v1_prov.get("has_agent_review")
        or v2_struct_aj.get("review_applied")
        or v2_struct.get("reviewed")
        or v2_struct.get("review_applied")
        or v2_assets.get("review_applied")
        or skel_reviewed
        or bool(structure_skeleton)
        or segment_count > 0
        or bool(raw_rehooks)
        or bool(hook_formula_agent)
        or v2_open_hook_aj.get("reviewed")
        or v2_hook_review.get("reviewed")
        or v2_end_aj.get("reviewed")
        or v2_end_review.get("reviewed")
        or v2_rhythm_rules.get("reviewed")
        or v2_prod_notes.get("reviewed")
    )

    return {
        "video_id": video_id,
        "run_dir": rdir.as_posix(),
        "title": title,
        "duration_s": round(duration_s, 2) if duration_s is not None else None,
        "outlier_score": outlier_score,
        "performance_tier": performance_tier,
        "cuts_per_min": cuts_per_min,
        "visual_change_per_min": visual_change_per_min,
        "cpm": cpm,
        "bgm_ratio": bgm_ratio,
        "bpm": bpm,
        "musical_key": musical_key,
        "sentence_sync_excess_pct": sync_excess,
        "hook_formula": hook_formula,
        "hook_0_3s_cuts": hook_0_3s_cuts,
        "structure_skeleton": structure_skeleton,
        "segment_count": segment_count,
        "rehook_interval_s": rehook_interval_s,
        "ending_mode": ending_mode,
        "dominant_production_label": dominant_label,
        "template_count": template_count,
        "top_palette": top_palette,
        "top_transitions": top_transitions,
        "top_sfx_types": top_sfx_types,
        "effect_names": effect_names,
        "schema_format": schema_format,
        "has_agent_review": has_agent_review,
        "production_label_source": prod_source,
    }


# =============================================================================
# 3. Two-Level Account DNA Aggregation (Catalog + Deep Cross-Video DNA)
# =============================================================================


def _compute_catalog_analytics(items: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(items)
    scored = [it for it in items if _safe_float(it.get("outlier_score")) is not None]

    tier_dist = {k: 0 for k in ("viral_outlier", "above_median", "baseline", "underperform", "unscored")}
    for it in items:
        t = str(it.get("performance_tier") or "unscored")
        tier_dist[t] = tier_dist.get(t, 0) + 1

    # Duration distribution
    dur_counts = {b: 0 for b in _DURATION_BUCKET_ORDER}
    durations: list[float] = []
    for it in items:
        b = str(it.get("duration_bucket") or "unknown")
        dur_counts[b] = dur_counts.get(b, 0) + 1
        d = _safe_float(it.get("duration_s"))
        if d is not None and d > 0:
            durations.append(d)

    duration_distribution = {
        "buckets": [
            {
                "bucket": b,
                "count": dur_counts.get(b, 0),
                "share": round(dur_counts.get(b, 0) / max(1, total), 3) if total else 0.0,
            }
            for b in _DURATION_BUCKET_ORDER
        ],
        "measured_n": len(durations),
        "median_duration_s": _median_or_none(durations),
        "mean_duration_s": _mean_or_none(durations),
        "min_duration_s": round(min(durations), 1) if durations else None,
        "max_duration_s": round(max(durations), 1) if durations else None,
    }

    # Posting cadence
    dts = sorted(dt for it in items if (dt := _parse_iso_dt(it.get("publish_time"))) is not None)
    gaps_days: list[float] = []
    for i in range(1, len(dts)):
        gap = (dts[i] - dts[i - 1]).total_seconds() / 86400.0
        if gap >= 0:
            gaps_days.append(gap)
    med_gap = _median_or_none(gaps_days)
    mean_gap = _mean_or_none(gaps_days)
    posts_per_month = round(30.0 / med_gap, 1) if (med_gap is not None and med_gap > 0) else None
    posting_cadence = {
        "dated_count": len(dts),
        "median_days_between_posts": med_gap,
        "mean_days_between_posts": mean_gap,
        "posts_per_month_est": posts_per_month,
        "earliest_publish_time": dts[0].strftime("%Y-%m-%dT%H:%M:%SZ") if dts else None,
        "latest_publish_time": dts[-1].strftime("%Y-%m-%dT%H:%M:%SZ") if dts else None,
    }

    # Engagement summary
    primaries = [
        float(it["engagement_primary"])
        for it in items
        if _safe_float(it.get("engagement_primary")) is not None
    ]
    bases = {
        str(it["engagement_basis"])
        for it in items
        if it.get("engagement_basis") in ("likes", "views")
    }
    metric_basis: str | None = (
        next(iter(bases)) if len(bases) == 1 else ("mixed" if len(bases) > 1 else None)
    )
    med_eng = _median_or_none(primaries)
    sorted_p = sorted(primaries)
    p75_eng = round(sorted_p[int((len(sorted_p) - 1) * 0.75)], 1) if sorted_p else None
    c2l_vals = [float(it["collect_to_like_ratio"]) for it in items if _safe_float(it.get("collect_to_like_ratio")) is not None]
    m2l_vals = [float(it["comment_to_like_ratio"]) for it in items if _safe_float(it.get("comment_to_like_ratio")) is not None]
    engagement_summary = {
        "metric_basis": metric_basis,
        "engagement_basis": metric_basis,
        "scored_n": len(scored),
        "median_engagement": med_eng,
        "p75_engagement": p75_eng,
        "max_engagement": round(max(primaries), 1) if primaries else None,
        "viral_threshold_engagement": round(med_eng * 2.0, 1) if (med_eng is not None and len(primaries) >= 3) else None,
        "median_collect_to_like_ratio": round(float(statistics.median(c2l_vals)), 3) if c2l_vals else None,
        "median_comment_to_like_ratio": round(float(statistics.median(m2l_vals)), 3) if m2l_vals else None,
    }

    # Hashtag clusters
    tag_acc: dict[str, dict[str, Any]] = {}
    for it in items:
        score = _safe_float(it.get("outlier_score"))
        is_viral = it.get("performance_tier") == "viral_outlier"
        vid = str(it.get("video_id") or "")
        for tag in it.get("hashtags") or []:
            tstr = str(tag).strip()
            if not tstr:
                continue
            rec = tag_acc.setdefault(
                tstr.lower(),
                {"tag": tstr, "count": 0, "scores": [], "viral_count": 0, "video_refs": []},
            )
            rec["count"] += 1
            rec["video_refs"].append(vid)
            if score is not None:
                rec["scores"].append(score)
            if is_viral:
                rec["viral_count"] += 1

    hashtag_clusters: list[dict[str, Any]] = []
    for rec in tag_acc.values():
        avg_sc = _mean_or_none(rec["scores"])
        hashtag_clusters.append(
            {
                "tag": rec["tag"],
                "count": rec["count"],
                "eligible_n": total,
                "share": round(rec["count"] / max(1, total), 3) if total else 0.0,
                "scored_n": len(rec["scores"]),
                "avg_outlier_score": avg_sc,
                "lift_vs_median": round(avg_sc - 1.0, 2) if avg_sc is not None else None,
                "viral_count": rec["viral_count"],
                "video_refs": rec["video_refs"],
            }
        )
    hashtag_clusters.sort(key=lambda r: (-r["count"], -(r["avg_outlier_score"] or 0.0), r["tag"]))

    # Title formulas
    titled_items = [it for it in items if str(it.get("title") or "").strip()]
    titled_n = len(titled_items)
    formula_acc: dict[str, dict[str, Any]] = {}
    for it in titled_items:
        score = _safe_float(it.get("outlier_score"))
        is_viral = it.get("performance_tier") == "viral_outlier"
        vid = str(it.get("video_id") or "")
        for fname in _classify_title_formulas(str(it.get("title") or "")):
            rec = formula_acc.setdefault(
                fname,
                {"formula": fname, "count": 0, "scores": [], "viral_count": 0, "video_refs": []},
            )
            rec["count"] += 1
            rec["video_refs"].append(vid)
            if score is not None:
                rec["scores"].append(score)
            if is_viral:
                rec["viral_count"] += 1

    title_formulas: list[dict[str, Any]] = []
    for rec in formula_acc.values():
        avg_sc = _mean_or_none(rec["scores"])
        title_formulas.append(
            {
                "formula": rec["formula"],
                "count": rec["count"],
                "eligible_n": titled_n,
                "share": round(rec["count"] / max(1, titled_n), 3) if titled_n else 0.0,
                "scored_n": len(rec["scores"]),
                "avg_outlier_score": avg_sc,
                "lift_vs_median": round(avg_sc - 1.0, 2) if avg_sc is not None else None,
                "viral_count": rec["viral_count"],
                "video_refs": rec["video_refs"],
            }
        )
    title_formulas.sort(key=lambda r: (-r["count"], -(r["avg_outlier_score"] or 0.0), r["formula"]))

    # Viral vs Baseline catalog comparison
    viral_items = [it for it in scored if it.get("performance_tier") == "viral_outlier"]
    baseline_items = [it for it in scored if it.get("performance_tier") == "baseline"]
    baseline_basis = "baseline_tier"
    if not baseline_items and viral_items:
        baseline_items = [it for it in scored if it.get("performance_tier") != "viral_outlier"]
        baseline_basis = "non_viral_scored"

    v_durs = [float(it["duration_s"]) for it in viral_items if _safe_float(it.get("duration_s")) is not None]
    b_durs = [float(it["duration_s"]) for it in baseline_items if _safe_float(it.get("duration_s")) is not None]
    v_med_dur = _median_or_none(v_durs)
    b_med_dur = _median_or_none(b_durs)

    v_c2l = [float(it["collect_to_like_ratio"]) for it in viral_items if _safe_float(it.get("collect_to_like_ratio")) is not None]
    b_c2l = [float(it["collect_to_like_ratio"]) for it in baseline_items if _safe_float(it.get("collect_to_like_ratio")) is not None]

    hashtag_lift: list[dict[str, Any]] = []
    if viral_items and baseline_items:
        v_ids = {str(it.get("video_id")) for it in viral_items}
        b_ids = {str(it.get("video_id")) for it in baseline_items}
        for hc in hashtag_clusters:
            v_hits = sum(1 for r in hc["video_refs"] if r in v_ids)
            b_hits = sum(1 for r in hc["video_refs"] if r in b_ids)
            v_rate = round(v_hits / len(viral_items), 3)
            b_rate = round(b_hits / len(baseline_items), 3)
            if v_hits > 0:
                hashtag_lift.append(
                    {
                        "tag": hc["tag"],
                        "viral_hits": v_hits,
                        "viral_rate": v_rate,
                        "baseline_hits": b_hits,
                        "baseline_rate": b_rate,
                        "rate_diff_pct": round((v_rate - b_rate) * 100.0, 1),
                    }
                )
        hashtag_lift.sort(key=lambda r: (-r["rate_diff_pct"], -r["viral_hits"], r["tag"]))

    outlier_vs_baseline_catalog = {
        "viral_n": len(viral_items),
        "baseline_n": len(baseline_items),
        "baseline_basis": baseline_basis,
        "viral_median_duration_s": v_med_dur,
        "baseline_median_duration_s": b_med_dur,
        "duration_delta_s": round(v_med_dur - b_med_dur, 1) if (v_med_dur is not None and b_med_dur is not None) else None,
        "viral_median_collect_to_like": round(float(statistics.median(v_c2l)), 3) if v_c2l else None,
        "baseline_median_collect_to_like": round(float(statistics.median(b_c2l)), 3) if b_c2l else None,
        "hashtag_lift": hashtag_lift[:8],
    }

    return {
        "total_videos": total,
        "scored_videos": len(scored),
        "tier_distribution": tier_dist,
        "duration_distribution": duration_distribution,
        "posting_cadence": posting_cadence,
        "engagement_summary": engagement_summary,
        "hashtag_clusters": hashtag_clusters[:15],
        "title_formulas": title_formulas,
        "outlier_vs_baseline_catalog": outlier_vs_baseline_catalog,
    }


def _compare_numeric_metric(
    all_runs: list[dict[str, Any]],
    viral_runs: list[dict[str, Any]],
    baseline_runs: list[dict[str, Any]],
    key: str,
) -> dict[str, Any]:
    all_vals = [float(r[key]) for r in all_runs if _safe_float(r.get(key)) is not None]
    v_vals = [float(r[key]) for r in viral_runs if _safe_float(r.get(key)) is not None]
    b_vals = [float(r[key]) for r in baseline_runs if _safe_float(r.get(key)) is not None]
    v_med = _median_or_none(v_vals)
    b_med = _median_or_none(b_vals)
    return {
        "eligible_n": len(all_vals),
        "all_median": _median_or_none(all_vals),
        "all_mean": _mean_or_none(all_vals),
        "viral_n": len(v_vals),
        "viral_median": v_med,
        "baseline_n": len(b_vals),
        "baseline_median": b_med,
        "delta": round(v_med - b_med, 2) if (v_med is not None and b_med is not None) else None,
    }


def _count_categorical(runs: list[dict[str, Any]], key: str, *, ignore: set[str] | None = None) -> list[dict[str, Any]]:
    excl = ignore or {"", "unknown", "none"}
    eligible = [r for r in runs if str(r.get(key) or "").strip() and str(r.get(key)).strip().lower() not in excl]
    counts: dict[str, list[str]] = {}
    for r in eligible:
        val = str(r[key]).strip()
        counts.setdefault(val, []).append(str(r.get("video_id") or ""))
    out: list[dict[str, Any]] = [
        {
            "value": k,
            "count": len(vids),
            "eligible_n": len(eligible),
            "support_rate": round(len(vids) / max(1, len(eligible)), 3),
            "video_refs": vids,
        }
        for k, vids in counts.items()
    ]
    out.sort(key=lambda item: (-int(item["count"]), str(item["value"])))
    return out


def _count_list_tokens(runs: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    eligible = [r for r in runs if isinstance(r.get(key), list) and len(r[key]) > 0]
    counts: dict[str, list[str]] = {}
    for r in eligible:
        vid = str(r.get("video_id") or "")
        seen_in_run: set[str] = set()
        for tok in r[key]:
            s = str(tok or "").strip()
            if s and s not in seen_in_run:
                seen_in_run.add(s)
                counts.setdefault(s, []).append(vid)
    out: list[dict[str, Any]] = [
        {
            "value": k,
            "count": len(vids),
            "eligible_n": len(eligible),
            "support_rate": round(len(vids) / max(1, len(eligible)), 3),
            "video_refs": vids,
        }
        for k, vids in counts.items()
    ]
    out.sort(key=lambda item: (-int(item["count"]), str(item["value"])))
    return out


def _cluster_shared_palette(runs: list[dict[str, Any]], *, rgb_tol: float = 28.0) -> list[dict[str, Any]]:
    """Cluster exact + perceptually near palette hexes across analyzed runs with strict denominators."""
    eligible = [r for r in runs if isinstance(r.get("top_palette"), list) and len(r["top_palette"]) > 0]
    if not eligible:
        return []

    clusters: list[dict[str, Any]] = []
    for r in eligible:
        vid = str(r.get("video_id") or "")
        for raw_hx in r["top_palette"]:
            hx = _normalize_hex(raw_hx)
            if not hx:
                continue
            rgb = _hex_to_rgb(hx)
            matched = None
            for cl in clusters:
                cr, cg, cb = cl["rgb"]
                dist = math.sqrt((rgb[0] - cr) ** 2 + (rgb[1] - cg) ** 2 + (rgb[2] - cb) ** 2)
                if dist <= rgb_tol:
                    matched = cl
                    break
            if matched is None:
                clusters.append({"hex": hx, "rgb": rgb, "video_refs": [vid], "variants": [hx]})
            else:
                if vid not in matched["video_refs"]:
                    matched["video_refs"].append(vid)
                if hx not in matched["variants"]:
                    matched["variants"].append(hx)

    out = [
        {
            "hex": cl["hex"],
            "variants": cl["variants"][:4],
            "run_count": len(cl["video_refs"]),
            "eligible_n": len(eligible),
            "support_rate": round(len(cl["video_refs"]) / len(eligible), 3),
            "video_refs": cl["video_refs"],
        }
        for cl in clusters
    ]
    out.sort(key=lambda c: (-c["run_count"], c["hex"]))
    return out[:10]


def _make_pattern(
    *,
    pattern_id: str,
    dimension: str,
    title: str,
    rule: str,
    support_n: int,
    eligible_n: int,
    video_refs: list[str],
    counterexamples: list[dict[str, str]],
    source: str,
) -> dict[str, Any]:
    src = source if source in ("tool_measured", "hybrid") else "tool_measured"
    rate = round(support_n / eligible_n, 3) if eligible_n > 0 else 0.0
    return {
        "pattern_id": pattern_id,
        "dimension": dimension,
        "title": title,
        "rule": rule,
        "support_n": int(support_n),
        "eligible_n": int(eligible_n),
        "support_rate": rate,
        "video_refs": list(video_refs),
        "counterexamples": list(counterexamples),
        "source": src,
    }


def _extract_dna_patterns(
    items: list[dict[str, Any]],
    catalog_analytics: dict[str, Any],
    analyzed_runs: list[dict[str, Any]],
    cohort_comparison: dict[str, Any],
) -> list[dict[str, Any]]:
    patterns: list[dict[str, Any]] = []

    # 1. Topic / Title Formula Pattern (Catalog-wide)
    formulas = catalog_analytics.get("title_formulas") or []
    titled_items = [it for it in items if str(it.get("title") or "").strip()]
    if formulas and titled_items:
        non_other = [f for f in formulas if f["formula"] != "其他/叙事型"]
        scored_cands = [f for f in non_other if f["count"] >= 2 and f.get("avg_outlier_score") is not None]
        if scored_cands:
            best_f = max(scored_cands, key=lambda f: (float(f["avg_outlier_score"]), f["count"]))
        elif non_other:
            best_f = non_other[0]
        else:
            best_f = formulas[0]

        ref_set = set(best_f["video_refs"])
        ce_items = [it for it in titled_items if str(it.get("video_id")) not in ref_set]
        # Prioritize high-performing counterexamples that succeeded without this title formula
        ce_items.sort(key=lambda it: -(_safe_float(it.get("outlier_score")) or 0.0))
        counterexamples = [
            {
                "video_id": str(it.get("video_id") or ""),
                "title": str(it.get("title") or ""),
                "why_exception": (
                    f"未采用「{best_f['formula']}」标题句式"
                    + (f"（离群倍率 {it['outlier_score']:.2f}x）" if _safe_float(it.get("outlier_score")) is not None else "")
                ),
            }
            for it in ce_items[:8]
        ]
        lift_txt = (
            f"，平均离群倍率 {best_f['avg_outlier_score']:.2f}x（较中位 {best_f['lift_vs_median']:+.2f}x）"
            if best_f.get("avg_outlier_score") is not None
            else ""
        )
        patterns.append(
            _make_pattern(
                pattern_id="dna_topic_title_formula",
                dimension="topic",
                title=f"高频/高溢价标题公式：{best_f['formula']}",
                rule=(
                    f"全账号 {best_f['eligible_n']} 条带标题视频中，{best_f['count']} 条（{best_f['share']:.0%}）"
                    f"命中「{best_f['formula']}」句式{lift_txt}。"
                ),
                support_n=best_f["count"],
                eligible_n=best_f["eligible_n"],
                video_refs=best_f["video_refs"],
                counterexamples=counterexamples,
                source="tool_measured",
            )
        )

    # 2. Visual Asset: Dominant Production Route
    prod_rows = cohort_comparison["visual_assets"]["dominant_production_label_counts"]
    if prod_rows:
        top_p = prod_rows[0]
        lbl_zh = PRODUCTION_LABEL_ZH.get(top_p["value"], top_p["value"])
        eligible_runs = [
            r for r in analyzed_runs
            if str(r.get("dominant_production_label") or "").strip()
        ]
        ref_set = set(top_p["video_refs"])
        ce = [
            {
                "video_id": str(r["video_id"]),
                "title": str(r["title"]),
                "why_exception": (
                    f"主导制作路由为「{PRODUCTION_LABEL_ZH.get(str(r['dominant_production_label']), str(r['dominant_production_label']))}」"
                    f"而非「{lbl_zh}」"
                ),
            }
            for r in eligible_runs
            if str(r["video_id"]) not in ref_set
        ]
        any_reviewed = any(r.get("production_label_source") == "agent_review" for r in eligible_runs)
        patterns.append(
            _make_pattern(
                pattern_id="dna_visual_production_route",
                dimension="visual_asset",
                title=f"核心制作路由：{lbl_zh}",
                rule=(
                    f"深度拆解样本中 {top_p['count']}/{top_p['eligible_n']} 条以「{lbl_zh}」作为第一主导视觉形态"
                    + ("（含 Agent 看图复核确认）。" if any_reviewed else "（基于信号层测量，建议看图抽检真人镜头）。")
                ),
                support_n=top_p["count"],
                eligible_n=top_p["eligible_n"],
                video_refs=top_p["video_refs"],
                counterexamples=ce,
                source="hybrid" if any_reviewed else "tool_measured",
            )
        )

    # 3. Visual Asset: Shared Palette Anchor
    shared_pal = cohort_comparison["visual_assets"]["shared_palette"]
    if shared_pal:
        anchor = shared_pal[0]
        eligible_runs = [r for r in analyzed_runs if r.get("top_palette")]
        ref_set = set(anchor["video_refs"])
        ce = [
            {
                "video_id": str(r["video_id"]),
                "title": str(r["title"]),
                "why_exception": f"主色板为 {', '.join(r['top_palette'][:3])}，未命中共享色锚 {anchor['hex']}",
            }
            for r in eligible_runs
            if str(r["video_id"]) not in ref_set
        ]
        top3_hex = " / ".join(c["hex"] for c in shared_pal[:3])
        patterns.append(
            _make_pattern(
                pattern_id="dna_visual_palette_anchor",
                dimension="visual_asset",
                title=f"跨片视觉色板锚定（主色 {anchor['hex']}）",
                rule=(
                    f"{anchor['run_count']}/{anchor['eligible_n']} 条深度样本共享色相锚点 `{anchor['hex']}`"
                    f"（RGB 距离 ≤28 聚类），高频色系：{top3_hex}。"
                ),
                support_n=anchor["run_count"],
                eligible_n=anchor["eligible_n"],
                video_refs=anchor["video_refs"],
                counterexamples=ce,
                source="tool_measured",
            )
        )

    # 4. Visual Asset: Recurring Effects (if >=1 effect library entry exists)
    rec_eff = cohort_comparison["visual_assets"]["recurring_effects"]
    if rec_eff:
        top_e = rec_eff[0]
        eligible_runs = [r for r in analyzed_runs if r.get("effect_names")]
        ref_set = set(top_e["video_refs"])
        ce = [
            {
                "video_id": str(r["video_id"]),
                "title": str(r["title"]),
                "why_exception": f"未收录「{top_e['value']}」，主要效果为 {', '.join(r['effect_names'][:2])}",
            }
            for r in eligible_runs
            if str(r["video_id"]) not in ref_set
        ]
        patterns.append(
            _make_pattern(
                pattern_id="dna_visual_recurring_effects",
                dimension="visual_asset",
                title=f"高频复用视觉效果：{top_e['value']}",
                rule=(
                    f"在已建效果库的 {top_e['eligible_n']} 条视频中，{top_e['count']} 条复用了「{top_e['value']}」"
                    f"（其余高频效果：{', '.join(e['value'] for e in rec_eff[1:4]) or '无'}）。"
                ),
                support_n=top_e["count"],
                eligible_n=top_e["eligible_n"],
                video_refs=top_e["video_refs"],
                counterexamples=ce,
                source="hybrid",
            )
        )

    # 5. Rhythm: Editing & Speech Pacing Signature
    cuts_runs = [r for r in analyzed_runs if _safe_float(r.get("cuts_per_min")) is not None]
    if cuts_runs:
        med_cuts = float(statistics.median([float(r["cuts_per_min"]) for r in cuts_runs]))
        lo_c = round(med_cuts * 0.65, 1)
        hi_c = round(max(med_cuts * 1.45, med_cuts + 2.5), 1)
        sup = [r for r in cuts_runs if lo_c <= float(r["cuts_per_min"]) <= hi_c]
        ce_runs = [r for r in cuts_runs if not (lo_c <= float(r["cuts_per_min"]) <= hi_c)]
        cpm_stat = cohort_comparison["pacing"]["cpm"]
        cpm_note = (
            f"，口播语速中位数 {cpm_stat['all_median']:.0f} 字/分"
            if cpm_stat.get("all_median") is not None and float(cpm_stat["all_median"]) > 0
            else "（含纯音乐/低口播样本）"
        )
        delta_cuts = cohort_comparison["pacing"]["cuts_per_min"].get("delta")
        viral_note = (
            f"；爆款较基线剪辑密度 {delta_cuts:+.1f} 刀/分"
            if delta_cuts is not None
            else ""
        )
        patterns.append(
            _make_pattern(
                pattern_id="dna_rhythm_pacing_band",
                dimension="rhythm",
                title=f"常态剪辑节奏带（{lo_c}–{hi_c} 刀/分）",
                rule=(
                    f"{len(sup)}/{len(cuts_runs)} 条深度样本剪辑密度稳定落在 {lo_c}–{hi_c} 刀/分"
                    f"（中位 {med_cuts:.1f} 刀/分{cpm_note}{viral_note}）。"
                ),
                support_n=len(sup),
                eligible_n=len(cuts_runs),
                video_refs=[str(r["video_id"]) for r in sup],
                counterexamples=[
                    {
                        "video_id": str(r["video_id"]),
                        "title": str(r["title"]),
                        "why_exception": f"实测剪辑密度 {r['cuts_per_min']:.1f} 刀/分，偏离中位带 [{lo_c}, {hi_c}]",
                    }
                    for r in ce_runs
                ],
                source="tool_measured",
            )
        )

    # 6. Audio: Ending Mode Strategy
    end_rows = cohort_comparison["audio"]["ending_mode_counts"]
    if end_rows:
        top_end = end_rows[0]
        end_zh = _ENDING_MODE_ZH.get(top_end["value"], top_end["value"])
        eligible_runs = [
            r for r in analyzed_runs
            if str(r.get("ending_mode") or "").strip() and str(r.get("ending_mode")).strip() != "unknown"
        ]
        ref_set = set(top_end["video_refs"])
        ce = [
            {
                "video_id": str(r["video_id"]),
                "title": str(r["title"]),
                "why_exception": f"采用「{_ENDING_MODE_ZH.get(str(r['ending_mode']), str(r['ending_mode']))}」收口",
            }
            for r in eligible_runs
            if str(r["video_id"]) not in ref_set
        ]
        bgm_med = cohort_comparison["audio"]["bgm_ratio"].get("all_median")
        bgm_txt = f"；全片 BGM 占比中位数 {bgm_med * 100:.1f}%" if bgm_med is not None else ""
        patterns.append(
            _make_pattern(
                pattern_id="dna_audio_ending_mode",
                dimension="audio",
                title=f"收尾声音策略：{end_zh}",
                rule=(
                    f"{top_end['count']}/{top_end['eligible_n']} 条可测样本采用「{end_zh}」收尾{bgm_txt}。"
                ),
                support_n=top_end["count"],
                eligible_n=top_end["eligible_n"],
                video_refs=top_end["video_refs"],
                counterexamples=ce,
                source="tool_measured",
            )
        )

    # 7. Audio/Motion: Sentence-level Sync Excess vs Random Chance Baseline
    sync_runs = [r for r in analyzed_runs if _safe_float(r.get("sentence_sync_excess_pct")) is not None]
    if sync_runs:
        med_sync = float(statistics.median([float(r["sentence_sync_excess_pct"]) for r in sync_runs]))
        strong_sync = med_sync >= 4.0
        if strong_sync:
            sup = [r for r in sync_runs if float(r["sentence_sync_excess_pct"]) >= 4.0]
            ce_runs = [r for r in sync_runs if float(r["sentence_sync_excess_pct"]) < 4.0]
            title_s = "音画同步律：按句首换画（显著高于随机基线）"
            rule_s = (
                f"{len(sup)}/{len(sync_runs)} 条口播样本句首 ±0.30s 画面变化命中率较随机基线高出 ≥+4.0 百分点"
                f"（中位超额 +{med_sync:.1f} 百分点 vs 随机机会基线），排动效以句首切换为主。"
            )
            why_tpl = "句首同步仅较随机基线 {v:+.1f} 百分点（< +4.0pp），更偏画面自主推进"
        else:
            sup = [r for r in sync_runs if float(r["sentence_sync_excess_pct"]) < 4.0]
            ce_runs = [r for r in sync_runs if float(r["sentence_sync_excess_pct"]) >= 4.0]
            title_s = "音画同步律：视觉自主推进（未显著高于随机基线）"
            rule_s = (
                f"{len(sup)}/{len(sync_runs)} 条样本句首同步较随机机会基线超额不足 +4.0 百分点"
                f"（中位 {med_sync:+.1f} 百分点 vs 随机基线），画面切换未强绑定口播句首。"
            )
            why_tpl = "句首同步显著高于随机基线（{v:+.1f} 百分点），存在强按句换画"
        patterns.append(
            _make_pattern(
                pattern_id="dna_audio_sentence_sync_vs_chance",
                dimension="audio",
                title=title_s,
                rule=rule_s,
                support_n=len(sup),
                eligible_n=len(sync_runs),
                video_refs=[str(r["video_id"]) for r in sup],
                counterexamples=[
                    {
                        "video_id": str(r["video_id"]),
                        "title": str(r["title"]),
                        "why_exception": why_tpl.format(v=float(r["sentence_sync_excess_pct"])),
                    }
                    for r in ce_runs
                ],
                source="tool_measured",
            )
        )

    # 8. Hook: Formula or 0-3s Cut Density
    hook_rows = cohort_comparison["structure"]["hook_formula_counts"]
    if hook_rows:
        top_h = hook_rows[0]
        top_h_zh = _HOOK_FORMULA_ZH.get(str(top_h["value"]), str(top_h["value"]))
        eligible_runs = [r for r in analyzed_runs if str(r.get("hook_formula") or "").strip()]
        ref_set = set(top_h["video_refs"])
        ce = [
            {
                "video_id": str(r["video_id"]),
                "title": str(r["title"]),
                "why_exception": (
                    f"开场采用「{_HOOK_FORMULA_ZH.get(str(r['hook_formula']), str(r['hook_formula']))}」"
                    f"公式而非「{top_h_zh}」"
                ),
            }
            for r in eligible_runs
            if str(r["video_id"]) not in ref_set
        ]
        h_cuts = cohort_comparison["structure"]["hook_0_3s_cuts"].get("all_median")
        cuts_note = f"；0–3s 切镜中位数 {h_cuts:.1f} 次" if h_cuts is not None else ""
        any_rev = any(r.get("has_agent_review") for r in eligible_runs)
        patterns.append(
            _make_pattern(
                pattern_id="dna_hook_formula_core",
                dimension="hook",
                title=f"核心开场钩子公式：{top_h_zh}",
                rule=(
                    f"{top_h['count']}/{top_h['eligible_n']} 条样本开场命中「{top_h_zh}」"
                    f"（`{top_h['value']}`）钩子范式{cuts_note}。"
                ),
                support_n=top_h["count"],
                eligible_n=top_h["eligible_n"],
                video_refs=top_h["video_refs"],
                counterexamples=ce,
                source="hybrid" if any_rev else "tool_measured",
            )
        )
    else:
        hc_runs = [r for r in analyzed_runs if _safe_int(r.get("hook_0_3s_cuts")) is not None]
        if hc_runs:
            fast = [r for r in hc_runs if int(r["hook_0_3s_cuts"]) >= 2]
            slow = [r for r in hc_runs if int(r["hook_0_3s_cuts"]) < 2]
            is_fast = len(fast) >= len(slow)
            sup = fast if is_fast else slow
            ce_runs = slow if is_fast else fast
            patterns.append(
                _make_pattern(
                    pattern_id="dna_hook_opening_cuts",
                    dimension="hook",
                    title="开场 0–3s 快切抓人（≥2 刀）" if is_fast else "开场 0–3s 稳镜直入（<2 刀）",
                    rule=(
                        f"{len(sup)}/{len(hc_runs)} 条样本在 0–3s "
                        + ("切镜 ≥2 次制造强视觉冲击。" if is_fast else "切镜 <2 次，以单镜头画面/口播直接切题。")
                    ),
                    support_n=len(sup),
                    eligible_n=len(hc_runs),
                    video_refs=[str(r["video_id"]) for r in sup],
                    counterexamples=[
                        {
                            "video_id": str(r["video_id"]),
                            "title": str(r["title"]),
                            "why_exception": f"前 3s 切镜 {r['hook_0_3s_cuts']} 次，与主流开场密度不同",
                        }
                        for r in ce_runs
                    ],
                    source="tool_measured",
                )
            )

    # 9. Structure: Rehook Cadence (Hybrid — Agent-annotated rehooks + measured duration)
    rh_runs = [r for r in analyzed_runs if _safe_float(r.get("rehook_interval_s")) is not None]
    if rh_runs:
        med_rh = float(statistics.median([float(r["rehook_interval_s"]) for r in rh_runs]))
        lo_rh = round(max(8.0, med_rh * 0.65), 1)
        hi_rh = round(med_rh * 1.45, 1)
        sup = [r for r in rh_runs if lo_rh <= float(r["rehook_interval_s"]) <= hi_rh]
        ce_runs = [r for r in rh_runs if not (lo_rh <= float(r["rehook_interval_s"]) <= hi_rh)]
        seg_med = cohort_comparison["structure"]["segment_count"].get("all_median")
        seg_txt = f"；单片结构分段中位数 {seg_med:.0f} 段" if seg_med is not None else ""
        patterns.append(
            _make_pattern(
                pattern_id="dna_structure_rehook_cadence",
                dimension="structure",
                title=f"再钩间隔节奏：每 {med_rh:.0f}s 重新抓一次注意力",
                rule=(
                    f"{len(sup)}/{len(rh_runs)} 条已标再钩点视频的平均再钩间隔落在 {lo_rh:.0f}–{hi_rh:.0f}s"
                    f"（中位 {med_rh:.1f}s{seg_txt}）。"
                ),
                support_n=len(sup),
                eligible_n=len(rh_runs),
                video_refs=[str(r["video_id"]) for r in sup],
                counterexamples=[
                    {
                        "video_id": str(r["video_id"]),
                        "title": str(r["title"]),
                        "why_exception": f"再钩间隔为 {r['rehook_interval_s']:.1f}s，偏离常态区间 [{lo_rh:.0f}s, {hi_rh:.0f}s]",
                    }
                    for r in ce_runs
                ],
                source="hybrid",
            )
        )

    patterns.sort(
        key=lambda p: (
            -(p["support_rate"] * min(1.0, p["eligible_n"] / 3.0)),
            -p["support_n"],
            p["pattern_id"],
        )
    )
    return patterns


def aggregate_account_dna(
    catalog: dict[str, Any],
    analyzed_runs: list[dict[str, Any]],
    *,
    sampling_plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Perform two-level account synthesis: Catalog-wide analytics + Cross-video Deep DNA with guardrails."""
    items = [it for it in (catalog.get("items") or []) if isinstance(it, dict)]
    coverage = _as_dict(catalog.get("coverage"))
    runs = [dict(r) for r in analyzed_runs if isinstance(r, dict)]

    # Enrich runs with catalog outlier_score/tier if missing
    cat_by_id = {str(it.get("video_id")): it for it in items if it.get("video_id")}
    for r in runs:
        cid = str(r.get("video_id") or "")
        if cid in cat_by_id:
            if _safe_float(r.get("outlier_score")) is None:
                r["outlier_score"] = _safe_float(cat_by_id[cid].get("outlier_score"))
            if str(r.get("performance_tier") or "unscored") == "unscored":
                r["performance_tier"] = str(cat_by_id[cid].get("performance_tier") or "unscored")

    catalog_analytics = _compute_catalog_analytics(items)

    # Split analyzed runs into viral vs baseline cohorts
    scored_runs = [r for r in runs if _safe_float(r.get("outlier_score")) is not None]
    viral_runs = [
        r for r in scored_runs
        if r.get("performance_tier") == "viral_outlier" or float(r["outlier_score"]) >= 2.0
    ]
    baseline_runs = [r for r in scored_runs if r.get("performance_tier") == "baseline"]
    if viral_runs and not baseline_runs:
        baseline_runs = [r for r in scored_runs if r not in viral_runs]

    if viral_runs and baseline_runs:
        cohort_split_mode = "viral_outlier_vs_baseline"
    elif len(scored_runs) >= 2:
        ranked = sorted(scored_runs, key=lambda r: float(r["outlier_score"]), reverse=True)
        mid = len(ranked) // 2
        viral_runs = ranked[:mid]
        baseline_runs = ranked[mid:]
        cohort_split_mode = "top_half_vs_bottom_half"
    else:
        viral_runs = []
        baseline_runs = []
        cohort_split_mode = "unscored_all_runs"

    cohort_comparison: dict[str, Any] = {
        "cohort_split_mode": cohort_split_mode,
        "viral_video_ids": [str(r["video_id"]) for r in viral_runs],
        "baseline_video_ids": [str(r["video_id"]) for r in baseline_runs],
        "pacing": {
            "cuts_per_min": _compare_numeric_metric(runs, viral_runs, baseline_runs, "cuts_per_min"),
            "visual_change_per_min": _compare_numeric_metric(runs, viral_runs, baseline_runs, "visual_change_per_min"),
            "cpm": _compare_numeric_metric(runs, viral_runs, baseline_runs, "cpm"),
        },
        "audio": {
            "bgm_ratio": _compare_numeric_metric(runs, viral_runs, baseline_runs, "bgm_ratio"),
            "bpm": _compare_numeric_metric(runs, viral_runs, baseline_runs, "bpm"),
            "sentence_sync_excess_pct": _compare_numeric_metric(
                runs, viral_runs, baseline_runs, "sentence_sync_excess_pct"
            ),
            "ending_mode_counts": _count_categorical(runs, "ending_mode"),
        },
        "structure": {
            "hook_formula_counts": _count_categorical(runs, "hook_formula"),
            "hook_0_3s_cuts": _compare_numeric_metric(runs, viral_runs, baseline_runs, "hook_0_3s_cuts"),
            "segment_count": _compare_numeric_metric(runs, viral_runs, baseline_runs, "segment_count"),
            "rehook_interval_s": _compare_numeric_metric(runs, viral_runs, baseline_runs, "rehook_interval_s"),
        },
        "visual_assets": {
            "dominant_production_label_counts": _count_categorical(runs, "dominant_production_label"),
            "template_count": _compare_numeric_metric(runs, viral_runs, baseline_runs, "template_count"),
            "shared_palette": _cluster_shared_palette(runs),
            "recurring_transitions": _count_list_tokens(runs, "top_transitions"),
            "recurring_sfx_types": _count_list_tokens(runs, "top_sfx_types"),
            "recurring_effects": _count_list_tokens(runs, "effect_names"),
        },
    }

    dna_patterns = _extract_dna_patterns(items, catalog_analytics, runs, cohort_comparison)

    # Limitations & bias guardrails
    limitations: list[str] = []
    if len(runs) == 0:
        limitations.append(
            "未提供单视频深度拆解样本（analyzed_total=0）：当前仅完成目录层统计，缺少剪辑节奏、色板与镜头 DNA。"
        )
    elif len(runs) < 3:
        limitations.append(
            f"小样本警示（analyzed_total={len(runs)} < 3）：跨视频 DNA 规律样本量偏少，统计波动较大，"
            "建议至少补齐 3–5 条（含爆款与中位基线对照）后再固化账号级复刻模板。"
        )

    if coverage.get("is_partial"):
        decl = (catalog.get("account") or {}).get("video_count_declared")
        limitations.append(
            f"目录非全量抓取：本次拉取 {coverage.get('fetched_count', len(items))} 条"
            + (f"（账号主页声明共 {decl} 条）" if decl else "")
            + "，历史早期爆款可能未纳入分母。"
        )

    m_cov = _safe_float(coverage.get("metrics_coverage_ratio"))
    if m_cov is not None and m_cov < 0.8 and len(items) > 0:
        limitations.append(
            f"公开互动指标覆盖率仅 {m_cov:.0%}：缺失指标的视频被标记为 `unscored` 且不计入离群倍率分母。"
        )

    if cohort_split_mode == "unscored_all_runs" and runs:
        limitations.append(
            "深度样本缺少可比互动指标：无法执行「爆款 vs 中位基线」对照检验，仅输出全样本共性。"
        )
    elif cohort_split_mode == "top_half_vs_bottom_half":
        limitations.append(
            "深度样本中无 ≥2.0x 严格爆款，已自动降级为「高分半区 vs 低分半区」相对对比。"
        )

    reviewed_n = sum(1 for r in runs if r.get("has_agent_review"))
    if runs and reviewed_n < len(runs):
        limitations.append(
            f"Agent 复核覆盖率 {reviewed_n}/{len(runs)}：未复核视频的制作路由与结构分段以工具信号为主，可能误判真人实拍镜头。"
        )

    if sampling_plan and sampling_plan.get("sampling_bias_note"):
        sampling_bias_note = str(sampling_plan["sampling_bias_note"])
    else:
        sampling_bias_note = (
            f"分母与抽样偏差说明〔工具测量〕：目录样本 N={len(items)}，深度拆解 n={len(runs)}"
            f"（对照组切分口径 `{cohort_split_mode}`：高表现 {len(viral_runs)} vs 对照 {len(baseline_runs)}）。"
            "深度抽样非随机全量遍历，所有规律均以 `support_n / eligible_n` 明示有效分母并列出反例。"
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": utc_now_iso(),
        "platform": str(catalog.get("platform") or "unknown"),
        "account": dict(catalog.get("account") or {}),
        "denominators": {
            "catalog_total": len(items),
            "catalog_scored": catalog_analytics["scored_videos"],
            "analyzed_total": len(runs),
            "analyzed_viral": len(viral_runs),
            "analyzed_baseline": len(baseline_runs),
            "analyzed_reviewed": reviewed_n,
            "cohort_split_mode": cohort_split_mode,
        },
        "catalog_analytics": catalog_analytics,
        "deep_dna": {
            "cohort_comparison": cohort_comparison,
            "analyzed_videos": runs,
        },
        "dna_patterns": dna_patterns,
        "sampling_bias_note": sampling_bias_note,
        "limitations": limitations,
    }


# =============================================================================
# 4. Dual-Output Rendering (Human Visual Atlas + Agent Exhaustive Playbook)
# =============================================================================


def _truncate_px(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_w: float,
) -> str:
    clean = " ".join(str(text or "").split())
    if not clean:
        return ""
    if draw.textlength(clean, font=font) <= max_w:
        return clean
    lo, hi = 1, len(clean)
    best = clean[:1]
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = clean[:mid] + "…"
        if draw.textlength(cand, font=font) <= max_w:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _wrap_px(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_w: float,
    max_lines: int = 2,
) -> list[str]:
    clean = " ".join(str(text or "").split())
    if not clean:
        return []
    lines: list[str] = []
    cur = ""
    for ch in clean:
        cand = cur + ch
        if draw.textlength(cand, font=font) <= max_w:
            cur = cand
        else:
            lines.append(cur)
            cur = ch
            if len(lines) >= max_lines:
                break
    if cur and len(lines) < max_lines:
        lines.append(cur)
    elif cur and len(lines) == max_lines:
        lines[-1] = _truncate_px(draw, lines[-1] + cur, font, max_w)
    return lines[:max_lines]


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    *,
    bg: str,
    fg: str = "#f8fafc",
    outline: str | None = None,
    pad_x: int = 10,
    pad_y: int = 4,
    radius: int = 10,
) -> int:
    tw = math.ceil(draw.textlength(text, font=font))
    bbox = draw.textbbox((0, 0), text, font=font)
    th = max(12, bbox[3] - bbox[1])
    w = tw + pad_x * 2
    h = th + pad_y * 2
    draw.rounded_rectangle([x, y, x + w, y + h], radius=radius, fill=bg, outline=outline, width=1 if outline else 0)
    draw.text((x + pad_x, y + pad_y - bbox[1]), text, fill=fg, font=font)
    return w


def _render_account_dna_png(
    out_path: Path,
    *,
    catalog: dict[str, Any],
    account_dna: dict[str, Any],
    font_path: Path | None = None,
) -> Path:
    """Render 1800x1120 magazine-grade dark Account DNA Visual Atlas via Pillow + load_font."""
    W, H = 1800, 1120
    img = Image.new("RGB", (W, H), "#0b1120")
    draw = ImageDraw.Draw(img)

    f_title = load_font(font_path, 28)
    f_h2 = load_font(font_path, 19)
    f_kpi_val = load_font(font_path, 22)
    f_body = load_font(font_path, 14)
    f_small = load_font(font_path, 12)
    f_tiny = load_font(font_path, 11)

    account = account_dna.get("account") or catalog.get("account") or {}
    platform = str(account_dna.get("platform") or catalog.get("platform") or "unknown").upper()
    nickname = str(account.get("nickname") or account.get("id") or "未命名账号")
    denom = account_dna.get("denominators") or {}
    cat_an = account_dna.get("catalog_analytics") or {}
    deep_dna = account_dna.get("deep_dna") or {}
    cohort = deep_dna.get("cohort_comparison") or {}
    patterns = account_dna.get("dna_patterns") or []
    items = catalog.get("items") or []
    analyzed_ids = {str(r.get("video_id")) for r in (deep_dna.get("analyzed_videos") or [])}

    # --- Top Banner (x: 24..1776, y: 18..122) ---
    draw.rounded_rectangle([24, 18, 1776, 122], radius=14, fill="#0f172a", outline="#1e293b", width=1)
    # Dual accent top bar
    draw.rectangle([38, 18, 900, 22], fill="#38bdf8")
    draw.rectangle([900, 18, 1762, 22], fill="#f43f5e")

    badge_w = _draw_pill(draw, 42, 34, platform, f_small, bg="#1e3a5f", fg="#38bdf8", outline="#38bdf8", pad_x=10, pad_y=4)
    draw.text(
        (42 + badge_w + 14, 30),
        _truncate_px(draw, f"{nickname} · 账号逆向 DNA 图谱", f_title, 760),
        fill="#f8fafc",
        font=f_title,
    )
    as_of = str(catalog.get("as_of") or account_dna.get("generated_at") or "")[:10]
    cadence = cat_an.get("posting_cadence") or {}
    cad_txt = (
        f"更新频率中位 {cadence['median_days_between_posts']:.1f} 天/更"
        if cadence.get("median_days_between_posts") is not None
        else "发布日期部分缺失"
    )
    foll = account.get("followers")
    foll_txt = f"粉丝 {_fmt_compact_int(foll)}" if foll is not None else "粉丝未知"
    draw.text(
        (42, 74),
        _truncate_px(
            draw,
            f"快照日期 {as_of}  |  {foll_txt}  |  {cad_txt}  |  〔工具测量〕目录统计 + 〔混合〕跨片 DNA 规则",
            f_body,
            880,
        ),
        fill="#94a3b8",
        font=f_body,
    )

    # 4 KPI pills on right of top banner
    eng_sum = cat_an.get("engagement_summary") or {}
    dur_dist = cat_an.get("duration_distribution") or {}
    viral_th = eng_sum.get("viral_threshold_engagement")
    basis_zh = "赞" if eng_sum.get("metric_basis") == "likes" else ("播" if eng_sum.get("metric_basis") == "views" else "")
    kpis = [
        ("目录样本 (N)", f"{denom.get('catalog_total', 0)} 条", "#38bdf8"),
        ("深度拆解 (n/N)", f"{denom.get('analyzed_total', 0)}/{denom.get('catalog_total', 0)}", "#a78bfa"),
        ("中位时长", _fmt_duration(dur_dist.get("median_duration_s")), "#10b981"),
        (
            "爆款阈值 (≥2.0x)",
            f"{_fmt_compact_int(viral_th)}{basis_zh}" if viral_th is not None else "无互动指标",
            "#f43f5e",
        ),
    ]
    kx = 976
    for label, val, col in kpis:
        draw.rounded_rectangle([kx, 30, kx + 188, 110], radius=10, fill="#111827", outline="#243045", width=1)
        draw.rectangle([kx + 12, 30, kx + 60, 33], fill=col)
        draw.text((kx + 14, 40), label, fill="#94a3b8", font=f_small)
        draw.text((kx + 14, 66), _truncate_px(draw, val, f_kpi_val, 162), fill="#f8fafc", font=f_kpi_val)
        kx += 198

    # =========================================================================
    # Panel 1 (Upper-Left): Duration vs Outlier Score Scatter (24..888, 138..606)
    # =========================================================================
    p1x0, p1y0, p1x1, p1y1 = 24, 138, 888, 606
    draw.rounded_rectangle([p1x0, p1y0, p1x1, p1y1], radius=14, fill="#111827", outline="#1f2937", width=1)
    draw.text((p1x0 + 20, p1y0 + 16), "01 · 时长 × 离群倍率散点矩阵 〔工具测量〕", fill="#f8fafc", font=f_h2)

    # Legend
    lx = p1x0 + 448
    ly = p1y0 + 20
    for col, txt, ring in (
        ("#f43f5e", "爆款≥2x", False),
        ("#a78bfa", "高于中位", False),
        ("#38bdf8", "基线", False),
        ("#fbbf24", "已深拆", True),
    ):
        if ring:
            draw.ellipse([lx, ly + 3, lx + 11, ly + 14], outline=col, width=2)
        else:
            draw.ellipse([lx, ly + 3, lx + 11, ly + 14], fill=col)
        draw.text((lx + 15, ly + 1), txt, fill="#cbd5e1", font=f_tiny)
        lx += int(draw.textlength(txt, font=f_tiny)) + 28

    plot_x0, plot_y0, plot_x1, plot_y1 = p1x0 + 72, p1y0 + 58, p1x1 - 28, p1y1 - 46
    draw.rectangle([plot_x0, plot_y0, plot_x1, plot_y1], fill="#0b1222", outline="#243045", width=1)

    scatter_pts = [
        it for it in items
        if _safe_float(it.get("duration_s")) is not None and _safe_float(it.get("outlier_score")) is not None
    ]
    if scatter_pts:
        raw_durs = sorted(float(it["duration_s"]) for it in scatter_pts)
        p95_dur = raw_durs[int(0.95 * (len(raw_durs) - 1))] if len(raw_durs) >= 6 else raw_durs[-1]
        x_clipped = raw_durs[-1] > max(60.0, p95_dur * 2.0)
        max_dur = max(30.0, (p95_dur * 1.15) if x_clipped else (raw_durs[-1] * 1.08))
        raw_max_sc = max(float(it["outlier_score"]) for it in scatter_pts)
        y_cap = max(2.6, min(10.0, raw_max_sc * 1.15))

        def _sx(d: float) -> int:
            return round(plot_x0 + max(0.0, min(1.0, d / max_dur)) * (plot_x1 - plot_x0))

        def _sy(sc: float) -> int:
            return round(plot_y1 - max(0.0, min(1.0, sc / y_cap)) * (plot_y1 - plot_y0))

        # Horizontal Y grid + labels
        y_ticks = [0.0, 1.0, 2.0]
        if y_cap > 3.2:
            y_ticks.append(round(y_cap * 0.65, 1))
        y_ticks.append(round(y_cap, 1))
        for yt in sorted(set(y_ticks)):
            yy = _sy(yt)
            if abs(yt - 2.0) < 0.05:
                line_col = "#9f1239"
                lbl_col = "#fb7185"
            elif abs(yt - 1.0) < 0.05:
                line_col = "#0e7490"
                lbl_col = "#38bdf8"
            else:
                line_col = "#1e293b"
                lbl_col = "#64748b"
            draw.line([(plot_x0 + 1, yy), (plot_x1 - 1, yy)], fill=line_col, width=1)
            draw.text((p1x0 + 16, yy - 7), f"{yt:.1f}x", fill=lbl_col, font=f_tiny)

        # Reference annotations
        if 2.0 <= y_cap:
            draw.text((plot_x1 - 118, _sy(2.0) - 16), "2.0x 爆款线", fill="#fb7185", font=f_tiny)
        draw.text((plot_x1 - 118, _sy(1.0) - 16), "1.0x 中位线", fill="#38bdf8", font=f_tiny)

        # X ticks
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            dv = max_dur * frac
            xx = _sx(dv)
            draw.line([(xx, plot_y0 + 1), (xx, plot_y1 - 1)], fill="#172033", width=1)
            tick_lbl = "0s" if frac == 0.0 else (f"≥{_fmt_duration(dv)}" if (frac == 1.0 and x_clipped) else _fmt_duration(dv))
            draw.text((max(plot_x0 - 4, xx - 16), plot_y1 + 8), tick_lbl, fill="#94a3b8", font=f_tiny)
        draw.text(((plot_x0 + plot_x1) // 2 - 42, plot_y1 + 24), "视频时长", fill="#64748b", font=f_tiny)

        # Plot dots (un-analyzed first, analyzed on top)
        ordered_pts = sorted(scatter_pts, key=lambda it: (1 if str(it.get("video_id")) in analyzed_ids else 0))
        label_slots_used: list[tuple[int, int]] = []
        for it in ordered_pts:
            vid = str(it.get("video_id"))
            px = _sx(float(it["duration_s"]))
            sc = float(it["outlier_score"])
            py = _sy(min(sc, y_cap))
            col = _TIER_COLOR.get(str(it.get("performance_tier") or "unscored"), "#94a3b8")
            is_an = vid in analyzed_ids
            r = 7 if is_an else 5
            draw.ellipse([px - r, py - r, px + r, py + r], fill=col, outline="#0b1120", width=1)
            if is_an:
                draw.ellipse([px - r - 4, py - r - 4, px + r + 4, py + r + 4], outline="#fbbf24", width=2)
                # Avoid overlapping labels and flip left when near right border
                if all(abs(px - ox) > 68 or abs(py - oy) > 22 for ox, oy in label_slots_used):
                    lbl = _truncate_px(draw, str(it.get("title") or vid), f_tiny, 128)
                    lw = math.ceil(draw.textlength(lbl, font=f_tiny))
                    if px + 14 + lw <= plot_x1 - 6:
                        tx = px + 14
                    else:
                        tx = max(plot_x0 + 6, px - 14 - lw)
                    ty = max(plot_y0 + 6, min(plot_y1 - 20, py - 18))
                    draw.rounded_rectangle(
                        [tx - 4, ty - 2, tx + lw + 4, ty + 14],
                        radius=4,
                        fill="#0b1222",
                        outline="#334155",
                        width=1,
                    )
                    draw.text((tx, ty), lbl, fill="#fde68a", font=f_tiny)
                    label_slots_used.append((px, py))
    else:
        # Offline / unscored graceful fallback: Duration bucket distribution bars
        draw.text(
            (plot_x0 + 18, plot_y0 + 14),
            "无公开互动指标 · 切换为目录时长档位分布视图（离线模式）",
            fill="#fbbf24",
            font=f_small,
        )
        buckets = dur_dist.get("buckets") or []
        max_cnt = max([int(b.get("count") or 0) for b in buckets] + [1])
        bar_area_y0, bar_area_y1 = plot_y0 + 52, plot_y1 - 36
        n_b = max(1, len(buckets))
        slot_w = (plot_x1 - plot_x0 - 40) / n_b
        for i, b in enumerate(buckets):
            cnt = int(b.get("count") or 0)
            bx0 = round(plot_x0 + 20 + i * slot_w + 10)
            bx1 = round(plot_x0 + 20 + (i + 1) * slot_w - 10)
            bh = round((cnt / max_cnt) * (bar_area_y1 - bar_area_y0))
            by0 = bar_area_y1 - bh
            draw.rounded_rectangle([bx0, by0, bx1, bar_area_y1], radius=6, fill="#38bdf8" if cnt > 0 else "#1e293b")
            draw.text((bx0 + 6, by0 - 18), str(cnt), fill="#f8fafc", font=f_small)
            draw.text((bx0 + 2, bar_area_y1 + 8), str(b.get("bucket")), fill="#94a3b8", font=f_tiny)

    # =========================================================================
    # Panel 2 (Upper-Right): Topic & Title Formula Bars (912..1776, 138..606)
    # =========================================================================
    p2x0, p2y0, p2x1, p2y1 = 912, 138, 1776, 606
    draw.rounded_rectangle([p2x0, p2y0, p2x1, p2y1], radius=14, fill="#111827", outline="#1f2937", width=1)
    draw.text((p2x0 + 20, p2y0 + 16), "02 · 标题公式与话题聚类（含离群溢价）〔工具测量〕", fill="#f8fafc", font=f_h2)

    formulas = (cat_an.get("title_formulas") or [])[:5]
    draw.text((p2x0 + 20, p2y0 + 52), "高频标题公式分布（条数 / 占比 / 较中位溢价）", fill="#94a3b8", font=f_small)
    fy = p2y0 + 78
    max_fc = max([int(f.get("count") or 0) for f in formulas] + [1])
    bar_x0, bar_x1 = p2x0 + 178, p2x1 - 166
    if formulas:
        for f in formulas:
            fname = _truncate_px(draw, str(f.get("formula") or "-"), f_body, 150)
            cnt = int(f.get("count") or 0)
            share = float(f.get("share") or 0.0)
            lift = _safe_float(f.get("lift_vs_median"))
            draw.text((p2x0 + 20, fy + 4), fname, fill="#e2e8f0", font=f_body)
            draw.rounded_rectangle([bar_x0, fy + 3, bar_x1, fy + 25], radius=6, fill="#1e293b")
            bw = max(6, round((cnt / max_fc) * (bar_x1 - bar_x0)))
            bar_col = "#f43f5e" if (lift is not None and lift >= 0.4) else ("#38bdf8" if lift is None or lift >= 0 else "#64748b")
            draw.rounded_rectangle([bar_x0, fy + 3, bar_x0 + bw, fy + 25], radius=6, fill=bar_col)
            draw.text((bar_x0 + 8, fy + 6), f"{cnt}条 ({share:.0%})", fill="#f8fafc", font=f_tiny)
            if lift is not None:
                pill_bg = "#064e3b" if lift >= 0 else "#3f1d2e"
                pill_fg = "#34d399" if lift >= 0 else "#fda4af"
                _draw_pill(draw, bar_x1 + 12, fy + 2, f"均值 {f['avg_outlier_score']:.2f}x ({lift:+.2f})", f_tiny, bg=pill_bg, fg=pill_fg, pad_x=8, pad_y=4)
            else:
                _draw_pill(draw, bar_x1 + 12, fy + 2, "无互动指标", f_tiny, bg="#1e293b", fg="#94a3b8", pad_x=8, pad_y=4)
            fy += 38
    else:
        draw.text((p2x0 + 20, fy + 10), "暂无可分类标题数据。", fill="#64748b", font=f_body)

    # Bottom section of Panel 2: Top 6 Hashtags
    hy_top = p2y0 + 286
    draw.line([(p2x0 + 20, hy_top), (p2x1 - 20, hy_top)], fill="#1f2937", width=1)
    draw.text((p2x0 + 20, hy_top + 12), "高频话题标签 Top 6（出现次数 & 平均离群倍率）", fill="#94a3b8", font=f_small)
    hashtags = (cat_an.get("hashtag_clusters") or [])[:6]
    if hashtags:
        for idx_h, hc in enumerate(hashtags):
            col_i = idx_h % 2
            row_i = idx_h // 2
            hx = p2x0 + 20 + col_i * 416
            hy = hy_top + 42 + row_i * 42
            draw.rounded_rectangle([hx, hy, hx + 400, hy + 34], radius=8, fill="#0f172a", outline="#243045", width=1)
            tag_txt = _truncate_px(draw, str(hc.get("tag") or ""), f_body, 210)
            draw.text((hx + 12, hy + 8), tag_txt, fill="#38bdf8", font=f_body)
            avg_sc = _safe_float(hc.get("avg_outlier_score"))
            meta_txt = f"{hc['count']}条" + (f" · {avg_sc:.2f}x" if avg_sc is not None else "")
            m_col = "#fbbf24" if (avg_sc is not None and avg_sc >= 1.5) else "#cbd5e1"
            tw = int(draw.textlength(meta_txt, font=f_small))
            draw.text((hx + 388 - tw, hy + 9), meta_txt, fill=m_col, font=f_small)
    else:
        draw.text((p2x0 + 20, hy_top + 52), "目录标题/简介未检出 #话题标签。", fill="#64748b", font=f_body)

    # =========================================================================
    # Panel 3 (Lower-Left): Deep DNA Fingerprint + Palette (24..888, 624..1084)
    # =========================================================================
    p3x0, p3y0, p3x1, p3y1 = 24, 624, 888, 1084
    draw.rounded_rectangle([p3x0, p3y0, p3x1, p3y1], radius=14, fill="#111827", outline="#1f2937", width=1)
    split_mode = str(cohort.get("cohort_split_mode") or "unscored_all_runs")
    split_zh = (
        f"爆款 n={denom.get('analyzed_viral', 0)} vs 基线 n={denom.get('analyzed_baseline', 0)}"
        if split_mode == "viral_outlier_vs_baseline"
        else f"高分半区 n={denom.get('analyzed_viral', 0)} vs 低分半区 n={denom.get('analyzed_baseline', 0)}"
        if split_mode == "top_half_vs_bottom_half"
        else f"全深度样本 n={denom.get('analyzed_total', 0)}（无互动对照组）"
    )
    draw.text((p3x0 + 20, p3y0 + 16), f"03 · 深度 DNA 指纹对照（{split_zh}）", fill="#f8fafc", font=f_h2)

    pac = cohort.get("pacing") or {}
    aud = cohort.get("audio") or {}
    st = cohort.get("structure") or {}

    def _scaled_stat(stat_dict: dict[str, Any], mult: float = 1.0) -> tuple[float | None, float | None, float | None]:
        v = _safe_float(stat_dict.get("viral_median"))
        b = _safe_float(stat_dict.get("baseline_median"))
        a = _safe_float(stat_dict.get("all_median"))
        return (
            round(v * mult, 1) if v is not None else None,
            round(b * mult, 1) if b is not None else None,
            round(a * mult, 1) if a is not None else None,
        )

    dna_rows = [
        ("剪辑密度 (刀/分)", *_scaled_stat(pac.get("cuts_per_min") or {}, 1.0), 25.0, "刀/分"),
        ("口播语速 (字/分)", *_scaled_stat(pac.get("cpm") or {}, 1.0), 400.0, "字/分"),
        ("配乐占比 (%)", *_scaled_stat(aud.get("bgm_ratio") or {}, 100.0), 100.0, "%"),
        ("再钩间隔 (秒)", *_scaled_stat(st.get("rehook_interval_s") or {}, 1.0), 90.0, "s"),
    ]

    # Cohort legend
    if split_mode != "unscored_all_runs":
        draw.rectangle([p3x1 - 240, p3y0 + 22, p3x1 - 228, p3y0 + 34], fill="#f43f5e")
        draw.text((p3x1 - 222, p3y0 + 21), "爆款/高分组", fill="#fda4af", font=f_tiny)
        draw.rectangle([p3x1 - 122, p3y0 + 22, p3x1 - 110, p3y0 + 34], fill="#38bdf8")
        draw.text((p3x1 - 104, p3y0 + 21), "基线对照组", fill="#7dd3fc", font=f_tiny)

    gy = p3y0 + 62
    gx0, gx1 = p3x0 + 186, p3x1 - 112
    bar_span = gx1 - gx0
    for label, v_val, b_val, a_val, ref_max, unit in dna_rows:
        draw.text((p3x0 + 20, gy + 12), label, fill="#e2e8f0", font=f_body)
        scale_max = max([ref_max] + [x for x in (v_val, b_val, a_val) if x is not None]) * 1.05
        if split_mode != "unscored_all_runs" and (v_val is not None or b_val is not None):
            # Viral bar
            draw.rounded_rectangle([gx0, gy + 4, gx1, gy + 20], radius=5, fill="#1e293b")
            if v_val is not None:
                vw = max(6, round((v_val / scale_max) * bar_span))
                draw.rounded_rectangle([gx0, gy + 4, gx0 + vw, gy + 20], radius=5, fill="#f43f5e")
                draw.text((gx1 + 10, gy + 4), f"{v_val:.1f}{unit}", fill="#fda4af", font=f_tiny)
            else:
                draw.text((gx1 + 10, gy + 4), "-", fill="#64748b", font=f_tiny)
            # Baseline bar
            draw.rounded_rectangle([gx0, gy + 24, gx1, gy + 40], radius=5, fill="#1e293b")
            if b_val is not None:
                bw = max(6, round((b_val / scale_max) * bar_span))
                draw.rounded_rectangle([gx0, gy + 24, gx0 + bw, gy + 40], radius=5, fill="#38bdf8")
                draw.text((gx1 + 10, gy + 24), f"{b_val:.1f}{unit}", fill="#7dd3fc", font=f_tiny)
            else:
                draw.text((gx1 + 10, gy + 24), "-", fill="#64748b", font=f_tiny)
        else:
            draw.rounded_rectangle([gx0, gy + 11, gx1, gy + 31], radius=6, fill="#1e293b")
            if a_val is not None:
                aw = max(6, round((a_val / scale_max) * bar_span))
                draw.rounded_rectangle([gx0, gy + 11, gx0 + aw, gy + 31], radius=6, fill="#38bdf8")
                draw.text((gx1 + 10, gy + 14), f"{a_val:.1f}{unit}", fill="#e2e8f0", font=f_small)
            else:
                draw.text((gx1 + 10, gy + 14), "未测量", fill="#64748b", font=f_tiny)
        gy += 58

    # Shared Color Palette Swatches at bottom of Panel 3
    pal_y = p3y0 + 308
    draw.line([(p3x0 + 20, pal_y), (p3x1 - 20, pal_y)], fill="#1f2937", width=1)
    draw.text((p3x0 + 20, pal_y + 12), "账号共享视觉色板 DNA（跨片聚类色块 & 出现分母）〔工具测量〕", fill="#94a3b8", font=f_small)
    shared_pal = ((cohort.get("visual_assets") or {}).get("shared_palette") or [])[:8]
    if shared_pal:
        sx = p3x0 + 20
        sw_w = 96
        for sw in shared_pal:
            sw_hex = str(sw.get("hex") or "#1e293b")
            draw.rounded_rectangle([sx, pal_y + 42, sx + sw_w, pal_y + 104], radius=10, fill=sw_hex, outline="#475569", width=1)
            draw.text((sx + 6, pal_y + 110), sw_hex.upper(), fill="#e2e8f0", font=f_tiny)
            draw.text((sx + 6, pal_y + 126), f"{sw['run_count']}/{sw['eligible_n']}片", fill="#94a3b8", font=f_tiny)
            sx += sw_w + 8
    else:
        draw.text((p3x0 + 20, pal_y + 56), "暂无可聚类的跨片色板数据（请先完成至少 1 条单视频深度分析）。", fill="#64748b", font=f_body)

    # =========================================================================
    # Panel 4 (Lower-Right): Top 4 Verified Account DNA Rules (912..1776, 624..1084)
    # =========================================================================
    p4x0, p4y0, p4x1, p4y1 = 912, 624, 1776, 1084
    draw.rounded_rectangle([p4x0, p4y0, p4x1, p4y1], radius=14, fill="#111827", outline="#1f2937", width=1)
    draw.text((p4x0 + 20, p4y0 + 16), "04 · 已核验 Top 4 账号 DNA 规律（含支持分母与反例数）", fill="#f8fafc", font=f_h2)

    top4 = patterns[:4]
    cy = p4y0 + 54
    card_h = 94
    if top4:
        for pat in top4:
            dim = str(pat.get("dimension") or "topic")
            accent = _DIMENSION_COLOR.get(dim, "#38bdf8")
            dim_zh = _DIMENSION_ZH.get(dim, dim)
            draw.rounded_rectangle([p4x0 + 20, cy, p4x1 - 20, cy + card_h], radius=10, fill="#0f172a", outline="#243045", width=1)
            draw.rounded_rectangle([p4x0 + 20, cy, p4x0 + 26, cy + card_h], radius=3, fill=accent)

            px_cur = p4x0 + 38
            dw = _draw_pill(draw, px_cur, cy + 10, dim_zh, f_tiny, bg="#1e293b", fg=accent, outline=accent, pad_x=8, pad_y=3, radius=8)
            px_cur += dw + 8

            src_txt = "工具测量" if pat.get("source") == "tool_measured" else "混合归因"
            src_fg = "#38bdf8" if pat.get("source") == "tool_measured" else "#c084fc"
            sw_pill = _draw_pill(draw, px_cur, cy + 10, src_txt, f_tiny, bg="#172033", fg=src_fg, pad_x=7, pad_y=3, radius=8)
            px_cur += sw_pill + 10

            # Right-side pills: Denominator + Counterexamples
            ce_cnt = len(pat.get("counterexamples") or [])
            ce_txt = f"反例 {ce_cnt} 条" if ce_cnt > 0 else "0 反例"
            ce_bg = "#451a03" if ce_cnt > 0 else "#064e3b"
            ce_fg = "#fbbf24" if ce_cnt > 0 else "#34d399"
            ce_w = math.ceil(draw.textlength(ce_txt, font=f_tiny)) + 16
            _draw_pill(draw, p4x1 - 30 - ce_w, cy + 10, ce_txt, f_tiny, bg=ce_bg, fg=ce_fg, pad_x=8, pad_y=3, radius=8)

            pct = round(float(pat.get("support_rate") or 0.0) * 100)
            den_txt = f"支持 {pat.get('support_n', 0)}/{pat.get('eligible_n', 0)} · {pct}%"
            den_w = math.ceil(draw.textlength(den_txt, font=f_tiny)) + 18
            _draw_pill(
                draw,
                p4x1 - 30 - ce_w - 8 - den_w,
                cy + 10,
                den_txt,
                f_tiny,
                bg="#1e3a5f",
                fg="#7dd3fc",
                pad_x=9,
                pad_y=3,
                radius=8,
            )

            title_max_w = max(120, (p4x1 - 30 - ce_w - 8 - den_w - 10) - px_cur)
            draw.text(
                (px_cur, cy + 12),
                _truncate_px(draw, str(pat.get("title") or ""), f_body, title_max_w),
                fill="#f8fafc",
                font=f_body,
            )

            rule_lines = _wrap_px(draw, str(pat.get("rule") or ""), f_small, (p4x1 - 34) - (p4x0 + 38), max_lines=2)
            ry = cy + 42
            for rline in rule_lines:
                draw.text((p4x0 + 38, ry), rline, fill="#cbd5e1", font=f_small)
                ry += 20
            cy += card_h + 10
    else:
        draw.text((p4x0 + 24, cy + 20), "暂无足够样本提炼账号级 DNA 规律。", fill="#64748b", font=f_body)

    # --- Footer Disclaimer ---
    lim_summary = (account_dna.get("limitations") or [account_dna.get("sampling_bias_note") or ""])[0]
    footer_txt = _truncate_px(
        draw,
        f"[口径提示] {lim_summary}  |  Video-REA-Studio v2.0",
        f_tiny,
        W - 48,
    )
    draw.text((26, H - 26), footer_txt, fill="#64748b", font=f_tiny)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    return out_path


def _safe_json_for_html_script(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")


def _render_account_atlas_html(
    out_path: Path,
    *,
    catalog: dict[str, Any],
    account_dna: dict[str, Any],
) -> Path:
    """Render ultra-minimal, zero-CDN interactive Account Atlas HTML5 + inline SVG."""
    account = account_dna.get("account") or catalog.get("account") or {}
    platform = str(account_dna.get("platform") or catalog.get("platform") or "unknown").upper()
    nickname = str(account.get("nickname") or account.get("id") or "未命名账号")
    denom = account_dna.get("denominators") or {}
    cat_an = account_dna.get("catalog_analytics") or {}
    deep_dna = account_dna.get("deep_dna") or {}
    cohort = deep_dna.get("cohort_comparison") or {}
    patterns = account_dna.get("dna_patterns") or []
    items = catalog.get("items") or []
    analyzed_map = {str(r.get("video_id")): r for r in (deep_dna.get("analyzed_videos") or [])}

    # Build interactive SVG scatter payload
    svg_w, svg_h = 820, 400
    pad_l, pad_r, pad_t, pad_b = 58, 24, 24, 44
    pw = svg_w - pad_l - pad_r
    ph = svg_h - pad_t - pad_b

    scatter_items = [
        it for it in items
        if _safe_float(it.get("duration_s")) is not None
    ]
    scored_scatter = [it for it in scatter_items if _safe_float(it.get("outlier_score")) is not None]

    svg_elements: list[str] = []
    js_videos: list[dict[str, Any]] = []

    if scored_scatter:
        raw_durs_s = sorted(float(it["duration_s"]) for it in scored_scatter)
        p95_dur_s = raw_durs_s[int(0.95 * (len(raw_durs_s) - 1))] if len(raw_durs_s) >= 6 else raw_durs_s[-1]
        x_clipped_s = raw_durs_s[-1] > max(60.0, p95_dur_s * 2.0)
        max_dur = max(30.0, (p95_dur_s * 1.15) if x_clipped_s else (raw_durs_s[-1] * 1.08))
        raw_max_sc = max(float(it["outlier_score"]) for it in scored_scatter)
        y_cap = max(2.6, min(10.0, raw_max_sc * 1.15))

        def _sx(d: float) -> float:
            return round(pad_l + max(0.0, min(1.0, d / max_dur)) * pw, 1)

        def _sy(sc: float) -> float:
            return round(pad_t + ph - max(0.0, min(1.0, sc / y_cap)) * ph, 1)

        for yt, col, dash in ((1.0, "#0ea5e9", "4 4"), (2.0, "#f43f5e", "6 4")):
            if yt <= y_cap:
                yy = _sy(yt)
                svg_elements.append(
                    f'<line x1="{pad_l}" y1="{yy}" x2="{svg_w - pad_r}" y2="{yy}" '
                    f'stroke="{col}" stroke-width="1.2" stroke-dasharray="{dash}" opacity="0.8"/>'
                )
                svg_elements.append(
                    f'<text x="{pad_l - 8}" y="{yy + 4}" text-anchor="end" fill="{col}" font-size="11">{yt:.1f}x</text>'
                )

        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            dv = max_dur * frac
            xx = _sx(dv)
            svg_elements.append(
                f'<line x1="{xx}" y1="{pad_t}" x2="{xx}" y2="{pad_t + ph}" stroke="#1e293b" stroke-width="1"/>'
            )
            tick_txt = "0s" if frac == 0.0 else (f"≥{_fmt_duration(dv)}" if (frac == 1.0 and x_clipped_s) else _fmt_duration(dv))
            svg_elements.append(
                f'<text x="{xx}" y="{svg_h - 14}" text-anchor="middle" fill="#94a3b8" font-size="11">{html.escape(tick_txt)}</text>'
            )

        for idx_i, it in enumerate(scored_scatter):
            vid = str(it.get("video_id") or f"v_{idx_i}")
            dur = float(it["duration_s"])
            sc = float(it["outlier_score"])
            tier = str(it.get("performance_tier") or "unscored")
            is_an = vid in analyzed_map
            cx = _sx(dur)
            cy = _sy(min(sc, y_cap))
            col = _TIER_COLOR.get(tier, "#94a3b8")
            rad = 7 if is_an else 5.5
            an_run = analyzed_map.get(vid) or {}
            js_videos.append(
                {
                    "idx": idx_i,
                    "video_id": vid,
                    "title": str(it.get("title") or vid),
                    "duration_label": _fmt_duration(dur),
                    "duration_s": dur,
                    "outlier_score": sc,
                    "tier": tier,
                    "tier_zh": _TIER_ZH.get(tier, tier),
                    "likes": it.get("likes"),
                    "views": it.get("views"),
                    "collects": it.get("collects"),
                    "comments": it.get("comments"),
                    "collect_to_like_ratio": it.get("collect_to_like_ratio"),
                    "publish_time": (str(it.get("publish_time") or "")[:10]) or "-",
                    "hashtags": list(it.get("hashtags") or []),
                    "analyzed": is_an,
                    "deep": {
                        "cuts_per_min": an_run.get("cuts_per_min"),
                        "cpm": an_run.get("cpm"),
                        "bgm_ratio": an_run.get("bgm_ratio"),
                        "hook_formula": an_run.get("hook_formula"),
                        "ending_mode": _ENDING_MODE_ZH.get(str(an_run.get("ending_mode") or ""), "-"),
                        "sentence_sync_excess_pct": an_run.get("sentence_sync_excess_pct"),
                    }
                    if is_an
                    else None,
                }
            )
            if is_an:
                svg_elements.append(
                    f'<circle class="dot-ring" data-idx="{idx_i}" data-tier="{html.escape(tier)}" data-an="1" '
                    f'cx="{cx}" cy="{cy}" r="{rad + 4}" fill="none" stroke="#fbbf24" stroke-width="2"/>'
                )
            svg_elements.append(
                f'<circle class="dot" tabindex="0" role="button" data-idx="{idx_i}" '
                f'data-tier="{html.escape(tier)}" data-an="{"1" if is_an else "0"}" '
                f'cx="{cx}" cy="{cy}" r="{rad}" fill="{col}" stroke="#0b1120" stroke-width="1.2">'
                f'<title>{html.escape(str(it.get("title") or vid))} ({sc:.2f}x · {_fmt_duration(dur)})</title></circle>'
            )
    else:
        svg_elements.append(
            f'<text x="{svg_w // 2}" y="{svg_h // 2}" text-anchor="middle" fill="#94a3b8" font-size="14">'
            "无公开互动指标（离线目录模式）：散点图需至少 3 条带点赞或播放量的视频。</text>"
        )

    # Formula bars HTML
    formula_bars_html: list[str] = []
    formulas = cat_an.get("title_formulas") or []
    max_fc = max([int(f.get("count") or 0) for f in formulas] + [1])
    for f in formulas[:6]:
        pct_w = max(4, round((int(f["count"]) / max_fc) * 100))
        lift = _safe_float(f.get("lift_vs_median"))
        lift_badge = (
            f'<span class="badge {"pos" if lift >= 0 else "neg"}">{f["avg_outlier_score"]:.2f}x ({lift:+.2f})</span>'
            if lift is not None
            else '<span class="badge muted">无指标</span>'
        )
        formula_bars_html.append(
            f'<div class="bar-row">'
            f'<div class="bar-label">{html.escape(str(f["formula"]))}</div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{pct_w}%">'
            f'<span>{f["count"]}条 ({float(f["share"]):.0%})</span></div></div>'
            f'{lift_badge}</div>'
        )

    # Palette swatches HTML
    swatches_html: list[str] = []
    for sw in (cohort.get("visual_assets") or {}).get("shared_palette") or []:
        hx = html.escape(str(sw["hex"]))
        swatches_html.append(
            f'<button type="button" class="swatch" data-hex="{hx}" title="点击复制 {hx}">'
            f'<span class="swatch-box" style="background:{hx}"></span>'
            f'<span class="swatch-hex">{hx.upper()}</span>'
            f'<span class="swatch-cnt">{sw["run_count"]}/{sw["eligible_n"]}片</span></button>'
        )

    # Expandable DNA Pattern cards HTML
    pattern_cards_html: list[str] = []
    for pat in patterns:
        dim = str(pat.get("dimension") or "topic")
        dim_zh = _DIMENSION_ZH.get(dim, dim)
        accent = _DIMENSION_COLOR.get(dim, "#38bdf8")
        src_zh = "〔工具测量〕" if pat.get("source") == "tool_measured" else "〔混合〕"
        ce_list = pat.get("counterexamples") or []
        pct = round(float(pat.get("support_rate") or 0.0) * 100)
        refs_html = "".join(
            f'<span class="ref-chip">{html.escape(str(r))}</span>' for r in (pat.get("video_refs") or [])
        ) or '<span class="muted">无</span>'
        if ce_list:
            ce_rows = "".join(
                f'<li><code>{html.escape(str(c["video_id"]))}</code> '
                f'<strong>{html.escape(str(c["title"]))}</strong> — {html.escape(str(c["why_exception"]))}</li>'
                for c in ce_list
            )
            ce_block = f'<ul class="ce-list">{ce_rows}</ul>'
        else:
            ce_block = '<p class="muted">当前有效分母内无反例（0 例）。</p>'

        pattern_cards_html.append(
            f'<details class="dna-card" style="border-left:4px solid {accent}">'
            f'<summary>'
            f'<span class="pill" style="color:{accent};border-color:{accent}">{html.escape(dim_zh)}</span>'
            f'<span class="dna-title">{html.escape(str(pat["title"]))}</span>'
            f'<span class="pill denom">支持 {pat["support_n"]}/{pat["eligible_n"]} ({pct}%)</span>'
            f'<span class="pill {"ce-warn" if ce_list else "ce-ok"}">反例 {len(ce_list)}</span>'
            f'<span class="pill muted">{src_zh}</span>'
            f'</summary>'
            f'<div class="dna-body">'
            f'<p class="dna-rule">{html.escape(str(pat["rule"]))}</p>'
            f'<div class="sub-hdr">支持视频 ({len(pat.get("video_refs") or [])})</div>'
            f'<div class="ref-wrap">{refs_html}</div>'
            f'<div class="sub-hdr">反例与例外说明 ({len(ce_list)})</div>'
            f'{ce_block}'
            f'</div></details>'
        )

    lim_html = "".join(f"<li>{html.escape(str(x))}</li>" for x in (account_dna.get("limitations") or []))
    eng_sum = cat_an.get("engagement_summary") or {}
    dur_dist = cat_an.get("duration_distribution") or {}
    viral_th = eng_sum.get("viral_threshold_engagement")

    page_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(nickname)} · Account DNA Atlas | Video-REA-Studio v2.0</title>
<style>
:root {{
  --bg: #0b1120; --panel: #111827; --card: #0f172a; --border: #1f2937;
  --text: #f8fafc; --muted: #94a3b8; --cyan: #38bdf8; --rose: #f43f5e; --gold: #fbbf24; --green: #10b981;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; padding: 24px; background: var(--bg); color: var(--text);
  font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", system-ui, -apple-system, sans-serif;
  line-height: 1.55;
}}
.wrap {{ max-width: 1380px; margin: 0 auto; }}
header {{
  background: var(--card); border: 1px solid var(--border); border-radius: 14px;
  padding: 20px 24px; margin-bottom: 18px; border-top: 3px solid var(--cyan);
}}
.hdr-top {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 14px; }}
h1 {{ margin: 0; font-size: 24px; }}
.tag {{ display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 12px; background: #1e3a5f; color: var(--cyan); margin-right: 8px; }}
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-top: 16px; }}
.kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }}
.kpi-l {{ font-size: 12px; color: var(--muted); }}
.kpi-v {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
.bias-box {{
  margin-top: 14px; padding: 10px 14px; border-radius: 10px; background: #172033;
  border-left: 3px solid var(--gold); font-size: 13px; color: #cbd5e1;
}}
.grid-2 {{ display: grid; grid-template-columns: 1.55fr 1fr; gap: 18px; margin-bottom: 18px; }}
@media (max-width: 980px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
section {{
  background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
  padding: 18px 20px; margin-bottom: 18px;
}}
h2 {{ margin: 0 0 12px 0; font-size: 17px; color: var(--text); }}
.filters {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }}
.flt {{
  background: var(--card); color: var(--muted); border: 1px solid var(--border);
  border-radius: 999px; padding: 4px 12px; font-size: 12px; cursor: pointer;
}}
.flt.active {{ background: #1e3a5f; color: var(--cyan); border-color: var(--cyan); }}
svg.scatter {{ width: 100%; height: auto; background: #0b1222; border-radius: 10px; border: 1px solid #1e293b; }}
circle.dot {{ cursor: pointer; transition: opacity .15s, r .15s; }}
circle.dot.dim, circle.dot-ring.dim {{ opacity: 0.12; }}
.inspector {{
  background: var(--card); border: 1px solid var(--border); border-radius: 10px;
  padding: 16px; min-height: 280px; font-size: 13px;
}}
.inspector h3 {{ margin: 0 0 8px 0; font-size: 15px; }}
.kv {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin: 10px 0; }}
.kv div {{ background: #111827; padding: 8px 10px; border-radius: 8px; }}
.kv span {{ display: block; font-size: 11px; color: var(--muted); }}
.dna-list {{ display: grid; gap: 10px; }}
details.dna-card {{
  background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px;
}}
details.dna-card summary {{
  cursor: pointer; list-style: none; display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
}}
.dna-title {{ font-weight: 600; flex: 1; min-width: 180px; }}
.pill {{ font-size: 11px; padding: 2px 8px; border-radius: 999px; border: 1px solid #334155; }}
.pill.denom {{ background: #1e3a5f; color: #7dd3fc; border-color: #1e3a5f; }}
.pill.ce-warn {{ background: #451a03; color: #fbbf24; border-color: #78350f; }}
.pill.ce-ok {{ background: #064e3b; color: #34d399; border-color: #065f46; }}
.pill.muted {{ color: var(--muted); background: #172033; }}
.dna-body {{ margin-top: 10px; padding-top: 10px; border-top: 1px solid var(--border); font-size: 13px; }}
.sub-hdr {{ font-size: 12px; color: var(--muted); margin: 10px 0 6px 0; font-weight: 600; }}
.ref-wrap {{ display: flex; flex-wrap: wrap; gap: 6px; }}
.ref-chip {{ font-size: 12px; padding: 2px 8px; border-radius: 6px; background: #1e293b; color: #e2e8f0; font-family: monospace; }}
.ce-list {{ margin: 4px 0 0 18px; padding: 0; color: #fde68a; }}
.bar-row {{ display: grid; grid-template-columns: 140px 1fr 130px; align-items: center; gap: 10px; margin-bottom: 10px; font-size: 13px; }}
.bar-track {{ background: #1e293b; border-radius: 6px; height: 24px; overflow: hidden; }}
.bar-fill {{ background: linear-gradient(90deg, #0284c7, #38bdf8); height: 100%; display: flex; align-items: center; padding-left: 8px; font-size: 11px; white-space: nowrap; }}
.badge {{ font-size: 11px; padding: 3px 8px; border-radius: 8px; text-align: center; }}
.badge.pos {{ background: #064e3b; color: #34d399; }}
.badge.neg {{ background: #3f1d2e; color: #fda4af; }}
.badge.muted {{ background: #1e293b; color: var(--muted); }}
.swatches {{ display: flex; flex-wrap: wrap; gap: 10px; }}
.swatch {{
  background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 8px;
  cursor: pointer; color: var(--text); text-align: left; width: 104px;
}}
.swatch-box {{ display: block; height: 42px; border-radius: 6px; border: 1px solid #475569; margin-bottom: 6px; }}
.swatch-hex {{ display: block; font-size: 11px; font-family: monospace; }}
.swatch-cnt {{ display: block; font-size: 11px; color: var(--muted); }}
.atlas-img {{ width: 100%; height: auto; border-radius: 10px; border: 1px solid var(--border); display: block; }}
.muted {{ color: var(--muted); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="hdr-top">
      <div><span class="tag">{html.escape(platform)}</span><h1>{html.escape(nickname)} · 账号逆向 DNA 图谱</h1></div>
      <div class="muted">生成时间 {html.escape(str(account_dna.get("generated_at") or "")[:19].replace("T", " "))} UTC · {html.escape(SCHEMA_VERSION)}</div>
    </div>
    <div class="kpis">
      <div class="kpi"><div class="kpi-l">目录样本数 (N)</div><div class="kpi-v">{denom.get("catalog_total", 0)} 条</div></div>
      <div class="kpi"><div class="kpi-l">深度拆解样本 (n/N)</div><div class="kpi-v">{denom.get("analyzed_total", 0)} / {denom.get("catalog_total", 0)}</div></div>
      <div class="kpi"><div class="kpi-l">中位时长 〔工具测量〕</div><div class="kpi-v">{html.escape(_fmt_duration(dur_dist.get("median_duration_s")))}</div></div>
      <div class="kpi"><div class="kpi-l">爆款阈值 (≥2.0x)</div><div class="kpi-v">{html.escape(_fmt_compact_int(viral_th)) if viral_th is not None else "无互动指标"}</div></div>
    </div>
    <div class="bias-box">
      <strong>口径与抽样偏差声明：</strong>{html.escape(str(account_dna.get("sampling_bias_note") or ""))}
      {f'<ul style="margin:6px 0 0 18px;padding:0">{lim_html}</ul>' if lim_html else ""}
    </div>
  </header>

  <div class="grid-2">
    <section style="margin-bottom:0">
      <h2>01 · 交互式时长 × 离群倍率散点矩阵 〔工具测量〕</h2>
      <div class="filters" id="scatterFilters">
        <button type="button" class="flt active" data-filter="all">全部 ({len(scored_scatter)})</button>
        <button type="button" class="flt" data-filter="viral_outlier">爆款 ≥2.0x</button>
        <button type="button" class="flt" data-filter="baseline">中位基线</button>
        <button type="button" class="flt" data-filter="analyzed">已深度拆解 (◎)</button>
      </div>
      <svg class="scatter" viewBox="0 0 {svg_w} {svg_h}" role="img" aria-label="Duration vs Outlier Score Scatter">
        {"".join(svg_elements)}
      </svg>
    </section>
    <section style="margin-bottom:0">
      <h2>节点详情检视器（悬停或点击散点）</h2>
      <div class="inspector" id="inspector">
        <p class="muted">将鼠标悬停或点击左侧任意视频圆点，查看标题、时长、离群倍率、话题标签及深度拆解指纹。</p>
      </div>
    </section>
  </div>

  <section>
    <h2>02 · 可展开账号 DNA 规律卡片（点击查看支持样本与反例）</h2>
    <div class="dna-list">
      {"".join(pattern_cards_html) or '<p class="muted">暂无可核验的账号 DNA 规律。</p>'}
    </div>
  </section>

  <div class="grid-2">
    <section style="margin-bottom:0">
      <h2>03 · 标题公式分布与离群溢价 〔工具测量〕</h2>
      {"".join(formula_bars_html) or '<p class="muted">暂无标题公式统计。</p>'}
    </section>
    <section style="margin-bottom:0">
      <h2>04 · 账号共享色板 DNA 〔工具测量〕</h2>
      <div class="swatches" id="swatchStrip">
        {"".join(swatches_html) or '<p class="muted">暂无跨片共享色板数据。</p>'}
      </div>
    </section>
  </div>

  <section>
    <h2>05 · 杂志级静态总览图（account_dna.png）</h2>
    <img class="atlas-img" src="account_dna.png" alt="Account DNA Visual Atlas">
  </section>
</div>
<script>
const VIDEOS = {_safe_json_for_html_script(js_videos)};
const insp = document.getElementById("inspector");
function esc(s) {{
  return String(s ?? "-").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}}
function renderInspector(v) {{
  if (!v) return;
  const tags = (v.hashtags || []).map(t => `<span class="ref-chip">${{esc(t)}}</span>`).join(" ") || '<span class="muted">无</span>';
  let deepHtml = "";
  if (v.analyzed && v.deep) {{
    const bgm = v.deep.bgm_ratio != null ? (v.deep.bgm_ratio * 100).toFixed(1) + "%" : "-";
    const sync = v.deep.sentence_sync_excess_pct != null ? (v.deep.sentence_sync_excess_pct >= 0 ? "+" : "") + v.deep.sentence_sync_excess_pct + "pp vs 随机" : "-";
    deepHtml = `<div class="sub-hdr">深度拆解 DNA 指纹</div><div class="kv">
      <div><span>剪辑密度</span>${{esc(v.deep.cuts_per_min)}} 刀/分</div>
      <div><span>口播语速</span>${{esc(v.deep.cpm)}} 字/分</div>
      <div><span>BGM占比 / 收口</span>${{esc(bgm)}} · ${{esc(v.deep.ending_mode)}}</div>
      <div><span>句首同步超额</span>${{esc(sync)}}</div>
    </div>`;
  }}
  insp.innerHTML = `
    <h3>${{esc(v.title)}}</h3>
    <div style="margin-bottom:8px">
      <span class="pill denom">${{esc(v.tier_zh)}}</span>
      <span class="pill">${{v.analyzed ? "◎ 已深度拆解" : "仅目录元数据"}}</span>
      <span class="pill muted">${{esc(v.publish_time)}}</span>
    </div>
    <div class="kv">
      <div><span>离群倍率</span><strong>${{v.outlier_score.toFixed(2)}}x</strong></div>
      <div><span>时长</span>${{esc(v.duration_label)}}</div>
      <div><span>赞 / 播</span>${{esc(v.likes)}} / ${{esc(v.views)}}</div>
      <div><span>藏赞比</span>${{v.collect_to_like_ratio != null ? v.collect_to_like_ratio : "-"}}</div>
    </div>
    <div class="sub-hdr">话题标签</div><div class="ref-wrap">${{tags}}</div>${{deepHtml}}`;
}}
document.querySelectorAll("circle.dot").forEach(el => {{
  const show = () => renderInspector(VIDEOS[Number(el.dataset.idx)]);
  el.addEventListener("mouseenter", show);
  el.addEventListener("click", show);
  el.addEventListener("focus", show);
}});
if (VIDEOS.length > 0) renderInspector(VIDEOS[0]);
document.querySelectorAll("#scatterFilters .flt").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll("#scatterFilters .flt").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    const f = btn.dataset.filter;
    document.querySelectorAll("circle.dot, circle.dot-ring").forEach(c => {{
      const match = f === "all" || (f === "analyzed" ? c.dataset.an === "1" : c.dataset.tier === f);
      c.classList.toggle("dim", !match);
    }});
  }});
}});
document.querySelectorAll(".swatch").forEach(btn => {{
  btn.addEventListener("click", () => {{
    const hx = btn.dataset.hex;
    if (navigator.clipboard) navigator.clipboard.writeText(hx).catch(() => {{}});
  }});
}});
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page_html, encoding="utf-8")
    return out_path


def _esc_md(val: Any) -> str:
    return str(val if val is not None else "-").replace("|", "\\|").replace("\n", " ")


def _render_agent_playbooks(
    agent_dir: Path,
    *,
    catalog: dict[str, Any],
    sampling_plan: dict[str, Any],
    account_dna: dict[str, Any],
) -> dict[str, Path]:
    agent_dir.mkdir(parents=True, exist_ok=True)

    cat_json_path = agent_dir / "account_catalog.json"
    plan_json_path = agent_dir / "sampling_plan.json"
    dna_json_path = agent_dir / "account_dna.json"
    cat_json_path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
    plan_json_path.write_text(json.dumps(sampling_plan, ensure_ascii=False, indent=2), encoding="utf-8")
    dna_json_path.write_text(json.dumps(account_dna, ensure_ascii=False, indent=2), encoding="utf-8")

    account = account_dna.get("account") or catalog.get("account") or {}
    nickname = str(account.get("nickname") or account.get("id") or "unknown")
    platform = str(account_dna.get("platform") or catalog.get("platform") or "unknown")
    denom = account_dna.get("denominators") or {}
    cat_an = account_dna.get("catalog_analytics") or {}
    deep = account_dna.get("deep_dna") or {}
    cohort = deep.get("cohort_comparison") or {}
    runs = deep.get("analyzed_videos") or []
    patterns = account_dna.get("dna_patterns") or []

    # --- 01_account_positioning_and_hits.md ---
    cov = catalog.get("coverage") or {}
    cad = cat_an.get("posting_cadence") or {}
    dur = cat_an.get("duration_distribution") or {}
    eng = cat_an.get("engagement_summary") or {}
    ovb = cat_an.get("outlier_vs_baseline_catalog") or {}

    md1: list[str] = [
        f"# 01 · 账号定位、目录分布与爆款命中分析｜{nickname}",
        "",
        "> **来源声明**：本文件全部统计项均为 **〔工具测量〕**，严格保留缺失值与抽样偏差说明。",
        "",
        "## 1. 账号快照与目录覆盖率〔工具测量〕",
        f"- **平台 / 账号**: `{platform}` / `{nickname}` (ID: `{account.get('id')}`)",
        f"- **简介**: {account.get('bio') or '（无）'}",
        f"- **规模**: 粉丝 `{_fmt_compact_int(account.get('followers'))}` | 总获赞 `{_fmt_compact_int(account.get('total_likes'))}` | 主页声明作品 `{account.get('video_count_declared')}`",
        f"- **本次目录覆盖**: 拉取 `{cov.get('fetched_count', 0)}` / 上限 `{cov.get('max_requested', 0)}` | 互动指标覆盖率 `{float(cov.get('metrics_coverage_ratio') or 0.0):.0%}` | 是否非全量 `{cov.get('is_partial')}`",
        f"- **发布节奏**: 有效日期 `{cad.get('dated_count', 0)}` 条 | 中位发片间隔 `{cad.get('median_days_between_posts')} 天` | 估测月更 `{cad.get('posts_per_month_est')} 条/月`",
        f"- **互动基准**: 指标口径 `{eng.get('metric_basis') or 'none'}` | 中位数 `{eng.get('median_engagement')}` | 爆款阈值 (≥2.0x) `{eng.get('viral_threshold_engagement')}` | 中位藏赞比 `{eng.get('median_collect_to_like_ratio')}` | 中位评赞比 `{eng.get('median_comment_to_like_ratio')}`",
        "",
        "## 2. 时长结构分布〔工具测量〕",
        f"- 中位时长 `{_fmt_duration(dur.get('median_duration_s'))}` | 均值 `{_fmt_duration(dur.get('mean_duration_s'))}` | 区间 `{_fmt_duration(dur.get('min_duration_s'))}` ~ `{_fmt_duration(dur.get('max_duration_s'))}`",
        "",
        "| 时长档位 | 视频数 | 占比 |",
        "| --- | ---: | ---: |",
    ]
    for b in dur.get("buckets") or []:
        md1.append(f"| `{b['bucket']}` | {b['count']} | {float(b['share']):.1%} |")

    md1.extend([
        "",
        "## 3. 标题公式与离群溢价〔工具测量〕",
        "| 标题公式 | 命中条数 / 有效分母 | 占比 | 均离群倍率 | 较中位溢价 | 爆款条数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for f in cat_an.get("title_formulas") or []:
        avg_s = f"{f['avg_outlier_score']:.2f}x" if f.get("avg_outlier_score") is not None else "-"
        lift_s = f"{f['lift_vs_median']:+.2f}x" if f.get("lift_vs_median") is not None else "-"
        md1.append(
            f"| {_esc_md(f['formula'])} | {f['count']}/{f['eligible_n']} | {float(f['share']):.1%} | {avg_s} | {lift_s} | {f['viral_count']} |"
        )

    md1.extend([
        "",
        "## 4. 高频话题标签聚类〔工具测量〕",
        "| 标签 | 出现次数 | 占比 | 均离群倍率 | 爆款数 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for hc in (cat_an.get("hashtag_clusters") or [])[:12]:
        avg_s = f"{hc['avg_outlier_score']:.2f}x" if hc.get("avg_outlier_score") is not None else "-"
        md1.append(
            f"| `{_esc_md(hc['tag'])}` | {hc['count']} | {float(hc['share']):.1%} | {avg_s} | {hc['viral_count']} |"
        )

    md1.extend([
        "",
        "## 5. 目录级爆款 vs 基线对比〔工具测量〕",
        f"- 对比分组：爆款 `n={ovb.get('viral_n', 0)}` vs 对照 `n={ovb.get('baseline_n', 0)}`（口径 `{ovb.get('baseline_basis')}`）",
        f"- 时长中位数：爆款 `{_fmt_duration(ovb.get('viral_median_duration_s'))}` vs 基线 `{_fmt_duration(ovb.get('baseline_median_duration_s'))}`（差值 `{ovb.get('duration_delta_s')}s`）",
        f"- 藏赞比中位数：爆款 `{ovb.get('viral_median_collect_to_like')}` vs 基线 `{ovb.get('baseline_median_collect_to_like')}`",
        "",
        "## 6. 成本感知分层抽样计划（`sampling_plan.json`）",
        f"> {sampling_plan.get('sampling_bias_note') or account_dna.get('sampling_bias_note')}",
        "",
        "| 序号 | Video ID | 标题 | 时长 | 离群倍率 | 抽样角色 | 理由 |",
        "| ---: | --- | --- | ---: | ---: | --- | --- |",
    ])
    for s in sampling_plan.get("selected") or []:
        sc_s = f"{float(s['outlier_score']):.2f}x" if _safe_float(s.get("outlier_score")) is not None else "-"
        md1.append(
            f"| {s['rank']} | `{_esc_md(s['video_id'])}` | {_esc_md(s['title'])} | {_fmt_duration(s.get('duration_s'))} | {sc_s} | `{s['selection_reason']}` | {_esc_md(s['rationale'])} |"
        )
    p01 = agent_dir / "01_account_positioning_and_hits.md"
    p01.write_text("\n".join(md1) + "\n", encoding="utf-8")

    # --- 02_reusable_style_and_assets_dna.md ---
    vis_c = cohort.get("visual_assets") or {}
    aud_c = cohort.get("audio") or {}
    pac_c = cohort.get("pacing") or {}
    md2: list[str] = [
        f"# 02 · 可复用视觉风格、资产与声音 DNA｜{nickname}",
        "",
        f"> **样本分母**：深度拆解 `n={denom.get('analyzed_total', 0)}/{denom.get('catalog_total', 0)}`（对照切分 `{denom.get('cohort_split_mode')}`）。",
        "> **同步指标口径**：所有音画句首同步数据均以 **较随机机会基线超额百分点（vs random baseline）** 衡量，杜绝无基线误判。",
        "",
        "## 1. 深度样本逐片 DNA 矩阵〔工具测量 + 混合标注〕",
        "| Video ID | 层级 | 时长 | 切镜/分 | 画面变化/分 | 语速(字/分) | BGM占比 | BPM / 调性 | 句首同步超额(vs随机) | 收口模式 | 主导视觉路由 | 模板数 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | --- | ---: |",
    ]
    for r in runs:
        bgm_s = f"{float(r['bgm_ratio']) * 100:.1f}%" if _safe_float(r.get("bgm_ratio")) is not None else "-"
        sync_s = (
            f"{float(r['sentence_sync_excess_pct']):+.1f}pp"
            if _safe_float(r.get("sentence_sync_excess_pct")) is not None
            else "-"
        )
        bpm_key = f"{r.get('bpm') or '-'} / {r.get('musical_key') or '-'}"
        prod_zh = PRODUCTION_LABEL_ZH.get(str(r.get("dominant_production_label") or ""), str(r.get("dominant_production_label") or "-"))
        end_zh = _ENDING_MODE_ZH.get(str(r.get("ending_mode") or "unknown"), str(r.get("ending_mode") or "-"))
        md2.append(
            f"| `{_esc_md(r['video_id'])}` | `{r.get('performance_tier')}` | {_fmt_duration(r.get('duration_s'))} | "
            f"{r.get('cuts_per_min') if r.get('cuts_per_min') is not None else '-'} | "
            f"{r.get('visual_change_per_min') if r.get('visual_change_per_min') is not None else '-'} | "
            f"{r.get('cpm') if r.get('cpm') is not None else '-'} | {bgm_s} | {_esc_md(bpm_key)} | "
            f"{sync_s} | {_esc_md(end_zh)} | {_esc_md(prod_zh)} | {r.get('template_count', 0)} |"
        )

    md2.extend([
        "",
        "## 2. 爆款 vs 基线核心参数对照〔工具测量〕",
        "| 维度指标 | 全深度中位 | 爆款/高分中位 | 基线对照中位 | 差值 (Δ) | 有效分母 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name, stat in (
        ("剪辑密度 (刀/分)", pac_c.get("cuts_per_min") or {}),
        ("画面变化密度 (次/分)", pac_c.get("visual_change_per_min") or {}),
        ("口播语速 (字/分)", pac_c.get("cpm") or {}),
        ("BGM 占比 (0-1)", aud_c.get("bgm_ratio") or {}),
        ("BPM", aud_c.get("bpm") or {}),
        ("句首同步超额 (pp vs 随机基线)", aud_c.get("sentence_sync_excess_pct") or {}),
    ):
        md2.append(
            f"| {name} | {stat.get('all_median') if stat.get('all_median') is not None else '-'} | "
            f"{stat.get('viral_median') if stat.get('viral_median') is not None else '-'} | "
            f"{stat.get('baseline_median') if stat.get('baseline_median') is not None else '-'} | "
            f"{stat.get('delta') if stat.get('delta') is not None else '-'} | {stat.get('eligible_n', 0)} |"
        )

    md2.extend([
        "",
        "## 3. 跨片共享色板 DNA〔工具测量〕",
        "| 代表 Hex | 聚类变体 | 支持片数 / 有效分母 | 支持率 | 关联视频 |",
        "| --- | --- | ---: | ---: | --- |",
    ])
    for sw in vis_c.get("shared_palette") or []:
        md2.append(
            f"| `{sw['hex']}` | {', '.join(f'`{v}`' for v in sw.get('variants') or [])} | "
            f"{sw['run_count']}/{sw['eligible_n']} | {float(sw['support_rate']):.0%} | {', '.join(sw['video_refs'])} |"
        )

    md2.extend(["", "## 4. 高频转场、音效与复用动效库"])
    tr_line = "、".join(f"`{x['value']}` ({x['count']}/{x['eligible_n']})" for x in (vis_c.get("recurring_transitions") or [])[:6]) or "无"
    sfx_line = "、".join(f"`{x['value']}` ({x['count']}/{x['eligible_n']})" for x in (vis_c.get("recurring_sfx_types") or [])[:6]) or "无"
    eff_line = "、".join(f"「{x['value']}」({x['count']}/{x['eligible_n']})" for x in (vis_c.get("recurring_effects") or [])[:8]) or "无"
    md2.append(f"- **高频转场〔工具测量〕**: {tr_line}")
    md2.append(f"- **高频 SFX 类型〔工具测量〕**: {sfx_line}")
    md2.append(f"- **跨片复用视觉效果〔混合〕**: {eff_line}")

    p02 = agent_dir / "02_reusable_style_and_assets_dna.md"
    p02.write_text("\n".join(md2) + "\n", encoding="utf-8")

    # --- 03_viral_structure_and_playbook.md ---
    md3: list[str] = [
        f"# 03 · 爆款结构骨架、已核验 DNA 规律与复刻执行手册｜{nickname}",
        "",
        "> **防编造与版权声明**：每条规律均附 `support_n / eligible_n` 分母与完整反例清单；只复刻结构、节奏与视觉工程做法，不整句照录原文案。",
        "",
        "## 1. 深度样本开场钩子与结构骨架汇总〔混合 / Agent 判断〕",
        "| Video ID | 层级 | 钩子公式 | 0–3s切镜 | 分段数 | 再钩间隔 | 结构骨架〔Agent 判断〕 |",
        "| --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for r in runs:
        rh_s = f"{r['rehook_interval_s']}s" if _safe_float(r.get("rehook_interval_s")) is not None else "-"
        md3.append(
            f"| `{_esc_md(r['video_id'])}` | `{r.get('performance_tier')}` | {_esc_md(r.get('hook_formula'))} | "
            f"{r.get('hook_0_3s_cuts') if r.get('hook_0_3s_cuts') is not None else '-'} | "
            f"{r.get('segment_count', 0)} | {rh_s} | {_esc_md(r.get('structure_skeleton') or '（未复核）')} |"
        )

    md3.extend(["", "## 2. 已核验账号级 DNA 规律与反例清单"])
    if patterns:
        for pat in patterns:
            src_zh = "〔工具测量〕" if pat.get("source") == "tool_measured" else "〔混合〕"
            ce_list = pat.get("counterexamples") or []
            md3.extend([
                f"### `{pat['pattern_id']}` · {pat['title']} {src_zh}",
                f"- **维度**: `{pat['dimension']}` | **支持分母**: `{pat['support_n']}/{pat['eligible_n']}` (`{float(pat['support_rate']):.0%}`)",
                f"- **规则描述**: {pat['rule']}",
                f"- **支持视频**: {', '.join(f'`{v}`' for v in (pat.get('video_refs') or [])) or '无'}",
            ])
            if ce_list:
                md3.append(f"- **反例样本 ({len(ce_list)})**:")
                for ce in ce_list:
                    md3.append(f"  - `{ce['video_id']}` **{ce['title']}**: {ce['why_exception']}")
            else:
                md3.append("- **反例样本**: 当前有效分母中无反例。")
            md3.append("")
    else:
        md3.append("- 暂无满足条件的跨片规律，请先补充单视频深度拆解。")

    md3.extend(["## 3. 局限性与抽样风险护栏"])
    md3.append(f"- **抽样偏差**: {account_dna.get('sampling_bias_note')}")
    for lim in account_dna.get("limitations") or []:
        md3.append(f"- **风险提示**: {lim}")

    p03 = agent_dir / "03_viral_structure_and_playbook.md"
    p03.write_text("\n".join(md3) + "\n", encoding="utf-8")

    # --- ACCOUNT_INDEX.md (with YAML frontmatter + token map) ---
    file_sizes = {
        "account_catalog.json": cat_json_path.stat().st_size,
        "sampling_plan.json": plan_json_path.stat().st_size,
        "account_dna.json": dna_json_path.stat().st_size,
        "01_account_positioning_and_hits.md": p01.stat().st_size,
        "02_reusable_style_and_assets_dna.md": p02.stat().st_size,
        "03_viral_structure_and_playbook.md": p03.stat().st_size,
    }
    idx_lines: list[str] = [
        "---",
        f"schema_version: {json.dumps(SCHEMA_VERSION, ensure_ascii=False)}",
        f"generated_at: {json.dumps(str(account_dna.get('generated_at') or ''), ensure_ascii=False)}",
        f"platform: {json.dumps(platform, ensure_ascii=False)}",
        f"account_id: {json.dumps(str(account.get('id') or ''), ensure_ascii=False)}",
        f"account_nickname: {json.dumps(nickname, ensure_ascii=False)}",
        f"catalog_total: {denom.get('catalog_total', 0)}",
        f"analyzed_total: {denom.get('analyzed_total', 0)}",
        f"cohort_split_mode: {json.dumps(str(denom.get('cohort_split_mode') or 'unscored_all_runs'), ensure_ascii=False)}",
        "files:",
        "  - account_catalog.json",
        "  - sampling_plan.json",
        "  - account_dna.json",
        "  - 01_account_positioning_and_hits.md",
        "  - 02_reusable_style_and_assets_dna.md",
        "  - 03_viral_structure_and_playbook.md",
        "---",
        "",
        f"# ACCOUNT INDEX · {nickname}（拆账号 Agent 导航入口）",
        "",
        "## 1. 口径隔离与分母/抽样偏差声明",
        f"- **抽样声明**: {account_dna.get('sampling_bias_note')}",
        "- **来源标识**: `〔工具测量〕` 表示纯程序化统计/信号测量；`〔Agent 判断〕` 表示人工或视觉 Agent 复核判断；`〔混合〕` 表示基于 Agent 标注再做跨片程序聚合。",
        "- **反例红线**: 任何引用本账号 DNA 规律的下游任务，必须连带检查 `support_n / eligible_n` 分母及 `counterexamples`。",
        "",
        "## 2. 文件与 Token 导航地图（按需加载）",
        "| 文件 | 用途 | 大小 (Bytes) | 估算 Tokens |",
        "| --- | --- | ---: | ---: |",
    ]
    desc_map = {
        "account_catalog.json": "全量目录元数据与离群倍率（机读 JSON）",
        "sampling_plan.json": "成本感知分层抽样清单与理由（机读 JSON）",
        "account_dna.json": "双层聚合账号 DNA、规律与反例（机读 JSON）",
        "01_account_positioning_and_hits.md": "账号定位、发片频率、标题公式与爆款目录对比",
        "02_reusable_style_and_assets_dna.md": "剪辑/口播/配乐指纹、色板 DNA、转场与复用效果",
        "03_viral_structure_and_playbook.md": "结构骨架、钩子范式、规律反例与复刻护栏",
    }
    for fname, fsize in file_sizes.items():
        est_tok = max(1, round(fsize / 3.2))
        idx_lines.append(f"| `{fname}` | {desc_map[fname]} | {fsize} | ~{est_tok} |")

    idx_lines.extend([
        "",
        "## 3. Top DNA 规律速览",
        "| Pattern ID | 维度 | 规律标题 | 支持分母 | 反例数 | 来源 |",
        "| --- | --- | --- | ---: | ---: | --- |",
    ])
    for pat in patterns:
        idx_lines.append(
            f"| `{pat['pattern_id']}` | `{pat['dimension']}` | {_esc_md(pat['title'])} | "
            f"{pat['support_n']}/{pat['eligible_n']} ({float(pat['support_rate']):.0%}) | "
            f"{len(pat.get('counterexamples') or [])} | `{pat['source']}` |"
        )

    idx_path = agent_dir / "ACCOUNT_INDEX.md"
    idx_path.write_text("\n".join(idx_lines) + "\n", encoding="utf-8")

    return {
        "agent_index_md": idx_path,
        "agent_catalog_json": cat_json_path,
        "agent_sampling_plan_json": plan_json_path,
        "agent_dna_json": dna_json_path,
        "agent_01_positioning_md": p01,
        "agent_02_style_assets_md": p02,
        "agent_03_playbook_md": p03,
    }


def write_account_outputs(
    out_dir: Path,
    *,
    catalog: dict[str, Any],
    sampling_plan: dict[str, Any],
    account_dna: dict[str, Any],
    font_path: Path | None = None,
) -> dict[str, Path]:
    """Write strictly separated `human/` visual atlas (allowlist-only) and `agent/` exhaustive playbooks."""
    base = Path(out_dir).expanduser().resolve()
    human_dir = base / "human"
    agent_dir = base / "agent"
    human_dir.mkdir(parents=True, exist_ok=True)
    agent_dir.mkdir(parents=True, exist_ok=True)

    resolved_font = font_path if (font_path is not None and font_path.is_file()) else resolve_chinese_font()

    png_path = _render_account_dna_png(
        human_dir / "account_dna.png",
        catalog=catalog,
        account_dna=account_dna,
        font_path=resolved_font,
    )
    html_path = _render_account_atlas_html(
        human_dir / "account_atlas.html",
        catalog=catalog,
        account_dna=account_dna,
    )

    # Enforce strict HUMAN_ACCOUNT_ALLOWLIST invariant
    human_files = {p.name for p in human_dir.iterdir() if p.is_file()}
    unexpected = human_files - HUMAN_ACCOUNT_ALLOWLIST
    if unexpected:
        raise RuntimeError(
            f"Human account output directory violated HUMAN_ACCOUNT_ALLOWLIST: {sorted(unexpected)}"
        )

    agent_paths = _render_agent_playbooks(
        agent_dir,
        catalog=catalog,
        sampling_plan=sampling_plan,
        account_dna=account_dna,
    )

    return {
        "human_atlas_html": html_path,
        "human_dna_png": png_path,
        **agent_paths,
    }
