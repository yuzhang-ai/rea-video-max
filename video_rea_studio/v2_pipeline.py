"""High-level v2.0 pipeline orchestrators for Single-Video and Account deconstruction."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .account_engine import (
    aggregate_account_dna,
    build_sampling_plan,
    load_analyzed_run_summary,
    write_account_outputs,
)
from .account_scraper import scrape_account_catalog
from .agent_blueprint import apply_v2_review, write_agent_blueprint
from .assets_engine import build_assets_manifest
from .config import Toolchain, discover_toolchain
from .cover_engine import (
    analyze_account_covers,
    analyze_cover_image,
    download_cover_image,
    render_account_cover_markdown,
)
from .human_atlas import render_human_atlas
from .packaging_meta import (
    analyze_account_titles_and_descriptions,
    analyze_title_and_description,
    render_account_title_desc_section_md,
    render_single_video_packaging_md,
)
from .performance_engine import build_performance_timeline
from .prosody_runner import run_prosody_measure
from .rhythm_engine import extract_text_events, load_segments_with_words
from .structure_engine import build_structure_blueprint
from .text_motion_tracker import track_text_animations
from .v2_schema import build_run_envelope
from .v2_validator import validate_v2_account_bundle, validate_v2_video_bundle


def _load_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else None


def _resolve_working_video(source_run_dir: Path, asset_pack: dict[str, Any]) -> Path | None:
    direct = source_run_dir / "clean_input.mp4"
    if direct.is_file():
        return direct
    ing = asset_pack.get("ingest") or {}
    for key in ("working_video_path", "raw_video_path"):
        cand = str(ing.get(key) or "").strip()
        if cand and Path(cand).is_file():
            return Path(cand)
    return None


def _safe_sample_subdir(videos_root: Path, target_dir: Path, raw_video_id: str, fallback_idx: int) -> Path:
    """Derive a collision-safe, traversal-proof direct child directory under `target_dir/videos`."""
    resolved_target = target_dir.resolve()
    resolved_root = videos_root.resolve()
    if not resolved_root.is_relative_to(resolved_target):
        raise ValueError(f"Sample videos root escapes target directory: {resolved_root}")
    seed = raw_video_id.strip() or f"sample_{fallback_idx}"
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12]
    dir_name = f"vid_{digest}"
    cand = (resolved_root / dir_name).resolve()
    if cand.parent != resolved_root or not cand.is_relative_to(resolved_target):
        raise ValueError(f"Refusing sample output path outside videos root: {cand}")
    return cand


def _is_valid_cached_run(run_path: Path) -> bool:
    """Verify cached sample run directory passes v2 validation (or has non-empty v1 asset_pack)."""
    if (run_path / "agent" / "INDEX.md").is_file():
        return bool(validate_v2_video_bundle(run_path).get("valid"))
    pack = _load_json_dict(run_path / "asset_pack.json")
    return bool(pack and pack.get("shots"))


def build_v2_video_bundle(
    source_run_dir: Path,
    *,
    out_dir: Path | None = None,
    title: str | None = None,
    description: str | None = None,
    cover_path: Path | None = None,
    platform_meta: dict[str, Any] | None = None,
    download_cover: bool = True,
    track_text_motion: bool = True,
    max_text_tracks: int = 80,
    burst_fps: float = 12.0,
    window_s: float = 0.5,
    recompute_prosody: bool = False,
    toolchain: Toolchain | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Build complete v2.0 dual outputs (`human/` + `agent/`) from an existing run directory.

    When `out_dir` is provided and differs from `source_run_dir`, `source_run_dir` is treated
    strictly read-only and child paths inside `source_run_dir` are rejected before any mkdir.
    """
    t0 = time.perf_counter()
    source_run_dir = source_run_dir.expanduser().resolve()
    target_dir = (out_dir or source_run_dir).expanduser().resolve()
    if out_dir is not None and target_dir != source_run_dir and target_dir.is_relative_to(source_run_dir):
        raise ValueError(
            f"Refusing to write standalone v2 output inside read-only source_run_dir: {target_dir} is inside {source_run_dir}"
        )
    target_dir.mkdir(parents=True, exist_ok=True)
    tc = toolchain or discover_toolchain()

    bd_path = source_run_dir / "rea" / "breakdown.json"
    if not bd_path.is_file():
        raise FileNotFoundError(f"Expected rea/breakdown.json inside {source_run_dir}")

    rea_breakdown = _load_json_dict(bd_path) or {}
    asset_pack = _load_json_dict(source_run_dir / "asset_pack.json") or {}
    existing_tasks = _load_json_dict(source_run_dir / "breakdown_tasks.json")
    existing_review = _load_json_dict(source_run_dir / "review_pack.json")

    src_meta = rea_breakdown.get("source") or {}
    ingest_meta = asset_pack.get("ingest") or {}
    duration_s = float(
        (asset_pack.get("pacing_profile") or {}).get("total_duration")
        or ingest_meta.get("duration")
        or src_meta.get("duration")
        or 0.0
    )
    fps = float(ingest_meta.get("fps") or src_meta.get("fps") or 30.0)
    width = int(ingest_meta.get("work_width") or src_meta.get("width") or 0)
    height = int(ingest_meta.get("work_height") or src_meta.get("height") or 0)
    sha256 = str(src_meta.get("sha256_head") or src_meta.get("sha256") or "")

    resolved_pm = (
        platform_meta
        if isinstance(platform_meta, dict)
        else (
            _load_json_dict(source_run_dir / "platform_meta.json")
            or _load_json_dict(source_run_dir / "download" / "platform_meta.json")
            or {}
        )
    )
    resolved_title = (
        (title or "").strip()
        or str(resolved_pm.get("title") or "").strip()
        or str(((existing_tasks or {}).get("meta") or {}).get("title") or "").strip()
        or target_dir.name
    )
    resolved_desc = (description or "").strip() or str(resolved_pm.get("desc") or resolved_pm.get("description") or "").strip() or resolved_title
    original_source = str(ingest_meta.get("original_source") or src_meta.get("filename") or "")

    crop_rect = ingest_meta.get("crop_rect")
    source_map: dict[str, Any] = {
        "source_run_dir": source_run_dir.as_posix(),
        "raw_resolution": {
            "width": int(ingest_meta.get("raw_width") or width),
            "height": int(ingest_meta.get("raw_height") or height),
        },
        "cropped": bool(ingest_meta.get("cropped")),
        "crop_rect": crop_rect if isinstance(crop_rect, dict) else None,
    }

    run_envelope = build_run_envelope(
        run_id=target_dir.name,
        mode="video_v2",
        sha256=sha256 or target_dir.name,
        duration_s=duration_s,
        fps=fps,
        width=width,
        height=height,
        source_map=source_map,
        title=resolved_title,
        original_source=original_source,
    )
    media_id = str(run_envelope["media_id"])

    # Load prosody without mutating read-only source_run_dir when building to a separate out_dir.
    prosody_path = source_run_dir / "speech" / "prosody.json"
    prosody_data: dict[str, Any] | None = _load_json_dict(prosody_path)
    if (prosody_data is None or recompute_prosody) and target_dir == source_run_dir:
        prosody_data = run_prosody_measure(source_run_dir, tc, force=recompute_prosody)

    speech_segments = load_segments_with_words(source_run_dir)
    text_events, _dedup_stats = extract_text_events(source_run_dir, rea_breakdown, asset_pack)

    # 1. Targeted burst text motion tracking (>50s text enter/exit + colors)
    working_video = _resolve_working_video(source_run_dir, asset_pack)
    if track_text_motion:
        text_motion_report = track_text_animations(
            working_video,
            text_events,
            media_id=media_id,
            duration_s=duration_s,
            ffmpeg=tc.ffmpeg,
            max_tracks=max_text_tracks,
            burst_fps=burst_fps,
            window_s=window_s,
        )
    else:
        text_motion_report = {
            "schema_version": run_envelope["schema_version"],
            "method": "skipped_by_flag",
            "status": "skipped_by_flag",
            "burst_fps": burst_fps,
            "window_s": window_s,
            "eligible_count": len(text_events),
            "tracked_count": 0,
            "coverage": 0.0,
            "anim_in_counts": {},
            "anim_out_counts": {},
            "tracks": [],
            "untracked_windows": [],
            "warnings": ["Text animation tracking skipped via --no-text-motion."],
        }

    # 2. Dimension 1: Assets & Provenance + unique_assets_sheet.jpg in agent/
    agent_dir = target_dir / "agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    assets_manifest = build_assets_manifest(
        source_run_dir,
        rea_breakdown,
        run_envelope=run_envelope,
        text_events=text_events,
        text_tracks=list(text_motion_report.get("tracks") or []),
        output_dir=agent_dir,
        font_path=tc.chinese_font,
    )
    # Preserve exact coverage/method contract in assets_manifest.text_motion_summary
    if isinstance(assets_manifest.get("text_motion_summary"), dict):
        assets_manifest["text_motion_summary"]["method"] = text_motion_report.get("method", "unknown")
        assets_manifest["text_motion_summary"]["coverage"] = float(text_motion_report.get("coverage") or 0.0)

    # 3. Dimension 2: Performance, Motion Choreography, AV Associations, 10-track Rhythm
    performance_timeline = build_performance_timeline(
        source_run_dir,
        rea_breakdown,
        run_envelope=run_envelope,
        speech_segments=speech_segments,
        prosody_data=prosody_data,
        text_events=text_events,
        text_motion_report=text_motion_report,
        seed=seed,
    )

    # 4. Dimension 3: Opening Hook, Highlights, Rehooks, Ending Forensics, Enriched Timeline
    structure_blueprint = build_structure_blueprint(
        source_run_dir,
        rea_breakdown,
        run_envelope=run_envelope,
        speech_segments=speech_segments,
        prosody_data=prosody_data,
        text_events=text_events,
        performance=performance_timeline,
        existing_breakdown_tasks=existing_tasks,
        existing_review_pack=existing_review,
    )

    # 5. Dual-Output Packaging: Agent Blueprint + Packaging Triad (Cover/Title/Desc) + Human Visual Atlas
    agent_files = write_agent_blueprint(
        target_dir,
        run_envelope=run_envelope,
        assets_manifest=assets_manifest,
        performance_timeline=performance_timeline,
        structure_blueprint=structure_blueprint,
        rea_breakdown=rea_breakdown,
        source_run_dir=source_run_dir,
    )

    # 5b. Packaging & CTR Triad (Cover + Title + Description/Hashtags) -> agent/00_packaging_cover_title_desc.md
    opening_speech = " ".join(
        str(s.get("text") or "").strip()
        for s in speech_segments
        if float(s.get("start") or 0.0) <= 15.0 and str(s.get("text") or "").strip()
    )
    title_desc_obj = analyze_title_and_description(
        raw_title=resolved_title,
        raw_desc=resolved_desc,
        opening_speech_text=opening_speech,
        video_id=str(resolved_pm.get("video_id") or target_dir.name),
        outlier_score=resolved_pm.get("outlier_score"),
        performance_tier=str(resolved_pm.get("performance_tier") or "unscored"),
    )
    first_frame_p = source_run_dir / "rea" / "shots" / "shot_001_first.jpg"
    resolved_cover_p: Path | None = None
    cover_src_tag = "none"
    if cover_path is not None and cover_path.expanduser().is_file():
        resolved_cover_p = cover_path.expanduser().resolve()
        cover_src_tag = "explicit_cover"
    elif (agent_dir / "cover.jpg").is_file():
        resolved_cover_p = agent_dir / "cover.jpg"
        cover_src_tag = "cached_cover"
    elif download_cover and str(resolved_pm.get("cover_url") or "").strip():
        dl_cov = download_cover_image(str(resolved_pm["cover_url"]), agent_dir / "cover.jpg")
        if dl_cov is not None:
            resolved_cover_p = dl_cov
            cover_src_tag = "downloaded_cover"
    if resolved_cover_p is None and first_frame_p.is_file():
        resolved_cover_p = first_frame_p
        cover_src_tag = "first_frame_fallback"

    cover_analysis: dict[str, Any] | None = None
    if resolved_cover_p is not None:
        compare_first = first_frame_p if (first_frame_p.is_file() and cover_src_tag != "first_frame_fallback") else None
        cover_analysis = analyze_cover_image(
            resolved_cover_p,
            first_frame_path=compare_first,
            video_id=str(resolved_pm.get("video_id") or target_dir.name),
            title=resolved_title,
            cover_url=str(resolved_pm.get("cover_url") or ""),
            outlier_score=resolved_pm.get("outlier_score"),
            performance_tier=str(resolved_pm.get("performance_tier") or "unscored"),
        )
        cover_analysis["cover_source"] = cover_src_tag

    packaging_meta_payload = {
        "schema_version": run_envelope["schema_version"],
        "media_id": media_id,
        "title_and_description": title_desc_obj,
        "cover": cover_analysis,
        "platform_meta": resolved_pm,
    }
    pkg_json_p = agent_dir / "packaging_meta.json"
    pkg_md_p = agent_dir / "00_packaging_cover_title_desc.md"
    pkg_json_p.write_text(json.dumps(packaging_meta_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pkg_md_p.write_text(
        render_single_video_packaging_md(title_desc_obj, cover_analysis, platform_meta=resolved_pm),
        encoding="utf-8",
    )
    agent_files["agent/packaging_meta.json"] = pkg_json_p
    agent_files["agent/00_packaging_cover_title_desc.md"] = pkg_md_p
    idx_md_p = agent_dir / "INDEX.md"
    if idx_md_p.is_file():
        idx_txt = idx_md_p.read_text(encoding="utf-8")
        if "00_packaging_cover_title_desc.md" not in idx_txt:
            pkg_row = (
                f"| `agent/00_packaging_cover_title_desc.md` | ~{max(120, len(pkg_md_p.read_text(encoding='utf-8')) // 3)} "
                "| 包装三件套：作品封面视觉参数、视频题目公式、简介正文、话题标签与平台互动元信息 |\n"
            )
            idx_txt = idx_txt.replace("| `agent/01_assets_and_provenance.md`", pkg_row + "| `agent/01_assets_and_provenance.md`", 1)
            idx_md_p.write_text(idx_txt, encoding="utf-8")

    human_files = render_human_atlas(
        target_dir,
        run_envelope=run_envelope,
        assets_manifest=assets_manifest,
        performance_timeline=performance_timeline,
        structure_blueprint=structure_blueprint,
        font_path=tc.chinese_font,
    )

    validation = validate_v2_video_bundle(target_dir, source_run_dir=source_run_dir)
    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "source_run_dir": str(source_run_dir),
        "out_dir": str(target_dir),
        "media_id": media_id,
        "title": resolved_title,
        "elapsed_seconds": elapsed_s,
        "text_motion": {
            "status": text_motion_report.get("status"),
            "tracked_count": text_motion_report.get("tracked_count"),
            "eligible_count": text_motion_report.get("eligible_count"),
            "coverage": text_motion_report.get("coverage"),
        },
        "counts": {
            "templates": len(assets_manifest.get("template_clusters") or []),
            "assets": len(assets_manifest.get("assets") or []),
            "motion_events": performance_timeline.get("total_motion_events"),
            "highlight_peaks": len(structure_blueprint.get("highlight_peaks") or []),
            "rehook_candidates": len(structure_blueprint.get("rehook_candidates") or []),
            "segments": len(structure_blueprint.get("segments") or []),
            "shots": len(performance_timeline.get("shot_performances") or []),
        },
        "human_files": {k: str(v) for k, v in human_files.items()},
        "agent_index": str(agent_files.get("agent/INDEX.md") or (agent_dir / "INDEX.md")),
        "validation": validation,
    }


def build_v2_account_bundle(
    source: str,
    *,
    out_dir: Path,
    max_videos: int = 50,
    top_k: int = 3,
    median_k: int = 2,
    recent_k: int = 1,
    diversity_k: int = 1,
    account_name: str = "",
    headless: bool = True,
    download_covers: bool = True,
    max_covers: int = 24,
    extra_run_dirs: list[Path] | None = None,
    analyze_fn: Callable[[dict[str, Any], Path], Path] | None = None,
    toolchain: Toolchain | None = None,
) -> dict[str, Any]:
    """Run full 3-layer Account Deconstruction (Catalog -> Smart Sampling -> Cross-Video DNA)."""
    t0 = time.perf_counter()
    target_dir = out_dir.expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    tc = toolchain or discover_toolchain()

    catalog = scrape_account_catalog(
        source,
        max_videos=max_videos,
        headless=headless,
        account_name=account_name,
    )
    sampling_plan = build_sampling_plan(
        catalog,
        top_k=top_k,
        median_k=median_k,
        recent_k=recent_k,
        diversity_k=diversity_k,
    )

    items_by_id = {str(it.get("video_id") or ""): it for it in (catalog.get("items") or [])}
    analyzed_summaries: list[dict[str, Any]] = []
    seen_dirs: set[Path] = set()

    # 1. Load any already analyzed runs referenced in catalog / sampling plan (or analyze on demand)
    videos_root = target_dir / "videos"
    for sel in sampling_plan.get("selected") or []:
        vid = str(sel.get("video_id") or "")
        cat_item = items_by_id.get(vid) or sel
        raw_run_dir = str(sel.get("local_run_dir") or cat_item.get("local_run_dir") or "").strip()
        run_path: Path | None = Path(raw_run_dir).expanduser().resolve() if raw_run_dir else None

        if run_path is None and analyze_fn is not None:
            cand_dir = _safe_sample_subdir(videos_root, target_dir, vid, len(analyzed_summaries) + 1)
            if cand_dir.is_dir() and _is_valid_cached_run(cand_dir):
                run_path = cand_dir
            else:
                run_path = analyze_fn(cat_item, cand_dir)

        if run_path and run_path.is_dir() and run_path not in seen_dirs and _is_valid_cached_run(run_path):
            analyzed_summaries.append(load_analyzed_run_summary(run_path, catalog_item=cat_item))
            seen_dirs.add(run_path)

    # 2. Load any explicitly supplied run directories (--run-dirs)
    for raw_extra in extra_run_dirs or []:
        ep = raw_extra.expanduser().resolve()
        if ep.is_dir() and ep not in seen_dirs:
            matched_item = items_by_id.get(ep.name)
            if matched_item is None:
                for it in catalog.get("items") or []:
                    if str(it.get("local_run_dir") or "").strip() and Path(str(it["local_run_dir"])).resolve() == ep:
                        matched_item = it
                        break
            analyzed_summaries.append(load_analyzed_run_summary(ep, catalog_item=matched_item))
            seen_dirs.add(ep)

    # 3. Also load remaining analyzed local runs from catalog if sampling_plan picked fewer than available
    for it in catalog.get("items") or []:
        raw_rd = str(it.get("local_run_dir") or "").strip()
        if not raw_rd:
            continue
        rp = Path(raw_rd).expanduser().resolve()
        if rp.is_dir() and rp not in seen_dirs:
            has_data = (
                (rp / "agent" / "structure_blueprint.json").is_file()
                or (rp / "asset_pack.json").is_file()
            )
            if has_data:
                analyzed_summaries.append(load_analyzed_run_summary(rp, catalog_item=it))
                seen_dirs.add(rp)

    account_dna = aggregate_account_dna(catalog, analyzed_summaries, sampling_plan=sampling_plan)

    # Layer D · Packaging & CTR Triad (Covers + Titles + Descriptions/Hashtags)
    cover_manifest = analyze_account_covers(
        catalog,
        out_dir=target_dir,
        max_covers=max_covers,
        download=download_covers,
        font_path=tc.chinese_font,
    )
    title_desc_agg = analyze_account_titles_and_descriptions(catalog)
    account_dna["cover_dna"] = {
        "analyzed_count": cover_manifest.get("analyzed_count", 0),
        "eligible_count": cover_manifest.get("eligible_count", 0),
        "cover_wall_sheet": cover_manifest.get("cover_wall_sheet"),
        "summary": cover_manifest.get("summary") or {},
        "cohort_comparison": cover_manifest.get("cohort_comparison") or {},
    }
    account_dna["title_desc_dna"] = {
        "analyzed_count": title_desc_agg.get("analyzed_count", 0),
        "summary": title_desc_agg.get("summary") or {},
        "cohort_comparison": title_desc_agg.get("cohort_comparison") or {},
        "formula_stats": title_desc_agg.get("formula_stats") or [],
    }
    existing_pids = {str(p.get("pattern_id") or "") for p in (account_dna.get("dna_patterns") or [])}
    for extra_pat in list(cover_manifest.get("dna_patterns") or []) + list(title_desc_agg.get("dna_patterns") or []):
        pid = str(extra_pat.get("pattern_id") or "")
        if pid and pid not in existing_pids:
            account_dna.setdefault("dna_patterns", []).append(extra_pat)
            existing_pids.add(pid)

    files = write_account_outputs(
        target_dir,
        catalog=catalog,
        sampling_plan=sampling_plan,
        account_dna=account_dna,
        font_path=tc.chinese_font,
    )

    acc_agent_dir = target_dir / "agent"
    cov_json_p = acc_agent_dir / "cover_manifest.json"
    td_json_p = acc_agent_dir / "title_desc_analysis.json"
    ctr_md_p = acc_agent_dir / "04_cover_and_ctr_dna.md"
    cov_json_p.write_text(json.dumps(cover_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    td_json_p.write_text(json.dumps(title_desc_agg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    acc_nick = str((catalog.get("account") or {}).get("nickname") or account_name or "")
    ctr_md = (
        render_account_cover_markdown(cover_manifest, account_nickname=acc_nick).rstrip()
        + "\n\n---\n\n"
        + render_account_title_desc_section_md(title_desc_agg)
    )
    ctr_md_p.write_text(ctr_md, encoding="utf-8")
    files["agent_cover_manifest_json"] = cov_json_p
    files["agent_title_desc_json"] = td_json_p
    files["agent_04_cover_ctr_md"] = ctr_md_p

    acc_idx_p = acc_agent_dir / "ACCOUNT_INDEX.md"
    if acc_idx_p.is_file():
        acc_idx_txt = acc_idx_p.read_text(encoding="utf-8")
        if "04_cover_and_ctr_dna.md" not in acc_idx_txt:
            extra_rows = (
                f"| `04_cover_and_ctr_dna.md` | 作品封面视觉 DNA、题目公式与简介话题策略（含爆款对比） | {len(ctr_md.encode('utf-8'))} | ~{max(100, len(ctr_md) // 3)} |\n"
                f"| `cover_manifest.json` | 封面逐条视觉测量与主色板数据（机读 JSON） | {cov_json_p.stat().st_size} | ~{max(100, cov_json_p.stat().st_size // 3)} |\n"
                f"| `title_desc_analysis.json` | 全账号题目与简介正文/话题拆解（机读 JSON） | {td_json_p.stat().st_size} | ~{max(100, td_json_p.stat().st_size // 3)} |\n"
            )
            acc_idx_txt = acc_idx_txt.replace(
                "## 3. Top DNA",
                extra_rows + "\n## 3. Top DNA",
                1,
            )
            acc_idx_p.write_text(acc_idx_txt, encoding="utf-8")

    validation = validate_v2_account_bundle(target_dir)
    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "source": source,
        "out_dir": str(target_dir),
        "platform": catalog.get("platform"),
        "account_nickname": (catalog.get("account") or {}).get("nickname"),
        "catalog_count": len(catalog.get("items") or []),
        "sampled_count": len(sampling_plan.get("selected") or []),
        "analyzed_count": len(analyzed_summaries),
        "covers_analyzed": cover_manifest.get("analyzed_count", 0),
        "cover_wall_sheet": cover_manifest.get("cover_wall_sheet"),
        "dna_patterns_count": len(account_dna.get("dna_patterns") or []),
        "elapsed_seconds": elapsed_s,
        "files": {k: str(v) for k, v in files.items()},
        "validation": validation,
    }


__all__ = [
    "apply_v2_review",
    "build_v2_account_bundle",
    "build_v2_video_bundle",
]
