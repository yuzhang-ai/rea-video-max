"""Unified CLI entrypoint for Video-REA-Studio (`rea-studio`)."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image

from video_rea_studio.analyzer import (
    analyze_all,
    compare_hook_panel,
    detect_repetitive_shot_descriptions,
    extract_review_tasks,
)
from video_rea_studio.asr_runner import (
    DEFAULT_HOTWORDS,
    AsrResult,
    load_asr_dir,
    merge_hotwords,
    run_local_asr,
)
from video_rea_studio.audio_gate import run_audio_gate
from video_rea_studio.auth_browser import default_cookies_path, interactive_login_and_export
from video_rea_studio.breakdown_packager import (
    build_breakdown_tasks_v2,
    render_our_breakdown_v2_markdown,
    save_breakdown_tasks,
)
from video_rea_studio.config import REA_VIDEO_INSTALL_HINT, check_rea_video_available, discover_toolchain
from video_rea_studio.craft_forensics import run_craft_scan
from video_rea_studio.evidence_pack import build_evidence_pack
from video_rea_studio.ingest import CropRect, IngestResult, prepare_media, probe_video
from video_rea_studio.motion_profile import analyze_motion_profile
from video_rea_studio.ocr_lexicon import (
    correct_transcript_with_ocr,
    extract_ocr_english_terms,
    load_ocr_events_for_lexicon,
    write_ocr_correction_outputs,
)
from video_rea_studio.ocr_runner import merge_sampled_ocr_into_breakdown, run_sampled_ocr
from video_rea_studio.packager import write_studio_outputs
from video_rea_studio.profiler import PipelineProfiler
from video_rea_studio.prosody_runner import run_prosody_measure
from video_rea_studio.qa_engine import QaOptions, run_video_qa
from video_rea_studio.rea_runner import (
    ReaRunOptions,
    ReaRunResult,
    ensure_review_tasks,
    load_breakdown,
    run_rea_apply_review,
    run_rea_decompose,
)
from video_rea_studio.release_packager import package_release
from video_rea_studio.rhythm_chart import render_rhythm_chart
from video_rea_studio.rhythm_engine import (
    compute_human_feel_appendix,
    compute_rhythm_tracks,
    compute_segment_metrics,
    detect_boundary_candidates,
    extract_four_layer_measurements,
    extract_text_events,
    extract_visual_events,
    extract_word_timeline,
    load_segments_with_words,
)
from video_rea_studio.stems_runner import merge_fast_stems_into_breakdown, run_fast_stems
from video_rea_studio.v2_pipeline import (
    apply_v2_review,
    build_v2_account_bundle,
    build_v2_video_bundle,
)
from video_rea_studio.v2_validator import (
    compare_v2_vs_rea_video,
    validate_v2_account_bundle,
    validate_v2_video_bundle,
)
from video_rea_studio.visuals import render_clean_audio_chart, render_clean_storyboard


def _print_json(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def compute_transcript_lcs_metrics(ref_text: str, hyp_text: str) -> dict[str, Any] | None:
    """Compute character-level LCS recall & precision cleanly across normalized alphanumeric chars."""
    ref_clean = "".join(ch.lower() for ch in ref_text if ch.isalnum())
    hyp_clean = "".join(ch.lower() for ch in hyp_text if ch.isalnum())
    if not ref_clean:
        return None
    overlap = _lcs_length(ref_clean, hyp_clean)
    recall = round(overlap / len(ref_clean), 3)
    precision = round(overlap / len(hyp_clean), 3) if hyp_clean else 0.0
    return {
        "ref_chars": len(ref_clean),
        "hyp_chars": len(hyp_clean),
        "lcs_overlap": overlap,
        "lcs_recall": recall,
        "lcs_precision": precision,
    }


def cmd_doctor(args: argparse.Namespace) -> int:
    """Verify ffmpeg, rea-video, models path, faster-whisper CUDA/CPU, yt-dlp, and fonts."""
    tc = discover_toolchain(
        rea_bin=args.rea_bin,
        rea_models=args.rea_models,
        fw_python=args.fw_python,
    )
    ffmpeg_ok = bool(shutil.which(tc.ffmpeg) or Path(tc.ffmpeg).is_file())
    ffprobe_ok = bool(shutil.which(tc.ffprobe) or Path(tc.ffprobe).is_file())
    rea_ok, rea_err = check_rea_video_available(tc.rea_video_cmd)
    report: dict[str, Any] = {
        "ffmpeg": tc.ffmpeg if ffmpeg_ok else None,
        "ffprobe": tc.ffprobe if ffprobe_ok else None,
        "rea_video_cmd": tc.rea_video_cmd,
        "rea_video_available": rea_ok,
        "rea_video_error": rea_err,
        "rea_video_install_hint": None if rea_ok else REA_VIDEO_INSTALL_HINT,
        "rea_models_dir": str(tc.rea_models_dir),
        "rea_models_count": len(list(tc.rea_models_dir.iterdir())) if tc.rea_models_dir.is_dir() else 0,
        "faster_whisper_python": tc.faster_whisper_python,
        "yt_dlp": tc.yt_dlp,
        "douyin_cookies_cached": default_cookies_path("douyin").is_file(),
        "chinese_font": str(tc.chinese_font) if tc.chinese_font else None,
        "proxy_url": tc.proxy_url,
        "capabilities": {
            "evidence_pack": ffmpeg_ok and ffprobe_ok,
            "motion_profile": ffmpeg_ok and ffprobe_ok,
            "qa_check": ffmpeg_ok and ffprobe_ok,
            "full_analyze": ffmpeg_ok and ffprobe_ok and rea_ok,
            "account_scrape": bool(tc.yt_dlp),
        },
    }
    _print_json(report)
    missing = [k for k in ("ffmpeg", "ffprobe") if not report[k]]
    if not rea_ok:
        err_clean = (rea_err or "unavailable").rstrip(".")
        print(f"[warn] rea-video unavailable: {err_clean}. {REA_VIDEO_INSTALL_HINT}", file=sys.stderr)
    if not tc.chinese_font:
        print("[warn] No CJK TrueType font found; charts will use ASCII fallback font.", file=sys.stderr)
    if getattr(args, "strict", False) and (missing or not rea_ok):
        return 1
    return 1 if missing else 0


def _resolve_hotwords(args: argparse.Namespace) -> list[str]:
    if getattr(args, "no_hotwords", False):
        return []
    raw = getattr(args, "hotwords", None)
    base: list[str] = (
        list(DEFAULT_HOTWORDS)
        if raw is None
        else [w.strip() for w in str(raw).replace("，", ",").split(",") if w.strip()]
    )
    extra = getattr(args, "hotwords_extra", None)
    return merge_hotwords(base, extra)


def _normalize_stems_mode(raw: Any) -> str:
    if isinstance(raw, bool):
        return "fast" if raw else "off"
    mode = str(raw or "off").strip().lower()
    return mode if mode in ("fast", "full", "off") else "fast"


def cmd_analyze(args: argparse.Namespace) -> int:
    """Execute complete Stage-1 reference video reverse-engineering pipeline."""
    tc = discover_toolchain(
        rea_bin=args.rea_bin,
        rea_models=args.rea_models,
        fw_python=args.fw_python,
    )
    out_dir = Path(args.output).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    profiler = PipelineProfiler()

    with profiler.track("ingest_crop", device="CPU/FFmpeg") as st_ing:
        ingest = prepare_media(
            args.source,
            out_dir,
            tc,
            crop_mode=args.crop,
            browser_cookies=args.cookies_from_browser,
            cookies_file=args.cookies,
        )
        st_ing["note"] = (
            f"已裁切 {ingest.raw_width}x{ingest.raw_height} -> {ingest.work_width}x{ingest.work_height}"
            if ingest.cropped
            else f"原生尺寸 {ingest.work_width}x{ingest.work_height}"
        )

    stems_mode = _normalize_stems_mode(args.stems)
    rea_dir = out_dir / "rea"
    opts = ReaRunOptions(
        lang=args.lang,
        ocr_mode=args.ocr,
        ocr_lang=args.ocr_lang,
        ocr_sample_fps=args.ocr_fps,
        stems=(stems_mode == "full"),
        speakers=args.speakers,
        vlm=args.vlm,
        packaging=not args.no_packaging,
        moments=args.moments,
        engine=args.engine,
        max_vlm_shots=args.max_vlm_shots,
        workers=args.workers,
    )

    fast_stems_info: dict[str, Any] | None = None
    used_parallel_stems = False
    if stems_mode == "fast" and ingest.has_audio:
        used_parallel_stems = True
        t_rea_start = time.monotonic()

        def _do_rea() -> tuple[ReaRunResult, float]:
            t0 = time.monotonic()
            rr = run_rea_decompose(
                ingest.working_video_path,
                rea_dir,
                tc,
                duration=ingest.duration,
                options=opts,
            )
            ensure_review_tasks(rea_dir, tc)
            return rr, round(time.monotonic() - t0, 2)

        def _do_fast_stems() -> tuple[dict[str, Any], float]:
            t0 = time.monotonic()
            info = run_fast_stems(ingest.working_video_path, rea_dir, tc)
            return info, round(time.monotonic() - t0, 2)

        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_rea = pool.submit(_do_rea)
            fut_stems = pool.submit(_do_fast_stems)
            rea_run, rea_elapsed = fut_rea.result()
            fast_stems_info, stems_elapsed = fut_stems.result()

        par_wall = round(time.monotonic() - t_rea_start, 2)
        profiler.record_external(
            "rea_signal_decompose",
            elapsed_seconds=rea_elapsed,
            device="CPU (ONNXRuntime/OpenCV)",
            status="ok",
            note=f"OCR策略={rea_run.ocr_strategy}; 与快速双轨分离并行 (并行墙钟 {par_wall}s)",
        )
        profiler.record_external(
            "studio_fast_stems",
            elapsed_seconds=stems_elapsed,
            device="CPU (ONNXRuntime MDX-Net)",
            status="ok" if fast_stems_info.get("ok") else "degraded",
            note=(
                "仅分人声与BGM（跳过 BandIt v2，音效未分离）"
                if fast_stems_info.get("ok")
                else f"快速分离失败: {fast_stems_info.get('reason', 'unknown')}"
            ),
        )
        if fast_stems_info.get("ok"):
            rea_run.warnings.append("已启用 --stems fast：仅分离人声与 BGM，已跳过 BandIt v2 音效分轨（音效未分离）。")
    else:
        rea_stage_name = "rea_signal_stems_decompose" if stems_mode == "full" else "rea_signal_decompose"
        with profiler.track(rea_stage_name, device="CPU (ONNXRuntime/OpenCV)") as st_rea:
            rea_run = run_rea_decompose(
                ingest.working_video_path,
                rea_dir,
                tc,
                duration=ingest.duration,
                options=opts,
            )
            ensure_review_tasks(rea_dir, tc)
            st_rea["note"] = f"OCR策略={rea_run.ocr_strategy}; stems={stems_mode}"

    breakdown = load_breakdown(rea_run.breakdown_path)
    if fast_stems_info is not None:
        breakdown = merge_fast_stems_into_breakdown(breakdown, fast_stems_info)
    bgm_wav_rel: str | None = None
    music_stem = rea_dir / "stems" / "music.wav"
    if music_stem.is_file():
        dst_bgm = out_dir / "audio_bgm.wav"
        shutil.copy2(music_stem, dst_bgm)
        bgm_wav_rel = "audio_bgm.wav"
    elif stems_mode in ("fast", "full") and ingest.has_audio:
        stem_reason = (breakdown.get("stems") or {}).get("reason") or "music.wav 未生成"
        rea_run.warnings.append(f"启用 --stems {stems_mode} 但分离未完整输出 BGM 音轨：{stem_reason}")

    if rea_run.ocr_strategy == "studio_sampled" and not args.no_packaging:
        with profiler.track("studio_sampled_ocr", device="CPU (RapidOCR)") as st_ocr:
            sampled_ocr = run_sampled_ocr(
                ingest.working_video_path,
                list(breakdown.get("shots") or []),
                ingest.duration,
                out_dir,
                tc,
                sample_fps=args.ocr_fps,
                ocr_lang=args.ocr_lang,
            )
            breakdown = merge_sampled_ocr_into_breakdown(breakdown, sampled_ocr)
            st_ocr["status"] = "downsampled"
            st_ocr["note"] = (
                f"{args.ocr_fps:.2f} fps + 切镜采样: 实扫 {sampled_ocr.get('frames_ocr_ran', 0)} 帧 / "
                f"复用静止帧 {sampled_ocr.get('frames_reused', 0)} 帧"
            )

    hotwords = _resolve_hotwords(args)
    ocr_events_for_lexicon: list[dict[str, Any]] = []
    ocr_hotwords_added: list[str] = []
    if getattr(args, "ocr_hotwords", False) or getattr(args, "ocr_correct", False):
        ocr_events_for_lexicon = load_ocr_events_for_lexicon(out_dir)
    if getattr(args, "ocr_hotwords", False) and not getattr(args, "no_hotwords", False) and ocr_events_for_lexicon:
        ocr_terms = [str(item["term"]) for item in extract_ocr_english_terms(ocr_events_for_lexicon, max_terms=25)]
        before_set = {w.lower() for w in hotwords}
        ocr_hotwords_added = [w for w in ocr_terms if w.lower() not in before_set]
        hotwords = merge_hotwords(hotwords, ocr_terms)

    with profiler.track("whisper_asr", device=f"Auto ({args.asr_device})", poll_vram=True) as st_asr:
        asr = run_local_asr(
            ingest.working_video_path,
            out_dir,
            tc,
            has_audio=ingest.has_audio,
            duration=ingest.duration,
            asr_mode=args.asr,
            model=args.asr_model,
            language=args.asr_lang,
            device=args.asr_device,
            offline=args.offline,
            hotwords=hotwords,
        )
        dev_used = str(asr.info.get("device") or "none")
        st_asr["device"] = "GPU (CUDA float16)" if dev_used == "cuda" else f"CPU ({dev_used})"
        st_asr["status"] = "fallback" if asr.info.get("fallback_note") else ("skipped" if args.asr == "off" else "ok")
        st_asr["note"] = (
            f"{asr.info.get('segment_count', 0)} 段 / {asr.info.get('char_count', 0)} 字 / 热词 {len(hotwords)} 个"
            + (f"（含 OCR 自动提取 +{len(ocr_hotwords_added)}）" if ocr_hotwords_added else "")
        )

    if getattr(args, "ocr_correct", False) and asr.segments and ocr_events_for_lexicon:
        ocr_corr = correct_transcript_with_ocr(
            asr.segments,
            ocr_events_for_lexicon,
            window_s=float(getattr(args, "ocr_window", 5.0)),
        )
        write_ocr_correction_outputs(asr.speech_dir, ocr_corr)

    rea_tasks_path = rea_dir / "review_tasks.json"
    rea_tasks = json.loads(rea_tasks_path.read_text(encoding="utf-8")) if rea_tasks_path.is_file() else None

    with profiler.track("charts_and_packaging", device="CPU (Pillow)") as st_pkg:
        preliminary_pack = analyze_all(
            ingest,
            rea_run,
            breakdown,
            asr,
            bgm_wav=bgm_wav_rel,
            stems_mode=stems_mode,
        )
        review_pack = extract_review_tasks(preliminary_pack, rea_review_tasks=rea_tasks)
        sb_path = render_clean_storyboard(
            preliminary_pack, rea_dir, out_dir / "storyboard_clean.jpg", font_path=tc.chinese_font
        )
        au_path = render_clean_audio_chart(
            preliminary_pack, out_dir / "audio_clean.png", font_path=tc.chinese_font
        )
        st_pkg["note"] = f"生成 {len(preliminary_pack['shots'])} 镜联系表与报告"

    if used_parallel_stems:
        profiler.mark_wall_clock()
    runtime_profile = profiler.to_dict()
    asset_pack = analyze_all(
        ingest,
        rea_run,
        breakdown,
        asr,
        runtime_profile=runtime_profile,
        bgm_wav=bgm_wav_rel,
        stems_mode=stems_mode,
    )
    outputs = write_studio_outputs(
        out_dir,
        asset_pack,
        storyboard_path=sb_path,
        audio_chart_path=au_path,
        review_pack=review_pack,
    )

    v2_summary: dict[str, Any] | None = None
    if getattr(args, "v2", False):
        cov_p = Path(args.cover).expanduser().resolve() if getattr(args, "cover", None) else None
        v2_summary = build_v2_video_bundle(
            out_dir,
            out_dir=out_dir,
            title=getattr(args, "title", None),
            description=getattr(args, "desc", None),
            cover_path=cov_p,
            track_text_motion=not getattr(args, "no_text_motion", False),
            max_text_tracks=int(getattr(args, "max_text_tracks", 80)),
            toolchain=tc,
        )

    summary = {
        "out_dir": str(out_dir),
        "shots": asset_pack["pacing_profile"]["shot_count"],
        "duration": asset_pack["pacing_profile"]["total_duration"],
        "ocr_strategy": rea_run.ocr_strategy,
        "stems_mode": stems_mode,
        "voice_present": asset_pack["audio_profile"]["voice_present"],
        "voice_suppressed_fp": asset_pack["audio_profile"]["voice_suppressed_false_positive"],
        "bgm_wav": bgm_wav_rel,
        "tempo_bpm": asset_pack["audio_profile"]["tempo_bpm"],
        "speech_chars": asset_pack["copywriting_pack"]["char_count"],
        "total_seconds": runtime_profile["total_seconds"],
        "overall_peak_vram_mb": runtime_profile["overall_peak_vram_mb"],
        "files": {k: str(v) for k, v in outputs.items()},
    }
    if v2_summary is not None:
        summary["v2"] = v2_summary
    _print_json(summary)
    if v2_summary is not None and not bool((v2_summary.get("validation") or {}).get("valid", False)):
        return 1
    return 0


def _reconstruct_ingest_from_pack(pack_data: dict[str, Any]) -> IngestResult:
    ing = pack_data.get("ingest") or {}
    cr = ing.get("crop_rect")
    crop_rect = (
        CropRect(
            x=int(cr["x"]),
            y=int(cr["y"]),
            width=int(cr["width"]),
            height=int(cr["height"]),
            reason=str(cr.get("reason") or ""),
        )
        if isinstance(cr, dict)
        else None
    )
    return IngestResult(
        original_source=str(ing.get("original_source") or ""),
        raw_video_path=Path(str(ing.get("raw_video_path") or "")),
        working_video_path=Path(str(ing.get("working_video_path") or "")),
        duration=float(ing.get("duration") or 0.0),
        raw_width=int(ing.get("raw_width") or 0),
        raw_height=int(ing.get("raw_height") or 0),
        work_width=int(ing.get("work_width") or 0),
        work_height=int(ing.get("work_height") or 0),
        fps=float(ing.get("fps") or 0.0),
        has_audio=bool(ing.get("has_audio", True)),
        cropped=bool(ing.get("cropped", False)),
        crop_rect=crop_rect,
        is_screen_recording_ui=bool(ing.get("is_screen_recording_ui", False)),
        warnings=list(ing.get("warnings") or []),
    )


def _sync_review_to_rea_answers(rea_dir: Path, review_pack: dict[str, Any], by: str) -> bool:
    """Propagate shot visual classification answers from studio review_pack into rea/review_answers.json."""
    ans_path = rea_dir / "review_answers.json"
    if not ans_path.is_file():
        return False
    rea_answers = json.loads(ans_path.read_text(encoding="utf-8"))
    shot_map = {str(item.get("id")): item for item in (rea_answers.get("shots") or [])}

    updated_any = False
    for rev_shot in review_pack.get("shots") or []:
        sid = str(rev_shot.get("id") or "")
        ans = rev_shot.get("answer") or {}
        if sid not in shot_map:
            continue
        target = shot_map[sid].get("answer") if isinstance(shot_map[sid].get("answer"), dict) else shot_map[sid]
        changed = False
        if ans.get("label_probs"):
            target["label_probs"] = ans["label_probs"]
            changed = True
        if ans.get("image_source"):
            target["image_source"] = ans["image_source"]
            changed = True
        if ans.get("description"):
            target["description"] = ans["description"]
            changed = True
        if ans.get("narrative_function_tag") or ans.get("narrative_point"):
            nar = target.get("narrative") if isinstance(target.get("narrative"), dict) else {}
            if ans.get("narrative_point"):
                nar["point"] = ans["narrative_point"]
            if ans.get("narrative_function_tag"):
                nar["role_zh"] = ans["narrative_function_tag"]
            target["narrative"] = nar
            changed = True
        if changed:
            target["_by"] = by
            updated_any = True

    if updated_any:
        rea_answers["by"] = by
        ans_path.write_text(json.dumps(rea_answers, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return updated_any


def cmd_apply_review(args: argparse.Namespace) -> int:
    """Apply completed `review_pack.json` answers into rea-video & Stage-1 deliverables."""
    tc = discover_toolchain(
        rea_bin=args.rea_bin,
        rea_models=args.rea_models,
        fw_python=args.fw_python,
    )
    out_dir = Path(args.out_dir).expanduser().resolve()
    rev_path = Path(args.review_pack).expanduser().resolve() if args.review_pack else (out_dir / "review_pack.json")
    if not rev_path.is_file():
        raise FileNotFoundError(f"review_pack.json not found: {rev_path}")

    pack_path = out_dir / "asset_pack.json"
    if not pack_path.is_file():
        raise FileNotFoundError(f"asset_pack.json not found in {out_dir}")

    review_pack = json.loads(rev_path.read_text(encoding="utf-8"))
    old_pack = json.loads(pack_path.read_text(encoding="utf-8"))
    rea_dir = out_dir / "rea"

    if _sync_review_to_rea_answers(rea_dir, review_pack, by=args.by):
        run_rea_apply_review(rea_dir, rea_dir / "review_answers.json", tc, by=args.by, lang=args.lang)

    ingest = _reconstruct_ingest_from_pack(old_pack)
    breakdown = load_breakdown(rea_dir / "breakdown.json")
    sampled_path = out_dir / "sampled_ocr.json"
    if sampled_path.is_file():
        breakdown = merge_sampled_ocr_into_breakdown(breakdown, json.loads(sampled_path.read_text(encoding="utf-8")))

    asr: AsrResult = load_asr_dir(out_dir / "speech", wav_path=out_dir / "speech" / "audio_16k.wav")
    rea_run = ReaRunResult(
        rea_dir=rea_dir,
        breakdown_path=rea_dir / "breakdown.json",
        videomd_path=(rea_dir / "VIDEO.md") if (rea_dir / "VIDEO.md").is_file() else None,
        command=[],
        ocr_enabled=bool((old_pack.get("meta") or {}).get("ocr_enabled", True)),
        ocr_skip_reason=None,
        elapsed_seconds=float((old_pack.get("meta") or {}).get("rea_elapsed_seconds", 0.0)),
        ocr_strategy=str((old_pack.get("meta") or {}).get("ocr_strategy") or "native_full"),
        warnings=[],
    )

    old_stems_mode = str(
        (old_pack.get("audio_profile") or {}).get("stems_mode")
        or (old_pack.get("meta") or {}).get("stems_mode")
        or ("full" if (old_pack.get("audio_profile") or {}).get("bgm_wav") else "off")
    )
    new_pack = analyze_all(
        ingest,
        rea_run,
        breakdown,
        asr,
        review_state=review_pack,
        runtime_profile=old_pack.get("runtime_profile"),
        bgm_wav=(old_pack.get("audio_profile") or {}).get("bgm_wav"),
        stems_mode=old_stems_mode,
    )
    sb_path = render_clean_storyboard(
        new_pack, rea_dir, out_dir / "storyboard_clean.jpg", font_path=tc.chinese_font
    )
    au_path = render_clean_audio_chart(
        new_pack, out_dir / "audio_clean.png", font_path=tc.chinese_font
    )
    write_studio_outputs(
        out_dir,
        new_pack,
        storyboard_path=sb_path,
        audio_chart_path=au_path,
        review_pack=review_pack,
    )
    _print_json(
        {
            "out_dir": str(out_dir),
            "review_applied": True,
            "reviewed_production_mix": new_pack["pacing_profile"].get("reviewed_production_mix"),
            "agent_formula": new_pack["hook_forensics"].get("agent_formula"),
        }
    )
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    """Validate structural integrity, visual charts, repetition warnings, and LCS transcript accuracy."""
    out_dir = Path(args.out_dir).expanduser().resolve()
    hyp_override: str | None = None
    if args.hyp_transcript:
        hyp_path = Path(args.hyp_transcript).expanduser().resolve()
        if not hyp_path.is_file():
            raise FileNotFoundError(f"Hypothesis transcript not found: {hyp_path}")
        if hyp_path.suffix.lower() == ".json":
            bd = json.loads(hyp_path.read_text(encoding="utf-8"))
            sp = bd.get("speech") or {}
            segs = sp.get("lines") or sp.get("segments") or []
            hyp_override = "\n".join(str(s.get("text") or "").strip() for s in segs if str(s.get("text") or "").strip())
        else:
            hyp_override = hyp_path.read_text(encoding="utf-8")

        ref_text = Path(args.transcript_ref).read_text(encoding="utf-8") if args.transcript_ref else ""
        metrics = compute_transcript_lcs_metrics(ref_text, hyp_override) if ref_text else None
        _print_json({"hyp_transcript": str(hyp_path), "transcript_check": metrics})
        return 0

    mode = str(getattr(args, "mode", "auto") or "auto")
    if mode == "auto":
        if (out_dir / "agent" / "ACCOUNT_INDEX.md").is_file() or (out_dir / "human" / "account_atlas.html").is_file():
            mode = "account_v2"
        elif (out_dir / "agent" / "INDEX.md").is_file() or (out_dir / "human" / "atlas.html").is_file():
            mode = "video_v2"
        else:
            mode = "v1"

    if mode == "video_v2":
        src_run = Path(args.source_run_dir).expanduser().resolve() if getattr(args, "source_run_dir", None) else None
        payload_v2 = validate_v2_video_bundle(out_dir, source_run_dir=src_run)
        _print_json(payload_v2)
        return 0 if payload_v2["valid"] else 1
    if mode == "account_v2":
        payload_acc = validate_v2_account_bundle(out_dir)
        _print_json(payload_acc)
        return 0 if payload_acc["valid"] else 1

    required_files = [
        "asset_pack.json",
        "deconstruct_report.md",
        "deconstruct_report.html",
        "VIDEO.md",
        "storyboard_clean.jpg",
        "audio_clean.png",
        "review_pack.json",
        "speech/transcript.txt",
        "speech/transcript_timestamped.txt",
        "speech/subtitles.srt",
        "speech/segments.jsonl",
        "speech/asr_info.json",
    ]
    errors: list[str] = []
    warnings: list[str] = []
    for rel in required_files:
        fp = out_dir / rel
        if not fp.is_file():
            errors.append(f"Missing required artifact: {rel}")

    pack: dict[str, Any] = {}
    if (out_dir / "asset_pack.json").is_file():
        pack = json.loads((out_dir / "asset_pack.json").read_text(encoding="utf-8"))
        if pack.get("schema") != "video-rea-studio.asset_pack.v1":
            errors.append(f"Unexpected asset_pack schema: {pack.get('schema')!r}")
        if not (pack.get("shots") or []):
            errors.append("asset_pack.shots is empty")
        if "copywriting_pack" not in pack or "packaging_pack" not in pack:
            errors.append("copywriting_pack and packaging_pack must both exist")
        warnings.extend(detect_repetitive_shot_descriptions(list(pack.get("shots") or [])))

    for img_name in ("storyboard_clean.jpg", "audio_clean.png"):
        img_p = out_dir / img_name
        if img_p.is_file():
            try:
                with Image.open(img_p) as im:
                    if im.width < 400 or im.height < 180:
                        errors.append(f"Image too small: {img_name} ({im.width}x{im.height})")
            except (OSError, ValueError) as exc:
                errors.append(f"Invalid image {img_name}: {exc}")

    transcript_score: dict[str, Any] | None = None
    if args.transcript_ref:
        ref_text = Path(args.transcript_ref).read_text(encoding="utf-8")
        hyp_text = (
            (out_dir / "speech" / "transcript.txt").read_text(encoding="utf-8")
            if (out_dir / "speech" / "transcript.txt").is_file()
            else ""
        )
        transcript_score = compute_transcript_lcs_metrics(ref_text, hyp_text)

    payload = {
        "out_dir": str(out_dir),
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "transcript_check": transcript_score,
    }
    _print_json(payload)
    return 0 if not errors else 1


def _lcs_length(a: str, b: str) -> int:
    """Compute Longest Common Subsequence length in O(|a|*|b|) time / O(|b|) space."""
    if not a or not b:
        return 0
    dp = [0] * (len(b) + 1)
    for ca in a:
        prev = 0
        for j, cb in enumerate(b, start=1):
            cur = dp[j]
            if ca == cb:
                dp[j] = prev + 1
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            prev = cur
    return dp[-1]


def cmd_compare(args: argparse.Namespace) -> int:
    """Objectively benchmark Video-REA-Studio output against a standalone rea-video baseline dir."""
    studio_dir = Path(args.studio_dir).expanduser().resolve()
    rea_dir = Path(args.rea_dir).expanduser().resolve()

    if (studio_dir / "agent" / "assets_manifest.json").is_file() and not (studio_dir / "asset_pack.json").is_file():
        v2_cmp = compare_v2_vs_rea_video(studio_dir, rea_dir)
        if args.output:
            Path(args.output).write_text(json.dumps(v2_cmp, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        _print_json(v2_cmp)
        return 0

    pack = json.loads((studio_dir / "asset_pack.json").read_text(encoding="utf-8"))
    rea_bd = json.loads((rea_dir / "breakdown.json").read_text(encoding="utf-8"))

    studio_speech = pack.get("copywriting_pack") or {}
    rea_speech = rea_bd.get("speech") or {}
    studio_audio = pack.get("audio_profile") or {}
    rea_voice = (rea_bd.get("audio") or {}).get("voice") or {}

    rea_src = rea_bd.get("source") or {}
    st_ing = pack.get("ingest") or {}
    st_res = f"{st_ing.get('work_width')}x{st_ing.get('work_height')}"
    rea_res = f"{rea_src.get('width')}x{rea_src.get('height')}"

    metrics = {
        "studio_dir": str(studio_dir),
        "rea_baseline_dir": str(rea_dir),
        "resolution": {
            "studio": st_res,
            "rea_baseline": rea_res,
            "auto_cropped": bool(st_ing.get("cropped")),
        },
        "speech_extraction": {
            "studio_has_speech": bool(studio_speech.get("has_speech")),
            "studio_char_count": int(studio_speech.get("char_count") or 0),
            "studio_latin_terms": list(studio_speech.get("key_latin_terms") or []),
            "rea_asr_segments": len(rea_speech.get("lines") or rea_speech.get("segments") or []) if isinstance(rea_speech, dict) else 0,
        },
        "voice_false_positive_audit": {
            "rea_raw_voice_present": bool(rea_voice.get("present")),
            "rea_raw_style": rea_voice.get("style"),
            "studio_voice_present": bool(studio_audio.get("voice_present")),
            "studio_suppressed_false_positive": bool(studio_audio.get("voice_suppressed_false_positive")),
        },
        "visual_charts": {
            "studio_cjk_clean_storyboard": (studio_dir / "storyboard_clean.jpg").is_file(),
            "studio_cjk_clean_audio": (studio_dir / "audio_clean.png").is_file(),
        },
        "methodology_and_hook": {
            "studio_review_applied": bool((pack.get("provenance") or {}).get("has_agent_review")),
            "studio_ocr_strategy": (pack.get("meta") or {}).get("ocr_strategy"),
            "rea_shots": len(rea_bd.get("shots") or []),
            "studio_shots": len(pack.get("shots") or []),
        },
    }

    if (studio_dir / "agent" / "assets_manifest.json").is_file():
        metrics["v2_depth_comparison"] = compare_v2_vs_rea_video(studio_dir, rea_dir)

    if args.output:
        Path(args.output).write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _print_json(metrics)
    return 0


def cmd_hook_compare(args: argparse.Namespace) -> int:
    """Perform relative Hook comparison across >=3 reference video studio outputs."""
    if len(args.dirs) < 3:
        print(f"[error] hook-compare 至少需要 3 个视频目录作参照系，当前只有 {len(args.dirs)} 个。", file=sys.stderr)
        return 2

    entries: list[tuple[str, dict[str, Any]]] = []
    for raw_d in args.dirs:
        d = Path(raw_d).expanduser().resolve()
        pack_file = d / "asset_pack.json"
        if not pack_file.is_file():
            raise FileNotFoundError(f"asset_pack.json not found in {d}")
        entries.append((d.name, json.loads(pack_file.read_text(encoding="utf-8"))))

    panel = compare_hook_panel(entries)
    if args.output:
        out_p = Path(args.output).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        md_lines = [
            f"# 跨视频 Hook 横向相对评分（参照池：{panel['panel_size']} 条视频）",
            "",
            f"- 参照池均值（仅作批内相对对照）：`{panel['panel_mean_score']}`",
            "",
            "| 排名 | 样本目录 | 〔工具测量〕0-3s镜/切 | 〔工具测量〕0-3.5s音效 | 〔Agent 判断〕公式 | 〔Agent 判断〕相对差值 |",
            "| ---: | --- | --- | ---: | --- | ---: |",
        ]
        for row in panel["rows"]:
            delta = f"{row['delta_vs_panel_mean']:+.1f}" if row["delta_vs_panel_mean"] is not None else "-"
            md_lines.append(
                f"| #{row['panel_rank']} | `{row['name']}` | {row['shot_count_3s']}镜 / {row['cut_count_3s']}切 | {row['sfx_0_3_5s']} | {row['agent_formula']} | {delta} |"
            )
        out_p.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    _print_json(panel)
    return 0


def cmd_login(args: argparse.Namespace) -> int:
    """Open an isolated persistent visible browser window to save authenticated cookies."""
    res = interactive_login_and_export(
        args.platform,
        start_url=args.url,
        channel=args.channel,
        timeout_seconds=args.timeout,
    )
    _print_json(res)
    return 0


def cmd_breakdown(args: argparse.Namespace) -> int:
    """Generate `breakdown_tasks.json`, `节奏谱.png`, and `我们的拆解.md` on an existing run dir."""
    tc = discover_toolchain(
        rea_bin=args.rea_bin,
        rea_models=args.rea_models,
        fw_python=args.fw_python,
    )
    run_dir = Path(args.run_dir).expanduser().resolve()
    pack_path = run_dir / "asset_pack.json"
    bd_path = run_dir / "rea" / "breakdown.json"
    if not pack_path.is_file() or not bd_path.is_file():
        raise FileNotFoundError(f"Expected asset_pack.json and rea/breakdown.json inside {run_dir}")

    asset_pack = json.loads(pack_path.read_text(encoding="utf-8"))
    breakdown = json.loads(bd_path.read_text(encoding="utf-8"))
    scenes_path = run_dir / "rea" / "frames" / "scenes.json"
    scenes_data = json.loads(scenes_path.read_text(encoding="utf-8")) if scenes_path.is_file() else None

    duration = float(
        (asset_pack.get("pacing_profile") or {}).get("total_duration")
        or (asset_pack.get("ingest") or {}).get("duration")
        or 1.0
    )

    prosody_data = run_prosody_measure(run_dir, tc, force=args.recompute_prosody)
    segments_raw = load_segments_with_words(run_dir)
    words, pauses = extract_word_timeline(segments_raw)
    visual_events = extract_visual_events(breakdown)
    text_events, text_dedup_stats = extract_text_events(run_dir, breakdown, asset_pack)
    boundary_candidates = detect_boundary_candidates(
        duration,
        segments_raw,
        pauses,
        breakdown,
        scenes_data=scenes_data,
    )
    rhythm_tracks = compute_rhythm_tracks(duration, visual_events, words, pauses, breakdown, text_events)
    four_layer = extract_four_layer_measurements(
        run_dir,
        breakdown,
        asset_pack,
        scenes_data,
        text_events,
        visual_events,
        words,
        segments=segments_raw,
        text_dedup_stats=text_dedup_stats,
    )
    human_feel = compute_human_feel_appendix(
        list(prosody_data.get("lines") or []),
        duration,
        pitch_measured=bool(prosody_data.get("pitch_measured")),
        pitch_warning=prosody_data.get("warning"),
    )

    tasks_path = run_dir / "breakdown_tasks.json"
    existing_tasks = (
        json.loads(tasks_path.read_text(encoding="utf-8"))
        if (tasks_path.is_file() and not args.reset)
        else None
    )
    tasks = build_breakdown_tasks_v2(
        run_dir,
        asset_pack,
        prosody_data,
        boundary_candidates,
        four_layer,
        human_feel,
        existing=existing_tasks,
    )
    if args.title:
        tasks["meta"]["title"] = args.title
    save_breakdown_tasks(tasks_path, tasks)

    segments_measured, seg_warnings = compute_segment_metrics(
        list(tasks.get("segments") or []),
        duration,
        visual_events,
        words,
        pauses,
        breakdown,
        text_events,
    )
    rehooks = list(tasks.get("rehooks") or [])
    chart_path = render_rhythm_chart(
        rhythm_tracks,
        segments_measured,
        rehooks,
        run_dir / "节奏谱.png",
        title=str(tasks["meta"]["title"]),
        font_path=tc.chinese_font,
    )
    md_text = render_our_breakdown_v2_markdown(
        asset_pack,
        tasks,
        segments_measured,
        seg_warnings,
        boundary_candidates,
        four_layer,
        human_feel,
    )
    md_path = run_dir / "我们的拆解.md"
    md_path.write_text(md_text, encoding="utf-8")

    ss = four_layer["motion"].get("speech_sync") or {}
    duck = four_layer["sound"].get("ducking") or {}
    _print_json(
        {
            "run_dir": str(run_dir),
            "tasks_json": str(tasks_path),
            "rhythm_chart": str(chart_path),
            "breakdown_md": str(md_path),
            "segments_count": len(segments_measured),
            "boundary_candidates_count": len(boundary_candidates),
            "rehooks_count": len(rehooks),
            "text_dedup_count": text_dedup_stats.get("merged_count"),
            "text_raw_fragments": text_dedup_stats.get("raw_fragments"),
            "ducking_db": duck.get("ducking_db"),
            "ducking_solo_seconds": duck.get("solo_music_seconds"),
            "sentence_sync_measured": (ss.get("sentence_sync") or {}).get("measured_ratio"),
            "sentence_sync_random": (ss.get("sentence_sync") or {}).get("random_ratio"),
            "sentence_sync_lift_pct": (ss.get("sentence_sync") or {}).get("lift_pct"),
            "warnings": seg_warnings,
        }
    )
    return 0


def cmd_asr(args: argparse.Namespace) -> int:
    """Re-run only the local faster-whisper ASR stage on an existing run directory (or video file)."""
    tc = discover_toolchain(
        rea_bin=args.rea_bin,
        rea_models=args.rea_models,
        fw_python=args.fw_python,
    )
    src = Path(args.source).expanduser().resolve()
    if src.is_dir():
        pack_path = src / "asset_pack.json"
        if (src / "clean_input.mp4").is_file():
            video_path = src / "clean_input.mp4"
        elif pack_path.is_file():
            ing = json.loads(pack_path.read_text(encoding="utf-8")).get("ingest") or {}
            video_path = Path(str(ing.get("working_video_path") or ing.get("raw_video_path") or ""))
        else:
            raise FileNotFoundError(f"No clean_input.mp4 or asset_pack.json found in {src}")
        default_out = src / "speech_rerun"
    else:
        video_path = src
        default_out = src.parent / f"{src.stem}_asr"

    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    out_dir = Path(args.output).expanduser().resolve() if args.output else default_out
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = probe_video(video_path, tc.ffprobe)
    hotwords = _resolve_hotwords(args)

    ocr_source_dir: Path | None = (
        Path(args.ocr_source).expanduser().resolve()
        if getattr(args, "ocr_source", None)
        else (src if src.is_dir() else None)
    )
    ocr_events_for_lexicon: list[dict[str, Any]] = []
    ocr_hotwords_added: list[str] = []
    if (getattr(args, "ocr_hotwords", False) or getattr(args, "ocr_correct", False)) and ocr_source_dir and ocr_source_dir.is_dir():
        ocr_events_for_lexicon = load_ocr_events_for_lexicon(ocr_source_dir)
    if getattr(args, "ocr_hotwords", False) and not getattr(args, "no_hotwords", False) and ocr_events_for_lexicon:
        ocr_terms = [str(item["term"]) for item in extract_ocr_english_terms(ocr_events_for_lexicon, max_terms=25)]
        before_set = {w.lower() for w in hotwords}
        ocr_hotwords_added = [w for w in ocr_terms if w.lower() not in before_set]
        hotwords = merge_hotwords(hotwords, ocr_terms)

    profiler = PipelineProfiler()
    with profiler.track("whisper_asr", device=f"Auto ({args.asr_device})", poll_vram=True) as st_asr:
        asr = run_local_asr(
            video_path,
            out_dir,
            tc,
            has_audio=bool(meta.get("has_audio", True)),
            duration=float(meta.get("duration") or 0.0),
            asr_mode="auto",
            model=args.asr_model,
            language=args.asr_lang,
            device=args.asr_device,
            offline=args.offline,
            hotwords=hotwords,
        )
        dev_used = str(asr.info.get("device") or "none")
        st_asr["device"] = "GPU (CUDA float16)" if dev_used == "cuda" else f"CPU ({dev_used})"
        st_asr["status"] = "fallback" if asr.info.get("fallback_note") else "ok"
        st_asr["note"] = f"{asr.info.get('segment_count', 0)} 段 / {asr.info.get('char_count', 0)} 字 / 热词 {len(hotwords)} 个"

    ocr_corr_summary: dict[str, Any] | None = None
    if getattr(args, "ocr_correct", False) and asr.segments and ocr_events_for_lexicon:
        ocr_corr = correct_transcript_with_ocr(
            asr.segments,
            ocr_events_for_lexicon,
            window_s=float(getattr(args, "ocr_window", 5.0)),
        )
        corr_files = write_ocr_correction_outputs(asr.speech_dir, ocr_corr)
        ocr_corr_summary = {
            "window_s": ocr_corr["window_s"],
            "correction_count": ocr_corr["correction_count"],
            "audit_markdown": str(corr_files["audit_markdown"]),
            "annotated_transcript": str(corr_files["annotated_transcript"]),
            "corrections": [
                {
                    "time": r["time_label"],
                    "original": r["original"],
                    "corrected": r["corrected"],
                    "evidence_time": r["evidence_time_label"],
                    "evidence_ocr": r["evidence_ocr_text"],
                }
                for r in ocr_corr["corrections"]
            ],
        }

    prof_dict = profiler.to_dict()
    _print_json(
        {
            "source_video": str(video_path),
            "out_dir": str(out_dir),
            "speech_dir": str(asr.speech_dir),
            "device": asr.info.get("device"),
            "hotwords_mode": asr.info.get("hotwords_mode"),
            "hotwords_count": len(hotwords),
            "ocr_hotwords_added": ocr_hotwords_added,
            "segment_count": asr.info.get("segment_count", 0),
            "char_count": asr.info.get("char_count", 0),
            "elapsed_seconds": prof_dict["total_seconds"],
            "peak_vram_mb": prof_dict["overall_peak_vram_mb"],
            "fallback_note": asr.info.get("fallback_note"),
            "ocr_post_correction": ocr_corr_summary,
        }
    )
    return 0


def cmd_v2_build(args: argparse.Namespace) -> int:
    """Build v2.0 dual outputs (`human/` + `agent/`) from an existing run directory (non-destructive if -o is new)."""
    tc = discover_toolchain(
        rea_bin=args.rea_bin,
        rea_models=args.rea_models,
        fw_python=args.fw_python,
    )
    src_dir = Path(args.source_run_dir).expanduser().resolve()
    out_dir = Path(args.output).expanduser().resolve() if args.output else src_dir
    cov_p = Path(args.cover).expanduser().resolve() if getattr(args, "cover", None) else None
    result = build_v2_video_bundle(
        src_dir,
        out_dir=out_dir,
        title=args.title,
        description=getattr(args, "desc", None),
        cover_path=cov_p,
        download_cover=not getattr(args, "no_download_covers", False),
        track_text_motion=not args.no_text_motion,
        max_text_tracks=args.max_text_tracks,
        burst_fps=args.burst_fps,
        window_s=args.window_s,
        recompute_prosody=args.recompute_prosody,
        toolchain=tc,
    )
    _print_json(result)
    return 0 if bool((result.get("validation") or {}).get("valid", True)) else 1


def cmd_v2_apply_review(args: argparse.Namespace) -> int:
    """Apply completed `agent/review_contract.json` and refresh both `agent/` and `human/` outputs."""
    tc = discover_toolchain(
        rea_bin=args.rea_bin,
        rea_models=args.rea_models,
        fw_python=args.fw_python,
    )
    out_dir = Path(args.out_dir).expanduser().resolve()
    try:
        res = apply_v2_review(out_dir, font_path=tc.chinese_font)
    except ValueError as exc:
        print(f"[error] v2-apply-review rejected: {exc}", file=sys.stderr)
        return 1
    val = validate_v2_video_bundle(out_dir)
    payload = {
        "out_dir": str(out_dir),
        "review": {
            "review_applied": res.get("review_applied"),
            "updated_templates": res.get("updated_templates"),
            "updated_shots": res.get("updated_shots"),
            "segments_count": res.get("segments_count"),
            "rehooks_count": res.get("rehooks_count"),
            "effect_library_count": res.get("effect_library_count"),
            "warnings": res.get("warnings"),
        },
        "validation": val,
    }
    _print_json(payload)
    return 0 if val["valid"] else 1


def cmd_account(args: argparse.Namespace) -> int:
    """Run Account Deconstruction (拆账号): Catalog -> Smart Sampling -> Cross-Video DNA + Dual Outputs."""
    tc = discover_toolchain(
        rea_bin=args.rea_bin,
        rea_models=args.rea_models,
        fw_python=args.fw_python,
    )
    out_dir = Path(args.output).expanduser().resolve()
    extra_runs = [Path(d).expanduser().resolve() for d in (args.run_dirs or [])]

    analyze_fn = None
    if args.analyze_samples:
        def _analyze_sample(item: dict[str, Any], sample_out: Path) -> Path:
            src_ref = str(item.get("local_video_path") or item.get("url") or "").strip()
            if not src_ref:
                return sample_out
            sub_ns = argparse.Namespace(
                source=src_ref,
                output=str(sample_out),
                rea_bin=args.rea_bin,
                rea_models=args.rea_models,
                fw_python=args.fw_python,
                crop="auto",
                cookies_from_browser=None,
                cookies=None,
                ocr="auto",
                ocr_lang="zh",
                ocr_fps=0.5,
                asr="auto",
                asr_model="large-v3-turbo",
                asr_lang="auto",
                asr_device="auto",
                hotwords=None,
                hotwords_extra=None,
                no_hotwords=False,
                ocr_hotwords=False,
                ocr_correct=True,
                ocr_window=5.0,
                offline=False,
                stems=args.stems,
                speakers=False,
                vlm=False,
                no_packaging=False,
                moments=False,
                engine="minimax-h3",
                max_vlm_shots=60,
                workers=None,
                lang="zh",
                v2=True,
                title=str(item.get("title") or ""),
                no_text_motion=False,
                max_text_tracks=60,
            )
            cmd_analyze(sub_ns)
            return sample_out

        analyze_fn = _analyze_sample

    result = build_v2_account_bundle(
        args.source,
        out_dir=out_dir,
        max_videos=args.max_videos,
        top_k=args.top_k,
        median_k=args.median_k,
        recent_k=args.recent_k,
        diversity_k=args.diversity_k,
        account_name=args.account_name or "",
        headless=not args.headed,
        download_covers=not getattr(args, "no_download_covers", False),
        max_covers=int(getattr(args, "max_covers", 24)),
        extra_run_dirs=extra_runs,
        analyze_fn=analyze_fn,
        toolchain=tc,
    )
    _print_json(result)
    return 0 if bool((result.get("validation") or {}).get("valid", True)) else 1


def cmd_qa_check(args: argparse.Namespace) -> int:
    """Run unified objective video QA check (A/V sync, loudness, BC-58 shimmer guard, black scan, optional boards)."""
    tc = discover_toolchain(
        rea_bin=args.rea_bin,
        rea_models=args.rea_models,
        fw_python=args.fw_python,
    )
    opts = QaOptions(
        motion_fps=float(args.motion_fps),
        black_fps=float(args.black_fps),
        subtitle_strip_ratio=float(args.subtitle_strip),
        allow_brief_black_s=float(args.allow_brief_black_s),
        allow_dark_split=bool(args.allow_dark_split),
        build_boards=bool(args.boards),
    )
    report = run_video_qa(
        args.video,
        out_dir=args.output,
        timeline_path=args.timeline,
        options=opts,
        toolchain=tc,
    )
    if args.mix_script or args.sfx_dir:
        ag = run_audio_gate(
            mix_script_or_envelope=args.mix_script,
            sfx_paths=args.sfx_dir,
            audio_or_video_path=args.video,
            timeline=args.timeline,
            ffmpeg_bin=tc.ffmpeg or "ffmpeg",
        )
        report["audio_gate"] = ag
        if not ag.get("all_passed", False):
            report["all_within_bounds"] = False
        if args.output:
            od = Path(args.output).expanduser().resolve()
            (od / "qa_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _print_json(report)
    if args.strict and not report.get("all_within_bounds", False):
        return 1
    return 0


def cmd_release_pack(args: argparse.Namespace) -> int:
    """Package final MP4, covers, spoken script, Bilibili chapters, attributions, and publish copy."""
    used_ids = [s.strip() for s in str(args.used_assets).split(",") if s.strip()] if args.used_assets else None
    manifest = package_release(
        args.video,
        args.timeline,
        args.output,
        covers_dir=args.covers,
        publish_md=args.publish_md,
        chapter_titles_json=args.chapter_titles,
        asset_manifest=args.asset_manifest,
        used_asset_ids=used_ids,
        max_chapter_chars=int(args.max_chapter_chars),
        min_chapter_gap_s=float(args.min_chapter_gap),
    )
    _print_json(manifest)
    return 0


def cmd_craft_scan(args: argparse.Namespace) -> int:
    """Run G1/G2/G3/G8 craft forensics (sub-beats, camera motion rates, rail stations, fill/bleed/texture)."""
    tc = discover_toolchain(
        rea_bin=args.rea_bin,
        rea_models=args.rea_models,
        fw_python=args.fw_python,
    )
    report = run_craft_scan(
        args.video,
        shots_source=args.shots,
        clip_offset_s=float(args.clip_offset),
        out_dir=args.output,
        sample_fps=float(args.sample_fps),
        subtitle_strip_ratio=float(args.subtitle_strip),
        toolchain=tc,
    )
    _print_json(report)
    return 0


def cmd_motion_profile(args: argparse.Namespace) -> int:
    """Run optical-flow / block-phase motion profiling to diagnose local vs camera motion."""
    tc = discover_toolchain(
        rea_bin=args.rea_bin,
        rea_models=args.rea_models,
        fw_python=args.fw_python,
    )
    out_path: Path | None = None
    if args.output:
        raw_out = Path(args.output).expanduser().resolve()
        if raw_out.suffix.lower() == ".json":
            out_path = raw_out
        else:
            raw_out.mkdir(parents=True, exist_ok=True)
            out_path = raw_out / "motion_profile.json"
    labels = [s.strip() for s in str(args.labels).split(",") if s.strip()] if args.labels else None
    report = analyze_motion_profile(
        args.video,
        start_s=float(args.start_s) if args.start_s is not None else None,
        duration_s=float(args.duration_s) if args.duration_s is not None else None,
        sample_fps=float(args.sample_fps),
        mask_bottom=float(args.mask_bottom),
        breakdown_path=args.breakdown,
        labels=labels,
        out_path=out_path,
        ffmpeg_bin=tc.ffmpeg,
        backend=str(args.backend),
    )
    _print_json(report)
    return 0


def cmd_evidence_pack(args: argparse.Namespace) -> int:
    """Build native-FPS cyan-ruler entrance strips, ±4f cut strips, and per-shot optical telemetry."""
    tc = discover_toolchain(
        rea_bin=args.rea_bin,
        rea_models=args.rea_models,
        fw_python=args.fw_python,
    )
    report = build_evidence_pack(
        args.video,
        args.output,
        start_s=float(args.start_s),
        end_s=float(args.end_s) if args.end_s is not None else None,
        shots=args.shots,
        refine_cuts=not bool(args.no_refine_cuts),
        toolchain=tc,
        max_strip_shots=int(args.max_strip_shots),
    )
    _print_json(report)
    return 0


def cmd_audio_gate(args: argparse.Namespace) -> int:
    """Run generalized B3 (BGM step), B4 (SFX hiss flatness), and ending pure-voice audio gates."""
    tc = discover_toolchain(
        rea_bin=args.rea_bin,
        rea_models=args.rea_models,
        fw_python=args.fw_python,
    )
    report = run_audio_gate(
        mix_script_or_envelope=args.mix_script,
        sfx_paths=args.sfx_dir,
        audio_or_video_path=args.video,
        timeline=args.timeline,
        ffmpeg_bin=tc.ffmpeg or "ffmpeg",
        max_gap_dbfs=float(args.max_gap_dbfs),
    )
    _print_json(report)
    if args.strict and not report.get("all_passed", False):
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for `rea-studio`."""
    parser = argparse.ArgumentParser(
        prog="rea-studio",
        description="Video-REA-Studio v2.1: Reference video reverse-engineering, native-FPS evidence packs, objective QA gates, and release packaging.",
    )
    parser.add_argument("--rea-bin", default=None, help="Override path to rea-video executable.")
    parser.add_argument("--rea-models", default=None, help="Override REA_VIDEO_MODELS path.")
    parser.add_argument("--fw-python", default=None, help="Override faster-whisper Python runtime.")

    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Check external tools, rea-video availability, fonts, GPU ASR runtime, and caches.")
    p_doc.add_argument("--strict", action="store_true", help="Exit non-zero if rea-video or ffmpeg/ffprobe is missing.")
    p_doc.set_defaults(func=cmd_doctor)

    p_ana = sub.add_parser("analyze", help="Run full Stage-1 video reverse-engineering on a video file or URL.")
    p_ana.add_argument("source", help="Local video file path or supported video URL.")
    p_ana.add_argument("-o", "--output", required=True, help="Output directory for studio asset pack.")
    p_ana.add_argument("--crop", default="auto", choices=("auto", "off"), help="Auto-crop portrait phone letterbox.")
    p_ana.add_argument("--cookies-from-browser", default=None, help="Browser cookie source (e.g. firefox, edge, chrome) for yt-dlp.")
    p_ana.add_argument("--cookies", default=None, help="Path to Netscape cookies.txt file for yt-dlp (avoids Windows Chrome/Edge DB locks).")
    p_ana.add_argument(
        "--ocr",
        default="auto",
        choices=("auto", "on", "native", "sampled", "off"),
        help="OCR strategy (>50s auto switches to sampled 0.5fps + cut frames).",
    )
    p_ana.add_argument("--ocr-lang", default="zh", choices=("zh", "en", "ja", "ko"))
    p_ana.add_argument("--ocr-fps", type=float, default=0.5, help="Sample rate for Studio downsampled OCR.")
    p_ana.add_argument("--asr", default="auto", choices=("auto", "off"), help="Local faster-whisper ASR mode.")
    p_ana.add_argument("--asr-model", default="large-v3-turbo")
    p_ana.add_argument("--asr-lang", default="auto")
    p_ana.add_argument("--asr-device", default="auto", choices=("auto", "cpu", "cuda"))
    p_ana.add_argument("--hotwords", default=None, help="Comma-separated base hotwords (replaces defaults).")
    p_ana.add_argument(
        "--hotwords-extra",
        default=None,
        help="Comma-separated per-video extra hotwords appended to base hotwords (e.g. 'Seedance,React,Eagle,Git').",
    )
    p_ana.add_argument("--no-hotwords", action="store_true", help="Disable all hotwords.")
    p_ana.add_argument(
        "--ocr-hotwords",
        action="store_true",
        help="Automatically append clean English/proper-noun terms extracted from on-screen OCR to Whisper hotwords.",
    )
    p_ana.add_argument(
        "--ocr-correct",
        action="store_true",
        help="Apply narrow-scope ±5s on-screen OCR post-correction to English/proper-noun ASR tokens (writes audit table).",
    )
    p_ana.add_argument(
        "--ocr-window",
        type=float,
        default=5.0,
        help="Time window (±seconds) around spoken token for --ocr-correct (default: 5.0).",
    )
    p_ana.add_argument("--offline", action="store_true", help="Require locally cached ASR model without network access.")
    p_ana.add_argument(
        "--stems",
        nargs="?",
        const="fast",
        default="fast",
        choices=("fast", "full", "off"),
        help="Audio separation mode: fast (default, vocals+BGM via MDX-Net, skips BandIt SFX), full (3-stem), or off.",
    )
    p_ana.add_argument("--speakers", action="store_true", help="Enable rea-video speaker diarization.")
    p_ana.add_argument("--vlm", action="store_true", help="Enable rea-video built-in API VLM review.")
    p_ana.add_argument("--no-packaging", action="store_true", help="Skip rea-video packaging layer analysis.")
    p_ana.add_argument("--moments", action="store_true", help="Enable rea-video highlight/moment extraction.")
    p_ana.add_argument("--engine", default="minimax-h3", help="Target replication video engine hint.")
    p_ana.add_argument("--max-vlm-shots", type=int, default=60)
    p_ana.add_argument("--workers", type=int, default=None)
    p_ana.add_argument("--lang", default="zh", choices=("zh", "en"))
    p_ana.add_argument("--v2", action="store_true", help="Also generate v2.0 dual outputs (`human/` + `agent/`).")
    p_ana.add_argument("--title", default=None, help="Optional title metadata for v2.0 outputs.")
    p_ana.add_argument("--desc", default=None, help="Optional description/caption metadata for v2.0 outputs.")
    p_ana.add_argument("--cover", default=None, help="Optional local cover/thumbnail image path for v2.0 packaging forensics.")
    p_ana.add_argument("--no-text-motion", action="store_true", help="Skip 12fps burst text animation tracking in v2 mode.")
    p_ana.add_argument("--max-text-tracks", type=int, default=80, help="Max text tracks for 12fps burst animation tracking.")
    p_ana.set_defaults(func=cmd_analyze)

    p_rev = sub.add_parser("apply-review", help="Apply Agent review_pack.json and regenerate final reports.")
    p_rev.add_argument("out_dir", help="Studio run output directory.")
    p_rev.add_argument("review_pack", nargs="?", default=None, help="Optional explicit review_pack.json path.")
    p_rev.add_argument("--by", default="Antigravity")
    p_rev.add_argument("--lang", default="zh", choices=("zh", "en"))
    p_rev.set_defaults(func=cmd_apply_review)

    p_val = sub.add_parser("validate", help="Audit completeness and quality of Stage-1 / v2.0 outputs.")
    p_val.add_argument("out_dir", help="Studio run or v2.0 output directory.")
    p_val.add_argument(
        "--mode",
        default="auto",
        choices=("auto", "v1", "video_v2", "account_v2"),
        help="Validation schema mode (auto-detects v2 video/account bundles vs v1 runs).",
    )
    p_val.add_argument("--source-run-dir", default=None, help="Optional source run dir for transcript-leakage check in video_v2 mode.")
    p_val.add_argument("--transcript-ref", default=None, help="Optional reference transcript .txt for LCS recall check.")
    p_val.add_argument("--hyp-transcript", default=None, help="Optional external transcript .txt or breakdown.json to score fairly with same LCS algorithm.")
    p_val.set_defaults(func=cmd_validate)

    p_cmp = sub.add_parser("compare", help="Compare studio output quantitatively against a standalone rea-video dir.")
    p_cmp.add_argument("studio_dir", help="Video-REA-Studio output directory.")
    p_cmp.add_argument("rea_dir", help="Standalone rea-video output directory.")
    p_cmp.add_argument("-o", "--output", default=None, help="Optional path to write comparison JSON.")
    p_cmp.set_defaults(func=cmd_compare)

    p_hcmp = sub.add_parser("hook-compare", help="Relatively rank Hook quality across >=3 analyzed videos.")
    p_hcmp.add_argument("dirs", nargs="+", help="Three or more Video-REA-Studio output directories.")
    p_hcmp.add_argument("-o", "--output", default=None, help="Optional Markdown report path.")
    p_hcmp.set_defaults(func=cmd_hook_compare)

    p_login = sub.add_parser(
        "login",
        help="Open an isolated persistent browser window (Edge/Chrome) to keep login cookies outside Git.",
    )
    p_login.add_argument("platform", nargs="?", default="douyin", choices=("douyin", "bilibili"))
    p_login.add_argument("--url", default=None, help="Optional video or login URL to open directly.")
    p_login.add_argument("--channel", default=None, choices=("msedge", "chrome", "chromium"))
    p_login.add_argument("--timeout", type=int, default=300, help="Max wait time in seconds before closing.")
    p_login.set_defaults(func=cmd_login)

    p_asr = sub.add_parser(
        "asr",
        help="Re-run only local faster-whisper ASR on an existing run dir or video file (for hotwords tuning).",
    )
    p_asr.add_argument("source", help="Existing run directory or local video file.")
    p_asr.add_argument("-o", "--output", default=None, help="Output directory (defaults to <run_dir>/speech_rerun).")
    p_asr.add_argument("--asr-model", default="large-v3-turbo")
    p_asr.add_argument("--asr-lang", default="auto")
    p_asr.add_argument("--asr-device", default="auto", choices=("auto", "cpu", "cuda"))
    p_asr.add_argument("--hotwords", default=None, help="Comma-separated base hotwords (replaces defaults).")
    p_asr.add_argument("--hotwords-extra", default=None, help="Comma-separated per-video extra hotwords.")
    p_asr.add_argument("--no-hotwords", action="store_true", help="Disable all hotwords.")
    p_asr.add_argument(
        "--ocr-hotwords",
        action="store_true",
        help="Automatically append clean English/proper-noun terms from existing run OCR into Whisper hotwords.",
    )
    p_asr.add_argument(
        "--ocr-correct",
        action="store_true",
        help="Run narrow-scope ±5s OCR English/proper-noun post-correction after ASR (preserves originals + audit table).",
    )
    p_asr.add_argument(
        "--ocr-window",
        type=float,
        default=5.0,
        help="Time window (±seconds) for --ocr-correct (default: 5.0).",
    )
    p_asr.add_argument(
        "--ocr-source",
        default=None,
        help="Optional run directory containing OCR artifacts when `source` is a raw video file.",
    )
    p_asr.add_argument("--offline", action="store_true", help="Require locally cached ASR model without network access.")
    p_asr.set_defaults(func=cmd_asr)

    p_brk = sub.add_parser(
        "breakdown",
        help="Build P1 v2 creator breakdown (`我们的拆解.md` + `节奏谱.png` + `breakdown_tasks.json`) on an existing run.",
    )
    p_brk.add_argument("run_dir", help="Existing Video-REA-Studio run output directory.")
    p_brk.add_argument("--title", default=None, help="Optional human-readable title for the video.")
    p_brk.add_argument("--recompute-prosody", action="store_true", help="Force recomputing rea_video.prosody measurements.")
    p_brk.add_argument("--reset", action="store_true", help="Reset breakdown_tasks.json template (clears Agent entries).")
    p_brk.set_defaults(func=cmd_breakdown)

    p_v2 = sub.add_parser(
        "v2-build",
        help="Build v2.0 Dual-Output bundle (`human/` minimal visual atlas + `agent/` exhaustive blueprint) from an existing run.",
    )
    p_v2.add_argument("source_run_dir", help="Existing run directory containing rea/breakdown.json (read-only if -o differs).")
    p_v2.add_argument("-o", "--output", default=None, help="Target output directory (defaults to source_run_dir; pass new dir to preserve baseline).")
    p_v2.add_argument("--title", default=None, help="Optional display title.")
    p_v2.add_argument("--desc", default=None, help="Optional description/caption text.")
    p_v2.add_argument("--cover", default=None, help="Optional local cover/thumbnail image path.")
    p_v2.add_argument("--no-download-covers", action="store_true", help="Skip downloading remote cover URLs.")
    p_v2.add_argument("--no-text-motion", action="store_true", help="Skip 12fps burst text animation tracking.")
    p_v2.add_argument("--max-text-tracks", type=int, default=80, help="Max text tracks to burst-track (default: 80).")
    p_v2.add_argument("--burst-fps", type=float, default=12.0, help="Burst FPS for text animation tracking (default: 12.0).")
    p_v2.add_argument("--window-s", type=float, default=0.5, help="±seconds window around text enter/exit anchors (default: 0.5).")
    p_v2.add_argument("--recompute-prosody", action="store_true", help="Force recomputing prosody when writing in-place.")
    p_v2.set_defaults(func=cmd_v2_build)

    p_v2r = sub.add_parser(
        "v2-apply-review",
        help="Apply completed `agent/review_contract.json` and regenerate both `agent/` and `human/` outputs.",
    )
    p_v2r.add_argument("out_dir", help="v2.0 video output directory containing agent/review_contract.json.")
    p_v2r.set_defaults(func=cmd_v2_apply_review)

    p_acc = sub.add_parser(
        "account",
        help="Account Deconstruction (拆账号): scrape catalog -> smart sample -> cross-video DNA + dual human/agent outputs.",
    )
    p_acc.add_argument("source", help="Douyin user URL, Bilibili space URL, local directory of runs/videos, or catalog JSON.")
    p_acc.add_argument("-o", "--output", required=True, help="Output directory for account dual outputs (`human/` + `agent/`).")
    p_acc.add_argument("--max-videos", type=int, default=50, help="Maximum catalog videos to inspect (default: 50).")
    p_acc.add_argument("--top-k", type=int, default=3, help="Sample top-K outlier hits (default: 3).")
    p_acc.add_argument("--median-k", type=int, default=2, help="Sample K median baseline videos (default: 2).")
    p_acc.add_argument("--recent-k", type=int, default=1, help="Sample K most recent videos (default: 1).")
    p_acc.add_argument("--diversity-k", type=int, default=1, help="Sample K format-diversity videos (default: 1).")
    p_acc.add_argument("--run-dirs", nargs="*", default=None, help="Optional extra existing analyzed run directories to include in DNA aggregation.")
    p_acc.add_argument("--account-name", default=None, help="Optional display name override for local folder/manifest inputs.")
    p_acc.add_argument("--analyze-samples", action="store_true", help="Sequentially run full v2 analysis on unanalyzed sampled videos (serialized for 4GB VRAM).")
    p_acc.add_argument("--stems", default="fast", choices=("fast", "full", "off"), help="Stems mode when --analyze-samples is enabled.")
    p_acc.add_argument("--headed", action="store_true", help="Show browser window when scraping Douyin account pages.")
    p_acc.add_argument("--no-download-covers", action="store_true", help="Skip downloading remote cover images.")
    p_acc.add_argument("--max-covers", type=int, default=24, help="Maximum account covers to download & analyze (default: 24).")
    p_acc.set_defaults(func=cmd_account)

    p_qa = sub.add_parser(
        "qa-check",
        help="Run unified objective QA checks (A/V sync, ebur128 loudness, BC-58 bg shimmer guard, native-FPS black scan, optional 640x360 boards).",
    )
    p_qa.add_argument("video", help="Target .mp4 video file (benchmark or self-rendered).")
    p_qa.add_argument("-o", "--output", default=None, help="Optional directory to write qa_report.json, qa_report.md, and mobile boards.")
    p_qa.add_argument("--timeline", default=None, help="Optional timeline.json for per-shot static ranking, ending voice-only silence check, and per-line mobile boards.")
    p_qa.add_argument("--motion-fps", type=float, default=2.0, help="Frame sampling rate for canvas MAD & BC-58 shimmer scan (default: 2.0).")
    p_qa.add_argument("--black-fps", type=float, default=0.0, help="Frame sampling rate for black-frame/half-tile scan (default: 0.0 = native FPS capped at 30fps).")
    p_qa.add_argument("--subtitle-strip", type=float, default=0.15, help="Bottom fraction excluded as subtitle band during motion scan (default: 0.15).")
    p_qa.add_argument("--allow-brief-black-s", type=float, default=0.0, help="Optional tolerance (seconds) for intentional <=2f black cut buffers (default: 0.0).")
    p_qa.add_argument("--allow-dark-split", action="store_true", help="Demote half-black-tile check to diagnostic when using intentional pitch-black split panels.")
    p_qa.add_argument("--mix-script", default=None, help="Optional BGM mix script / envelope JSON for integrated B3 ramp step check.")
    p_qa.add_argument("--sfx-dir", default=None, help="Optional SFX directory or WAV file for integrated B4 spectral flatness check.")
    p_qa.add_argument("--boards", action="store_true", help="Also generate 640x360-per-cell mobile readability contact boards (requires -o).")
    p_qa.add_argument("--strict", action="store_true", help="Return non-zero exit code when any hard gate exceeds bounds (static ratio is diagnostic only).")
    p_qa.set_defaults(func=cmd_qa_check)

    p_rel = sub.add_parser(
        "release-pack",
        help="Non-destructively package final MP4, covers, spoken script, Bilibili <=18-char chapters, CC-BY attributions, and publish doc.",
    )
    p_rel.add_argument("video", help="Final rendered .mp4 video file (read-only source).")
    p_rel.add_argument("--timeline", required=True, help="Timeline JSON containing `fps`, `shots`, and `lines`.")
    p_rel.add_argument("-o", "--output", required=True, help="Destination folder for standalone release delivery.")
    p_rel.add_argument("--covers", default=None, help="Optional directory containing finalized platform cover images.")
    p_rel.add_argument("--publish-md", default=None, help="Optional publishing copy Markdown file to include.")
    p_rel.add_argument("--chapter-titles", default=None, help="Optional JSON mapping shot IDs to custom Bilibili chapter titles.")
    p_rel.add_argument("--asset-manifest", default=None, help="Optional visual asset manifest.json to auto-generate attributions.txt for CC-BY assets.")
    p_rel.add_argument("--used-assets", default=None, help="Optional comma-separated asset IDs used in this episode (filters --asset-manifest).")
    p_rel.add_argument("--max-chapter-chars", type=int, default=18, help="Max characters per Bilibili chapter title (default: 18).")
    p_rel.add_argument("--min-chapter-gap", type=float, default=5.0, help="Minimum seconds between chapters (default: 5.0).")
    p_rel.set_defaults(func=cmd_release_pack)

    p_craft = sub.add_parser(
        "craft-scan",
        help="Run G1/G2/G3/G8 craft forensics: intra-shot sub-beats, camera pan/zoom rates, infinite-canvas rail stations, hero fill/bleed & texture.",
    )
    p_craft.add_argument("video", help="Target .mp4 video file or slice.")
    p_craft.add_argument("-o", "--output", default=None, help="Optional output dir for craft_forensics.json & craft_forensics.md.")
    p_craft.add_argument("--shots", default=None, help="Optional breakdown.json or timeline.json providing shot boundaries.")
    p_craft.add_argument("--clip-offset", type=float, default=0.0, help="Start offset in seconds if `video` is a sub-clip of `--shots` (e.g. 10.0).")
    p_craft.add_argument("--sample-fps", type=float, default=4.0, help="Frame sampling rate for sub-beat & camera motion tracking (default: 4.0).")
    p_craft.add_argument("--subtitle-strip", type=float, default=0.14, help="Bottom fraction excluded as subtitle strip (default: 0.14).")
    p_craft.set_defaults(func=cmd_craft_scan)

    p_mp = sub.add_parser(
        "motion-profile",
        help="Diagnose local vs camera motion area distribution to distinguish kinetic animation from static slide decks.",
    )
    p_mp.add_argument("video", help="Target .mp4 video file.")
    p_mp.add_argument("-o", "--output", default=None, help="Optional output directory or .json path.")
    p_mp.add_argument("--start-s", type=float, default=None, help="Optional window start in seconds.")
    p_mp.add_argument("--duration-s", type=float, default=None, help="Optional window duration in seconds.")
    p_mp.add_argument("--sample-fps", type=float, default=15.0, help="Sampling rate for optical-flow/phase analysis (default: 15.0).")
    p_mp.add_argument("--mask-bottom", type=float, default=0.17, help="Bottom fraction excluded as subtitle zone (default: 0.17).")
    p_mp.add_argument("--breakdown", default=None, help="Optional breakdown.json to restrict analysis to specific shot labels.")
    p_mp.add_argument("--labels", default=None, help="Optional comma-separated shot labels when using --breakdown.")
    p_mp.add_argument("--backend", default="auto", choices=("auto", "opencv", "numpy"), help="Motion backend (default: auto).")
    p_mp.set_defaults(func=cmd_motion_profile)

    p_ep = sub.add_parser(
        "evidence-pack",
        help="Generate native-FPS cyan-ruler 0..15f entrance strips, ±4f cut strips, steady triplets, and per-shot optical telemetry.",
    )
    p_ep.add_argument("video", help="Target .mp4 video file.")
    p_ep.add_argument("-o", "--output", required=True, help="Output directory for evidence_pack.json, evidence_pack.md, and review strips.")
    p_ep.add_argument("--start-s", type=float, default=0.0, help="Window start in seconds (default: 0.0).")
    p_ep.add_argument("--end-s", type=float, default=None, help="Optional window end in seconds.")
    p_ep.add_argument("--shots", default=None, help="Optional breakdown.json or timeline.json providing initial shot cuts.")
    p_ep.add_argument("--no-refine-cuts", action="store_true", help="Disable interior-ROI rapid-flash cut refinement.")
    p_ep.add_argument("--max-strip-shots", type=int, default=40, help="Maximum shots to render image strips for (default: 40).")
    p_ep.set_defaults(func=cmd_evidence_pack)

    p_ag = sub.add_parser(
        "audio-gate",
        help="Run generalized B3 (BGM ramp step), B4 (SFX spectral hiss), and ending pure-voice silence gates.",
    )
    p_ag.add_argument("--video", default=None, help="Optional rendered MP4 or master audio file for ending pure-voice check.")
    p_ag.add_argument("--timeline", default=None, help="Optional timeline.json (required with --video for ending check).")
    p_ag.add_argument("--mix-script", default=None, help="Optional mix script or BGM envelope JSON for B3 step-jump check.")
    p_ag.add_argument("--sfx-dir", default=None, help="Optional SFX directory or WAV file for B4 hiss flatness check.")
    p_ag.add_argument("--max-gap-dbfs", type=float, default=-50.0, help="Max allowed RMS dBFS in ending pure-voice gap (default: -50.0).")
    p_ag.add_argument("--strict", action="store_true", help="Return non-zero exit code when any audio gate fails.")
    p_ag.set_defaults(func=cmd_audio_gate)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    _ = probe_video
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
