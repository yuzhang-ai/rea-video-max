"""Black-box runner around JuneYaooo/rea-video decompose and apply-review."""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from video_rea_studio.config import REA_VIDEO_INSTALL_HINT, Toolchain, check_rea_video_available


@dataclass(frozen=True)
class ReaRunOptions:
    """Execution options controlling rea-video decompose behavior."""

    lang: str = "zh"
    ocr_mode: str = "auto"  # "auto" | "on" | "native" | "sampled" | "off"
    ocr_lang: str = "zh"
    ocr_sample_fps: float = 0.5
    stems: bool = False
    asr: bool = False  # Enable rea-video's native SenseVoice ASR ONLY for fair A/B baseline runs
    speakers: bool = False
    vlm: bool = False
    packaging: bool = True
    moments: bool = False
    engine: str = "minimax-h3"
    max_vlm_shots: int = 60
    workers: int | None = None


@dataclass(frozen=True)
class ReaRunResult:
    """Outputs and diagnostics from a rea-video decompose run."""

    rea_dir: Path
    breakdown_path: Path
    videomd_path: Path | None
    command: list[str]
    ocr_enabled: bool
    ocr_skip_reason: str | None
    elapsed_seconds: float
    ocr_strategy: str = "native_full"  # "native_full" | "studio_sampled" | "off"
    warnings: list[str] = field(default_factory=list)


def decide_ocr_plan(ocr_mode: str, duration: float) -> tuple[str, str | None]:
    """Select OCR execution strategy without silently dropping OCR on long (>50s) videos."""
    if ocr_mode in ("on", "native"):
        return "native_full", None
    if ocr_mode == "sampled":
        return "studio_sampled", "使用 Studio 降采样 OCR（约 0.5 fps + 切镜首帧采样）。"
    if ocr_mode == "off":
        return "off", "Full-frame RapidOCR disabled (--ocr off)."
    if ocr_mode == "auto":
        if duration > 50.0:
            msg = (
                f"视频时长 {duration:.1f}s (>50s)：已自动切换为 Studio 降采样 OCR"
                "（约 0.5 fps + 切镜关键帧），避免全帧 RapidOCR 在 CPU 上长时间阻塞。"
            )
            return "studio_sampled", msg
        return "native_full", None
    raise ValueError(f"Unsupported ocr_mode: {ocr_mode!r}")


def decide_ocr_enabled(ocr_mode: str, duration: float) -> tuple[bool, str | None]:
    """Backward-compatible helper indicating whether native rea-video 2fps OCR runs."""
    strategy, note = decide_ocr_plan(ocr_mode, duration)
    return strategy == "native_full", note


def build_decompose_command(
    video_path: Path,
    rea_dir: Path,
    toolchain: Toolchain,
    options: ReaRunOptions,
    *,
    ocr_enabled: bool,
) -> list[str]:
    """Construct exact CLI arguments for `rea-video decompose`."""
    cmd = [*toolchain.rea_video_cmd, "decompose", str(video_path), "-o", str(rea_dir)]
    cmd.extend(["--lang", options.lang, "--engine", options.engine])
    cmd.extend(["--max-vlm-shots", str(options.max_vlm_shots)])

    if options.workers is not None:
        cmd.extend(["--workers", str(options.workers)])

    cmd.append("--vlm" if options.vlm else "--no-vlm")
    if not options.vlm:
        cmd.append("--no-whole")
    if not options.moments:
        cmd.append("--no-moments")

    if not ocr_enabled:
        cmd.append("--no-ocr")
    else:
        cmd.extend(["--ocr-lang", options.ocr_lang])

    if not options.packaging:
        cmd.append("--no-packaging")
    if not options.stems:
        cmd.append("--no-stems")

    if not options.asr:
        # Studio handles spoken ASR via faster-whisper CUDA/CPU unless benchmarking native ASR.
        cmd.append("--no-asr")
    if not options.speakers:
        cmd.append("--no-speakers")
    return cmd


def _subprocess_env(toolchain: Toolchain) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["REA_VIDEO_MODELS"] = str(toolchain.rea_models_dir)
    return env


def run_rea_decompose(
    video_path: Path,
    rea_dir: Path,
    toolchain: Toolchain,
    duration: float,
    options: ReaRunOptions | None = None,
) -> ReaRunResult:
    """Invoke `rea-video decompose` as an isolated engine and validate `breakdown.json`."""
    rea_ok, rea_err = check_rea_video_available(toolchain.rea_video_cmd)
    if not rea_ok:
        raise RuntimeError(
            f"rea-video is not available ({rea_err}). {REA_VIDEO_INSTALL_HINT} "
            "For frame-level analysis without rea-video, run `rea-studio evidence-pack`, "
            "`rea-studio motion-profile`, or `rea-studio qa-check`."
        )
    opts = options or ReaRunOptions()
    rea_dir.mkdir(parents=True, exist_ok=True)
    strategy, plan_note = decide_ocr_plan(opts.ocr_mode, duration)
    ocr_enabled = strategy == "native_full"
    cmd = build_decompose_command(video_path, rea_dir, toolchain, opts, ocr_enabled=ocr_enabled)

    t0 = time.monotonic()
    res = subprocess.run(
        cmd,
        check=False,
        env=_subprocess_env(toolchain),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    elapsed = round(time.monotonic() - t0, 2)

    breakdown_path = rea_dir / "breakdown.json"
    if res.returncode != 0 or not breakdown_path.is_file():
        tail = (res.stderr or res.stdout or "").strip().splitlines()[-12:]
        raise RuntimeError(f"rea-video decompose failed ({res.returncode}): " + " | ".join(tail))

    videomd = rea_dir / "VIDEO.md"
    warnings: list[str] = []
    if plan_note:
        warnings.append(plan_note)

    return ReaRunResult(
        rea_dir=rea_dir,
        breakdown_path=breakdown_path,
        videomd_path=videomd if videomd.is_file() else None,
        command=cmd,
        ocr_enabled=strategy != "off",
        ocr_skip_reason=plan_note,
        elapsed_seconds=elapsed,
        ocr_strategy=strategy,
        warnings=warnings,
    )


def ensure_review_tasks(rea_dir: Path, toolchain: Toolchain, *, force: bool = False) -> Path:
    """Run `rea-video review` to prepare/refresh `review_tasks.json` and `review_answers.json` template."""
    cmd = [*toolchain.rea_video_cmd, "review", str(rea_dir)]
    if force:
        cmd.append("--force")
    res = subprocess.run(
        cmd,
        check=False,
        env=_subprocess_env(toolchain),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if res.returncode != 0:
        tail = (res.stderr or res.stdout or "").strip().splitlines()[-8:]
        raise RuntimeError("rea-video review failed: " + " | ".join(tail))
    return rea_dir / "review_answers.json"


def run_rea_apply_review(
    rea_dir: Path,
    answers_path: Path,
    toolchain: Toolchain,
    *,
    by: str = "Antigravity",
    lang: str = "zh",
) -> Path:
    """Apply multimodal visual review answers back into `rea_dir/breakdown.json` and reports."""
    cmd = [
        *toolchain.rea_video_cmd,
        "apply-review",
        str(rea_dir),
        str(answers_path),
        "--by",
        by,
        "--lang",
        lang,
    ]
    res = subprocess.run(
        cmd,
        check=False,
        env=_subprocess_env(toolchain),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if res.returncode != 0:
        tail = (res.stderr or res.stdout or "").strip().splitlines()[-8:]
        raise RuntimeError("rea-video apply-review failed: " + " | ".join(tail))
    return rea_dir / "breakdown.json"


def load_breakdown(breakdown_path: Path) -> dict[str, Any]:
    """Read and parse `rea-video` breakdown JSON."""
    return json.loads(breakdown_path.read_text(encoding="utf-8"))
