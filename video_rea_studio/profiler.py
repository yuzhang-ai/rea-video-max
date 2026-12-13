"""Per-stage runtime duration and NVIDIA GPU VRAM profiler telemetry."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any


def query_gpu_info() -> tuple[str | None, float | None]:
    """Query current GPU name and used VRAM (MiB) via nvidia-smi if available."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None, None
    res = subprocess.run(
        [smi, "--query-gpu=name,memory.used", "--format=csv,noheader,nounits"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if res.returncode != 0 or not res.stdout.strip():
        return None, None
    first = res.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first.split(",")]
    if len(parts) >= 2:
        try:
            return parts[0], float(parts[1])
        except ValueError:
            return parts[0], None
    return parts[0] if parts else None, None


@dataclass
class StageRecord:
    """Measured runtime and peak resource usage for a single pipeline stage."""

    stage: str
    elapsed_seconds: float
    device: str
    peak_vram_mb: float | None
    status: str
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize stage profiling entry."""
        return {
            "stage": self.stage,
            "elapsed_seconds": self.elapsed_seconds,
            "device": self.device,
            "peak_vram_mb": self.peak_vram_mb,
            "status": self.status,
            "note": self.note,
        }


@dataclass
class PipelineProfiler:
    """Tracks per-stage execution duration and sampled peak GPU memory."""

    gpu_name: str | None = field(default=None, init=False)
    baseline_vram_mb: float | None = field(default=None, init=False)
    stages: list[StageRecord] = field(default_factory=list)
    _start_t: float = field(default_factory=time.monotonic, init=False)
    _parallel_wall_seconds: float | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.gpu_name, self.baseline_vram_mb = query_gpu_info()
        self._start_t = time.monotonic()

    @contextmanager
    def track(
        self,
        stage: str,
        *,
        device: str = "CPU",
        poll_vram: bool = False,
        poll_interval: float = 0.5,
    ) -> Iterator[dict[str, str]]:
        """Measure wall-clock time and optional peak VRAM across a pipeline step."""
        state: dict[str, str] = {"status": "ok", "note": "", "device": device}
        peak: list[float] = []
        stop = threading.Event()

        _, init_mem = query_gpu_info() if poll_vram and self.gpu_name else (None, None)
        if init_mem is not None:
            peak.append(init_mem)

        def _sampler() -> None:
            while not stop.wait(poll_interval):
                _, mem = query_gpu_info()
                if mem is not None:
                    peak.append(mem)

        thread: threading.Thread | None = None
        if poll_vram and self.gpu_name:
            thread = threading.Thread(target=_sampler, daemon=True)
            thread.start()

        t0 = time.monotonic()
        try:
            yield state
        finally:
            stop.set()
            if thread is not None:
                thread.join(timeout=1.0)
            elapsed = round(time.monotonic() - t0, 2)
            if poll_vram and self.gpu_name:
                _, end_mem = query_gpu_info()
                if end_mem is not None:
                    peak.append(end_mem)
            peak_val = round(max(peak), 1) if peak else None
            self.stages.append(
                StageRecord(
                    stage=stage,
                    elapsed_seconds=elapsed,
                    device=state["device"],
                    peak_vram_mb=peak_val,
                    status=state["status"],
                    note=state["note"],
                )
            )

    def record_external(
        self,
        stage: str,
        *,
        elapsed_seconds: float,
        device: str,
        status: str = "ok",
        peak_vram_mb: float | None = None,
        note: str = "",
    ) -> None:
        """Append pre-measured stage timing (e.g. from subprocess output)."""
        self.stages.append(
            StageRecord(
                stage=stage,
                elapsed_seconds=round(float(elapsed_seconds), 2),
                device=device,
                peak_vram_mb=peak_vram_mb,
                status=status,
                note=note,
            )
        )

    def mark_wall_clock(self) -> None:
        """Freeze wall-clock duration when overlapping parallel stages ran inside this profiler."""
        self._parallel_wall_seconds = round(max(0.0, time.monotonic() - self._start_t), 2)

    def to_dict(self) -> dict[str, Any]:
        """Serialize complete pipeline timing and VRAM summary."""
        peaks = [s.peak_vram_mb for s in self.stages if s.peak_vram_mb is not None]
        stage_sum = round(sum(s.elapsed_seconds for s in self.stages), 2)
        total = self._parallel_wall_seconds if self._parallel_wall_seconds is not None else stage_sum
        return {
            "gpu_name": self.gpu_name,
            "baseline_vram_mb": self.baseline_vram_mb,
            "overall_peak_vram_mb": round(max(peaks), 1) if peaks else None,
            "total_seconds": total,
            "stage_sum_seconds": stage_sum,
            "wall_seconds": self._parallel_wall_seconds,
            "stages": [s.to_dict() for s in self.stages],
        }
