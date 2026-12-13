"""Isolated downsampled OCR worker executed inside the rea-video Python runtime.

Avoids importing video_rea_studio so it can execute directly inside the RapidOCR venv.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any


def _band(cy: float) -> str:
    if cy < 0.22:
        return "top"
    if cy > 0.70:
        return "bottom"
    return "middle"


def _norm_text(s: str) -> str:
    return re.sub(r"[\s，。、,.!！?？:：;；·•'\"“”‘’/\-—_~（）()\[\]【】]+", "", s).lower()


def _detect_shot_index(t: float, shots: list[dict[str, Any]]) -> int | None:
    for idx, s in enumerate(shots, start=1):
        if float(s.get("start", 0.0)) <= t <= float(s.get("end", 0.0)):
            return int(s.get("index") or idx)
    return None


def main(argv: list[str] | None = None) -> int:
    """Run downsampled RapidOCR on specified timestamps of a video and write JSON output."""
    parser = argparse.ArgumentParser(description="Run downsampled RapidOCR on selected frames.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timestamps-json", type=Path, required=True)
    parser.add_argument("--shots-json", type=Path, required=True)
    parser.add_argument("--ocr-lang", default="zh")
    args = parser.parse_args(argv)

    import os

    import cv2
    import numpy as np
    from rea_video.overlay import get_ocr

    os.environ["REA_OCR_LANG"] = args.ocr_lang

    timestamps: list[float] = json.loads(args.timestamps_json.read_text(encoding="utf-8"))
    shots: list[dict[str, Any]] = json.loads(args.shots_json.read_text(encoding="utf-8"))

    t0 = time.monotonic()
    ocr = get_ocr()
    if ocr is None:
        raise RuntimeError("RapidOCR engine unavailable inside rea-video runtime.")

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for OCR: {args.video}")

    prev_small = None
    prev_hits: list[dict[str, Any]] = []
    all_hits: list[dict[str, Any]] = []
    frames_ocr_ran = 0
    frames_reused = 0

    try:
        for t in timestamps:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(t)) * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            small_h = max(16, int(192 * h / max(1, w)) // 8 * 8)
            small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (192, small_h), interpolation=cv2.INTER_AREA)

            if prev_small is not None and small.shape == prev_small.shape:
                diff = cv2.absdiff(small, prev_small).reshape(small.shape[0] // 8, 8, small.shape[1] // 8, 8)
                if float(diff.mean(axis=(1, 3)).max()) < 2.0:
                    all_hits.extend([dict(it, t=round(float(t), 3)) for it in prev_hits])
                    frames_reused += 1
                    continue

            prev_small = small
            frames_ocr_ran += 1
            res, _ = ocr(frame)
            cur_hits: list[dict[str, Any]] = []
            for box, text, conf in res or []:
                c_val = float(conf)
                txt_str = str(text or "").strip()
                if c_val < 0.6 or not re.search(r"[\w\u4e00-\u9fff]", txt_str):
                    continue
                pts = np.asarray(box, dtype=np.float32)
                x0, y0 = pts.min(axis=0)
                x1, y1 = pts.max(axis=0)
                bw = float(x1 - x0) / max(1, w)
                bh = float(y1 - y0) / max(1, h)
                bx = float(x0) / max(1, w)
                by = float(y0) / max(1, h)
                cy = by + 0.5 * bh
                cur_hits.append(
                    {
                        "t": round(float(t), 3),
                        "text": txt_str,
                        "conf": round(c_val, 3),
                        "bbox": [round(bx, 4), round(by, 4), round(bw, 4), round(bh, 4)],
                        "line_h": round(bh, 4),
                        "band": _band(cy),
                        "shot": _detect_shot_index(float(t), shots),
                    }
                )
            prev_hits = cur_hits
            all_hits.extend(cur_hits)
    finally:
        cap.release()

    # Merge consecutive appearances of same normalized text within <= 3.5s into text cues.
    cues: list[dict[str, Any]] = []
    by_norm: dict[str, list[dict[str, Any]]] = {}
    for hit in all_hits:
        key = _norm_text(hit["text"])
        if not key:
            continue
        by_norm.setdefault(key, []).append(hit)

    cue_idx = 0
    for group in by_norm.values():
        group.sort(key=lambda item: float(item["t"]))
        cluster: list[dict[str, Any]] = []
        for item in group:
            if not cluster or (float(item["t"]) - float(cluster[-1]["t"])) <= 3.5:
                cluster.append(item)
            else:
                cue_idx += 1
                cues.append(_build_cue(cue_idx, cluster))
                cluster = [item]
        if cluster:
            cue_idx += 1
            cues.append(_build_cue(cue_idx, cluster))

    cues.sort(key=lambda c: (float(c["t0"]), float(c["t1"])))
    elapsed = round(time.monotonic() - t0, 2)
    payload = {
        "mode": "studio_sampled",
        "elapsed_seconds": elapsed,
        "timestamps_count": len(timestamps),
        "frames_ocr_ran": frames_ocr_ran,
        "frames_reused": frames_reused,
        "text_cues": cues,
        "summary_zh": [
            f"降采样 OCR 共分析 {frames_ocr_ran} 帧（复用静止帧 {frames_reused} 帧），合并保留 {len(cues)} 处屏幕文本线索（长视频 0.5 fps + 切镜采样）"
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


def _build_cue(cue_idx: int, cluster: list[dict[str, Any]]) -> dict[str, Any]:
    rep = max(cluster, key=lambda item: (float(item["conf"]), len(item["text"])))
    t0 = round(min(float(item["t"]) for item in cluster), 2)
    t1 = round(max(float(item["t"]) for item in cluster) + 1.0, 2)
    line_h = float(rep.get("line_h") or 0.04)
    band = str(rep.get("band") or "middle")
    if band == "bottom" and line_h <= 0.09:
        kind, kind_zh = "subtitle", "字幕"
    elif line_h >= 0.08:
        kind, kind_zh = "huazi", "花字"
    elif band == "top":
        kind, kind_zh = "title", "标题"
    else:
        kind, kind_zh = "label", "文字标注"
    return {
        "id": f"sampled_{cue_idx:03d}",
        "t0": t0,
        "t1": t1,
        "shot": rep.get("shot"),
        "kind": kind,
        "kind_zh": kind_zh,
        "text": rep["text"],
        "conf": rep["conf"],
        "band": band,
        "bbox": rep.get("bbox"),
        "samples": len(cluster),
        "decor": [],
        "style_zh": f"抽样识别 · 字高约 {line_h * 100:.1f}%",
    }


if __name__ == "__main__":
    raise SystemExit(main())
