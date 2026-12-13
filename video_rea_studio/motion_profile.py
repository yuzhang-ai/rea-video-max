"""Optical-flow & motion profile diagnostic (`static` / `camera` / `local` / `cut`, plus fade vs real motion).

Uses OpenCV Farneback optical flow + RANSAC partial-affine fitting when `cv2` is available,
and falls back cleanly to a deterministic pure-NumPy batched 2D FFT patch phase-correlation
+ similarity-RANSAC backend when `cv2` is absent (zero extra runtime dependencies).

All metrics are deterministic tool measurements (`〔工具测量〕`).
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from .config import discover_toolchain

try:
    import cv2 as _cv2
except ImportError:  # pragma: no cover - verified via explicit backend tests
    _cv2 = None

DEFAULT_WIDTH = 320
DEFAULT_HEIGHT = 180
DEFAULT_FPS = 15.0


def has_opencv() -> bool:
    """Return True if optional OpenCV (`cv2`) is importable in the active environment."""
    return _cv2 is not None


def _iter_ffmpeg_gray_frames(
    video_path: Path,
    *,
    ffmpeg_bin: str,
    sample_fps: float,
    width: int,
    height: int,
    start_s: float | None = None,
    duration_s: float | None = None,
) -> Iterator[tuple[float, np.ndarray]]:
    """Stream `(timestamp_s, gray_uint8_frame)` via FFmpeg rawvideo pipe."""
    cmd: list[str] = [ffmpeg_bin, "-v", "error"]
    if start_s is not None and start_s > 0.0:
        cmd.extend(["-ss", f"{start_s:.4f}"])
    cmd.extend(["-i", str(video_path)])
    if duration_s is not None and duration_s > 0.0:
        cmd.extend(["-t", f"{duration_s:.4f}"])
    cmd.extend(
        [
            "-vf",
            f"fps={sample_fps},scale={width}:{height}:flags=area,format=gray",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    frame_bytes = width * height
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    n = 0
    base_t = float(start_s or 0.0)
    try:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            yield base_t + n / sample_fps, np.frombuffer(buf, dtype=np.uint8).reshape(height, width).copy()
            n += 1
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()
        proc.wait()


def _blur3x3_numpy(img: np.ndarray) -> np.ndarray:
    """Fast separable 3x3 Gaussian-like blur `[1, 2, 1] / 4` in pure NumPy."""
    f = img.astype(np.float32)
    p = np.pad(f, 1, mode="edge")
    hx = (p[:, :-2] + 2.0 * p[:, 1:-1] + p[:, 2:]) * 0.25
    return (hx[:-2, :] + 2.0 * hx[1:-1, :] + hx[2:, :]) * 0.25


def _batched_phase_corr(
    prev_patches: np.ndarray,
    curr_patches: np.ndarray,
    win2d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute sub-pixel `(dx, dy, confidence)` across a batch `(K, P, P)` via 2D FFT."""
    k_cnt, ph, pw = prev_patches.shape
    a = prev_patches - prev_patches.mean(axis=(1, 2), keepdims=True)
    b = curr_patches - curr_patches.mean(axis=(1, 2), keepdims=True)
    std_a = a.std(axis=(1, 2))
    std_b = b.std(axis=(1, 2))
    valid = (std_a >= 2.0) & (std_b >= 2.0)

    dx = np.zeros(k_cnt, dtype=np.float32)
    dy = np.zeros(k_cnt, dtype=np.float32)
    conf = np.zeros(k_cnt, dtype=np.float32)
    if not np.any(valid):
        return dx, dy, conf

    fa = np.fft.rfft2(a[valid] * win2d, axes=(-2, -1))
    fb = np.fft.rfft2(b[valid] * win2d, axes=(-2, -1))
    cross = fb * np.conj(fa)
    cross = cross / np.maximum(np.abs(cross), 1e-6)
    corr = np.fft.irfft2(cross, s=(ph, pw), axes=(-2, -1))

    flat = corr.reshape(corr.shape[0], -1)
    peak_idx = np.argmax(flat, axis=1)
    py = peak_idx // pw
    px = peak_idx % pw
    batch_i = np.arange(corr.shape[0])
    peak_val = corr[batch_i, py, px]

    # Parabolic sub-pixel peak refinement
    vx_m = corr[batch_i, py, (px - 1) % pw]
    vx_p = corr[batch_i, py, (px + 1) % pw]
    denom_x = vx_m - 2.0 * peak_val + vx_p
    sub_x = np.where(np.abs(denom_x) > 1e-7, np.clip(0.5 * (vx_m - vx_p) / np.where(np.abs(denom_x) > 1e-7, denom_x, 1.0), -0.5, 0.5), 0.0)

    vy_m = corr[batch_i, (py - 1) % ph, px]
    vy_p = corr[batch_i, (py + 1) % ph, px]
    denom_y = vy_m - 2.0 * peak_val + vy_p
    sub_y = np.where(np.abs(denom_y) > 1e-7, np.clip(0.5 * (vy_m - vy_p) / np.where(np.abs(denom_y) > 1e-7, denom_y, 1.0), -0.5, 0.5), 0.0)

    sx = px.astype(np.float32) + sub_x.astype(np.float32)
    sy = py.astype(np.float32) + sub_y.astype(np.float32)
    sx = np.where(sx > pw / 2.0, sx - pw, sx)
    sy = np.where(sy > ph / 2.0, sy - ph, sy)

    dx[valid] = sx
    dy[valid] = sy
    conf[valid] = peak_val.astype(np.float32)
    return dx, dy, conf


def _fit_similarity_least_squares(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """Solve 4-DOF 2D similarity transform `dst ~= [[a, -b, tx], [b, a, ty]] @ [x, y, 1]`."""
    n = len(src)
    if n < 2:
        return None
    x = src[:, 0]
    y = src[:, 1]
    u = dst[:, 0]
    v = dst[:, 1]
    # Build linear system A @ [a, b, tx, ty]^T = rhs
    a_mat = np.zeros((2 * n, 4), dtype=np.float64)
    rhs = np.zeros(2 * n, dtype=np.float64)
    a_mat[0::2, 0] = x
    a_mat[0::2, 1] = -y
    a_mat[0::2, 2] = 1.0
    rhs[0::2] = u
    a_mat[1::2, 0] = y
    a_mat[1::2, 1] = x
    a_mat[1::2, 3] = 1.0
    rhs[1::2] = v
    try:
        sol, _, _, _ = np.linalg.lstsq(a_mat, rhs, rcond=None)
    except np.linalg.LinAlgError:
        return None
    a_v, b_v, tx, ty = [float(z) for z in sol]
    return np.array([[a_v, -b_v, tx], [b_v, a_v, ty]], dtype=np.float32)


def _estimate_similarity_ransac(
    src: np.ndarray,
    dst: np.ndarray,
    *,
    reproj_threshold: float = 0.65,
    max_iters: int = 64,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Deterministic pure-NumPy RANSAC for 4-DOF partial-affine (similarity) camera motion."""
    n = len(src)
    empty_inl = np.zeros(n, dtype=bool)
    if n < 3:
        return None, empty_inl

    rng = np.random.default_rng(0)
    best_inl = empty_inl
    best_cnt = 0
    best_err_sum = float("inf")

    for _ in range(max_iters):
        idx = rng.choice(n, size=2, replace=False)
        p1, p2 = src[idx[0]], src[idx[1]]
        q1, q2 = dst[idx[0]], dst[idx[1]]
        dpx = float(p2[0] - p1[0])
        dpy = float(p2[1] - p1[1])
        denom = dpx * dpx + dpy * dpy
        if denom < 25.0:
            continue
        dqx = float(q2[0] - q1[0])
        dqy = float(q2[1] - q1[1])
        a_v = (dpx * dqx + dpy * dqy) / denom
        b_v = (dpx * dqy - dpy * dqx) / denom
        # Guard against degenerate scale spikes
        sc = float(np.hypot(a_v, b_v))
        if sc < 0.70 or sc > 1.40:
            continue
        tx = float(q1[0]) - (a_v * float(p1[0]) - b_v * float(p1[1]))
        ty = float(q1[1]) - (b_v * float(p1[0]) + a_v * float(p1[1]))

        pred_x = a_v * src[:, 0] - b_v * src[:, 1] + tx
        pred_y = b_v * src[:, 0] + a_v * src[:, 1] + ty
        errs = np.hypot(pred_x - dst[:, 0], pred_y - dst[:, 1])
        inl = errs <= reproj_threshold
        cnt = int(inl.sum())
        err_sum = float(errs[inl].sum()) if cnt > 0 else float("inf")
        if cnt > best_cnt or (cnt == best_cnt and err_sum < best_err_sum):
            best_cnt = cnt
            best_err_sum = err_sum
            best_inl = inl

    if best_cnt < 3:
        return None, empty_inl

    mat = _fit_similarity_least_squares(src[best_inl], dst[best_inl])
    if mat is None:
        return None, empty_inl
    pred_x = mat[0, 0] * src[:, 0] + mat[0, 1] * src[:, 1] + mat[0, 2]
    pred_y = mat[1, 0] * src[:, 0] + mat[1, 1] * src[:, 1] + mat[1, 2]
    errs = np.hypot(pred_x - dst[:, 0], pred_y - dst[:, 1])
    final_inl = errs <= reproj_threshold
    return mat, final_inl


def _build_patch_grid(hm: int, width: int) -> tuple[int, list[int], list[int], np.ndarray]:
    """Build evenly spaced overlapping patch origins covering `(hm, width)`."""
    p_size = min(32, max(16, (min(hm, width) // 4) * 2))
    # Ensure p_size <= hm and p_size <= width
    p_size = min(p_size, hm, width)
    if p_size < 8:
        return p_size, [], [], np.zeros((0, 2), dtype=np.float32)

    n_rows = max(2, min(6, round(hm / max(16.0, p_size * 0.75))))
    n_cols = max(2, min(9, round(width / max(16.0, p_size * 0.95))))
    ys = [round(float(v)) for v in np.linspace(0, hm - p_size, num=n_rows)]
    xs = [round(float(v)) for v in np.linspace(0, width - p_size, num=n_cols)]
    ys = sorted(set(ys))
    xs = sorted(set(xs))

    centers = np.array(
        [[x + p_size * 0.5, y + p_size * 0.5] for y in ys for x in xs],
        dtype=np.float32,
    )
    return p_size, ys, xs, centers


def _analyze_pair_numpy(
    prev_f: np.ndarray,
    curr_f: np.ndarray,
    t_s: float,
    *,
    hm: int,
    p_size: int,
    ys: list[int],
    xs: list[int],
    centers: np.ndarray,
    win2d: np.ndarray,
) -> dict[str, Any]:
    """Classify one consecutive blurred frame pair using pure-NumPy patch phase correlation + RANSAC."""
    p = prev_f[:hm]
    c = curr_f[:hm]
    width = p.shape[1]

    ad = np.abs(c - p)
    change = ad > 12.0
    change_area = float(change.mean())
    mean_diff = float(ad.mean() / 255.0)
    if mean_diff > 0.10 and change_area > 0.35:
        return {"t": round(t_s, 3), "cls": "cut"}

    n_rows, n_cols = len(ys), len(xs)
    if n_rows == 0 or n_cols == 0:
        cls = "static" if change_area < 0.002 else "local"
        return {
            "t": round(t_s, 3),
            "cls": cls,
            "change": round(change_area, 5),
            "moving": 0.0,
            "fade": round(change_area, 5),
            "g": 0.0,
            "inl": 0.0,
            "span": False,
            "scale": 1.0,
            "trans": 0.0,
        }

    # Extract `(K, P, P)` patch stacks
    p_patches = np.stack([p[y : y + p_size, x : x + p_size] for y in ys for x in xs], axis=0)
    c_patches = np.stack([c[y : y + p_size, x : x + p_size] for y in ys for x in xs], axis=0)

    gx = np.abs(np.diff(p_patches, axis=2))
    gy = np.abs(np.diff(p_patches, axis=1))
    grad_mean = gx.mean(axis=(1, 2)) + gy.mean(axis=(1, 2))
    tex = (p_patches.std(axis=(1, 2)) > 4.0) & (grad_mean > 2.2)

    dx, dy, conf = _batched_phase_corr(p_patches, c_patches, win2d)
    valid = tex & (conf >= 0.08)

    g_disp, inl_ratio, span_ok, scale, trans = 0.0, 0.0, False, 1.0, 0.0
    mat: np.ndarray | None = None
    if int(valid.sum()) >= 4:
        src = centers[valid]
        dst = src + np.stack([dx[valid], dy[valid]], axis=1)
        mat, inl = _estimate_similarity_ransac(src, dst, reproj_threshold=0.70)
        if mat is not None and int(inl.sum()) >= 3:
            inl_ratio = float(inl.mean())
            ip = src[inl]
            span_ok = bool((np.ptp(ip[:, 0]) > 0.50 * width) and (np.ptp(ip[:, 1]) > 0.42 * hm))
            ones = np.ones((centers.shape[0], 1), dtype=np.float32)
            moved = np.hstack([centers, ones]) @ mat.T
            g_disp = float(np.linalg.norm(moved - centers, axis=1).mean())
            scale = float(np.hypot(mat[0, 0], mat[1, 0]))
            trans = float(np.hypot(mat[0, 2], mat[1, 2]))

    if mat is not None:
        ex = mat[0, 0] * centers[:, 0] + mat[0, 1] * centers[:, 1] + mat[0, 2] - centers[:, 0]
        ey = mat[1, 0] * centers[:, 0] + mat[1, 1] * centers[:, 1] + mat[1, 2] - centers[:, 1]
        rx = dx - ex
        ry = dy - ey
    else:
        rx, ry = dx, dy

    res_grid = np.hypot(rx, ry).reshape(n_rows, n_cols)
    fmag_grid = np.hypot(dx, dy).reshape(n_rows, n_cols)

    # Map each pixel to its nearest patch cell for fast dense residual vs fade evaluation
    row_idx = np.clip((np.arange(hm) * n_rows) // max(1, hm), 0, n_rows - 1)
    col_idx = np.clip((np.arange(width) * n_cols) // max(1, width), 0, n_cols - 1)
    res_map = res_grid[row_idx[:, None], col_idx[None, :]]
    fmag_map = fmag_grid[row_idx[:, None], col_idx[None, :]]

    moving = (res_map > 0.4) & (ad > 8.0)
    fade = change & (fmag_map < 0.25)
    cam = g_disp >= 0.05 and inl_ratio >= 0.6 and span_ok
    if cam:
        cls = "camera"
    elif change_area < 0.002:
        cls = "static"
    else:
        cls = "local"

    return {
        "t": round(t_s, 3),
        "cls": cls,
        "change": round(change_area, 5),
        "moving": round(float(moving.mean()), 5),
        "fade": round(float(fade.mean()), 5),
        "g": round(g_disp, 4),
        "inl": round(inl_ratio, 3),
        "span": bool(span_ok),
        "scale": round(scale, 5),
        "trans": round(trans, 4),
    }


def _analyze_pair_opencv(
    prev_f: np.ndarray,
    curr_f: np.ndarray,
    t_s: float,
    *,
    hm: int,
    gpts: np.ndarray,
    ones: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
) -> dict[str, Any]:
    """Classify one consecutive blurred uint8 frame pair via OpenCV Farneback + RANSAC affine."""
    assert _cv2 is not None
    p = prev_f[:hm]
    c = curr_f[:hm]
    width = p.shape[1]

    ad = _cv2.absdiff(p, c)
    change = ad > 12
    change_area = float(change.mean())
    mean_diff = float(ad.mean() / 255.0)
    if mean_diff > 0.10 and change_area > 0.35:
        return {"t": round(t_s, 3), "cls": "cut"}

    flow = _cv2.calcOpticalFlowFarneback(p, c, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    sx = _cv2.Sobel(p, _cv2.CV_32F, 1, 0)
    sy = _cv2.Sobel(p, _cv2.CV_32F, 0, 1)
    gm = np.sqrt(sx * sx + sy * sy)
    gi = gpts.astype(int)
    tex = gm[gi[:, 1], gi[:, 0]] > 25

    g_disp, inl_ratio, span_ok, scale, trans = 0.0, 0.0, False, 1.0, 0.0
    mat = None
    if int(tex.sum()) >= 30:
        src = gpts[tex]
        dst = src + flow[gi[tex, 1], gi[tex, 0]]
        mat, inl = _cv2.estimateAffinePartial2D(src, dst, method=_cv2.RANSAC, ransacReprojThreshold=0.3)
        if mat is not None and inl is not None:
            inl_mask = inl.ravel().astype(bool)
            inl_ratio = float(inl_mask.mean())
            ip = src[inl_mask]
            if len(ip):
                span_ok = bool((np.ptp(ip[:, 0]) > 0.6 * width) and (np.ptp(ip[:, 1]) > 0.5 * hm))
            moved = np.hstack([gpts, ones]) @ mat.T
            g_disp = float(np.linalg.norm(moved - gpts, axis=1).mean())
            scale = float(np.hypot(mat[0, 0], mat[1, 0]))
            trans = float(np.hypot(mat[0, 2], mat[1, 2]))

    if mat is not None:
        ex = mat[0, 0] * xx + mat[0, 1] * yy + mat[0, 2] - xx
        ey = mat[1, 0] * xx + mat[1, 1] * yy + mat[1, 2] - yy
        rx, ry = flow[..., 0] - ex, flow[..., 1] - ey
    else:
        rx, ry = flow[..., 0], flow[..., 1]

    res = np.sqrt(rx * rx + ry * ry)
    fmag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    moving = (res > 0.4) & (ad > 8)
    fade = change & (fmag < 0.25)
    cam = g_disp >= 0.05 and inl_ratio >= 0.6 and span_ok
    if cam:
        cls = "camera"
    elif change_area < 0.002:
        cls = "static"
    else:
        cls = "local"

    return {
        "t": round(t_s, 3),
        "cls": cls,
        "change": round(change_area, 5),
        "moving": round(float(moving.mean()), 5),
        "fade": round(float(fade.mean()), 5),
        "g": round(g_disp, 4),
        "inl": round(inl_ratio, 3),
        "span": bool(span_ok),
        "scale": round(scale, 5),
        "trans": round(trans, 4),
    }


def _summarize_motion_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    counts = {"static": 0, "camera": 0, "local": 0, "cut": 0}
    fade_dom = 0
    moving_dom = 0
    for r in rows:
        c = str(r.get("cls") or "static")
        counts[c] = counts.get(c, 0) + 1
        if c != "cut":
            mv = float(r.get("moving") or 0.0)
            fd = float(r.get("fade") or 0.0)
            if fd > mv and fd >= 0.003:
                fade_dom += 1
            elif mv >= fd and mv >= 0.003:
                moving_dom += 1
    non_cut = max(1, total - counts["cut"])
    return {
        "pairs_total": total,
        "cut_count": counts["cut"],
        "static_count": counts["static"],
        "camera_count": counts["camera"],
        "local_count": counts["local"],
        "static_pct": round(counts["static"] / non_cut * 100.0, 1) if total > counts["cut"] else 0.0,
        "camera_pct": round(counts["camera"] / non_cut * 100.0, 1) if total > counts["cut"] else 0.0,
        "local_pct": round(counts["local"] / non_cut * 100.0, 1) if total > counts["cut"] else 0.0,
        "fade_dominant_pairs": fade_dom,
        "moving_dominant_pairs": moving_dom,
    }


def analyze_motion_frames(
    frames_with_ts: Iterable[tuple[float, np.ndarray]],
    *,
    mask_bottom: float = 0.17,
    segments: list[tuple[float, float]] | None = None,
    backend: str = "auto",
) -> dict[str, Any]:
    """Classify an iterable of `(timestamp_s, gray_frame)` pairs into `static`/`camera`/`local`/`cut`."""
    use_cv2 = (backend == "opencv" or (backend == "auto" and _cv2 is not None)) and _cv2 is not None
    active_backend = "opencv_farneback" if use_cv2 else "numpy_block_phase"

    def _included(ts: float) -> bool:
        return segments is None or any(s <= ts < e for s, e in segments)

    rows: list[dict[str, Any]] = []
    prev_blur: np.ndarray | None = None
    prev_t: float | None = None
    frames_seen = 0

    # Lazy geometry init on first frame
    hm = 0
    gpts = np.zeros((0, 2), dtype=np.float32)
    ones = np.zeros((0, 1), dtype=np.float32)
    xx = np.zeros((1, 1), dtype=np.float32)
    yy = np.zeros((1, 1), dtype=np.float32)
    p_size = 0
    ys: list[int] = []
    xs: list[int] = []
    centers = np.zeros((0, 2), dtype=np.float32)
    win2d = np.zeros((1, 1), dtype=np.float32)

    for ts, raw_frame in frames_with_ts:
        frames_seen += 1
        gray = raw_frame
        if gray.ndim == 3:
            gray = (0.299 * gray[:, :, 0] + 0.587 * gray[:, :, 1] + 0.114 * gray[:, :, 2]).astype(np.uint8)
        if frames_seen == 1:
            h, w = gray.shape[:2]
            hm = max(8, int(h * (1.0 - max(0.0, min(0.45, mask_bottom)))))
            if use_cv2:
                gy, gx = np.mgrid[3:hm:6, 3:w:6]
                gpts = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float32)
                ones = np.ones((gpts.shape[0], 1), dtype=np.float32)
                yy, xx = np.mgrid[0:hm, 0:w].astype(np.float32)
            else:
                p_size, ys, xs, centers = _build_patch_grid(hm, w)
                if p_size >= 8:
                    wy = np.hanning(p_size).astype(np.float32)
                    wx = np.hanning(p_size).astype(np.float32)
                    win2d = np.outer(wy, wx)

        if use_cv2:
            assert _cv2 is not None
            fb = _cv2.GaussianBlur(gray.astype(np.uint8), (3, 3), 0)
        else:
            fb = _blur3x3_numpy(gray)

        if prev_blur is not None and prev_t is not None and _included(prev_t) and _included(ts):
            if use_cv2:
                row = _analyze_pair_opencv(
                    prev_blur,
                    fb,
                    ts,
                    hm=hm,
                    gpts=gpts,
                    ones=ones,
                    xx=xx,
                    yy=yy,
                )
            else:
                row = _analyze_pair_numpy(
                    prev_blur,
                    fb,
                    ts,
                    hm=hm,
                    p_size=p_size,
                    ys=ys,
                    xs=xs,
                    centers=centers,
                    win2d=win2d,
                )
            rows.append(row)

        prev_blur = fb
        prev_t = ts

    return {
        "schema_version": "motion_profile_v1",
        "source_tag": "工具测量",
        "backend": active_backend,
        "frames_analyzed": frames_seen,
        "segments": [list(seg) for seg in segments] if segments is not None else None,
        "summary": _summarize_motion_rows(rows),
        "rows": rows,
    }


def _load_segments_from_breakdown(
    breakdown_path: Path,
    labels: set[str],
) -> list[tuple[float, float]]:
    data = json.loads(breakdown_path.read_text(encoding="utf-8"))
    segs: list[tuple[float, float]] = []
    for sh in data.get("shots") or []:
        if not isinstance(sh, dict):
            continue
        base_lbl = (sh.get("base") or {}).get("label") if isinstance(sh.get("base"), dict) else sh.get("production_label")
        if str(base_lbl or "") in labels:
            segs.append((float(sh.get("start", 0.0)), float(sh.get("end", 0.0))))
    return segs


def analyze_motion_profile(
    video_path: str | Path,
    *,
    start_s: float | None = None,
    duration_s: float | None = None,
    sample_fps: float = DEFAULT_FPS,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    mask_bottom: float = 0.17,
    segments: list[tuple[float, float]] | None = None,
    breakdown_path: str | Path | None = None,
    labels: set[str] | list[str] | None = None,
    out_path: str | Path | None = None,
    ffmpeg_bin: str | None = None,
    backend: str = "auto",
) -> dict[str, Any]:
    """Run motion profile forensics on a video file (`static`/`camera`/`local`/`cut`, fade vs moving)."""
    vp = Path(video_path).expanduser().resolve()
    if not vp.is_file():
        raise FileNotFoundError(f"Video not found: {vp}")

    eff_ffmpeg = ffmpeg_bin or discover_toolchain().ffmpeg
    if not eff_ffmpeg:
        raise RuntimeError("ffmpeg is required on PATH for motion profile analysis.")

    eff_segments = list(segments) if segments is not None else None
    if eff_segments is None and breakdown_path is not None:
        want = set(labels) if labels is not None else {"code_render"}
        eff_segments = _load_segments_from_breakdown(Path(breakdown_path).expanduser().resolve(), want)

    frame_stream = _iter_ffmpeg_gray_frames(
        vp,
        ffmpeg_bin=eff_ffmpeg,
        sample_fps=sample_fps,
        width=width,
        height=height,
        start_s=start_s,
        duration_s=duration_s,
    )
    result = analyze_motion_frames(
        frame_stream,
        mask_bottom=mask_bottom,
        segments=eff_segments,
        backend=backend,
    )
    result["video"] = vp.name
    result["fps"] = float(sample_fps)

    if out_path is not None:
        op = Path(out_path).expanduser().resolve()
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    return result
