"""Offline float32 bicubic lens pre-warp & SVG barrel displacement map generator.

Provides zero-runtime-overhead optical distortion preparation for Remotion primitives:
1. `pincushion_warp_image`: Pure-NumPy float32 Catmull-Rom bicubic (or bilinear) pincushion/barrel
   remapping for `PincushionScanlineShell` (H-38), avoiding per-frame SVG filter cost and 8-bit banding.
2. `generate_barrel_displacement_map`: Smooth Brown-Conrady spherical barrel displacement PNG
   (R=dx, G=dy, 128=neutral) for `<feDisplacementMap>` inside `OpticalPaperZoom`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image

InterpolationMode = Literal["bicubic", "bilinear"]


def _catmull_rom_weights(t: NDArray[np.float32]) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
]:
    """Compute exact 4-tap Catmull-Rom (a = -0.5) cubic convolution weights for fractional offset `t`."""
    t2 = t * t
    t3 = t2 * t
    w_m1 = np.float32(-0.5) * t3 + t2 - np.float32(0.5) * t
    w_0 = np.float32(1.5) * t3 - np.float32(2.5) * t2 + np.float32(1.0)
    w_p1 = np.float32(-1.5) * t3 + np.float32(2.0) * t2 + np.float32(0.5) * t
    w_p2 = np.float32(0.5) * t3 - np.float32(0.5) * t2
    return w_m1, w_0, w_p1, w_p2


def _sample_bilinear_f32(
    src: NDArray[np.float32],
    sx: NDArray[np.float32],
    sy: NDArray[np.float32],
) -> NDArray[np.float32]:
    h, w = src.shape[0], src.shape[1]
    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (sx - x0).astype(np.float32)[:, :, None]
    wy = (sy - y0).astype(np.float32)[:, :, None]
    top = src[y0, x0] * (np.float32(1.0) - wx) + src[y0, x1] * wx
    bot = src[y1, x0] * (np.float32(1.0) - wx) + src[y1, x1] * wx
    return top * (np.float32(1.0) - wy) + bot * wy


def _sample_bicubic_f32(
    src: NDArray[np.float32],
    sx: NDArray[np.float32],
    sy: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Separable 4x4 Catmull-Rom bicubic sampler in float32 (zero external SciPy dependency)."""
    h, w = src.shape[0], src.shape[1]
    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    tx = (sx - x0).astype(np.float32)
    ty = (sy - y0).astype(np.float32)

    wx = _catmull_rom_weights(tx)
    wy = _catmull_rom_weights(ty)
    xs = tuple(np.clip(x0 + offset, 0, w - 1) for offset in (-1, 0, 1, 2))
    ys = tuple(np.clip(y0 + offset, 0, h - 1) for offset in (-1, 0, 1, 2))

    out = np.zeros_like(src, dtype=np.float32)
    for row_idx in range(4):
        yi = ys[row_idx]
        row_blend = (
            src[yi, xs[0]] * wx[0][:, :, None]
            + src[yi, xs[1]] * wx[1][:, :, None]
            + src[yi, xs[2]] * wx[2][:, :, None]
            + src[yi, xs[3]] * wx[3][:, :, None]
        )
        out += row_blend * wy[row_idx][:, :, None]
    return out


def warp_array_pincushion(
    arr: np.ndarray,
    k: float = 0.28,
    s0: float = 1.06,
    *,
    interpolation: InterpolationMode = "bicubic",
) -> NDArray[np.float32]:
    """Apply radial optical pincushion (`k > 0`) or barrel (`k < 0`) distortion to a 2D/3D image array.

    Uses inverse radial mapping:
        src_xy = center + (dst_xy - center) * (s0 / (1 + k * r^2))
    where `r^2 = ((x - cx)^2 + (y - cy)^2) / (cx^2 + cy^2)` equals `1.0` at the four corners.
    With `k = 0.28, s0 = 1.06`, center magnifies subtly while edges curve inward cleanly with zero border gap.
    """
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if h < 2 or w < 2:
        raise ValueError(f"Image dimensions must be >= 2x2, got {w}x{h}")
    if s0 <= 0.0:
        raise ValueError(f"Center scale s0 must be > 0, got {s0}")
    if k <= -0.95:
        raise ValueError(f"Distortion coefficient k must be > -0.95 to avoid corner singularity, got {k}")
    if interpolation not in ("bicubic", "bilinear"):
        raise ValueError(f"Unsupported interpolation mode: {interpolation!r}")

    was_2d = arr.ndim == 2
    src_f32: NDArray[np.float32] = np.asarray(arr, dtype=np.float32)
    if was_2d:
        src_f32 = src_f32[:, :, None]

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = np.float32((w - 1) * 0.5)
    cy = np.float32((h - 1) * 0.5)
    dx = xx - cx
    dy = yy - cy
    r2_denom = np.float32(max(float(cx * cx + cy * cy), 1.0))
    r2 = (dx * dx + dy * dy) / r2_denom
    factor = np.float32(s0) / (np.float32(1.0) + np.float32(k) * r2)

    sx = np.clip(cx + dx * factor, np.float32(0.0), np.float32(w - 1.0))
    sy = np.clip(cy + dy * factor, np.float32(0.0), np.float32(h - 1.0))

    if interpolation == "bicubic":
        warped = _sample_bicubic_f32(src_f32, sx, sy)
    else:
        warped = _sample_bilinear_f32(src_f32, sx, sy)

    return warped[:, :, 0] if was_2d else warped


def _cover_resize(im: Image.Image, target_w: int, target_h: int) -> Image.Image:
    if target_w < 2 or target_h < 2:
        raise ValueError(f"Target size must be >= 2x2, got {target_w}x{target_h}")
    sw, sh = im.size
    cov = max(target_w / sw, target_h / sh)
    cw, ch = max(target_w, round(sw * cov)), max(target_h, round(sh * cov))
    resized = im.resize((cw, ch), Image.Resampling.LANCZOS)
    x0 = (cw - target_w) // 2
    y0 = (ch - target_h) // 2
    return resized.crop((x0, y0, x0 + target_w, y0 + target_h))


def pincushion_warp_image(
    in_path: str | Path,
    out_path: str | Path,
    k: float = 0.28,
    *,
    s0: float = 1.06,
    target_size: tuple[int, int] | None = None,
    interpolation: InterpolationMode = "bicubic",
) -> Path:
    """Load an image, optionally cover-crop to `target_size`, apply float32 pincushion warp, and save."""
    src_path = Path(in_path).expanduser().resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"Input image not found: {src_path}")

    dst_path = Path(out_path).expanduser().resolve()
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(src_path) as raw_im:
        has_alpha = "A" in raw_im.getbands()
        mode = "RGBA" if has_alpha else "RGB"
        im = raw_im.convert(mode)
        if target_size is not None:
            im = _cover_resize(im, target_size[0], target_size[1])
        arr = np.asarray(im, dtype=np.float32)

    warped = warp_array_pincushion(arr, k=k, s0=s0, interpolation=interpolation)
    out_u8 = np.clip(np.round(warped), 0.0, 255.0).astype(np.uint8)
    Image.fromarray(out_u8, mode=mode).save(dst_path)
    return dst_path


def build_barrel_displacement_array(
    width: int = 960,
    height: int = 540,
    strength: float = 0.14,
    *,
    zero_radius_sq: float = 0.30,
) -> NDArray[np.uint8]:
    """Generate an RGB uint8 Brown-Conrady barrel displacement map array for SVG `<feDisplacementMap>`.

    R encodes horizontal shift `dx`, G encodes vertical shift `dy` (128 = 0 shift, 0 = -0.5*scale,
    255 = +0.5*scale), and B is fixed neutral 128. Positive `strength` produces spherical barrel bulge;
    negative `strength` produces pincushion pull.
    """
    if width < 2 or height < 2:
        raise ValueError(f"Displacement map dimensions must be >= 2x2, got {width}x{height}")

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5
    norm_r = max(cx, 1.0)

    nx = (xx - cx) / norm_r
    ny = (yy - cy) / norm_r
    r2 = nx * nx + ny * ny

    factor = float(strength) * (r2 - float(zero_radius_sq))
    dx_norm = nx * factor
    dy_norm = ny * factor

    r_u8 = np.clip(np.round((dx_norm + 0.5) * 255.0), 0.0, 255.0).astype(np.uint8)
    g_u8 = np.clip(np.round((dy_norm + 0.5) * 255.0), 0.0, 255.0).astype(np.uint8)
    b_u8 = np.full((height, width), 128, dtype=np.uint8)
    return np.dstack([r_u8, g_u8, b_u8])


def generate_barrel_displacement_map(
    out_path: str | Path,
    width: int = 960,
    height: int = 540,
    strength: float = 0.14,
    *,
    zero_radius_sq: float = 0.30,
) -> Path:
    """Write a lossless RGB PNG barrel lens displacement map for SVG `<feDisplacementMap>`."""
    dst_path = Path(out_path).expanduser().resolve()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    rgb = build_barrel_displacement_array(
        width=width,
        height=height,
        strength=strength,
        zero_radius_sq=zero_radius_sq,
    )
    Image.fromarray(rgb, mode="RGB").save(dst_path, format="PNG")
    return dst_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline float32 bicubic pincushion pre-warp & SVG barrel displacement map generator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pin = sub.add_parser("pincushion", help="Apply float32 pincushion/barrel distortion to an image.")
    p_pin.add_argument("in_path", help="Source image path.")
    p_pin.add_argument("out_path", help="Output warped image path.")
    p_pin.add_argument("--k", type=float, default=0.28, help="Radial distortion coefficient (default: 0.28).")
    p_pin.add_argument("--s0", type=float, default=1.06, help="Center scale factor (default: 1.06).")
    p_pin.add_argument("--width", type=int, default=None, help="Optional cover-crop target width.")
    p_pin.add_argument("--height", type=int, default=None, help="Optional cover-crop target height.")
    p_pin.add_argument(
        "--interpolation",
        choices=("bicubic", "bilinear"),
        default="bicubic",
        help="Resampling kernel (default: bicubic).",
    )

    p_map = sub.add_parser("barrel-map", help="Generate an SVG <feDisplacementMap> barrel lens PNG.")
    p_map.add_argument("out_path", help="Output PNG path.")
    p_map.add_argument("--width", type=int, default=960, help="Map width in pixels (default: 960).")
    p_map.add_argument("--height", type=int, default=540, help="Map height in pixels (default: 540).")
    p_map.add_argument("--strength", type=float, default=0.14, help="Normalized barrel strength (default: 0.14).")
    p_map.add_argument(
        "--zero-radius-sq",
        type=float,
        default=0.30,
        help="Normalized radius^2 where displacement crosses zero (default: 0.30).",
    )

    args = parser.parse_args(argv)

    if args.command == "pincushion":
        if (args.width is None) != (args.height is None):
            parser.error("--width and --height must be provided together.")
        target_size = (args.width, args.height) if args.width is not None else None
        out = pincushion_warp_image(
            args.in_path,
            args.out_path,
            k=float(args.k),
            s0=float(args.s0),
            target_size=target_size,
            interpolation=args.interpolation,
        )
        with Image.open(out) as saved:
            dims = [int(saved.width), int(saved.height)]
        print(
            json.dumps(
                {
                    "command": "pincushion",
                    "out_path": str(out),
                    "dimensions_px": dims,
                    "k": float(args.k),
                    "s0": float(args.s0),
                    "interpolation": args.interpolation,
                },
                ensure_ascii=False,
            )
        )
        return 0

    out = generate_barrel_displacement_map(
        args.out_path,
        width=int(args.width),
        height=int(args.height),
        strength=float(args.strength),
        zero_radius_sq=float(args.zero_radius_sq),
    )
    print(
        json.dumps(
            {
                "command": "barrel-map",
                "out_path": str(out),
                "dimensions_px": [int(args.width), int(args.height)],
                "strength": float(args.strength),
                "zero_radius_sq": float(args.zero_radius_sq),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
