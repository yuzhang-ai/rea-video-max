from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "studio_kit" / "assets" / "prewarp_lens.py"


def _load_prewarp_module() -> Any:
    spec = importlib.util.spec_from_file_location("prewarp_lens_under_test", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_MOD = _load_prewarp_module()
build_barrel_displacement_array = _MOD.build_barrel_displacement_array
generate_barrel_displacement_map = _MOD.generate_barrel_displacement_map
main = _MOD.main
pincushion_warp_image = _MOD.pincushion_warp_image
warp_array_pincushion = _MOD.warp_array_pincushion


def _make_grid_image(width: int = 160, height: int = 90) -> np.ndarray:
    """Create a synthetic high-contrast RGB test grid with bright border & center crosshair."""
    arr = np.full((height, width, 3), 24, dtype=np.uint8)
    arr[::15, :, :] = 220
    arr[:, ::16, :] = 220
    arr[height // 2 - 1 : height // 2 + 2, :, 0] = 255
    arr[:, width // 2 - 1 : width // 2 + 2, 1] = 255
    return arr


def test_warp_array_identity_bicubic_and_bilinear() -> None:
    src = _make_grid_image(65, 45).astype(np.float32)
    for mode in ("bicubic", "bilinear"):
        out = warp_array_pincushion(src, k=0.0, s0=1.0, interpolation=mode)
        assert out.dtype == np.float32
        assert out.shape == src.shape
        assert np.allclose(out, src, atol=1e-4)


def test_warp_array_pincushion_pulls_corners_inward_and_keeps_center_stable() -> None:
    # Draw a bright solid square centered at the image center on dark background
    h, w = 101, 101
    arr = np.zeros((h, w, 3), dtype=np.float32)
    arr[50, 50, :] = 255.0
    # Corner diagonal gradient: increases linearly with radius
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r_map = np.hypot(xx - 50.0, yy - 50.0)

    warped_r = warp_array_pincushion(r_map, k=0.28, s0=1.06, interpolation="bicubic")
    assert warped_r.shape == (h, w)
    # Center stays at radius 0
    assert abs(float(warped_r[50, 50])) < 1e-3
    # At corner (r2 = 1.0): factor = 1.06 / 1.28 = 0.828125 < 1.0 -> samples strictly closer to center!
    expected_corner_r = float(r_map[0, 0]) * (1.06 / 1.28)
    assert abs(float(warped_r[0, 0]) - expected_corner_r) < 0.25
    # Exact 4-corner symmetry
    assert abs(float(warped_r[0, 0]) - float(warped_r[0, -1])) < 1e-3
    assert abs(float(warped_r[0, 0]) - float(warped_r[-1, 0])) < 1e-3
    assert abs(float(warped_r[0, 0]) - float(warped_r[-1, -1])) < 1e-3


def test_warp_array_validation_errors() -> None:
    arr = np.zeros((16, 16, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="s0"):
        warp_array_pincushion(arr, k=0.28, s0=0.0)
    with pytest.raises(ValueError, match="singularity"):
        warp_array_pincushion(arr, k=-1.0, s0=1.0)
    with pytest.raises(ValueError, match="2D or 3D"):
        warp_array_pincushion(np.zeros((10,), dtype=np.float32))


def test_pincushion_warp_image_preserves_rgb_rgba_and_target_size(tmp_path: Path) -> None:
    src_rgb = tmp_path / "sample_rgb.png"
    out_rgb = tmp_path / "nested" / "warped_rgb.png"
    Image.fromarray(_make_grid_image(160, 90), mode="RGB").save(src_rgb)

    saved_rgb = pincushion_warp_image(src_rgb, out_rgb, k=0.28, s0=1.06, target_size=(120, 68))
    assert saved_rgb == out_rgb.resolve()
    assert out_rgb.is_file()
    with Image.open(out_rgb) as im:
        assert im.mode == "RGB"
        assert im.size == (120, 68)

    # RGBA preservation
    src_rgba = tmp_path / "sample_rgba.png"
    out_rgba = tmp_path / "warped_rgba.png"
    rgba = np.full((64, 64, 4), (40, 120, 200, 180), dtype=np.uint8)
    Image.fromarray(rgba, mode="RGBA").save(src_rgba)

    pincushion_warp_image(src_rgba, out_rgba, k=0.20, interpolation="bilinear")
    with Image.open(out_rgba) as im:
        assert im.mode == "RGBA"
        assert im.size == (64, 64)
        center_px = im.getpixel((32, 32))
        assert center_px == (40, 120, 200, 180)


def test_pincushion_warp_image_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        pincushion_warp_image(tmp_path / "does_not_exist.png", tmp_path / "out.png")


def test_barrel_displacement_map_symmetry_and_neutral_center(tmp_path: Path) -> None:
    # Zero strength must produce a completely neutral (128, 128, 128) map
    zero_map = build_barrel_displacement_array(width=65, height=45, strength=0.0)
    assert zero_map.shape == (45, 65, 3)
    assert zero_map.dtype == np.uint8
    assert np.all(zero_map == 128)

    # Positive barrel strength at odd dimensions has exact neutral center and opposite edges
    out_png = tmp_path / "maps" / "barrel.png"
    saved = generate_barrel_displacement_map(out_png, width=960, height=540, strength=0.14)
    assert saved == out_png.resolve()
    assert out_png.is_file()

    with Image.open(out_png) as im:
        assert im.mode == "RGB"
        assert im.size == (960, 540)
        arr = np.asarray(im)

    # Blue channel is always 128
    assert np.all(arr[:, :, 2] == 128)
    # Center neighborhood is neutral (~128)
    assert abs(int(arr[270, 480, 0]) - 128) <= 1
    assert abs(int(arr[270, 480, 1]) - 128) <= 1
    # Antisymmetric left/right horizontal shifts & top/bottom vertical shifts
    left_r = int(arr[270, 10, 0])
    right_r = int(arr[270, 949, 0])
    assert left_r < 128 < right_r
    assert abs((left_r + right_r) - 255) <= 1

    top_g = int(arr[10, 480, 1])
    bot_g = int(arr[529, 480, 1])
    # Wait: at x=center, y=top/bot: r2 = (260/480)^2 = 0.293 ~ 0.30; test at corner (10, 10) vs (529, 949)
    tl_g = int(arr[10, 10, 1])
    br_g = int(arr[529, 949, 1])
    assert tl_g < 128 < br_g
    assert abs((tl_g + br_g) - 255) <= 1
    assert abs((top_g + bot_g) - 255) <= 1


def test_cli_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "in.png"
    out_pin = tmp_path / "pin.png"
    out_map = tmp_path / "map.png"
    Image.fromarray(_make_grid_image(96, 54), mode="RGB").save(src)

    rc_pin = main(["pincushion", str(src), str(out_pin), "--k", "0.28", "--width", "80", "--height", "45"])
    assert rc_pin == 0
    payload_pin = json.loads(capsys.readouterr().out)
    assert payload_pin["command"] == "pincushion"
    assert payload_pin["dimensions_px"] == [80, 45]
    assert out_pin.is_file()

    rc_map = main(["barrel-map", str(out_map), "--width", "320", "--height", "180", "--strength", "0.14"])
    assert rc_map == 0
    payload_map = json.loads(capsys.readouterr().out)
    assert payload_map["command"] == "barrel-map"
    assert payload_map["dimensions_px"] == [320, 180]
    assert out_map.is_file()
