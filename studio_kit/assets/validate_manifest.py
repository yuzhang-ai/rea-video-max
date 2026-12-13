"""Visual asset library manifest validator & CC-BY attribution exporter.

Verifies every entry in a visual asset `manifest.json`:
1. File exists on disk at `library_root / relative_path`.
2. Actual image dimensions (via Pillow for raster assets) match recorded `dimensions_px`.
3. `native_source_px` is explicitly recorded so archived upscaling never hides true native resolution.
4. Flags silent archive inflation (`actual_max_edge > native_max_edge * 1.05`).
5. Evaluates B11 upscale limit (`max_display_px / true_native_px <= 1.50`), honoring explicit
   `b11_exempt_bokeh: true` for heavily out-of-focus ambient plates.
6. Exports required attribution lines (e.g. `CC BY 2.0` / `CC BY 4.0`) to `attributions.txt`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image

RASTER_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _needs_attribution(item: dict[str, Any]) -> bool:
    if item.get("requires_attribution"):
        return True
    lic = str(item.get("license") or "").upper()
    return ("CC BY" in lic or "CC-BY" in lic) and "CC0" not in lic


def _format_attribution(item: dict[str, Any]) -> str:
    custom = str(item.get("attribution_text") or "").strip()
    if custom:
        return custom
    name = str(item.get("name") or item.get("id") or "Untitled asset").strip()
    lic = str(item.get("license") or "Unknown license").strip()
    origin = str(item.get("generator_or_origin") or "").strip()
    return f"{name} — {lic}" + (f" ({origin})" if origin else "")


def validate_manifest(
    manifest_path: str | Path,
    *,
    max_upscale_ratio: float = 1.5,
) -> dict[str, Any]:
    """Validate an asset library `manifest.json` and return a structured audit report."""
    mp = Path(manifest_path).expanduser().resolve()
    if not mp.is_file():
        raise FileNotFoundError(f"Manifest not found: {mp}")

    lib_root = mp.parent
    data = json.loads(mp.read_text(encoding="utf-8"))
    assets = list(data.get("assets") or [])

    errors: list[str] = []
    warnings: list[str] = []
    attributions: list[dict[str, str]] = []
    per_asset: list[dict[str, Any]] = []

    for item in assets:
        aid = str(item.get("id") or "<missing-id>")
        rel = str(item.get("relative_path") or "")
        fp = lib_root / rel
        exists = fp.is_file()
        if not exists:
            errors.append(f"{aid}: missing file `{rel}`")

        recorded_dims = item.get("dimensions_px")
        native_dims = item.get("native_cutout_px") or item.get("native_source_px")
        actual_dims: list[int] | None = None
        is_raster = fp.suffix.lower() in RASTER_EXTS

        if exists and is_raster:
            with Image.open(fp) as im:
                actual_dims = [int(im.width), int(im.height)]
            if recorded_dims and list(recorded_dims) != actual_dims:
                errors.append(
                    f"{aid}: recorded dimensions_px {recorded_dims} != actual disk pixels {actual_dims}"
                )

        if is_raster and not item.get("native_source_px"):
            errors.append(f"{aid}: missing required `native_source_px` field (cannot audit B11 honestly)")

        inflation_ratio: float | None = None
        if actual_dims and native_dims and min(native_dims) > 0:
            inflation_ratio = round(max(actual_dims) / max(native_dims), 3)
            if inflation_ratio > 1.05:
                warnings.append(
                    f"{aid}: archive pixels {actual_dims} inflated {inflation_ratio}x over native {native_dims}"
                )

        b11_ratio: float | None = None
        b11_exempt = bool(item.get("b11_exempt_bokeh"))
        max_disp = item.get("max_display_px")
        if is_raster and native_dims and max_disp and min(native_dims) > 0:
            ratios = [float(max_disp[0]) / float(native_dims[0]), float(max_disp[1]) / float(native_dims[1])]
            b11_ratio = round(max(ratios), 3)
            if not b11_exempt and b11_ratio > max_upscale_ratio:
                errors.append(
                    f"{aid}: B11 upscale violation {b11_ratio}x > {max_upscale_ratio}x "
                    f"(display {max_disp} vs native {native_dims})"
                )

        if _needs_attribution(item):
            attributions.append(
                {
                    "id": aid,
                    "license": str(item.get("license") or ""),
                    "credit": _format_attribution(item),
                }
            )

        per_asset.append(
            {
                "id": aid,
                "exists": exists,
                "actual_px": actual_dims,
                "native_px": native_dims,
                "archive_inflation_ratio": inflation_ratio,
                "b11_display_ratio": b11_ratio,
                "b11_exempt_bokeh": b11_exempt,
                "requires_attribution": _needs_attribution(item),
            }
        )

    return {
        "manifest_path": str(mp),
        "total_assets": len(assets),
        "valid": len(errors) == 0,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
        "attributions": attributions,
        "assets": per_asset,
    }


def write_attributions_file(attributions: list[dict[str, str]], out_path: str | Path) -> Path:
    """Write license-mandated attributions list to a plain-text file."""
    op = Path(out_path).expanduser().resolve()
    lines = ["# Asset Attributions (Required by License)", ""]
    if attributions:
        lines.extend(f"- {row['credit']}" for row in attributions)
    else:
        lines.append("- None (all selected assets are CC0 / Public Domain / original)")
    op.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return op


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate visual asset manifest.json & export CC-BY attributions.")
    parser.add_argument("manifest", help="Path to visual asset library manifest.json.")
    parser.add_argument("--max-upscale", type=float, default=1.5, help="B11 max upscale ratio (default: 1.5).")
    parser.add_argument("--out-attributions", default=None, help="Optional path to write attributions.txt.")
    args = parser.parse_args(argv)

    report = validate_manifest(args.manifest, max_upscale_ratio=float(args.max_upscale))
    if args.out_attributions:
        write_attributions_file(report["attributions"], args.out_attributions)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
