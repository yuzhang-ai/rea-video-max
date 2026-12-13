import React from "react";
import { AbsoluteFill, Easing, Img, interpolate, staticFile, useCurrentFrame, useVideoConfig } from "remotion";
import { CLAMP, STUDIO_COLORS, STUDIO_FONTS, STUDIO_LAYOUT } from "../DesignTokens";

const resolveMediaSrc = (src: string): string => {
  if (/^(https?:|data:|blob:|\/)/i.test(src)) {
    return src;
  }
  return staticFile(src);
};

export interface PincushionScanlineShellProps {
  /** Pre-warped image path (relative to Remotion `public/` or absolute URL). */
  imageSrc?: string;
  /** Optional custom content node rendered inside the 3-tier tilt-shift stack instead of `imageSrc`. */
  children?: React.ReactNode;
  /** Start time in seconds for rack-focus pull and stamp delay (default: 0). */
  startSec?: number;
  /** Optional explicit start frame override. */
  startFrame?: number;
  /** Enable initial optical rack-focus + scale settle + spotlight opening (default: false). */
  focusPull?: boolean;
  /** Duration of the rack-focus pull in seconds (default: 0.12s). */
  focusPullDurationSec?: number;
  /** Optional explicit rack-focus duration override in frames. */
  focusPullFrames?: number;
  /** Initial blur radius in px at start of rack-focus pull (default: 15). */
  focusPullStartBlurPx?: number;
  /** Initial optical scale at start of rack-focus pull (clamped >= 1.0, default: 1.035). */
  focusPullStartScale?: number;
  /** Initial spotlight opening multiplier at start of rack-focus pull (default: 0.88). */
  spotlightStartRatio?: number;
  /** Base horizontal spotlight ellipse radius percentage (default: 52). */
  spotlightRxPct?: number;
  /** Base vertical spotlight ellipse radius percentage (default: 50). */
  spotlightRyPct?: number;
  /** Calibrated page brightness multiplier (default: 0.92). */
  brightness?: number;
  /** Outer tier tilt-shift blur radius in px (default: 10.5). */
  outerBlurPx?: number;
  /** Mid transition band blur radius in px (default: 4.0). */
  midBlurPx?: number;
  /** Spotlight outer edge darkness opacity (0..1, default: 0.66). */
  edgeDarkness?: number;
  /** Straight horizontal CRT scanline pitch in px (default: 8.33). */
  scanlinePitchPx?: number;
  /** Straight CRT scanline dark band opacity (0..1, default: 0.39). */
  scanlineDarkness?: number;
  /** Optional hard-cut editorial stamp text layered underneath scanlines & spotlight. */
  stampText?: string;
  /** Delay before `stampText` / `overlaySlot` appears, in seconds (default: 0). */
  stampDelaySec?: number;
  /** Optional explicit stamp delay override in frames. */
  stampDelayFrames?: number;
  /** Background color for optional `stampText` badge (default: STUDIO_COLORS.crimson). */
  stampBgColor?: string;
  /** Text color for optional `stampText` badge (default: "#FFFFFF"). */
  stampTextColor?: string;
  /** Vertical offset from center in px for optional `stampText` (default: -196). */
  stampOffsetYPx?: number;
  /** Font size in px for optional `stampText` (default: 112, clamped >= minInfoFontPx). */
  stampFontSizePx?: number;
  /** Font family for optional `stampText` (default: STUDIO_FONTS.serif). */
  stampFontFamily?: string;
  /** Optional custom overlay node rendered under scanlines & vignette after `stampDelaySec`. */
  overlaySlot?: React.ReactNode;
  /** Shell base background fill color (default: "#181818"). */
  backgroundColor?: string;
}

/**
 * Optical CRT / Pincushion Flash Shell (H-38).
 *
 * Pair with offline float32 pincushion pre-warped PNGs from `studio_kit/assets/prewarp_lens.py`
 * for zero per-frame SVG warp overhead underneath straight horizontal CRT scanlines.
 *
 * Enforces:
 * - R5 (BC-66): Container scale is strictly clamped `>= 1.0`. Spotlight opening animates
 *   radial-gradient ellipse radii directly instead of shrinking box scale.
 * - R6 (BC-58): Pure static scanline gradient — zero per-frame animated grain.
 */
export const PincushionScanlineShell: React.FC<PincushionScanlineShellProps> = ({
  imageSrc,
  children,
  startSec = 0,
  startFrame,
  focusPull = false,
  focusPullDurationSec = 0.12,
  focusPullFrames,
  focusPullStartBlurPx = 15,
  focusPullStartScale = 1.035,
  spotlightStartRatio = 0.88,
  spotlightRxPct = 52,
  spotlightRyPct = 50,
  brightness = 0.92,
  outerBlurPx = 10.5,
  midBlurPx = 4.0,
  edgeDarkness = 0.66,
  scanlinePitchPx = 8.33,
  scanlineDarkness = 0.39,
  stampText,
  stampDelaySec = 0,
  stampDelayFrames,
  stampBgColor = STUDIO_COLORS.crimson,
  stampTextColor = "#FFFFFF",
  stampOffsetYPx = -196,
  stampFontSizePx = 112,
  stampFontFamily = STUDIO_FONTS.serif,
  overlaySlot,
  backgroundColor = "#181818",
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const resolvedStartF = startFrame ?? Math.round(startSec * fps);
  const localFrame = Math.max(0, frame - resolvedStartF);
  const resolvedPullF = focusPullFrames ?? Math.max(1, Math.round(focusPullDurationSec * fps));
  const resolvedStampDelayF = stampDelayFrames ?? Math.max(0, Math.round(stampDelaySec * fps));

  const pullProgress = focusPull
    ? interpolate(localFrame, [0, resolvedPullF], [0, 1], { ...CLAMP, easing: Easing.out(Easing.quad) })
    : 1;

  const pullBlur = focusPull ? (1 - pullProgress) * Math.max(0, focusPullStartBlurPx) : 0;
  // R5 scale floor: pullScale starts >= 1.0 and settles cleanly to 1.0
  const safeStartScale = Math.max(1.0, focusPullStartScale);
  const pullScale = focusPull ? Math.max(1.0, 1.0 + (safeStartScale - 1.0) * (1 - pullProgress)) : 1.0;

  // BC-66: animate spotlight ellipse radii directly (never shrink container scale < 1.0)
  const spotRatio = focusPull
    ? interpolate(localFrame, [0, Math.max(1, resolvedPullF * 0.7)], [spotlightStartRatio, 1.0], {
        ...CLAMP,
        easing: Easing.out(Easing.cubic),
      })
    : 1.0;

  const spotRx = (spotlightRxPct * spotRatio).toFixed(1);
  const spotRy = (spotlightRyPct * spotRatio).toFixed(1);
  const clampedEdge = Math.max(0, Math.min(0.95, edgeDarkness));
  const clampedScan = Math.max(0, Math.min(0.9, scanlineDarkness));
  const pitch = Math.max(2, scanlinePitchPx);

  const showOverlay = localFrame >= resolvedStampDelayF;
  const resolvedSrc = imageSrc ? resolveMediaSrc(imageSrc) : undefined;

  const renderSurface = () => {
    if (resolvedSrc) {
      return <Img src={resolvedSrc} style={{ width: "100%", height: "100%", objectFit: "cover" }} />;
    }
    return <>{children}</>;
  };

  return (
    <AbsoluteFill style={{ backgroundColor, overflow: "hidden" }}>
      {/* L0: 3-tier horizontal-band tilt-shift blur stack (scale strictly >= 1.0) */}
      <AbsoluteFill
        style={{
          filter: `brightness(${brightness.toFixed(3)})`,
          transform: `scale(${pullScale.toFixed(4)})`,
          transformOrigin: "50% 48%",
        }}
      >
        {/* Tier 1: Outer corner/top/bottom optical blur (1.03x overscan prevents blur edge bleed) */}
        <AbsoluteFill style={{ filter: `blur(${(outerBlurPx + pullBlur).toFixed(2)}px)`, transform: "scale(1.03)" }}>
          {renderSurface()}
        </AbsoluteFill>

        {/* Tier 2: Mid-blur horizontal transition band */}
        <AbsoluteFill
          style={{
            filter: `blur(${(midBlurPx + pullBlur).toFixed(2)}px)`,
            transform: "scale(1.015)",
            WebkitMaskImage:
              "radial-gradient(ellipse 88% 48% at 50% 48%, rgba(0,0,0,1) 0%, rgba(0,0,0,1) 46%, rgba(0,0,0,0) 92%)",
            maskImage:
              "radial-gradient(ellipse 88% 48% at 50% 48%, rgba(0,0,0,1) 0%, rgba(0,0,0,1) 46%, rgba(0,0,0,0) 92%)",
          }}
        >
          {renderSurface()}
        </AbsoluteFill>

        {/* Tier 3: Sharp center horizontal focus band */}
        <AbsoluteFill
          style={{
            filter: pullBlur > 0.1 ? `blur(${pullBlur.toFixed(2)}px)` : undefined,
            WebkitMaskImage:
              "radial-gradient(ellipse 74% 32% at 50% 48%, rgba(0,0,0,1) 0%, rgba(0,0,0,1) 44%, rgba(0,0,0,0) 88%)",
            maskImage:
              "radial-gradient(ellipse 74% 32% at 50% 48%, rgba(0,0,0,1) 0%, rgba(0,0,0,1) 44%, rgba(0,0,0,0) 88%)",
          }}
        >
          {renderSurface()}
        </AbsoluteFill>
      </AbsoluteFill>

      {/* L1: Optional stamp/callout under scanlines & vignette */}
      {showOverlay && (stampText || overlaySlot) && (
        <AbsoluteFill style={{ alignItems: "center", justifyContent: "center", pointerEvents: "none" }}>
          {stampText && (
            <div
              style={{
                marginTop: stampOffsetYPx,
                backgroundColor: stampBgColor,
                color: stampTextColor,
                fontFamily: stampFontFamily,
                fontWeight: 700,
                fontSize: Math.max(STUDIO_LAYOUT.minInfoFontPx, stampFontSizePx),
                letterSpacing: "0.03em",
                padding: "14px 50px 18px 50px",
                boxShadow: "0 10px 28px rgba(0,0,0,0.44)",
                lineHeight: 1.0,
              }}
            >
              {stampText}
            </div>
          )}
          {overlaySlot}
        </AbsoluteFill>
      )}

      {/* L2: Unified full-frame elliptical spotlight (animated radii, zero box shrinkage) */}
      <AbsoluteFill
        style={{
          pointerEvents: "none",
          background: `radial-gradient(ellipse ${spotRx}% ${spotRy}% at 50% 49%, rgba(255,255,255,0.16) 0%, rgba(255,255,255,0.02) 30%, rgba(0,0,0,0.22) 58%, rgba(0,0,0,${Math.max(0, clampedEdge - 0.08).toFixed(2)}) 84%, rgba(0,0,0,${clampedEdge.toFixed(2)}) 100%)`,
        }}
      />

      {/* L3: Straight CRT horizontal scanlines layered ON TOP of optical warp & spotlight */}
      <AbsoluteFill
        style={{
          pointerEvents: "none",
          backgroundImage: `repeating-linear-gradient(to bottom, rgba(0,0,0,${clampedScan.toFixed(2)}) 0px, rgba(0,0,0,${clampedScan.toFixed(2)}) ${(pitch * 0.3).toFixed(2)}px, rgba(0,0,0,0.13) ${(pitch * 0.49).toFixed(2)}px, rgba(255,255,255,0.07) ${(pitch * 0.65).toFixed(2)}px, rgba(255,255,255,0.07) ${(pitch * 0.83).toFixed(2)}px, rgba(0,0,0,0.28) ${pitch.toFixed(2)}px)`,
        }}
      />
    </AbsoluteFill>
  );
};
