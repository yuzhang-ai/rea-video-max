import React from "react";
import { Easing, Img, interpolate, staticFile, useCurrentFrame, useVideoConfig } from "remotion";
import { CLAMP, STUDIO_FONTS, STUDIO_LAYOUT } from "../DesignTokens";

const resolveMediaSrc = (src: string): string => {
  if (/^(https?:|data:|blob:|\/)/i.test(src)) {
    return src;
  }
  return staticFile(src);
};

export interface OpticalBloomCardProps {
  /** Optional card header label displayed near the top band. */
  title?: string;
  /** Optional photo/artwork path (relative to Remotion `public/` or absolute URL). */
  imageSrc?: string;
  /** Optional custom content node rendered inside the card body instead of `imageSrc`. */
  children?: React.ReactNode;
  /** Entrance start time in seconds (default: 0). */
  startSec?: number;
  /** Optional explicit start frame override. */
  startFrame?: number;
  /** Phase-1 expand-contract & defocus duration in seconds (default: 0.24s). */
  enterDurationSec?: number;
  /** Phase-2 damped upward float recovery duration in seconds (default: 0.24s). */
  floatReturnSec?: number;
  /** Total highlight-priority optical bloom tail duration in seconds (default: 0.52s). */
  bloomDurationSec?: number;
  /** Absolute X position in px (if either `left` or `top` is set, uses `position: "absolute"`). */
  left?: number;
  /** Absolute Y position in px. */
  top?: number;
  /** Card width in px (default: 514). */
  width?: number;
  /** Card height in px (default: 556). */
  height?: number;
  /** Downward settle dip distance in px during Phase 1 before rising back to 0 in Phase 2 (default: 7). */
  floatDipPx?: number;
  /** Initial expand scale at entry (clamped >= 1.0, default: 1.045). */
  peakScale?: number;
  /** Multiplier for cool-gray floor lift & highlight bloom layers (default: 1.0). */
  bloomIntensity?: number;
  /** Subtle continuous sinusoidal vertical breathing amplitude after settle in px (default: 1.4). */
  breathAmplitudePx?: number;
  /** Card dark surface color (default: "#151A22"). */
  cardBgColor?: string;
  /** Radial inner backlight CSS gradient tint (default: cool steel-blue radial glow). */
  innerBacklight?: string;
  /** Settled CSS filter string applied to `imageSrc` (default: "brightness(1.45) contrast(1.08)"). */
  settledImageFilter?: string;
  /** Header label font size in px (default: 78, enforced >= minInfoFontPx). */
  labelFontSizePx?: number;
  /** Header label font weight (default: 500). */
  labelFontWeight?: number;
  /** Header label font family (default: STUDIO_FONTS.sans). */
  labelFontFamily?: string;
  /** Header label color (default: "#F5F7FA"). */
  labelColor?: string;
  /** Header label top offset in px (default: 94). */
  labelTopPx?: number;
  /** Top offset in px where the lower photo bay begins beneath the header fade (default: 150). */
  imageTopOffsetPx?: number;
  /** Crisp border radius in px (default: 0 for technical hardware card aesthetic). */
  borderRadiusPx?: number;
  /** Show subtle 9x9px 45-degree inner white top-left & top-right corner triangles (default: true). */
  showCornerTriangles?: boolean;
  /** Additional style overrides merged onto the outer card wrapper. */
  style?: React.CSSProperties;
}

const easeOutCubic = Easing.out(Easing.cubic);

/**
 * 3-Layer Highlight-Priority Optical Bloom Card (H-39).
 *
 * Replaces flat white sticker fades with realistic optical overexposure:
 * 1. Main card exposure lift (`brightness 0.95 -> 1.92 -> 1.00`)
 * 2. Restrained cool-gray screen veil (`#DCE4EC`, capped <= 0.55 so dark cards never wash into dead white)
 * 3. Screen-blended blurred bright duplicate (`blur(18px)`) so metallic/specular highlights bloom & contract
 *
 * Paired with 2-phase kinematics (expand-contract + damped upward float + subtle breath) and R5 scale >= 1.0.
 */
export const OpticalBloomCard: React.FC<OpticalBloomCardProps> = ({
  title,
  imageSrc,
  children,
  startSec = 0,
  startFrame,
  enterDurationSec = 0.24,
  floatReturnSec = 0.24,
  bloomDurationSec = 0.52,
  left,
  top,
  width = 514,
  height = 556,
  floatDipPx = 7,
  peakScale = 1.045,
  bloomIntensity = 1.0,
  breathAmplitudePx = 1.4,
  cardBgColor = "#151A22",
  innerBacklight = "radial-gradient(ellipse 74% 64% at 48% 66%, rgba(110,175,235,0.18) 0%, rgba(110,175,235,0) 76%)",
  settledImageFilter = "brightness(1.45) contrast(1.08)",
  labelFontSizePx = 78,
  labelFontWeight = 500,
  labelFontFamily = STUDIO_FONTS.sans,
  labelColor = "#F5F7FA",
  labelTopPx = 94,
  imageTopOffsetPx = 150,
  borderRadiusPx = 0,
  showCornerTriangles = true,
  style,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const resolvedStartF = startFrame ?? Math.round(startSec * fps);
  if (frame < resolvedStartF) {
    return null;
  }

  const tSec = (frame - resolvedStartF) / fps;
  const safeEnterSec = Math.max(1 / fps, enterDurationSec);
  const safeFloatSec = Math.max(1 / fps, floatReturnSec);
  const safeBloomSec = Math.max(1 / fps, bloomDurationSec);

  // Normalized time coordinates matching proven optical envelope
  const uEnter = tSec / safeEnterSec; // 0..1 across Phase 1
  const uBloom = tSec / safeBloomSec; // 0..1 across full bloom decay

  const op = interpolate(uEnter, [0, 1 / 6, 2 / 6, 3 / 6], [0, 0.28, 0.68, 1.0], CLAMP);
  const blur = interpolate(uEnter, [0, 1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6, 1], [8.5, 7.0, 5.2, 2.4, 1.3, 0.4, 0], CLAMP);

  // Phase 1 expand-contract scale (R5: strictly >= 1.0)
  const safePeakScale = Math.max(1.0, peakScale);
  const scaleDelta = safePeakScale - 1.0;
  const scale = Math.max(
    1.0,
    1.0 + scaleDelta * interpolate(uEnter, [0, 0.5, 4 / 6, 5 / 6, 1], [1.0, 0.89, 0.62, 0.27, 0], CLAMP),
  );

  // Phase 1 dip (0 -> +floatDipPx) -> Phase 2 damped upward float (+floatDipPx -> 0) + subtle breath
  const settleEndSec = safeEnterSec + safeFloatSec;
  const dyBase =
    tSec <= safeEnterSec
      ? interpolate(uEnter, [0, 0.5, 1], [0, floatDipPx * 0.35, floatDipPx], CLAMP)
      : interpolate(tSec, [safeEnterSec, settleEndSec], [floatDipPx, 0], { ...CLAMP, easing: easeOutCubic });
  const breathY = tSec > settleEndSec ? Math.sin((tSec - settleEndSec) * 2.0) * breathAmplitudePx : 0;

  // 3-layer highlight-priority optical bloom with smooth exponential decay tail
  const intensity = Math.max(0, bloomIntensity);
  const contentBright =
    1.0 +
    (interpolate(
      uBloom,
      [0, 2 / 13, 3 / 13, 4 / 13, 5 / 13, 6 / 13, 7 / 13, 8 / 13, 10 / 13, 1],
      [-0.05, 0.38, 0.92, 0.76, 0.56, 0.38, 0.24, 0.14, 0.05, 0],
      CLAMP,
    ) *
      intensity);

  const grayLiftOp =
    interpolate(
      uBloom,
      [0, 1 / 13, 2 / 13, 3 / 13, 4 / 13, 5 / 13, 6 / 13, 7 / 13, 8 / 13, 10 / 13, 1],
      [0, 0.05, 0.18, 0.28, 0.24, 0.19, 0.14, 0.1, 0.06, 0.025, 0],
      CLAMP,
    ) * intensity;

  const bloomOp =
    interpolate(
      uBloom,
      [0, 1 / 13, 2 / 13, 3 / 13, 4 / 13, 5 / 13, 6 / 13, 7 / 13, 8 / 13, 10 / 13, 1],
      [0, 0.1, 0.36, 0.72, 0.62, 0.48, 0.34, 0.22, 0.13, 0.05, 0],
      CLAMP,
    ) * intensity;

  const glowRadius = Math.round(
    interpolate(uBloom, [0, 2 / 13, 3 / 13, 4 / 13, 5 / 13, 6 / 13, 8 / 13, 11 / 13], [0, 18, 30, 24, 16, 10, 5, 0], CLAMP) *
      Math.min(1.5, intensity),
  );
  const glowAlpha =
    interpolate(uBloom, [0, 2 / 13, 3 / 13, 4 / 13, 5 / 13, 6 / 13, 8 / 13, 11 / 13], [0, 0.2, 0.4, 0.3, 0.19, 0.11, 0.05, 0], CLAMP) *
    Math.min(1.3, intensity);

  const settleProg = interpolate(uBloom, [4 / 13, 9 / 13], [0, 1], CLAMP);
  const resolvedSrc = imageSrc ? resolveMediaSrc(imageSrc) : undefined;
  const safeLabelSize = Math.max(STUDIO_LAYOUT.minInfoFontPx, labelFontSizePx);
  const mediaBayHeight = Math.max(80, height - imageTopOffsetPx);

  const renderCardBody = (isBloomCopy: boolean) => (
    <div style={{ position: "relative", width: "100%", height: "100%", backgroundColor: isBloomCopy ? "#000000" : cardBgColor }}>
      {resolvedSrc ? (
        <div style={{ position: "absolute", left: 0, right: 0, bottom: 0, height: mediaBayHeight, overflow: "hidden" }}>
          <Img
            src={resolvedSrc}
            style={{
              width: "100%",
              height: "100%",
              objectFit: "cover",
              filter: isBloomCopy ? "brightness(1.85) contrast(1.38)" : settledImageFilter,
            }}
          />
          {!isBloomCopy && innerBacklight && (
            <div style={{ position: "absolute", inset: 0, background: innerBacklight, pointerEvents: "none" }} />
          )}
          <div
            style={{
              position: "absolute",
              inset: 0,
              background: `linear-gradient(180deg, ${cardBgColor}E8 0%, ${cardBgColor}18 26%, rgba(0,0,0,0) 45%)`,
              pointerEvents: "none",
            }}
          />
        </div>
      ) : (
        <div
          style={{
            position: "absolute",
            inset: 0,
            filter: isBloomCopy ? "brightness(1.85) contrast(1.38)" : undefined,
          }}
        >
          {children}
        </div>
      )}

      {title && (
        <div
          style={{
            position: "absolute",
            left: 0,
            right: 0,
            top: labelTopPx,
            textAlign: "center",
            fontFamily: labelFontFamily,
            fontWeight: labelFontWeight,
            fontSize: safeLabelSize,
            letterSpacing: "0.04em",
            color: labelColor,
            lineHeight: 1.0,
          }}
        >
          {title}
        </div>
      )}
    </div>
  );

  const positionedStyle: React.CSSProperties =
    left !== undefined || top !== undefined
      ? { position: "absolute", left: left ?? 0, top: top ?? 0 }
      : { position: "relative" };

  return (
    <div
      style={{
        ...positionedStyle,
        width,
        height,
        borderRadius: borderRadiusPx,
        backgroundColor: cardBgColor,
        border: "1px solid rgba(215,230,245,0.48)",
        borderTopColor: "rgba(235,244,252,0.64)",
        boxShadow:
          glowRadius > 0
            ? `0 0 ${glowRadius}px rgba(235,245,255,${glowAlpha.toFixed(2)}), 0 0 34px rgba(155,195,240,0.16), 0 18px 48px rgba(0,0,0,0.68)`
            : "0 0 36px rgba(155,195,240,0.16), 0 18px 48px rgba(0,0,0,0.68)",
        overflow: "hidden",
        opacity: op,
        transform: `translate3d(0, ${(dyBase + breathY).toFixed(2)}px, 0) scale(${scale.toFixed(4)})`,
        transformOrigin: "center center",
        filter: blur > 0.1 ? `blur(${blur.toFixed(2)}px)` : undefined,
        ...style,
      }}
    >
      {/* Layer 1: Main card with optical exposure lift */}
      <div style={{ position: "absolute", inset: 0, filter: `brightness(${Math.max(0.5, contentBright).toFixed(3)})` }}>
        {renderCardBody(false)}
      </div>

      {/* Layer 2: Restrained cool-gray exposure floor lift */}
      {grayLiftOp > 0.004 && (
        <div
          style={{
            position: "absolute",
            inset: 0,
            backgroundColor: `rgba(220, 228, 236, ${Math.min(0.55, grayLiftOp).toFixed(3)})`,
            mixBlendMode: "screen",
            pointerEvents: "none",
          }}
        />
      )}

      {/* Layer 3: Screen-blended blurred highlight bloom duplicate */}
      {bloomOp > 0.008 && (
        <div
          style={{
            position: "absolute",
            inset: -24,
            opacity: Math.min(1.0, bloomOp),
            mixBlendMode: "screen",
            filter: "blur(18px)",
            pointerEvents: "none",
          }}
        >
          <div style={{ position: "absolute", inset: 24 }}>{renderCardBody(true)}</div>
        </div>
      )}

      {/* Optional 9x9px 45-degree inner corner triangles */}
      {showCornerTriangles && (
        <svg
          width={width}
          height={24}
          style={{ position: "absolute", left: 0, top: 0, pointerEvents: "none", opacity: 0.72 * settleProg }}
        >
          <polygon points="4,4 13,4 4,13" fill="#CED6DF" />
          <polygon points={`${width - 4},4 ${width - 13},4 ${width - 4},13`} fill="#CED6DF" />
        </svg>
      )}
    </div>
  );
};
