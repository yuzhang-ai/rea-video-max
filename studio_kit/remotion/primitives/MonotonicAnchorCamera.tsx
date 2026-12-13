import React from "react";
import { AbsoluteFill, useCurrentFrame, useVideoConfig } from "remotion";
import { STUDIO_COLORS } from "../DesignTokens";

export interface MonotonicAnchorCameraProps {
  /** Primary foreground scene rendered inside the single-anchor monotonic camera container. */
  children: React.ReactNode;
  /** Optional parallax background layer scaled from the exact same fixed optical anchor. */
  background?: React.ReactNode;
  /** Optional unscaled foreground overlay (e.g. silhouette or framing element) rendered on top. */
  foreground?: React.ReactNode;
  /** Start time of the camera decay in seconds (default: 0). */
  startSec?: number;
  /** Total duration of the camera decay in seconds (defaults to composition/sequence duration). */
  durationSec?: number;
  /** Optional explicit start frame override (takes precedence over `startSec`). */
  startFrame?: number;
  /** Optional explicit duration override in frames (takes precedence over `durationSec`). */
  durationFrames?: number;
  /** Initial zoom scale at t = 0 (default: 2.10). Enforced >= 1.0 when `enforceScaleFloor` is true. */
  startScale?: number;
  /** Final settled zoom scale at t = duration (default: 1.00). Enforced >= 1.0 when `enforceScaleFloor` is true. */
  endScale?: number;
  /** Analytic decay half-time constant in seconds (default: 0.86s, proven C-infinity curve). */
  tauSec?: number;
  /** Analytic decay exponent controlling peak velocity sharpness (default: 2.35). */
  power?: number;
  /** Single fixed optical anchor [xPct, yPct] for CSS transformOrigin (default: [52, 49]). */
  anchorPct?: readonly [number, number];
  /** Parallax coupling ratio for `background` relative to foreground zoom delta (default: 0.62). */
  bgParallaxFactor?: number;
  /** Negative inset bleed in pixels for `background` to prevent blur/edge exposure (default: 60). */
  bgBleedPx?: number;
  /** Canvas base fill color (default: STUDIO_COLORS.pitchBlack). */
  backgroundColor?: string;
  /** Static perimeter vignette opacity (0..1, default: 0.44; set 0 to disable). */
  vignetteOpacity?: number;
  /** Enforce R5 scale floor (`scale >= 1.0`) to prevent frame-border leakage (default: true). */
  enforceScaleFloor?: boolean;
}

/**
 * Pure analytic single-anchor monotonic scale curve (H-37 / R2):
 *   raw(t) = 1 / (1 + (t / tauSec)^power)
 * Normalized strictly across [0, durationSec] so velocity never changes sign (zero direction reversal).
 */
export function computeMonotonicAnchorScale(
  elapsedSec: number,
  durationSec: number,
  startScale: number,
  endScale: number,
  tauSec = 0.86,
  power = 2.35,
  enforceScaleFloor = true,
): number {
  const safeStart = enforceScaleFloor ? Math.max(1.0, startScale) : startScale;
  const safeEnd = enforceScaleFloor ? Math.max(1.0, endScale) : endScale;
  if (durationSec <= 0) {
    return safeEnd;
  }

  const safeTau = Math.max(1e-4, tauSec);
  const safePower = Math.max(0.25, power);
  const t = Math.max(0, Math.min(durationSec, elapsedSec));
  const raw = (sec: number) => 1 / (1 + Math.pow(Math.max(0, sec) / safeTau, safePower));

  const rawEnd = raw(durationSec);
  const denom = Math.max(1e-6, 1 - rawEnd);
  const norm = Math.max(0, Math.min(1, (raw(t) - rawEnd) / denom));

  const scale = safeEnd + (safeStart - safeEnd) * norm;
  return enforceScaleFloor ? Math.max(1.0, scale) : scale;
}

/**
 * Single-anchor strictly monotonic optical zoom camera (H-37).
 *
 * Enforces:
 * - R2: One fixed `anchorPct` (`transformOrigin`) with C-infinity analytic decay — never pairs
 *   conflicting independent `translate` curves against zoom scale.
 * - R5: Scale floor (`>= 1.0`) on both camera plane and optional parallax background plane.
 * - R6: Static vignette only (zero animated noise).
 */
export const MonotonicAnchorCamera: React.FC<MonotonicAnchorCameraProps> = ({
  children,
  background,
  foreground,
  startSec = 0,
  durationSec,
  startFrame,
  durationFrames,
  startScale = 2.1,
  endScale = 1.0,
  tauSec = 0.86,
  power = 2.35,
  anchorPct = [52, 49],
  bgParallaxFactor = 0.62,
  bgBleedPx = 60,
  backgroundColor = STUDIO_COLORS.pitchBlack,
  vignetteOpacity = 0.44,
  enforceScaleFloor = true,
}) => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();

  const resolvedStartF = startFrame ?? Math.round(startSec * fps);
  const resolvedDurF =
    durationFrames ??
    (durationSec !== undefined ? Math.max(1, Math.round(durationSec * fps)) : Math.max(1, durationInFrames - resolvedStartF));

  const elapsedSec = Math.max(0, (frame - resolvedStartF) / fps);
  const totalSec = Math.max(1 / fps, (resolvedDurF - 1) / fps);

  const camScale = computeMonotonicAnchorScale(
    elapsedSec,
    totalSec,
    startScale,
    endScale,
    tauSec,
    power,
    enforceScaleFloor,
  );

  const rawBgScale = 1.0 + (camScale - 1.0) * bgParallaxFactor;
  const bgScale = enforceScaleFloor ? Math.max(1.0, rawBgScale) : rawBgScale;
  const originStr = `${anchorPct[0]}% ${anchorPct[1]}%`;
  const clampedVig = Math.max(0, Math.min(1, vignetteOpacity));

  return (
    <AbsoluteFill style={{ backgroundColor, overflow: "hidden" }}>
      {background && (
        <div
          style={{
            position: "absolute",
            inset: -Math.max(0, bgBleedPx),
            transform: `scale(${bgScale.toFixed(5)})`,
            transformOrigin: originStr,
          }}
        >
          {background}
        </div>
      )}

      {clampedVig > 0 && (
        <AbsoluteFill
          style={{
            pointerEvents: "none",
            background: `radial-gradient(ellipse 76% 76% at ${anchorPct[0]}% ${anchorPct[1]}%, rgba(0,0,0,0.04) 30%, rgba(0,0,0,${clampedVig.toFixed(3)}) 100%)`,
          }}
        />
      )}

      <div
        style={{
          position: "absolute",
          inset: 0,
          transform: `scale(${camScale.toFixed(5)})`,
          transformOrigin: originStr,
        }}
      >
        {children}
      </div>

      {foreground}
    </AbsoluteFill>
  );
};
