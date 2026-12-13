import React from "react";
import { Easing, Img, interpolate, staticFile, useCurrentFrame, useVideoConfig } from "remotion";
import { CLAMP, STUDIO_COLORS, STUDIO_FONTS, STUDIO_LAYOUT } from "./DesignTokens";

export interface WebCameraKey {
  /** Keyframe time in frames (native composition fps). */
  frame: number;
  focusX: number; // % of natural image width (0..100)
  focusY: number; // % of natural image height (0..100)
  zoom: number; // 1.0 = full width fit, >1.0 zooms toward focus point
}

export interface WebHighlight {
  x: number;
  y: number;
  w: number;
  h: number;
  startFrame: number;
  /** Optional sweep duration in frames; defaults to ~0.35s scaled by composition fps. */
  duration?: number;
  fill?: string;
  blendMode?: React.CSSProperties["mixBlendMode"];
  underlineColor?: string;
  borderLeftColor?: string;
}

export interface WebStickerLine {
  text: string;
  fontSize?: number;
  weight?: number;
  color?: string;
  serif?: boolean;
  highlightBg?: string;
}

export interface WebSticker {
  x: number;
  y: number;
  w: number;
  startFrame: number;
  lines: WebStickerLine[];
  tag?: string;
  tagBg?: string;
  tagColor?: string;
  bg?: string;
  borderColor?: string;
  leftBarColor?: string;
}

export interface WebSpotlightBand {
  yStart: number;
  yEnd: number;
  startFrame: number;
  dimOpacity?: number;
}

/**
 * Real webpage 2x/4x capture + line-focused push-in + multiply highlight + faithful translation sticker.
 *
 * Rules enforced:
 * - Default highlight uses `mixBlendMode: "multiply"` with `#FCF902` (true highlighter ink, BC-57).
 * - Sticker text floor enforces B7 (`>= 20px` secondary / `>= 26px` recommended info).
 * - Optional borderless mode (`borderRadius = 0`, omit `browserLabel`) avoids fake rounded UI shells (BC-53).
 * - Dynamic timing reads `useVideoConfig().fps` instead of assuming 60 fps.
 */
export const NativeWebSticker: React.FC<{
  src: string;
  naturalWidth: number;
  naturalHeight: number;
  width: number;
  height: number;
  cameraKeys: WebCameraKey[];
  highlights?: WebHighlight[];
  stickers?: WebSticker[];
  spotlight?: WebSpotlightBand;
  theme?: "light" | "dark";
  browserLabel?: string;
  borderRadius?: number;
  borderColor?: string;
  outerScale?: number;
  stageBg?: string;
  stageStyle?: React.CSSProperties;
}> = ({
  src,
  naturalWidth,
  naturalHeight,
  width,
  height,
  cameraKeys,
  highlights = [],
  stickers = [],
  spotlight,
  theme = "light",
  browserLabel,
  borderRadius = 0,
  borderColor,
  outerScale,
  stageBg,
  stageStyle,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const headerH = browserLabel ? 40 : 0;
  const viewH = height - headerH;

  let focusX = 50;
  let focusY = 50;
  let zoom = 1;

  if (cameraKeys.length > 0) {
    if (frame <= cameraKeys[0].frame) {
      ({ focusX, focusY, zoom } = cameraKeys[0]);
    } else if (frame >= cameraKeys[cameraKeys.length - 1].frame) {
      ({ focusX, focusY, zoom } = cameraKeys[cameraKeys.length - 1]);
    } else {
      for (let i = 0; i < cameraKeys.length - 1; i++) {
        const a = cameraKeys[i];
        const b = cameraKeys[i + 1];
        if (frame >= a.frame && frame <= b.frame) {
          const t = Easing.inOut(Easing.cubic)((frame - a.frame) / Math.max(1, b.frame - a.frame));
          focusX = a.focusX + (b.focusX - a.focusX) * t;
          focusY = a.focusY + (b.focusY - a.focusY) * t;
          zoom = a.zoom + (b.zoom - a.zoom) * t;
          break;
        }
      }
    }
  }

  const imgBaseW = width;
  const imgBaseH = (width * naturalHeight) / naturalWidth;
  const scaledW = imgBaseW * zoom;
  const scaledH = imgBaseH * zoom;

  const rawTx = width / 2 - (imgBaseW * focusX * zoom) / 100;
  const rawTy = viewH / 2 - (imgBaseH * focusY * zoom) / 100;

  const tx = scaledW >= width ? Math.max(width - scaledW, Math.min(0, rawTx)) : (width - scaledW) / 2;
  const ty = scaledH >= viewH ? Math.max(viewH - scaledH, Math.min(0, rawTy)) : (viewH - scaledH) / 2;

  const isDark = theme === "dark";
  const resolvedStageBg = stageBg ?? (isDark ? STUDIO_COLORS.obsidian : "#FFFFFF");
  const frameBorder = borderColor ?? (isDark ? "rgba(255,255,255,0.18)" : STUDIO_COLORS.borderStrong);

  const spotDur = Math.max(4, Math.round(0.28 * fps));
  const spotAlpha = spotlight
    ? interpolate(frame, [spotlight.startFrame, spotlight.startFrame + spotDur], [0, spotlight.dimOpacity ?? 0.56], {
        ...CLAMP,
        easing: Easing.out(Easing.cubic),
      })
    : 0;

  const defaultHighlightDur = Math.max(6, Math.round(0.35 * fps));
  const stickerEnterDur = Math.max(4, Math.round(0.2 * fps));

  return (
    <div
      style={{
        width,
        height,
        borderRadius,
        overflow: "hidden",
        border: borderRadius > 0 || borderColor ? `2px solid ${frameBorder}` : undefined,
        background: resolvedStageBg,
        boxShadow: isDark
          ? "0 24px 60px rgba(0, 0, 0, 0.52)"
          : "0 18px 46px rgba(28, 22, 14, 0.14)",
        display: "flex",
        flexDirection: "column",
        position: "relative",
        ...(outerScale !== undefined
          ? { transform: `scale(${outerScale.toFixed(4)})`, transformOrigin: "center center" }
          : undefined),
        ...stageStyle,
      }}
    >
      {browserLabel && (
        <div
          style={{
            height: headerH,
            flexShrink: 0,
            background: isDark ? "#181B24" : "#EFECE4",
            borderBottom: isDark ? "1px solid rgba(255,255,255,0.10)" : `1px solid ${STUDIO_COLORS.border}`,
            padding: "0 16px",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 7 }}>
            <span style={{ width: 10, height: 10, borderRadius: 99, background: "#E05A52" }} />
            <span style={{ width: 10, height: 10, borderRadius: 99, background: "#E4AE38" }} />
            <span style={{ width: 10, height: 10, borderRadius: 99, background: "#43B25C" }} />
          </div>
          <div
            style={{
              fontFamily: STUDIO_FONTS.mono,
              fontSize: STUDIO_LAYOUT.minSecondaryFontPx,
              fontWeight: 700,
              color: isDark ? "rgba(248,246,241,0.78)" : STUDIO_COLORS.inkSoft,
              letterSpacing: 0.4,
              whiteSpace: "nowrap",
            }}
          >
            {browserLabel}
          </div>
          <div style={{ width: 44 }} />
        </div>
      )}

      <div style={{ position: "relative", width, height: viewH, overflow: "hidden", background: resolvedStageBg }}>
        <div
          style={{
            position: "absolute",
            left: 0,
            top: 0,
            width: imgBaseW,
            height: imgBaseH,
            transformOrigin: "0 0",
            transform: `translate3d(${tx.toFixed(2)}px, ${ty.toFixed(2)}px, 0) scale(${zoom.toFixed(4)})`,
          }}
        >
          <Img src={staticFile(src)} style={{ width: "100%", height: "100%", display: "block" }} />

          {spotlight && spotAlpha > 0.005 && (
            <>
              <div
                style={{
                  position: "absolute",
                  left: 0,
                  top: 0,
                  width: "100%",
                  height: `${spotlight.yStart}%`,
                  background: `rgba(8, 10, 16, ${spotAlpha.toFixed(3)})`,
                  pointerEvents: "none",
                }}
              />
              <div
                style={{
                  position: "absolute",
                  left: 0,
                  top: `${spotlight.yEnd}%`,
                  width: "100%",
                  height: `${Math.max(0, 100 - spotlight.yEnd)}%`,
                  background: `rgba(8, 10, 16, ${spotAlpha.toFixed(3)})`,
                  pointerEvents: "none",
                }}
              />
            </>
          )}

          {highlights.map((hl, idx) => {
            const dur = hl.duration ?? defaultHighlightDur;
            const p = interpolate(frame, [hl.startFrame, hl.startFrame + dur], [0, 100], {
              ...CLAMP,
              easing: Easing.out(Easing.cubic),
            });
            if (p <= 0.1) return null;
            const resolvedBlend = hl.blendMode ?? (isDark ? "screen" : "multiply");
            const resolvedFill = hl.fill ?? (isDark ? "rgba(252, 249, 2, 0.34)" : STUDIO_COLORS.highlightMultiply);
            return (
              <div
                key={`hl-${idx}`}
                style={{
                  position: "absolute",
                  left: `${hl.x}%`,
                  top: `${hl.y}%`,
                  width: `${hl.w}%`,
                  height: `${hl.h}%`,
                  background: resolvedFill,
                  mixBlendMode: resolvedBlend,
                  borderBottom: hl.underlineColor ? `3px solid ${hl.underlineColor}` : undefined,
                  borderLeft: hl.borderLeftColor ? `3px solid ${hl.borderLeftColor}` : undefined,
                  borderRadius: 2,
                  clipPath: `inset(0 ${(100 - p).toFixed(1)}% 0 0)`,
                  pointerEvents: "none",
                }}
              />
            );
          })}

          {stickers.map((st, idx) => {
            if (frame < st.startFrame - 1) return null;
            const t = interpolate(frame, [st.startFrame, st.startFrame + stickerEnterDur], [0, 1], {
              ...CLAMP,
              easing: Easing.out(Easing.cubic),
            });
            const ySlide = interpolate(t, [0, 1], [8, 0]);
            const scaleIn = interpolate(t, [0, 1], [0.96, 1]);
            return (
              <div
                key={`st-${idx}`}
                style={{
                  position: "absolute",
                  left: `${st.x}%`,
                  top: `${st.y}%`,
                  width: `${st.w}%`,
                  opacity: t,
                  transform: `translateY(${ySlide.toFixed(1)}px) scale(${scaleIn.toFixed(4)})`,
                  transformOrigin: "left top",
                  background: st.bg ?? STUDIO_COLORS.paperCard,
                  border: `1.5px solid ${st.borderColor ?? STUDIO_COLORS.crimson}`,
                  borderLeft: `5px solid ${st.leftBarColor ?? st.borderColor ?? STUDIO_COLORS.crimson}`,
                  borderRadius: 4,
                  padding: "8px 16px",
                  boxShadow: "0 10px 24px rgba(0, 0, 0, 0.28)",
                  display: "flex",
                  flexDirection: "column",
                  gap: 4,
                  boxSizing: "border-box",
                }}
              >
                {st.tag && (
                  <div
                    style={{
                      alignSelf: "flex-start",
                      padding: "2px 8px",
                      borderRadius: 3,
                      background: st.tagBg ?? STUDIO_COLORS.crimson,
                      color: st.tagColor ?? "#FFFFFF",
                      fontFamily: STUDIO_FONTS.sans,
                      fontWeight: 800,
                      fontSize: STUDIO_LAYOUT.minSecondaryFontPx,
                      lineHeight: 1.25,
                    }}
                  >
                    {st.tag}
                  </div>
                )}
                {st.lines.map((ln, lIdx) => (
                  <div
                    key={lIdx}
                    style={{
                      fontFamily: ln.serif ? STUDIO_FONTS.serif : STUDIO_FONTS.sans,
                      fontWeight: ln.weight ?? 900,
                      fontSize: Math.max(STUDIO_LAYOUT.minSecondaryFontPx, ln.fontSize ?? 24),
                      lineHeight: 1.28,
                      color: ln.color ?? STUDIO_COLORS.ink,
                      background: ln.highlightBg,
                      padding: ln.highlightBg ? "2px 12px" : undefined,
                      borderRadius: ln.highlightBg ? 3 : undefined,
                      alignSelf: ln.highlightBg ? "flex-start" : undefined,
                    }}
                  >
                    {ln.text}
                  </div>
                ))}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
