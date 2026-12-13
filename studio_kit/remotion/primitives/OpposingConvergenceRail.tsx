import React, { useId } from "react";
import { AbsoluteFill, Easing, Img, interpolate, staticFile, useCurrentFrame, useVideoConfig } from "remotion";
import { CLAMP, STUDIO_COLORS, STUDIO_FONTS, STUDIO_LAYOUT } from "../DesignTokens";

const resolveMediaSrc = (src: string): string => {
  if (/^(https?:|data:|blob:|\/)/i.test(src)) {
    return src;
  }
  return staticFile(src);
};

export interface TitleOverPropStation {
  layout: "title_over_prop";
  id?: string;
  /** Time in seconds when this station's opposing convergence begins (station 0 defaults to 0). */
  arriveSec: number;
  /** Optional explicit start frame override. */
  startFrame?: number;
  /** Camera pan duration in seconds from the previous station (ignored for station 0, default: 0.96s). */
  panDurationSec?: number;
  /** Optional world-space X center coordinate in px (defaults to `960 + index * stationSpacingPx`). */
  worldCenterX?: number;
  /** Condensed bold display title dropping from above with typewriter reveal. */
  title: string;
  /** Optional gold script accent behind the dropping title. */
  scriptAccent?: string;
  /** Optional prop cutout image path rising from below to converge with the title. */
  propImageSrc?: string;
  /** Optional custom React node rising from below instead of `propImageSrc`. */
  propSlot?: React.ReactNode;
  /** Prop display width in px (default: 640). */
  propWidthPx?: number;
  /** Optional static tilt angle in degrees for the rising prop (default: 0). */
  propRotateDeg?: number;
  /** Distance in px the title drops from top (default: 320). */
  titleDropPx?: number;
  /** Distance in px the prop rises from bottom (default: 185). */
  propRisePx?: number;
  /** Initial title drop tilt angle in degrees (default: -9). */
  titleStartRotDeg?: number;
  /** Pause the typewriter cursor mid-word for organic rhythm (default: false). */
  pauseCursorMidway?: boolean;
}

export interface CardBesideFrameStation {
  layout: "card_beside_frame";
  id?: string;
  /** Time in seconds when this station's opposing convergence begins. */
  arriveSec: number;
  /** Optional explicit start frame override. */
  startFrame?: number;
  /** Camera pan duration in seconds from the previous station (default: 0.96s). */
  panDurationSec?: number;
  /** Optional world-space X center coordinate in px. */
  worldCenterX?: number;
  /** Optional square card logo/artwork path dropping from top while swinging. */
  cardImageSrc?: string;
  /** Optional custom React node rendered inside the dropping rounded-square card. */
  cardSlot?: React.ReactNode;
  /** Card background fill color (default: "#F5F5F4"). */
  cardBgColor?: string;
  /** Large primary metric or headline rising inside the decoupled hairline frame (e.g. "10x"). */
  headlineMetric: string;
  /** Secondary unit text next to `headlineMetric` (e.g. "faster"). */
  headlineUnit?: string;
  /** Sub-headline rising from below the frame edge. */
  subHeadline?: string;
  /** Optional gold script accent behind/beside the text block. */
  scriptAccent?: string;
  /** Distance in px the hero card drops from above (default: 455). */
  cardDropPx?: number;
  /** Swinging angle range [startDeg, endDeg] for the dropping card (default: [-11, 8.5]). */
  cardSwingDeg?: readonly [number, number];
  /** Independent hairline frame rotation range [startDeg, endDeg] underneath horizontal text (default: [-9.5, -0.5]). */
  frameRotateDeg?: readonly [number, number];
}

export type ConvergenceStation = TitleOverPropStation | CardBesideFrameStation;

export interface OpposingConvergenceRailProps {
  /** Ordered horizontal stations traversed by the asymmetric long-tail camera rail. */
  stations: ConvergenceStation[];
  /** Horizontal world spacing in px between consecutive stations when `worldCenterX` is omitted (default: 1180). */
  stationSpacingPx?: number;
  /** Base paper/stage fill color (default: STUDIO_COLORS.coldPaperBg "#B8B8B6"). */
  backgroundColor?: string;
  /** Optional repeating static paper texture path (`public/` relative or URL). */
  bgTextureSrc?: string;
  /** Repeating tile size in px for `bgTextureSrc` (default: 1360). */
  bgTextureTilePx?: number;
  /** Primary display ink color (default: "#1B1B1E"). */
  inkColor?: string;
  /** Gold script accent color (default: "#C8A82E"). */
  scriptColor?: string;
  /** Enable optical outer-edge depth-of-field blur frame (default: true). */
  enableEdgeDoF?: boolean;
  /** Outer-edge DoF blur radius in px (default: 4.5). */
  edgeBlurPx?: number;
  /** Perimeter vignette opacity (0..1, default: 0.36). */
  vignetteOpacity?: number;
  /** B7/B9 subtitle safe bottom clearance in px (default: STUDIO_LAYOUT.subtitleSafeBottomPx = 116). */
  subtitleSafeBottomPx?: number;
}

const easeOutCubic = Easing.out(Easing.cubic);
const easeOutQuart = Easing.out(Easing.poly(4));
const easeOut35 = Easing.out(Easing.poly(3.5));
const easePanPrimary = Easing.bezier(0.22, 0.85, 0.25, 1);
const easePanSecondary = Easing.bezier(0.32, 0.78, 0.28, 1);

const renderTypedTitle = (
  text: string,
  visibleCount: number,
  showCursor: boolean,
  inkColor: string,
) => {
  const chars = Array.from(text);
  return (
    <div
      style={{
        position: "relative",
        display: "inline-flex",
        alignItems: "baseline",
        fontFamily: STUDIO_FONTS.displaySerif,
        fontWeight: 700,
        fontSize: 256,
        lineHeight: 0.94,
        color: inkColor,
        transform: "scaleX(0.72)",
        transformOrigin: "left top",
        letterSpacing: "-0.02em",
        whiteSpace: "nowrap",
        filter: "drop-shadow(7px 11px 10px rgba(0,0,0,0.32))",
      }}
    >
      {chars.map((ch, idx) => {
        const isVis = idx < visibleCount;
        const isCursorSlot = showCursor && idx === visibleCount;
        return (
          <span key={idx} style={{ position: "relative", display: "inline-block" }}>
            <span style={{ opacity: isVis ? 1 : 0 }}>{ch}</span>
            {isCursorSlot && (
              <span
                style={{
                  position: "absolute",
                  left: 8,
                  top: 220,
                  width: 112,
                  height: 15,
                  backgroundColor: inkColor,
                  borderRadius: 1,
                }}
              />
            )}
          </span>
        );
      })}
    </div>
  );
};

interface WorldStageProps {
  camX: number;
  frame: number;
  fps: number;
  canvasWidth: number;
  canvasHeight: number;
  worldWidth: number;
  stations: ConvergenceStation[];
  stationCenters: number[];
  stationStartFrames: number[];
  backgroundColor: string;
  resolvedTexSrc?: string;
  bgTextureTilePx: number;
  inkColor: string;
  scriptColor: string;
  maxBottomY: number;
}

const ConvergenceWorldStage: React.FC<WorldStageProps> = ({
  camX,
  frame,
  fps,
  canvasHeight,
  worldWidth,
  stations,
  stationCenters,
  stationStartFrames,
  backgroundColor,
  resolvedTexSrc,
  bgTextureTilePx,
  inkColor,
  scriptColor,
  maxBottomY,
}) => {
  return (
    <div
      style={{
        position: "absolute",
        left: 0,
        top: 0,
        width: worldWidth,
        height: canvasHeight,
        transform: `translate3d(${(-camX).toFixed(2)}px, 0, 0)`,
      }}
    >
      {/* Static overscanned world background (R5 scale >= 1.0, R6 zero animated noise) */}
      <div
        style={{
          position: "absolute",
          left: -400,
          top: -120,
          width: worldWidth + 800,
          height: canvasHeight + 240,
          backgroundColor,
          ...(resolvedTexSrc
            ? {
                backgroundImage: `url(${resolvedTexSrc})`,
                backgroundSize: `${bgTextureTilePx}px ${bgTextureTilePx}px`,
                backgroundRepeat: "repeat",
                filter: "brightness(0.95) contrast(0.98)",
              }
            : undefined),
        }}
      />

      {stations.map((station, idx) => {
        const cx = stationCenters[idx];
        const startF = stationStartFrames[idx];
        const tSec = (frame - startF) / fps;

        if (station.layout === "title_over_prop") {
          const dropPx = station.titleDropPx ?? 320;
          const risePx = station.propRisePx ?? 185;
          const startRot = station.titleStartRotDeg ?? -9;

          const titleY = interpolate(tSec, [0.08, 1.32], [-dropPx, 0], { ...CLAMP, easing: easeOutQuart });
          const titleRot = interpolate(tSec, [0.08, 0.72], [startRot, 0], { ...CLAMP, easing: easeOutCubic });

          const chars = Array.from(station.title);
          const charCount = chars.length;
          const typeProgress = interpolate(tSec, [0.2, 0.84], [0, charCount], CLAMP);
          const visibleCount = Math.min(charCount, Math.floor(typeProgress));

          const midPause = station.pauseCursorMidway && tSec >= 0.48 && tSec <= 0.58;
          const showCursor = tSec >= 0.08 && visibleCount < charCount && !midPause;

          const scriptOp = interpolate(tSec, [0.36, 0.84], [0, 1], CLAMP);
          const scriptX = interpolate(tSec, [0.36, 1.0], [95, 0], { ...CLAMP, easing: easeOutCubic });

          const propOp = interpolate(tSec, [0.04, 0.36], [0, 1], CLAMP);
          const propY = interpolate(tSec, [0.08, 1.24], [risePx, 0], { ...CLAMP, easing: easeOutQuart });

          const propW = station.propWidthPx ?? 640;
          const estPropH = Math.round(propW * 0.76);
          // B9 subtitle safe bottom clamp
          const propTop = Math.min(392, Math.max(220, maxBottomY - estPropH));
          const titleTop = Math.max(150, propTop - 156);
          const resolvedPropSrc = station.propImageSrc ? resolveMediaSrc(station.propImageSrc) : undefined;

          return (
            <React.Fragment key={station.id ?? `st-${idx}`}>
              <div
                style={{
                  position: "absolute",
                  left: cx - 356,
                  top: titleTop,
                  transform: `translate3d(0, ${titleY.toFixed(2)}px, 0) rotate(${titleRot.toFixed(2)}deg)`,
                  transformOrigin: "left bottom",
                }}
              >
                {station.scriptAccent && (
                  <div
                    style={{
                      position: "absolute",
                      left: 520,
                      top: 158,
                      fontFamily: STUDIO_FONTS.scriptAccent,
                      fontWeight: 600,
                      fontSize: 78,
                      color: scriptColor,
                      opacity: scriptOp,
                      transform: `translate3d(${scriptX.toFixed(1)}px, 0, 0)`,
                      filter: "drop-shadow(1px 3px 5px rgba(0,0,0,0.52))",
                      whiteSpace: "nowrap",
                    }}
                  >
                    {station.scriptAccent}
                  </div>
                )}
                {renderTypedTitle(station.title, visibleCount, showCursor, inkColor)}
              </div>

              {(resolvedPropSrc || station.propSlot) && (
                <div
                  style={{
                    position: "absolute",
                    left: cx - Math.round(propW * 0.54),
                    top: propTop,
                    width: propW,
                    opacity: propOp,
                    transform: `translate3d(0, ${propY.toFixed(2)}px, 0) rotate(${station.propRotateDeg ?? 0}deg)`,
                    filter:
                      "drop-shadow(0px 8px 10px rgba(0,0,0,0.40)) drop-shadow(6px 24px 30px rgba(0,0,0,0.26))",
                  }}
                >
                  {resolvedPropSrc ? (
                    <Img src={resolvedPropSrc} style={{ width: "100%", height: "auto", display: "block" }} />
                  ) : (
                    station.propSlot
                  )}
                </div>
              )}
            </React.Fragment>
          );
        }

        // Layout 2: Card beside decoupled rotating hairline frame with strictly horizontal rising text
        const [swingStart, swingEnd] = station.cardSwingDeg ?? [-11, 8.5];
        const [frameRotStart, frameRotEnd] = station.frameRotateDeg ?? [-9.5, -0.5];
        const cardDrop = station.cardDropPx ?? 455;

        const cardOp = interpolate(tSec, [0.08, 0.36], [0, 1], CLAMP);
        const cardY = interpolate(tSec, [0.12, 1.08], [-cardDrop, 0], { ...CLAMP, easing: easeOut35 });
        const cardRot = interpolate(tSec, [0.12, 1.08], [swingStart, swingEnd], { ...CLAMP, easing: easeOutCubic });
        const cardBlur = interpolate(tSec, [0.12, 0.36], [3, 0], CLAMP);

        const frameOp = interpolate(tSec, [0.32, 0.76], [0, 1], CLAMP);
        const frameRot = interpolate(tSec, [0.36, 1.24], [frameRotStart, frameRotEnd], {
          ...CLAMP,
          easing: Easing.out(Easing.quad),
        });
        const frameY = interpolate(tSec, [0.36, 1.08], [20, 0], { ...CLAMP, easing: easeOutCubic });

        const numOp = interpolate(tSec, [0.24, 0.52], [0, 1], CLAMP);
        const numY = interpolate(tSec, [0.28, 1.08], [197, 0], { ...CLAMP, easing: easeOut35 });
        const numBlur = interpolate(tSec, [0.24, 0.52], [3.5, 0], CLAMP);

        const unitOp = interpolate(tSec, [0.48, 0.76], [0, 1], CLAMP);
        const unitY = interpolate(tSec, [0.52, 1.08], [93, 0], { ...CLAMP, easing: easeOutCubic });

        const subOp = interpolate(tSec, [0.72, 1.08], [0, 1], CLAMP);
        const subY = interpolate(tSec, [0.76, 1.32], [160, 0], { ...CLAMP, easing: easeOutCubic });
        const subBlur = interpolate(tSec, [0.72, 1.0], [2.5, 0], CLAMP);

        const scriptOp = interpolate(tSec, [1.0, 1.32], [0, 1], CLAMP);
        const scriptY = interpolate(tSec, [1.0, 1.32], [30, 0], { ...CLAMP, easing: easeOutCubic });

        const cardSize = 446;
        const frameH = 392;
        const cardTop = Math.min(306, Math.max(140, maxBottomY - cardSize - 24));
        const frameTop = cardTop + 8;
        const resolvedCardImg = station.cardImageSrc ? resolveMediaSrc(station.cardImageSrc) : undefined;

        return (
          <React.Fragment key={station.id ?? `st-${idx}`}>
            {/* Decoupled rotating hairline rectangle underneath horizontal text */}
            <div
              style={{
                position: "absolute",
                left: cx - 140,
                top: frameTop,
                width: 700,
                height: frameH,
                border: "2.8px solid rgba(28, 28, 32, 0.90)",
                backgroundColor: "rgba(255, 255, 255, 0.03)",
                opacity: frameOp,
                transform: `translate3d(0, ${frameY.toFixed(2)}px, 0) rotate(${frameRot.toFixed(2)}deg)`,
                transformOrigin: "center center",
                boxShadow: "inset 0 0 18px rgba(0,0,0,0.04)",
              }}
            />

            {/* Strictly horizontal text stack rising independently from below */}
            <div style={{ position: "absolute", left: cx - 5, top: frameTop + 54 }}>
              <div style={{ display: "flex", alignItems: "baseline", gap: 14 }}>
                <span
                  style={{
                    display: "inline-block",
                    fontFamily: STUDIO_FONTS.serif,
                    fontWeight: 900,
                    fontSize: 138,
                    lineHeight: 0.96,
                    color: inkColor,
                    opacity: numOp,
                    transform: `translate3d(0, ${numY.toFixed(2)}px, 0) skewX(-12deg)`,
                    filter: `${numBlur > 0.1 ? `blur(${numBlur.toFixed(2)}px) ` : ""}drop-shadow(4px 7px 7px rgba(0,0,0,0.28))`,
                  }}
                >
                  {station.headlineMetric}
                </span>
                {station.headlineUnit && (
                  <span
                    style={{
                      display: "inline-block",
                      fontFamily: STUDIO_FONTS.serif,
                      fontWeight: 900,
                      fontSize: 50,
                      lineHeight: 1.0,
                      color: inkColor,
                      opacity: unitOp,
                      transform: `translate3d(0, ${unitY.toFixed(2)}px, 0) skewX(-12deg)`,
                      filter: "drop-shadow(2px 4px 5px rgba(0,0,0,0.24))",
                    }}
                  >
                    {station.headlineUnit}
                  </span>
                )}
              </div>

              {station.subHeadline && (
                <div
                  style={{
                    marginTop: 18,
                    fontFamily: STUDIO_FONTS.serif,
                    fontWeight: 900,
                    fontSize: 84,
                    lineHeight: 1.06,
                    color: inkColor,
                    opacity: subOp,
                    transform: `translate3d(0, ${subY.toFixed(2)}px, 0) skewX(-12deg)`,
                    filter: `${subBlur > 0.1 ? `blur(${subBlur.toFixed(2)}px) ` : ""}drop-shadow(4px 7px 7px rgba(0,0,0,0.28))`,
                    whiteSpace: "nowrap",
                  }}
                >
                  {station.subHeadline}
                </div>
              )}

              {station.scriptAccent && (
                <div
                  style={{
                    position: "absolute",
                    left: 380,
                    top: 94,
                    fontFamily: STUDIO_FONTS.scriptAccent,
                    fontWeight: 600,
                    fontSize: 68,
                    color: scriptColor,
                    opacity: scriptOp,
                    transform: `translate3d(0, ${scriptY.toFixed(2)}px, 0)`,
                    filter: "drop-shadow(1px 3px 5px rgba(0,0,0,0.52))",
                    whiteSpace: "nowrap",
                  }}
                >
                  {station.scriptAccent}
                </div>
              )}
            </div>

            {/* Dropping rounded-square hero card swinging smoothly into place */}
            <div
              style={{
                position: "absolute",
                left: cx - 508,
                top: cardTop,
                width: cardSize,
                height: cardSize,
                borderRadius: 40,
                backgroundColor: station.cardBgColor ?? "#F5F5F4",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                opacity: cardOp,
                transform: `translate3d(0, ${cardY.toFixed(2)}px, 0) rotate(${cardRot.toFixed(2)}deg)`,
                transformOrigin: "center center",
                filter: cardBlur > 0.1 ? `blur(${cardBlur.toFixed(2)}px)` : undefined,
                boxShadow:
                  "0 8px 18px rgba(0,0,0,0.24), 14px 28px 44px rgba(0,0,0,0.22), inset 0 1px 0 rgba(255,255,255,0.9)",
              }}
            >
              {resolvedCardImg ? (
                <Img src={resolvedCardImg} style={{ width: 274, height: 274, objectFit: "contain" }} />
              ) : (
                station.cardSlot
              )}
            </div>
          </React.Fragment>
        );
      })}
    </div>
  );
};

/**
 * Multi-Station Opposing Vertical Convergence Camera Rail (H-42 / H-35).
 *
 * Drives a wide world-space stage with asymmetric long-tail horizontal camera pans while paired
 * titles/cards drop from above and props/metrics rise simultaneously from below to converge.
 * Enforces B9 subtitle safe bottom clearance, R5 scale floor, and R6 static surface texture.
 */
export const OpposingConvergenceRail: React.FC<OpposingConvergenceRailProps> = ({
  stations,
  stationSpacingPx = 1180,
  backgroundColor = STUDIO_COLORS.coldPaperBg,
  bgTextureSrc,
  bgTextureTilePx = 1360,
  inkColor = "#1B1B1E",
  scriptColor = "#C8A82E",
  enableEdgeDoF = true,
  edgeBlurPx = 4.5,
  vignetteOpacity = 0.36,
  subtitleSafeBottomPx = STUDIO_LAYOUT.subtitleSafeBottomPx,
}) => {
  const frame = useCurrentFrame();
  const { fps, width, height } = useVideoConfig();
  const rawId = useId();
  const idPrefix = `rail-${rawId.replace(/[^a-zA-Z0-9_-]/g, "")}`;

  if (stations.length === 0) {
    return <AbsoluteFill style={{ backgroundColor }} />;
  }

  const stationCenters = stations.map((st, idx) => st.worldCenterX ?? Math.round(width * 0.5) + idx * stationSpacingPx);
  const stationStartFrames = stations.map((st) => st.startFrame ?? Math.round(st.arriveSec * fps));

  // Compute piecewise asymmetric long-tail horizontal camera pan X
  const firstCamX = stationCenters[0] - Math.round(width * 0.5);
  let camX = firstCamX;
  for (let i = 1; i < stations.length; i++) {
    const prevCamX = stationCenters[i - 1] - Math.round(width * 0.5);
    const targetCamX = stationCenters[i] - Math.round(width * 0.5);
    const panDurF = Math.max(1, Math.round((stations[i].panDurationSec ?? 0.96) * fps));
    const panStartF = Math.max(0, stationStartFrames[i] - Math.round(panDurF * 0.12));
    const panEndF = panStartF + panDurF;
    const easingFn = i % 2 === 1 ? easePanPrimary : easePanSecondary;

    if (frame >= panEndF) {
      camX = targetCamX;
    } else if (frame >= panStartF) {
      camX = interpolate(frame, [panStartF, panEndF], [prevCamX, targetCamX], { ...CLAMP, easing: easingFn });
      break;
    } else {
      break;
    }
  }

  const maxCenterX = Math.max(...stationCenters);
  const worldWidth = Math.max(width + 1600, maxCenterX + width);
  const maxBottomY = Math.max(400, height - Math.max(0, subtitleSafeBottomPx));
  const resolvedTexSrc = bgTextureSrc ? resolveMediaSrc(bgTextureSrc) : undefined;

  const stageProps: WorldStageProps = {
    camX,
    frame,
    fps,
    canvasWidth: width,
    canvasHeight: height,
    worldWidth,
    stations,
    stationCenters,
    stationStartFrames,
    backgroundColor,
    resolvedTexSrc,
    bgTextureTilePx,
    inkColor,
    scriptColor,
    maxBottomY,
  };

  return (
    <AbsoluteFill style={{ backgroundColor, overflow: "hidden" }}>
      {enableEdgeDoF && (
        <svg width="0" height="0" style={{ position: "absolute" }}>
          <defs>
            <filter id={`${idPrefix}-edge-soft`} x="-10%" y="-10%" width="120%" height="120%">
              <feGaussianBlur stdDeviation="16" />
            </filter>
            <mask id={`${idPrefix}-outer-mask`} maskUnits="userSpaceOnUse" x="0" y="0" width={width} height={height}>
              <rect x="0" y="0" width={width} height={height} fill="white" />
              <rect
                x={Math.round(width * 0.09)}
                y={Math.round(height * 0.08)}
                width={Math.round(width * 0.82)}
                height={Math.round(height * 0.84)}
                rx="26"
                ry="26"
                fill="black"
                filter={`url(#${idPrefix}-edge-soft)`}
              />
            </mask>
          </defs>
        </svg>
      )}

      <ConvergenceWorldStage {...stageProps} />

      {enableEdgeDoF && edgeBlurPx > 0.1 && (
        <div
          style={{
            position: "absolute",
            inset: 0,
            mask: `url(#${idPrefix}-outer-mask)`,
            WebkitMask: `url(#${idPrefix}-outer-mask)`,
            pointerEvents: "none",
          }}
        >
          <div style={{ position: "absolute", inset: -24, filter: `blur(${edgeBlurPx.toFixed(2)}px)` }}>
            <div style={{ position: "absolute", inset: 24 }}>
              <ConvergenceWorldStage {...stageProps} />
            </div>
          </div>
        </div>
      )}

      {vignetteOpacity > 0 && (
        <AbsoluteFill
          style={{
            pointerEvents: "none",
            background: `radial-gradient(ellipse 68% 66% at 50% 48%, rgba(0,0,0,0) 46%, rgba(0,0,0,${(vignetteOpacity * 0.39).toFixed(3)}) 78%, rgba(0,0,0,${vignetteOpacity.toFixed(3)}) 100%)`,
          }}
        />
      )}
    </AbsoluteFill>
  );
};
