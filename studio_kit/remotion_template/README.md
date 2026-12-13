# Standalone Remotion Episode Template (30 fps Default)

Self-contained Remotion 4.x episode template for `Video-REA-Studio`. Install dependencies once inside this directory (or copy this folder for each new episode) with zero external workspace `node_modules` coupling.

## Quick Start

```bash
npm install
npm run typecheck
npm run dev
```

## Conventions

- Default frame rate: **30 fps** (`STUDIO_LAYOUT.fps`). All custom components must convert timings through `useVideoConfig().fps`.
- Reserve `bottom >= 116px` (`STUDIO_LAYOUT.subtitleSafeBottomPx`) for `<SubtitlePill>`.
- Use `<SpeakerStageSlot mode="video" | "prop_centerpiece" | "desk_ambient">` so filmed on-camera / desk-hands footage and faceless fallback plates swap in one prop without touching foreground overlays.
- Never import legacy code from `../remotion/_deprecated_v1/`.
