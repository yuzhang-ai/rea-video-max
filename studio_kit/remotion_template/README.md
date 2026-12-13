# Standalone Remotion Episode Template (30 fps Default)

This five-second Remotion 4.x example imports components from [../remotion/](../remotion/). Keep both directories side by side when copying the example. Install npm dependencies in this directory.

## Quick Start

```bash
npm ci
npm run typecheck
npm run dev
```

## Conventions

- Default frame rate: **30 fps** (`STUDIO_LAYOUT.fps`). All custom components must convert timings through `useVideoConfig().fps`.
- Reserve `bottom >= 116px` (`STUDIO_LAYOUT.subtitleSafeBottomPx`) for `<SubtitlePill>`.
- Use `<SpeakerStageSlot mode="video" | "prop_centerpiece" | "desk_ambient">` so filmed on-camera / desk-hands footage and faceless fallback plates swap in one prop without touching foreground overlays.
- Never import legacy code from `../remotion/_deprecated_v1/`.
