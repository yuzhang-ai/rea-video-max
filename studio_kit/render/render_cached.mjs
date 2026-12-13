/**
 * Generic shot-level content-hash cached Remotion renderer.
 *
 * Features:
 * - Zero external hardcoded paths; auto-resolves `@remotion/bundler` & `@remotion/renderer`
 *   from the project's `node_modules` or `studio_kit/remotion_template/node_modules`
 * - Computes SHA-256 content hash of (bundled code + shot spec + frame range + render profile)
 *   and reuses `<cacheDir>/<id>_<hash>.mp4` in 0.0s on cache hit
 * - Automatic `concurrency=1` routing for shots flagged `heavyOptics: true` (protects WebGL/filter memory)
 * - Fast 720p JPEG draft mode (`--proxy`) for rapid iteration before final 1080p PNG master render
 * - Lossless FFmpeg concat demuxer stitching + optional `--audio` mux
 *
 * Usage:
 *   node studio_kit/render/render_cached.mjs
 *     --entry src/index.ts --comp EpisodeMain --shots shots.json --out out/episode.mp4
 *     [--cache-dir out/_cache] [--audio out/master.mp3] [--proxy] [--concurrency 3]
 *     [--public-dir public] [--remotion-root studio_kit/remotion_template]
 *     [--crf 18] [--preset fast] [--browser <path>] [--ffmpeg ffmpeg] [--no-cache] [--dry-run]
 */
import { spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_TEMPLATE_DIR = path.resolve(SCRIPT_DIR, "..", "remotion_template");

const USAGE = `Usage:
  node studio_kit/render/render_cached.mjs
    --entry <src/index.ts> --comp <CompositionId>
    --shots <shots.json | inline-json> --out <output.mp4>
    [--cache-dir <dir>] [--audio <audio.mp3|wav>]
    [--proxy] [--concurrency 3] [--public-dir <dir>]
    [--remotion-root <dir>] [--crf <n>] [--preset <x264-preset>]
    [--browser <path>] [--ffmpeg ffmpeg] [--no-cache] [--dry-run]`;

function parseArgs(argv) {
  const out = {
    entry: "",
    comp: "",
    shots: "",
    out: "",
    cacheDir: "",
    audio: "",
    proxy: false,
    concurrency: 3,
    publicDir: "",
    remotionRoot: "",
    crf: null,
    preset: "",
    browser: "",
    ffmpeg: "ffmpeg",
    noCache: false,
    dryRun: false,
    help: false,
  };

  for (let i = 2; i < argv.length; i++) {
    const k = argv[i];
    if (k === "--help" || k === "-h") { out.help = true; continue; }
    if (k === "--proxy") { out.proxy = true; continue; }
    if (k === "--no-cache") { out.noCache = true; continue; }
    if (k === "--dry-run") { out.dryRun = true; continue; }

    const eqIdx = k.indexOf("=");
    let flag = k;
    let val;
    if (eqIdx !== -1) {
      flag = k.slice(0, eqIdx);
      val = k.slice(eqIdx + 1);
    } else {
      val = argv[i + 1];
      i++;
    }

    if (flag === "--entry") out.entry = val ?? "";
    else if (flag === "--comp") out.comp = val ?? "";
    else if (flag === "--shots") out.shots = val ?? "";
    else if (flag === "--out") out.out = val ?? "";
    else if (flag === "--cache-dir") out.cacheDir = val ?? "";
    else if (flag === "--audio") out.audio = val ?? "";
    else if (flag === "--concurrency") out.concurrency = Number(val);
    else if (flag === "--public-dir") out.publicDir = val ?? "";
    else if (flag === "--remotion-root") out.remotionRoot = val ?? "";
    else if (flag === "--crf") out.crf = Number(val);
    else if (flag === "--preset") out.preset = val ?? "";
    else if (flag === "--browser") out.browser = val ?? "";
    else if (flag === "--ffmpeg") out.ffmpeg = val ?? "ffmpeg";
    else {
      throw new Error(`Unknown argument: ${k}\n${USAGE}`);
    }
  }

  if (out.help) return out;
  if (!out.entry || !out.comp || !out.shots || !out.out) {
    throw new Error(`Required arguments: --entry, --comp, --shots, --out\n${USAGE}`);
  }
  if (!Number.isInteger(out.concurrency) || out.concurrency < 1) {
    throw new Error("--concurrency must be a positive integer");
  }
  return out;
}

function loadShots(shotsArg) {
  let rawText;
  const trimmed = shotsArg.trim();
  if (trimmed.startsWith("[") || trimmed.startsWith("{")) {
    rawText = trimmed;
  } else {
    const filePath = path.resolve(trimmed);
    if (!fs.existsSync(filePath)) {
      throw new Error(`Shots JSON file not found: ${filePath}`);
    }
    rawText = fs.readFileSync(filePath, "utf-8");
  }
  const parsed = JSON.parse(rawText);
  const list = Array.isArray(parsed) ? parsed : parsed?.shots;
  if (!Array.isArray(list) || list.length === 0) {
    throw new Error("--shots must be a non-empty JSON array (or { shots: [...] })");
  }
  return list.map((shot, idx) => {
    const id = String(shot.id ?? `shot_${String(idx + 1).padStart(2, "0")}`);
    const startFrame = Number(shot.startFrame);
    const endFrame = Number(shot.endFrame);
    if (!Number.isInteger(startFrame) || !Number.isInteger(endFrame) || startFrame < 0 || endFrame < startFrame) {
      throw new Error(`Invalid frame range on shot '${id}': [${shot.startFrame}, ${shot.endFrame}]`);
    }
    return {
      id,
      safeId: id.replace(/[^A-Za-z0-9_.-]+/g, "_"),
      startFrame,
      endFrame,
      heavyOptics: Boolean(shot.heavyOptics),
      props: shot.props && typeof shot.props === "object" ? shot.props : null,
    };
  });
}

function canonicalJson(value) {
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(",")}]`;
  const keys = Object.keys(value).sort();
  return `{${keys.map((k) => `${JSON.stringify(k)}:${canonicalJson(value[k])}`).join(",")}}`;
}

function hashDirectory(rootDir) {
  const hash = crypto.createHash("sha256");
  const maxContentBytes = 8 * 1024 * 1024;
  const walk = (dir) => {
    const entries = fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name));
    for (const ent of entries) {
      if (ent.name === "node_modules" || ent.name === ".git") continue;
      const full = path.join(dir, ent.name);
      const rel = path.relative(rootDir, full).replace(/\\/g, "/");
      if (ent.isDirectory()) {
        hash.update(`D:${rel}\n`);
        walk(full);
      } else if (ent.isFile()) {
        const st = fs.statSync(full);
        if (st.size <= maxContentBytes) {
          hash.update(`F:${rel}:${st.size}:`);
          hash.update(fs.readFileSync(full));
          hash.update("\n");
        } else {
          hash.update(`L:${rel}:${st.size}:${Math.round(st.mtimeMs)}\n`);
        }
      }
    }
  };
  walk(rootDir);
  return hash.digest("hex");
}

function computeShotHash({ bundleHash, comp, shot, renderProfile }) {
  const payload = canonicalJson({
    bundleHash,
    comp,
    id: shot.id,
    startFrame: shot.startFrame,
    endFrame: shot.endFrame,
    heavyOptics: shot.heavyOptics,
    props: shot.props,
    renderProfile,
  });
  return crypto.createHash("sha256").update(payload).digest("hex").slice(0, 16);
}

function resolveRemotionNodeModules(entryPath, explicitRoot) {
  const candidates = [];
  if (explicitRoot) {
    const resolved = path.resolve(explicitRoot);
    candidates.push(resolved.endsWith("node_modules") ? resolved : path.join(resolved, "node_modules"));
  }
  let cur = path.dirname(path.resolve(entryPath));
  for (let depth = 0; depth < 8; depth++) {
    candidates.push(path.join(cur, "node_modules"));
    const parent = path.dirname(cur);
    if (parent === cur) break;
    cur = parent;
  }
  candidates.push(path.join(DEFAULT_TEMPLATE_DIR, "node_modules"));

  for (const nm of candidates) {
    const bundlerPkg = path.join(nm, "@remotion", "bundler", "package.json");
    const rendererPkg = path.join(nm, "@remotion", "renderer", "package.json");
    if (fs.existsSync(bundlerPkg) && fs.existsSync(rendererPkg)) {
      return nm;
    }
  }
  throw new Error(
    "Could not locate node_modules containing @remotion/bundler and @remotion/renderer. " +
    `Install dependencies in ${DEFAULT_TEMPLATE_DIR} or pass --remotion-root <dir>.`
  );
}

function detectBrowserExecutable(explicitPath) {
  const envPath = process.env.BROWSER_EXECUTABLE || process.env.CHROME_PATH || "";
  const candidates = [
    explicitPath,
    envPath,
    "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
    "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
    "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    "/usr/bin/microsoft-edge",
  ].filter(Boolean);
  for (const cand of candidates) {
    if (fs.existsSync(cand)) return cand;
  }
  return undefined;
}

function runFfmpegConcatAndMux({ ffmpegBin, segmentPaths, outPath, audioPath, tempDir }) {
  const listPath = path.join(tempDir, "concat_list.txt");
  const lines = segmentPaths.map((segPath) => {
    const normalized = path.resolve(segPath).replace(/\\/g, "/").replace(/'/g, "'\\''");
    return `file '${normalized}'`;
  });
  fs.writeFileSync(listPath, `${lines.join("\n")}\n`, "utf-8");

  const resolvedOut = path.resolve(outPath);
  fs.mkdirSync(path.dirname(resolvedOut), { recursive: true });

  const ffArgs = [
    "-y",
    "-v",
    "error",
    "-f",
    "concat",
    "-safe",
    "0",
    "-i",
    listPath,
  ];
  if (audioPath) {
    ffArgs.push(
      "-i",
      path.resolve(audioPath),
      "-map",
      "0:v:0",
      "-map",
      "1:a:0",
      "-c:v",
      "copy",
      "-c:a",
      "aac",
      "-b:a",
      "192k",
      "-ar",
      "48000",
      "-ac",
      "2",
      "-movflags",
      "+faststart",
      resolvedOut
    );
  } else {
    ffArgs.push("-c", "copy", "-movflags", "+faststart", resolvedOut);
  }

  const res = spawnSync(ffmpegBin, ffArgs, { stdio: "inherit" });
  if (res.error) throw res.error;
  if (res.status !== 0) {
    throw new Error(`FFmpeg concat/mux failed with exit code ${res.status}`);
  }
}

async function main() {
  const args = parseArgs(process.argv);
  if (args.help) {
    console.log(USAGE);
    return;
  }

  const entryPath = path.resolve(args.entry);
  if (!fs.existsSync(entryPath)) {
    throw new Error(`Entry file not found: ${entryPath}`);
  }
  const shots = loadShots(args.shots);
  const outPath = path.resolve(args.out);
  const cacheDir = path.resolve(args.cacheDir || path.join(path.dirname(outPath), "_shot_cache"));
  fs.mkdirSync(cacheDir, { recursive: true });

  const renderProfile = {
    proxy: args.proxy,
    codec: "h264",
    pixelFormat: "yuv420p",
    crf: args.crf ?? (args.proxy ? 23 : 18),
    x264Preset: args.preset || (args.proxy ? "veryfast" : "fast"),
    imageFormat: args.proxy ? "jpeg" : "png",
    jpegQuality: args.proxy ? 78 : null,
    targetHeight: args.proxy ? 720 : null,
  };

  if (args.dryRun) {
    const srcHash = hashDirectory(path.dirname(entryPath));
    const plan = shots.map((shot) => {
      const hash = computeShotHash({ bundleHash: srcHash, comp: args.comp, shot, renderProfile });
      const cacheFile = path.join(cacheDir, `${shot.safeId}_${hash}.mp4`);
      const cacheHit = !args.noCache && fs.existsSync(cacheFile) && fs.statSync(cacheFile).size > 0;
      return {
        id: shot.id,
        frameRange: [shot.startFrame, shot.endFrame],
        frames: shot.endFrame - shot.startFrame + 1,
        heavyOptics: shot.heavyOptics,
        concurrency: shot.heavyOptics ? 1 : args.concurrency,
        hash,
        cacheFile,
        cacheHit,
      };
    });
    console.log(JSON.stringify({ dryRun: true, comp: args.comp, renderProfile, plan }, null, 2));
    return;
  }

  const remotionNodeModules = resolveRemotionNodeModules(entryPath, args.remotionRoot);
  const bundlerReq = createRequire(path.join(remotionNodeModules, "@remotion", "bundler", "package.json"));
  const rendererReq = createRequire(path.join(remotionNodeModules, "@remotion", "renderer", "package.json"));
  const { bundle } = await import(pathToFileURL(bundlerReq.resolve("@remotion/bundler")).href);
  const { renderMedia, selectComposition } = await import(
    pathToFileURL(rendererReq.resolve("@remotion/renderer")).href
  );

  const browserExecutable = detectBrowserExecutable(args.browser);
  const defaultPublicDir = path.resolve(path.dirname(entryPath), "..", "public");
  const publicDir = args.publicDir
    ? path.resolve(args.publicDir)
    : (fs.existsSync(defaultPublicDir) ? defaultPublicDir : null);

  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), "rea-render-cached-"));
  const bundleOut = path.join(tempDir, "bundle");
  fs.mkdirSync(bundleOut, { recursive: true });

  const tAll0 = Date.now();
  try {
    console.log(`[render-cached] Bundling ${entryPath} (${args.comp}, proxy=${args.proxy})...`);
    const tBundle0 = Date.now();
    const serveUrl = await bundle({
      entryPoint: entryPath,
      publicDir,
      outDir: bundleOut,
      webpackOverride: (cfg) => ({
        ...cfg,
        resolve: {
          ...cfg.resolve,
          modules: [remotionNodeModules, "node_modules", ...(cfg.resolve?.modules ?? [])],
        },
        resolveLoader: {
          ...cfg.resolveLoader,
          modules: [remotionNodeModules, "node_modules", ...(cfg.resolveLoader?.modules ?? [])],
        },
      }),
    });
    const bundleSec = Number(((Date.now() - tBundle0) / 1000).toFixed(2));
    const bundleHash = hashDirectory(bundleOut);
    console.log(`[render-cached] Bundled in ${bundleSec}s | bundleHash=${bundleHash.slice(0, 12)}`);

    const browserOpts = browserExecutable
      ? { browserExecutable, chromiumOptions: { gl: "angle" } }
      : {};

    let baseComp = null;
    const ensureBaseComp = async () => {
      if (!baseComp) {
        baseComp = await selectComposition({
          serveUrl,
          id: args.comp,
          timeoutInMilliseconds: 120000,
          ...browserOpts,
        });
      }
      return baseComp;
    };

    const segmentPaths = [];
    const shotReports = [];

    for (const shot of shots) {
      const hash = computeShotHash({ bundleHash, comp: args.comp, shot, renderProfile });
      const cacheFile = path.join(cacheDir, `${shot.safeId}_${hash}.mp4`);
      const nFrames = shot.endFrame - shot.startFrame + 1;
      const shotConcurrency = shot.heavyOptics ? 1 : args.concurrency;

      if (!args.noCache && fs.existsSync(cacheFile) && fs.statSync(cacheFile).size > 0) {
        console.log(`[render-cached] HIT  ${shot.id} [${shot.startFrame}..${shot.endFrame}] -> ${path.basename(cacheFile)} (0.0s)`);
        segmentPaths.push(cacheFile);
        shotReports.push({
          id: shot.id,
          hash,
          frameRange: [shot.startFrame, shot.endFrame],
          frames: nFrames,
          heavyOptics: shot.heavyOptics,
          concurrency: shotConcurrency,
          cache_hit: true,
          seconds: 0.0,
          file: cacheFile,
        });
        continue;
      }

      const comp = shot.props
        ? await selectComposition({
            serveUrl,
            id: args.comp,
            inputProps: shot.props,
            timeoutInMilliseconds: 120000,
            ...browserOpts,
          })
        : await ensureBaseComp();

      const scale = args.proxy && comp.height > 720 ? Number((720 / comp.height).toFixed(6)) : 1;
      const tmpOut = `${cacheFile}.tmp.${process.pid}.mp4`;
      const t0 = Date.now();
      let lastLog = -1;
      console.log(
        `[render-cached] MISS ${shot.id} [${shot.startFrame}..${shot.endFrame}] ` +
        `(${nFrames}f, concurrency=${shotConcurrency}${shot.heavyOptics ? " [heavyOptics]" : ""}${args.proxy ? ", 720p proxy" : ""})...`
      );
      try {
        await renderMedia({
          composition: comp,
          serveUrl,
          inputProps: shot.props ?? undefined,
          frameRange: [shot.startFrame, shot.endFrame],
          codec: renderProfile.codec,
          crf: renderProfile.crf,
          x264Preset: renderProfile.x264Preset,
          pixelFormat: renderProfile.pixelFormat,
          imageFormat: renderProfile.imageFormat,
          ...(args.proxy ? { jpegQuality: renderProfile.jpegQuality } : {}),
          scale,
          muted: true,
          outputLocation: tmpOut,
          concurrency: shotConcurrency,
          timeoutInMilliseconds: 180000,
          ...browserOpts,
          onProgress: ({ renderedFrames }) => {
            if (renderedFrames % 50 === 0 && renderedFrames !== lastLog) {
              lastLog = renderedFrames;
              console.log(`  [${shot.id}] rendered=${renderedFrames}/${nFrames}`);
            }
          },
        });
        fs.renameSync(tmpOut, cacheFile);
      } catch (err) {
        fs.rmSync(tmpOut, { force: true });
        throw err;
      }

      const sec = Number(((Date.now() - t0) / 1000).toFixed(2));
      console.log(`[render-cached] DONE ${shot.id} in ${sec}s (${(sec / nFrames).toFixed(3)}s/f)`);
      segmentPaths.push(cacheFile);
      shotReports.push({
        id: shot.id,
        hash,
        frameRange: [shot.startFrame, shot.endFrame],
        frames: nFrames,
        heavyOptics: shot.heavyOptics,
        concurrency: shotConcurrency,
        cache_hit: false,
        seconds: sec,
        sec_per_frame: Number((sec / nFrames).toFixed(3)),
        file: cacheFile,
      });
    }

    const tMux0 = Date.now();
    runFfmpegConcatAndMux({
      ffmpegBin: args.ffmpeg,
      segmentPaths,
      outPath,
      audioPath: args.audio || null,
      tempDir,
    });
    const muxSec = Number(((Date.now() - tMux0) / 1000).toFixed(2));
    const totalSec = Number(((Date.now() - tAll0) / 1000).toFixed(2));

    const hitCount = shotReports.filter((s) => s.cache_hit).length;
    const report = {
      source_tag: "工具测量",
      comp: args.comp,
      out: outPath,
      audio: args.audio ? path.resolve(args.audio) : null,
      proxy: args.proxy,
      render_profile: renderProfile,
      bundle_hash: bundleHash,
      bundle_seconds: bundleSec,
      concat_mux_seconds: muxSec,
      total_seconds: totalSec,
      cache_hit_count: hitCount,
      rendered_count: shotReports.length - hitCount,
      shots: shotReports,
    };
    const reportPath = `${outPath}.render_report.json`;
    fs.writeFileSync(reportPath, JSON.stringify(report, null, 2), "utf-8");
    console.log(
      `[render-cached] Output ready: ${outPath} | hits=${hitCount}/${shotReports.length} | total=${totalSec}s`
    );
  } finally {
    fs.rmSync(tempDir, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
