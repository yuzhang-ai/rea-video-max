/**
 * Generic 2x/4x DPI clean web-evidence screenshot & DOM Range layout capturer via local Chromium/Edge CDP.
 *
 * Features:
 * - Default 16:9 viewport (1200x675) with configurable --scale (2x default, 4x for deep optical zoom)
 * - Light/dark color-scheme emulation (--color-scheme light|dark, default light)
 * - Automatic <details> expansion (--open-details "all" or CSS selector)
 * - Cookie/modal/sticky-banner cleanup
 * - Exact DOM Range.getBoundingClientRect() bounding boxes (CSS, pixel, and 0..1 normalized)
 *   for target phrases (--phrases "phrase A||phrase B" --out-layout layout.json)
 * - Collision-free dynamic CDP port selection (random available port in 9230-9399 by default)
 *
 * Usage:
 *   node studio_kit/capture/capture_web.mjs --url "https://..." --out "shot.png"
 *     [--scale 4] [--width 1200] [--height 675] [--color-scheme light]
 *     [--open-details "all"] [--phrases "phrase A||phrase B"] [--out-layout "layout.json"]
 *     [--container ".fig-setup-body"] [--scroll-to ".target"] [--wait-ms 3000]
 *     [--hide ".modal,.cookie-banner"] [--proxy "http://127.0.0.1:7897"] [--port 0]
 */
import { spawn } from "node:child_process";
import fs from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";

const USAGE = `Usage:
  node studio_kit/capture/capture_web.mjs --url <url> --out <output.png>
    [--scale 2|4] [--width 1200] [--height 675]
    [--color-scheme light|dark] [--open-details all|<css-selector>]
    [--phrases "phrase A||phrase B"] [--out-layout <layout.json>]
    [--container <css-selector>] [--scroll-to <css-selector|px>]
    [--wait-ms 3000] [--hide ".sel1,.sel2"] [--proxy <url>]
    [--port 0] [--browser <path>]`;

function parseArgs(argv) {
  const out = {
    url: "",
    out: "",
    width: 1200,
    height: 675,
    scale: 2,
    colorScheme: "light",
    openDetails: "",
    phrases: "",
    outLayout: "",
    container: "",
    scrollTo: "",
    waitMs: 3000,
    hide: "",
    proxy: "",
    port: 0,
    browser: "",
    help: false,
  };

  for (let i = 2; i < argv.length; i++) {
    const k = argv[i];
    if (k === "--help" || k === "-h") {
      out.help = true;
      continue;
    }
    const v = argv[i + 1];
    if (k === "--url") { out.url = v ?? ""; i++; }
    else if (k === "--out") { out.out = v ?? ""; i++; }
    else if (k === "--width") { out.width = Number(v); i++; }
    else if (k === "--height") { out.height = Number(v); i++; }
    else if (k === "--scale") { out.scale = Number(v); i++; }
    else if (k === "--color-scheme") { out.colorScheme = (v ?? "light").toLowerCase(); i++; }
    else if (k === "--open-details") { out.openDetails = v ?? ""; i++; }
    else if (k === "--phrases") { out.phrases = v ?? ""; i++; }
    else if (k === "--out-layout") { out.outLayout = v ?? ""; i++; }
    else if (k === "--container") { out.container = v ?? ""; i++; }
    else if (k === "--scroll-to") { out.scrollTo = v ?? ""; i++; }
    else if (k === "--wait-ms") { out.waitMs = Number(v); i++; }
    else if (k === "--hide") { out.hide = v ?? ""; i++; }
    else if (k === "--proxy") { out.proxy = v ?? ""; i++; }
    else if (k === "--port") { out.port = Number(v); i++; }
    else if (k === "--browser") { out.browser = v ?? ""; i++; }
    else {
      throw new Error(`Unknown argument: ${k}\n${USAGE}`);
    }
  }

  if (out.help) return out;
  if (!out.url || !out.out) {
    throw new Error(`Required arguments: --url <url> --out <output.png>\n${USAGE}`);
  }
  if (!Number.isFinite(out.width) || out.width <= 0 || !Number.isFinite(out.height) || out.height <= 0) {
    throw new Error("--width and --height must be positive numbers");
  }
  if (!Number.isFinite(out.scale) || out.scale <= 0 || out.scale > 8) {
    throw new Error("--scale must be between 0 and 8 (recommended: 2 or 4)");
  }
  if (out.colorScheme !== "light" && out.colorScheme !== "dark") {
    throw new Error("--color-scheme must be 'light' or 'dark'");
  }
  if (!Number.isFinite(out.port) || out.port < 0 || out.port > 65535) {
    throw new Error("--port must be 0 (auto) or a valid TCP port (1..65535)");
  }
  return out;
}

function findBrowserExecutable(explicitPath) {
  const envPath = process.env.BROWSER_EXECUTABLE || process.env.CHROME_PATH || "";
  const candidates = [
    explicitPath,
    envPath,
    // Windows
    "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
    "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
    "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
    "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
    // macOS
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    // Linux
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    "/usr/bin/microsoft-edge",
  ].filter(Boolean);

  for (const cand of candidates) {
    if (fs.existsSync(cand)) return cand;
  }
  throw new Error("No Chromium/Edge/Chrome executable found. Pass --browser <path> or set CHROME_PATH.");
}

function canListenPort(port) {
  return new Promise((resolve) => {
    const srv = net.createServer();
    srv.unref();
    srv.once("error", () => resolve(false));
    srv.listen(port, "127.0.0.1", () => {
      const addr = srv.address();
      const boundPort = typeof addr === "object" && addr ? addr.port : port;
      srv.close(() => resolve(boundPort));
    });
  });
}

async function pickCdpPort(requestedPort, minPort = 9230, maxPort = 9399) {
  if (requestedPort > 0) return requestedPort;

  const span = maxPort - minPort + 1;
  const ports = Array.from({ length: span }, (_, i) => minPort + i);
  // Fisher-Yates shuffle so parallel captures probe disjoint ports
  for (let i = ports.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    const tmp = ports[i];
    ports[i] = ports[j];
    ports[j] = tmp;
  }
  for (const port of ports) {
    const ok = await canListenPort(port);
    if (ok) return ok;
  }
  // Fallback to OS-assigned ephemeral port
  const ephemeral = await canListenPort(0);
  if (ephemeral) return ephemeral;
  throw new Error("Unable to allocate an available local TCP port for CDP.");
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function waitForWsUrl(port, timeoutMs = 20000) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    try {
      const res = await fetch(`http://127.0.0.1:${port}/json/list`);
      if (res.ok) {
        const list = await res.json();
        const page = list.find((t) => t.type === "page" && t.webSocketDebuggerUrl);
        if (page) return page.webSocketDebuggerUrl;
      }
    } catch {
      // retry until browser CDP server is listening
    }
    await sleep(200);
  }
  throw new Error(`Timed out waiting for headless browser CDP endpoint on port ${port}`);
}

function createCdpClient(wsUrl) {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(wsUrl);
    let nextId = 1;
    const pending = new Map();
    const listeners = new Map();

    ws.addEventListener("open", () => {
      resolve({
        send(method, params = {}) {
          const id = nextId++;
          return new Promise((res, rej) => {
            pending.set(id, { res, rej });
            ws.send(JSON.stringify({ id, method, params }));
          });
        },
        on(event, fn) {
          if (!listeners.has(event)) listeners.set(event, []);
          listeners.get(event).push(fn);
        },
        close() {
          ws.close();
        },
      });
    });

    ws.addEventListener("message", (evt) => {
      const msg = JSON.parse(String(evt.data));
      if (msg.id && pending.has(msg.id)) {
        const { res, rej } = pending.get(msg.id);
        pending.delete(msg.id);
        if (msg.error) rej(new Error(JSON.stringify(msg.error)));
        else res(msg.result);
      } else if (msg.method && listeners.has(msg.method)) {
        for (const fn of listeners.get(msg.method)) fn(msg.params);
      }
    });
    ws.addEventListener("error", (err) => reject(err));
  });
}

function buildDomPrepExpression({ extraHide, openDetails, scrollTo, viewportHeight }) {
  return `(() => {
    const extraHide = ${JSON.stringify(extraHide)};
    const openDetails = ${JSON.stringify(openDetails)};
    const scrollToSpec = ${JSON.stringify(scrollTo)};
    const vh = ${Number(viewportHeight)};

    // 1. Expand requested <details> elements before cleanup & scroll
    let openedDetailsCount = 0;
    if (openDetails) {
      const openOne = (det) => {
        if (det && det.tagName === "DETAILS" && !det.open) {
          det.open = true;
          det.setAttribute("open", "");
          openedDetailsCount++;
        }
      };
      if (openDetails.toLowerCase() === "all") {
        document.querySelectorAll("details").forEach(openOne);
      } else {
        try {
          document.querySelectorAll(openDetails).forEach((el) => {
            if (el.tagName === "DETAILS") {
              openOne(el);
            } else {
              const parentDet = el.closest("details");
              if (parentDet) openOne(parentDet);
              el.querySelectorAll("details").forEach(openOne);
            }
          });
        } catch {}
      }
    }

    // 2. Hide noisy modals, cookie banners, and bottom fixed overlays
    const sels = [
      '[role="dialog"]', '.modal', '.cookie-banner', '[class*="cookie"]',
      '[class*="consent"]', '.crayons-modal', '.crayons-banner',
      ...extraHide
    ];
    for (const sel of sels) {
      try {
        document.querySelectorAll(sel).forEach((el) => { el.style.display = "none"; });
      } catch {}
    }
    document.querySelectorAll("div, section, aside").forEach((el) => {
      const st = window.getComputedStyle(el);
      if (st.position === "fixed" && el.getBoundingClientRect().top > Math.round(vh * 0.45)) {
        el.style.display = "none";
      }
    });

    // 3. Scroll positioning
    if (scrollToSpec) {
      const yNum = Number(scrollToSpec);
      if (Number.isFinite(yNum)) {
        window.scrollTo(0, yNum);
      } else {
        try {
          const target = document.querySelector(scrollToSpec);
          if (target) {
            target.scrollIntoView({ behavior: "instant", block: "center" });
          }
        } catch {}
      }
    } else {
      window.scrollTo(0, 0);
    }

    return {
      opened_details_count: openedDetailsCount,
      scroll_x: window.scrollX,
      scroll_y: window.scrollY
    };
  })()`;
}

function buildLayoutMeasurementExpression({ phrases, containerSelector, width, height, scale }) {
  return `(() => {
    const phrases = ${JSON.stringify(phrases)};
    const containerSel = ${JSON.stringify(containerSelector)};
    const vw = ${Number(width)};
    const vh = ${Number(height)};
    const dpr = ${Number(scale)};

    const fmtCss = (r) => ({
      x: r.x,
      y: r.y,
      width: r.width,
      height: r.height,
      right: r.right,
      bottom: r.bottom
    });
    const fmtPx = (r) => ({
      x: Math.round(r.x * dpr),
      y: Math.round(r.y * dpr),
      width: Math.round(r.width * dpr),
      height: Math.round(r.height * dpr),
      right: Math.round(r.right * dpr),
      bottom: Math.round(r.bottom * dpr)
    });
    const fmtNorm = (r) => ({
      x: Number((r.x / vw).toFixed(6)),
      y: Number((r.y / vh).toFixed(6)),
      width: Number((r.width / vw).toFixed(6)),
      height: Number((r.height / vh).toFixed(6)),
      right: Number((r.right / vw).toFixed(6)),
      bottom: Number((r.bottom / vh).toFixed(6))
    });

    const isVisibleEl = (el) => {
      if (!el) return false;
      const tag = el.tagName;
      if (tag === "SCRIPT" || tag === "STYLE" || tag === "NOSCRIPT" || tag === "TEMPLATE") return false;
      const st = window.getComputedStyle(el);
      if (st.display === "none" || st.visibility === "hidden" || st.opacity === "0") return false;
      return true;
    };

    // Build flat text stream mapping every character back to its DOM (TextNode, offset)
    const rawChars = [];
    const rawMap = [];
    const normChars = [];
    const normMap = [];
    let prevWasSpace = false;

    const walker = document.createTreeWalker(document.body || document.documentElement, NodeFilter.SHOW_TEXT);
    let node;
    while ((node = walker.nextNode())) {
      const parent = node.parentElement;
      if (!isVisibleEl(parent)) continue;
      const text = node.nodeValue || "";
      if (!text) continue;
      for (let idx = 0; idx < text.length; idx++) {
        const ch = text[idx];
        rawChars.push(ch);
        rawMap.push({ node, offset: idx });
        if (/\\s/.test(ch)) {
          if (!prevWasSpace) {
            normChars.push(" ");
            normMap.push({ node, offset: idx });
            prevWasSpace = true;
          }
        } else {
          normChars.push(ch);
          normMap.push({ node, offset: idx });
          prevWasSpace = false;
        }
      }
    }
    const rawFull = rawChars.join("");
    const normFull = normChars.join("");

    const findRangeMatches = (query) => {
      const results = [];
      const collectFrom = (haystack, charMap, needle) => {
        if (!needle) return;
        let fromIdx = 0;
        while (fromIdx < haystack.length) {
          const hit = haystack.indexOf(needle, fromIdx);
          if (hit === -1) break;
          const endCharIdx = hit + needle.length - 1;
          const startRef = charMap[hit];
          const endRef = charMap[endCharIdx];
          if (startRef && endRef) {
            try {
              const range = document.createRange();
              range.setStart(startRef.node, startRef.offset);
              range.setEnd(endRef.node, endRef.offset + 1);
              const rect = range.getBoundingClientRect();
              const cRects = Array.from(range.getClientRects()).filter((cr) => cr.width > 0.1 && cr.height > 0.1);
              if (rect.width > 0.1 && rect.height > 0.1) {
                const inViewport = rect.bottom > 0 && rect.top < vh && rect.right > 0 && rect.left < vw;
                const parentEl = startRef.node.parentElement;
                const st = parentEl ? window.getComputedStyle(parentEl) : null;
                results.push({
                  rect,
                  cRects,
                  inViewport,
                  typography: st ? {
                    fontSize: st.fontSize,
                    lineHeight: st.lineHeight,
                    fontFamily: st.fontFamily,
                    color: st.color
                  } : null
                });
              }
            } catch {}
          }
          fromIdx = hit + Math.max(1, needle.length);
        }
      };

      collectFrom(rawFull, rawMap, query);
      if (results.length === 0) {
        const normQuery = query.replace(/\\s+/g, " ").trim();
        collectFrom(normFull, normMap, normQuery);
      }
      return results;
    };

    const phraseEntries = phrases.map((phrase) => {
      const hits = findRangeMatches(phrase);
      if (hits.length === 0) {
        return {
          phrase,
          found: false,
          match_count: 0,
          in_viewport: false,
          client_rects_count: 0,
          css: null,
          px: null,
          norm: null,
          client_rects_css: [],
          client_rects_px: [],
          client_rects_norm: [],
          typography: null
        };
      }
      // Prefer the first match currently inside the viewport
      const best = hits.find((h) => h.inViewport) || hits[0];
      return {
        phrase,
        found: true,
        match_count: hits.length,
        in_viewport: best.inViewport,
        client_rects_count: best.cRects.length,
        css: fmtCss(best.rect),
        px: fmtPx(best.rect),
        norm: fmtNorm(best.rect),
        client_rects_css: best.cRects.map(fmtCss),
        client_rects_px: best.cRects.map(fmtPx),
        client_rects_norm: best.cRects.map(fmtNorm),
        typography: best.typography
      };
    });

    let container = null;
    if (containerSel) {
      try {
        const el = document.querySelector(containerSel);
        if (el) {
          const r = el.getBoundingClientRect();
          const st = window.getComputedStyle(el);
          container = {
            selector: containerSel,
            tag: el.tagName,
            class_name: typeof el.className === "string" ? el.className : "",
            border_radius: st.borderRadius,
            css: fmtCss(r),
            px: fmtPx(r),
            norm: fmtNorm(r)
          };
        }
      } catch {}
    }

    const bodyBg = document.body ? window.getComputedStyle(document.body).backgroundColor : "";
    const htmlBg = document.documentElement ? window.getComputedStyle(document.documentElement).backgroundColor : "";

    return {
      title: document.title || "",
      page_bg: bodyBg && bodyBg !== "rgba(0, 0, 0, 0)" ? bodyBg : htmlBg,
      scroll_css: { x: window.scrollX, y: window.scrollY },
      container,
      phrases: phraseEntries
    };
  })()`;
}

async function main() {
  const args = parseArgs(process.argv);
  if (args.help) {
    console.log(USAGE);
    return;
  }

  const browserBin = findBrowserExecutable(args.browser);
  const cdpPort = await pickCdpPort(args.port);
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "rea-cdp-"));

  const flags = [
    "--headless=new",
    "--disable-gpu",
    "--no-first-run",
    "--no-default-browser-check",
    "--hide-scrollbars",
    `--remote-debugging-port=${cdpPort}`,
    `--user-data-dir=${userDataDir}`,
    `--window-size=${args.width},${args.height}`,
  ];
  if (args.proxy) flags.push(`--proxy-server=${args.proxy}`);
  flags.push("about:blank");

  const proc = spawn(browserBin, flags, { stdio: "ignore" });
  try {
    const wsUrl = await waitForWsUrl(cdpPort);
    const cdp = await createCdpClient(wsUrl);
    try {
      await cdp.send("Page.enable");
      await cdp.send("Runtime.enable");
      await cdp.send("Emulation.setEmulatedMedia", {
        features: [{ name: "prefers-color-scheme", value: args.colorScheme }],
      });
      await cdp.send("Emulation.setDeviceMetricsOverride", {
        width: args.width,
        height: args.height,
        deviceScaleFactor: args.scale,
        mobile: false,
      });

      const loadDone = new Promise((res) => {
        cdp.on("Page.loadEventFired", () => res());
        setTimeout(res, 25000);
      });
      await cdp.send("Page.navigate", { url: args.url });
      await loadDone;
      await sleep(args.waitMs);

      const extraHide = args.hide
        ? args.hide.split(",").map((s) => s.trim()).filter(Boolean)
        : [];
      const prepEval = await cdp.send("Runtime.evaluate", {
        returnByValue: true,
        expression: buildDomPrepExpression({
          extraHide,
          openDetails: args.openDetails,
          scrollTo: args.scrollTo,
          viewportHeight: args.height,
        }),
      });
      const prepResult = prepEval?.result?.value ?? { opened_details_count: 0 };
      await sleep(450);

      const phraseList = args.phrases
        ? args.phrases.split("||").map((s) => s.trim()).filter(Boolean)
        : [];

      let layoutData = null;
      if (args.outLayout || phraseList.length > 0) {
        const layoutEval = await cdp.send("Runtime.evaluate", {
          returnByValue: true,
          expression: buildLayoutMeasurementExpression({
            phrases: phraseList,
            containerSelector: args.container,
            width: args.width,
            height: args.height,
            scale: args.scale,
          }),
        });
        const measured = layoutEval?.result?.value ?? {};
        layoutData = {
          source_tag: "工具测量",
          url: args.url,
          title: measured.title ?? "",
          color_scheme: args.colorScheme,
          viewport_css: {
            width: args.width,
            height: args.height,
            scale: args.scale,
          },
          image_px: {
            width: Math.round(args.width * args.scale),
            height: Math.round(args.height * args.scale),
          },
          page_bg: measured.page_bg ?? "",
          scroll_css: measured.scroll_css ?? { x: 0, y: 0 },
          opened_details_count: prepResult.opened_details_count ?? 0,
          container: measured.container ?? null,
          phrases: measured.phrases ?? [],
          captured_png: args.out,
          captured_at: new Date().toISOString(),
        };
      }

      const shot = await cdp.send("Page.captureScreenshot", {
        format: "png",
        fromSurface: true,
      });
      const outPath = path.resolve(args.out);
      fs.mkdirSync(path.dirname(outPath), { recursive: true });
      fs.writeFileSync(outPath, Buffer.from(shot.data, "base64"));

      if (args.outLayout && layoutData) {
        const layoutPath = path.resolve(args.outLayout);
        fs.mkdirSync(path.dirname(layoutPath), { recursive: true });
        fs.writeFileSync(layoutPath, JSON.stringify(layoutData, null, 2), "utf-8");
      }

      const foundCount = layoutData
        ? layoutData.phrases.filter((p) => p.found).length
        : 0;
      console.log(
        `Captured ${args.scale}x (${Math.round(args.width * args.scale)}x${Math.round(args.height * args.scale)}px, ${args.colorScheme}) screenshot: ${outPath} (${fs.statSync(outPath).size} bytes)` +
        (args.outLayout ? ` | layout=${path.resolve(args.outLayout)} (phrases=${foundCount}/${phraseList.length})` : "")
      );
    } finally {
      cdp.close();
    }
  } finally {
    try {
      proc.kill();
    } catch {
      // ignore if already exited
    }
    fs.rmSync(userDataDir, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
