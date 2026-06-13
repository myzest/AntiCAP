#!/usr/bin/env node
"use strict";

/**
 * Generic grid CAPTCHA collector.
 *
 * Modes:
 *   A) Local response JSON:
 *      node collect-grid-captcha.js --input raw-response.json
 *
 *   B) Browser capture:
 *      node collect-grid-captcha.js --headful --url "https://..."
 *      node collect-grid-captcha.js --headful
 *
 * This collector only captures/decrypts/writes dataset samples. It does not
 * verify, submit, auto-click, or solve CAPTCHA challenges.
 */

const fs = require("fs");
const path = require("path");
const crypto = require("crypto");
const { decryptImages } = require("./lib/decryptors/v0020_decrypt.cjs");
const { parseGridClickResponse, isGridClickGetUrl } = require("./lib/response_parser.cjs");
const { writeSample } = require("./lib/sample_writer.cjs");
const { getGridPunishUrl } = require("./lib/punish_url_provider.cjs");

function usage() {
  console.log(`Usage:
  node collectors/grid-captcha/collect-grid-captcha.js --input raw-response.json [options]
  node collectors/grid-captcha/collect-grid-captcha.js --headful [--url URL] [options]
  node collectors/grid-captcha/collect-grid-captcha.js --headless --url URL [options]

Options:
  --input FILE              Read a local gridClickGet response JSON and write one sample.
  --headful                 Launch Chromium in headful mode and listen for gridClickGet.
  --headless                Launch Chromium in headless mode and listen for gridClickGet.
  --url URL                 Optional page/punish URL to open. If omitted, auto-generate grid punishUrl.
  --output DIR              Output root. Default: collectors/grid-captcha/output
  --source-type TYPE        Source type metadata. Default: inferred or generic-grid.
  --source-url URL          Source URL metadata for --input mode.
  --punish-url URL          Punish URL metadata.
  --once                    Stop after first captured gridClickGet sample.
  --target-count N          Auto-capture until N unique samples are saved. Default: 1.
  --auto                    Enable automatic reload/refresh loop until target-count or timeout.
  --reload-interval MS      Delay between auto reload/refresh attempts. Default: 3000.
  --max-per-punish N        Re-generate punishUrl after N samples from one URL. Default: 10.
  --max-empty N             Re-generate punishUrl after N consecutive empty/invalid gridClickGet responses. Default: 3.
  --refresh-selector SEL    Optional refresh button selector(s), comma-separated. Defaults to common refresh selectors.
  --no-refresh-click        Disable refresh button click; use page reload only.
  --phone PHONE             Optional phone for auto punishUrl provider. Default: generated test-number pattern.
  --youku-client-root DIR   Reference provider root. Default: /Users/zest/myworks/youku-client.
  --max-slider-retries N    Auto punishUrl provider slider retries. Default: 3.
  --user-data-dir DIR       Optional persistent Chromium profile dir for logged-in/cookie state.
  --storage-state FILE      Optional Playwright storage state JSON.
  --keep-open               Keep browser open after capture/timeout.
  --timeout MS              Browser capture timeout. Default: 60000.
  --sample-prefix PREFIX    Sample id prefix. Default: grid.
  --iv HEX                  Optional AES-CBC IV hex for V0020 decryptor.
  --help                    Show this help.
`);
}

function parseArgs(argv) {
  const args = {
    input: "",
    headful: false,
    headless: false,
    url: "",
    output: path.resolve(__dirname, "output"),
    sourceType: "",
    sourceUrl: "",
    punishUrl: "",
    once: false,
    keepOpen: false,
    timeout: 60000,
    targetCount: 1,
    auto: false,
    reloadInterval: 3000,
    maxPerPunish: 10,
    maxEmpty: 3,
    refreshSelector: "#click-refresh,.nc_refresh,[aria-label*=\"刷新\"],[title*=\"刷新\"]",
    noRefreshClick: false,
    phone: "",
    youkuClientRoot: "/Users/zest/myworks/youku-client",
    maxSliderRetries: 3,
    userDataDir: "",
    storageState: "",
    samplePrefix: "grid",
    iv: "",
  };

  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    const next = () => {
      if (i + 1 >= argv.length) throw new Error(`${a} requires a value`);
      return argv[++i];
    };
    if (a === "--help" || a === "-h") args.help = true;
    else if (a === "--input") args.input = next();
    else if (a === "--headful") args.headful = true;
    else if (a === "--headless") args.headless = true;
    else if (a === "--url") args.url = next();
    else if (a === "--output") args.output = path.resolve(next());
    else if (a === "--source-type") args.sourceType = next();
    else if (a === "--source-url") args.sourceUrl = next();
    else if (a === "--punish-url") args.punishUrl = next();
    else if (a === "--once") args.once = true;
    else if (a === "--keep-open") args.keepOpen = true;
    else if (a === "--timeout") args.timeout = Number(next());
    else if (a === "--target-count") args.targetCount = Number(next());
    else if (a === "--auto") args.auto = true;
    else if (a === "--reload-interval") args.reloadInterval = Number(next());
    else if (a === "--max-per-punish") args.maxPerPunish = Number(next());
    else if (a === "--max-empty") args.maxEmpty = Number(next());
    else if (a === "--refresh-selector") args.refreshSelector = next();
    else if (a === "--no-refresh-click") args.noRefreshClick = true;
    else if (a === "--phone") args.phone = next();
    else if (a === "--youku-client-root") args.youkuClientRoot = path.resolve(next());
    else if (a === "--max-slider-retries") args.maxSliderRetries = Number(next()) || 3;
    else if (a === "--user-data-dir") args.userDataDir = path.resolve(next());
    else if (a === "--storage-state") args.storageState = path.resolve(next());
    else if (a === "--sample-prefix") args.samplePrefix = next();
    else if (a === "--iv") args.iv = next();
    else throw new Error(`unknown argument: ${a}`);
  }

  if (!Number.isFinite(args.timeout) || args.timeout <= 0) {
    throw new Error("--timeout must be a positive number");
  }
  if (!Number.isFinite(args.targetCount) || args.targetCount <= 0) {
    throw new Error("--target-count must be a positive number");
  }
  args.targetCount = Math.floor(args.targetCount);
  if (!Number.isFinite(args.reloadInterval) || args.reloadInterval < 500) {
    throw new Error("--reload-interval must be >= 500");
  }
  if (!Number.isFinite(args.maxPerPunish) || args.maxPerPunish <= 0) {
    throw new Error("--max-per-punish must be a positive number");
  }
  args.maxPerPunish = Math.floor(args.maxPerPunish);
  if (!Number.isFinite(args.maxEmpty) || args.maxEmpty <= 0) {
    throw new Error("--max-empty must be a positive number");
  }
  args.maxEmpty = Math.floor(args.maxEmpty);
  return args;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function gridFingerprint(body) {
  const candidate = body?.body || body;
  const data = candidate?.data?.images ? candidate.data : candidate;
  const images = Array.isArray(data?.images) ? data.images : [];
  const compact = {
    encryptToken: data?.encryptToken || "",
    questionText: data?.questionText || "",
    images: images.map((img) => ({
      imageId: img?.imageId || "",
      index: img?.index,
      content: img?.content || "",
    })),
  };
  return crypto.createHash("sha256").update(JSON.stringify(compact)).digest("hex");
}

async function withTimeout(promise, ms, label) {
  let timer;
  try {
    return await Promise.race([
      promise,
      new Promise((_, reject) => { timer = setTimeout(() => reject(new Error(`${label} timeout after ${ms}ms`)), ms); }),
    ]);
  } finally {
    clearTimeout(timer);
  }
}

async function triggerRefreshOrReload(page, args) {
  if (!args.noRefreshClick && args.refreshSelector) {
    const selectors = String(args.refreshSelector).split(",").map((x) => x.trim()).filter(Boolean);
    for (const selector of selectors) {
      try {
        const loc = page.locator(selector).first();
        if (await loc.count()) {
          await loc.click({ timeout: 1000 });
          console.log(`[grid-captcha] clicked refresh selector: ${selector}`);
          return;
        }
      } catch (_) {}
    }
    console.log(`[grid-captcha] refresh selector not found, fallback reload: ${selectors.join(",")}`);
  }

  try {
    if (args.url) {
      await page.goto(args.url, { waitUntil: "domcontentloaded", timeout: 30000 });
    } else {
      await page.reload({ waitUntil: "domcontentloaded", timeout: 30000 });
    }
  } catch (err) {
    console.log(`[grid-captcha] reload warning: ${err.message}`);
  }
}

async function openNewGridPunish(page, context, args, headless) {
  const generated = await getGridPunishUrl({
    phone: args.phone,
    headless,
    verbose: true,
    maxSliderRetries: args.maxSliderRetries,
    youkuClientRoot: args.youkuClientRoot,
  });
  args.url = generated.punishUrl;
  args.punishUrl = args.punishUrl || generated.punishUrl;
  if (generated.cookies?.length) {
    await context.addCookies(generated.cookies).catch((err) => {
      console.log(`[grid-captcha] add provider cookies warning: ${err.message}`);
    });
  }
  console.log(`[grid-captcha] open: ${generated.punishUrl}`);
  await page.goto(generated.punishUrl, { waitUntil: "domcontentloaded", timeout: 30000 }).catch((err) => {
    console.error(`[grid-captcha] page.goto warning: ${err.message}`);
  });
  return generated.punishUrl;
}

async function collectFromBody(body, options = {}) {
  const parsed = parseGridClickResponse(body, {
    sourceType: options.sourceType || undefined,
    sourceUrl: options.sourceUrl || undefined,
    punishUrl: options.punishUrl || undefined,
    samplePrefix: options.samplePrefix || "grid",
  });

  const decryptedMap = decryptImages(parsed.data, options.iv || undefined);
  const result = await writeSample(parsed, decryptedMap, { outputRoot: options.output });

  printResult(result);
  return result;
}

function printResult(result) {
  console.log("[grid-captcha] sample saved");
  console.log(`  sampleId: ${result.sampleId}`);
  console.log(`  raw: ${result.rawPath}`);
  console.log(`  images: ${result.imagesDir}`);
  if (result.questionPath) console.log(`  question: ${result.questionPath}`);
  if (result.questionRawPath) console.log(`  questionRaw: ${result.questionRawPath}`);
  console.log(`  gridImages: ${result.gridImageCount}` + (result.missingGridImages ? ` missing=${result.missingGridImages}` : ""));
  console.log(`  assembled: ${result.assembledPath}`);
  console.log(`  labels: ${result.labelPath}`);
  if (result.decryptErrors?.length) {
    console.log(`  decryptErrors: ${result.decryptErrors.length}`);
    for (const err of result.decryptErrors.slice(0, 5)) console.log(`    - ${JSON.stringify(err)}`);
  }
}

async function collectFromInput(args) {
  const inputPath = path.resolve(args.input);
  const text = fs.readFileSync(inputPath, "utf8");
  const body = JSON.parse(text);
  await collectFromBody(body, {
    output: args.output,
    sourceType: args.sourceType || undefined,
    sourceUrl: args.sourceUrl || inputPath,
    punishUrl: args.punishUrl || undefined,
    samplePrefix: args.samplePrefix,
    iv: args.iv || undefined,
  });
}

async function collectFromBrowser(args) {
  const { chromium } = require("playwright");
  const headless = args.headless || !args.headful;
  const targetCount = args.targetCount;
  const once = args.once || (!args.auto && targetCount <= 1);
  let savedCount = 0;
  let browser = null;
  let context = null;
  let page = null;
  const seen = new Set();
  const inFlight = new Set();
  const providerMode = !args.url;
  let samplesThisPunish = 0;
  let emptyStreak = 0;
  let rotateRequested = false;
  let rotating = false;

  console.log(`[grid-captcha] launching Chromium headless=${headless}`);
  if (args.userDataDir) {
    context = await chromium.launchPersistentContext(args.userDataDir, {
      headless,
      ignoreHTTPSErrors: true,
      viewport: { width: 1440, height: 900 },
      locale: "zh-CN",
      userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/135.0.0.0 Safari/537.36",
      extraHTTPHeaders: { "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8" },
    });
    page = context.pages()[0] || await context.newPage();
  } else {
    browser = await chromium.launch({ headless });
    const contextOptions = {
      ignoreHTTPSErrors: true,
      viewport: { width: 1440, height: 900 },
      locale: "zh-CN",
      userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/135.0.0.0 Safari/537.36",
      extraHTTPHeaders: { "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8" },
    };
    if (args.storageState) contextOptions.storageState = args.storageState;
    context = await browser.newContext(contextOptions);
    page = await context.newPage();
  }

  await page.addInitScript(() => {
    try { Object.defineProperty(navigator, "language", { value: "zh-CN", configurable: true }); } catch (_) {}
    try { Object.defineProperty(navigator, "languages", { value: ["zh-CN", "zh", "en"], configurable: true }); } catch (_) {}
  });

  let doneResolve;
  const done = new Promise((resolve) => { doneResolve = resolve; });
  let finished = false;
  const finish = () => {
    if (!finished) {
      finished = true;
      doneResolve();
    }
  };

  page.on("response", async (resp) => {
    const url = resp.url();
    if (!isGridClickGetUrl(url)) return;
    try {
      const body = await resp.json();
      const fp = gridFingerprint({ url, body });
      if (seen.has(fp) || inFlight.has(fp)) {
        console.log(`[grid-captcha] duplicate gridClickGet skipped fp=${fp.slice(0, 10)}`);
        return;
      }
      inFlight.add(fp);

      const imageCount = body?.data?.images?.length || body?.images?.length || 0;
      console.log(`[grid-captcha] captured gridClickGet images=${imageCount} fp=${fp.slice(0, 10)} url=${url}`);
      try {
        if (imageCount <= 0) {
          emptyStreak += 1;
          console.log(`[grid-captcha] empty gridClickGet ${emptyStreak}/${args.maxEmpty}`);
          if (emptyStreak >= args.maxEmpty) rotateRequested = true;
          return;
        }

        await collectFromBody({ url, body }, {
          output: args.output,
          sourceType: args.sourceType || undefined,
          sourceUrl: args.sourceUrl || url,
          punishUrl: args.punishUrl || args.url || "",
          samplePrefix: args.samplePrefix,
          iv: args.iv || undefined,
        });
        seen.add(fp);
        savedCount += 1;
        samplesThisPunish += 1;
        emptyStreak = 0;
        console.log(`[grid-captcha] progress ${savedCount}/${targetCount} currentPunish=${samplesThisPunish}/${args.maxPerPunish}`);
        if (samplesThisPunish >= args.maxPerPunish && savedCount < targetCount) rotateRequested = true;
        if (once || savedCount >= targetCount) finish();
      } finally {
        inFlight.delete(fp);
      }
    } catch (err) {
      console.error(`[grid-captcha] failed to process gridClickGet: ${err.message}`);
    }
  });

  let targetUrl = args.url;
  if (!targetUrl) {
    targetUrl = await openNewGridPunish(page, context, args, headless);
  } else {
    console.log(`[grid-captcha] open: ${targetUrl}`);
    await page.goto(targetUrl, { waitUntil: "domcontentloaded", timeout: Math.min(args.timeout, 30000) }).catch((err) => {
      console.error(`[grid-captcha] page.goto warning: ${err.message}`);
    });
  }

  const autoEnabled = args.auto || targetCount > 1;
  if (autoEnabled) {
    console.log(`[grid-captcha] auto capture enabled target=${targetCount} reloadInterval=${args.reloadInterval}ms`);
    (async () => {
      while (!finished && savedCount < targetCount) {
        await sleep(args.reloadInterval);
        if (finished || savedCount >= targetCount) break;
        if (rotateRequested && providerMode && !rotating) {
          rotating = true;
          console.log(`[grid-captcha] rotate punishUrl samplesThisPunish=${samplesThisPunish} emptyStreak=${emptyStreak}`);
          try {
            samplesThisPunish = 0;
            emptyStreak = 0;
            rotateRequested = false;
            await openNewGridPunish(page, context, args, headless);
          } catch (err) {
            console.error(`[grid-captcha] rotate punishUrl failed: ${err.message}`);
            await sleep(Math.max(args.reloadInterval, 5000));
            rotateRequested = true;
          } finally {
            rotating = false;
          }
          continue;
        }
        console.log(`[grid-captcha] auto trigger next challenge, saved=${savedCount}/${targetCount}`);
        await triggerRefreshOrReload(page, args);
      }
    })().catch((err) => console.error(`[grid-captcha] auto loop error: ${err.message}`));
  }

  const timer = setTimeout(() => {
    console.log(`[grid-captcha] timeout after ${args.timeout}ms, saved=${savedCount}/${targetCount}`);
    finish();
  }, args.timeout);

  await done;
  clearTimeout(timer);

  if (args.keepOpen) {
    console.log("[grid-captcha] keep-open enabled; press Ctrl+C to exit.");
    await new Promise(() => {});
  }

  await withTimeout(context.close(), 5000, "context.close").catch((err) => console.log(`[grid-captcha] close context warning: ${err.message}`));
  if (browser) await withTimeout(browser.close(), 5000, "browser.close").catch((err) => console.log(`[grid-captcha] close browser warning: ${err.message}`));
  if (savedCount === 0) {
    throw new Error("no gridClickGet response captured");
  }
}

async function main() {
  const args = parseArgs(process.argv);
  if (args.help) {
    usage();
    return;
  }

  if (args.input) {
    await collectFromInput(args);
    return;
  }

  if (args.headful || args.headless) {
    await collectFromBrowser(args);
    return;
  }

  usage();
  throw new Error("choose one mode: --input FILE or --headful/--headless");
}

main().catch((err) => {
  console.error(`[grid-captcha] ERROR: ${err.stack || err.message}`);
  process.exitCode = 1;
});
