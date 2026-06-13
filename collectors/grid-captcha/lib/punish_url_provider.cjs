"use strict";

/**
 * Optional Baxia/youku-client compatible punishUrl provider.
 *
 * This is kept outside the generic collector core. It reuses the already
 * working chain in /Users/zest/myworks/youku-client to obtain a grid punishUrl
 * when no --url is provided, then returns URL + cookies to the generic capture
 * loop. No grid verify/submit is performed here.
 */

const path = require("path");

const DEFAULT_YOUKU_CLIENT_ROOT = "/Users/zest/myworks/youku-client";

function randomUsTestPhone() {
  const areaCodes = ["201", "202", "203", "205", "206", "207", "208", "209", "210", "212", "213", "214", "215", "216", "217"];
  const area = areaCodes[Math.floor(Math.random() * areaCodes.length)];
  const last = String(100 + Math.floor(Math.random() * 100)).padStart(4, "0");
  return `+1${area}555${last}`;
}

function parseCookieString(cookieString, domain = ".youku.com") {
  return String(cookieString || "")
    .split(";")
    .map((s) => s.trim())
    .filter(Boolean)
    .map((s) => {
      const i = s.indexOf("=");
      if (i < 0) return null;
      return { name: s.slice(0, i), value: s.slice(i + 1), domain, path: "/" };
    })
    .filter(Boolean);
}

function addOrReplaceCookie(cookies, cookie) {
  return [
    ...cookies.filter((c) => !(c.name === cookie.name && c.domain === cookie.domain && c.path === cookie.path)),
    cookie,
  ];
}

function cookieString(cookies) {
  return cookies.map((c) => `${c.name}=${c.value}`).join("; ");
}

function extractSmsToken(responseBody) {
  return responseBody?.content?.data?.smsToken || responseBody?.data?.smsToken || "";
}

async function initSmsSession(root) {
  const { Collector } = require(path.join(root, "collector"));
  const { randomDeviceId, SMS_PATH } = require(path.join(root, "config"));
  const col = new Collector();
  await col.init();
  return {
    collector: col,
    baseCookies: col.getCookieString(),
    smsOpts: {
      deviceId: String(randomDeviceId()),
      csrfToken: String(col.getCsrfToken()),
      umidToken: String(col.getUmidToken()),
      hsiz: String(col.getHsiz()),
      ua140: String(col.getUa140(SMS_PATH) || ""),
      bxUa: String(col.getBxUa(SMS_PATH) || ""),
      bxEt: String(col.getBxEt(SMS_PATH) || ""),
    },
  };
}

async function sendSmsForPunish(root, { phone, cookies, smsOpts, label }) {
  const { getPunishUrl } = require(path.join(root, "utils/getPunishUrl"));
  const res = await getPunishUrl({ phone, cookies: cookieString(cookies), ...smsOpts });
  const smsToken = extractSmsToken(res.responseBody);
  const ret = Array.isArray(res.responseBody?.ret) ? res.responseBody.ret[0] : res.responseBody?.ret;
  console.log(`[${label}] ret=${ret || "n/a"} smsToken=${smsToken ? "yes" : "no"} punishUrl=${res.punishUrl ? "yes" : "no"}`);
  if (!smsToken && !res.punishUrl) {
    console.log(`[${label}] body=${JSON.stringify(res.responseBody).slice(0, 500)}`);
  }
  return { ...res, smsToken };
}

async function getGridPunishUrl(options = {}) {
  const root = path.resolve(options.youkuClientRoot || DEFAULT_YOUKU_CLIENT_ROOT);
  const { solveSlider } = require(path.join(root, "utils/playwright_slider"));

  const phone = options.phone || randomUsTestPhone();
  const headless = options.headless !== false;
  console.log(`[PunishProvider] phone=${phone} headless=${headless}`);
  console.log("[PunishProvider] init collector session");

  const session = await initSmsSession(root);
  let cookies = parseCookieString(session.baseCookies);

  console.log("[PunishProvider] SMS#1 -> slider punishUrl");
  const s1 = await sendSmsForPunish(root, { phone, cookies, smsOpts: session.smsOpts, label: "SMS#1" });
  if (!s1.punishUrl) throw new Error("SMS#1 did not return slider punishUrl");

  console.log("[PunishProvider] solve slider");
  const slider = await solveSlider(s1.punishUrl, cookies, {
    headless,
    verbose: options.verbose !== false,
    maxRetries: options.maxSliderRetries || 3,
  });
  const x5sec = slider?.x5cookies?.x5sec || "";
  if (!x5sec) throw new Error("slider did not return x5sec");
  cookies = addOrReplaceCookie(cookies, { name: "x5sec", value: x5sec, domain: ".youku.com", path: "/" });
  console.log(`[PunishProvider] slider ok x5sec=${x5sec.slice(0, 24)}...`);

  console.log("[PunishProvider] SMS#2 with x5sec -> grid punishUrl");
  const s2 = await sendSmsForPunish(root, { phone, cookies, smsOpts: session.smsOpts, label: "SMS#2" });
  if (s2.smsToken && !s2.punishUrl) {
    throw new Error("SMS#2 returned smsToken directly; no grid punishUrl this round");
  }

  const punishUrl = s2.punishUrl || s1.punishUrl;
  if (!punishUrl) throw new Error("SMS#2 did not return grid punishUrl");
  return { punishUrl, cookies, phone, x5sec };
}

module.exports = { getGridPunishUrl };
