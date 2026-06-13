"use strict";

const crypto = require("crypto");

function nowIso() {
  return new Date().toISOString();
}

function makeSampleId(prefix = "grid") {
  const ts = new Date().toISOString().replace(/[-:.TZ]/g, "").slice(0, 14);
  return `${prefix}_${ts}_${crypto.randomBytes(4).toString("hex")}`;
}

function unwrapBody(input) {
  if (typeof input === "string") return JSON.parse(input);
  if (Buffer.isBuffer(input)) return JSON.parse(input.toString("utf8"));
  return input;
}

function extractGridData(raw) {
  const body = unwrapBody(raw);
  if (!body || typeof body !== "object") {
    throw new Error("response body must be an object");
  }

  // Common forms:
  // 1) raw gridClickGet payload: { images, questionText, encryptToken }
  // 2) API wrapper: { code, data: { images, questionText, encryptToken } }
  // 3) log wrapper: { url, body: ... }
  const candidate = body.body ? unwrapBody(body.body) : body;
  const data = candidate?.data?.images ? candidate.data : candidate;

  if (!data || !Array.isArray(data.images) || data.images.length === 0) {
    throw new Error("not a gridClickGet-style response: missing data.images/images");
  }

  const missingContent = data.images.filter((img) => !img || !img.content);
  if (missingContent.length > 0) {
    throw new Error(`grid images missing content: ${missingContent.length}/${data.images.length}`);
  }

  return { body, candidate, data };
}

function normalizeImageMeta(images) {
  return images.map((img, pos) => ({
    imageId: img.imageId == null ? "" : String(img.imageId),
    index: Number.isFinite(Number(img.index)) ? Number(img.index) : pos,
  }));
}

function parseGridClickResponse(raw, options = {}) {
  const { body, candidate, data } = extractGridData(raw);
  const createdAt = options.createdAt || nowIso();
  const sourceUrl = options.sourceUrl || body.url || candidate.url || "";
  const sampleId = options.sampleId || makeSampleId(options.samplePrefix || "grid");
  const sourceType = options.sourceType || inferSourceType(sourceUrl, data) || "generic-grid";

  return {
    sampleId,
    sourceType,
    sourceUrl,
    punishUrl: options.punishUrl || "",
    createdAt,
    rawBody: body,
    data,
    images: normalizeImageMeta(data.images),
    encryptToken: data.encryptToken || "",
  };
}

function inferSourceType(sourceUrl, data) {
  const u = String(sourceUrl || "").toLowerCase();
  if (u.includes("gridclick") || data?.encryptToken) return "baxia-grid";
  return "generic-grid";
}

function isGridClickGetUrl(url) {
  return /gridClickGet/i.test(String(url || ""));
}

module.exports = {
  nowIso,
  makeSampleId,
  unwrapBody,
  extractGridData,
  parseGridClickResponse,
  isGridClickGetUrl,
};
