"use strict";

const fs = require("fs");
const path = require("path");
const { assemble, cleanQuestion } = require("./image_assembler.cjs");

function ensureDir(dir) {
  fs.mkdirSync(dir, { recursive: true });
}

function writeJson(file, data) {
  ensureDir(path.dirname(file));
  fs.writeFileSync(file, JSON.stringify(data, null, 2), "utf8");
}

function safeName(value) {
  return String(value == null ? "" : value).replace(/[^a-zA-Z0-9._-]+/g, "_").slice(0, 120) || "unknown";
}

function relPath(fromDir, file) {
  return path.relative(fromDir, file).split(path.sep).join("/");
}

function getMapValue(map, key) {
  return map?.get?.(key) ?? map?.[key];
}

async function writeSample(parsed, decryptedMap, options = {}) {
  const outputRoot = path.resolve(options.outputRoot || path.join(__dirname, "..", "output"));
  const sampleId = parsed.sampleId;
  const rawDir = path.join(outputRoot, "raw");
  const imagesDir = path.join(outputRoot, "images", sampleId);
  const assembledDir = path.join(outputRoot, "assembled");
  const labelsDir = path.join(outputRoot, "labels");

  ensureDir(rawDir);
  ensureDir(imagesDir);
  ensureDir(assembledDir);
  ensureDir(labelsDir);

  const rawPath = path.join(rawDir, `${sampleId}.json`);
  const rawRecord = {
    sampleId,
    sourceType: parsed.sourceType,
    sourceUrl: parsed.sourceUrl,
    punishUrl: parsed.punishUrl,
    images: parsed.images,
    encryptToken: parsed.encryptToken,
    createdAt: parsed.createdAt,
    body: parsed.rawBody,
  };
  writeJson(rawPath, rawRecord);

  const questionBuf = getMapValue(decryptedMap, "question");
  let questionPath = "";
  let questionRawPath = "";
  if (questionBuf) {
    const abs = path.join(imagesDir, "question.webp");
    fs.writeFileSync(abs, questionBuf);
    questionPath = relPath(outputRoot, abs);

    const rawAbs = path.join(imagesDir, "question_raw.png");
    const cleanBuf = await cleanQuestion(questionBuf);
    fs.writeFileSync(rawAbs, cleanBuf);
    questionRawPath = relPath(outputRoot, rawAbs);
  }

  const gridImages = [];
  for (const meta of parsed.images) {
    const index = meta.index;
    const imageId = meta.imageId;
    const buf = getMapValue(decryptedMap, `grid_${index}`) || (imageId ? getMapValue(decryptedMap, imageId) : null);
    if (!buf) {
      gridImages.push({ index, imageId, path: "", missing: true });
      continue;
    }
    const filename = `grid_${index}_${safeName(imageId)}.webp`;
    const abs = path.join(imagesDir, filename);
    fs.writeFileSync(abs, buf);
    gridImages.push({ index, imageId, path: relPath(outputRoot, abs) });
  }

  const assembledBuf = await assemble(parsed.data, decryptedMap);
  const assembledPathAbs = path.join(assembledDir, `${sampleId}.png`);
  fs.writeFileSync(assembledPathAbs, assembledBuf);

  const label = {
    sampleId,
    sourceType: parsed.sourceType,
    sourceUrl: parsed.sourceUrl,
    punishUrl: parsed.punishUrl,
    questionImage: questionPath,
    questionRawImage: questionRawPath,
    gridImages,
    assembledImage: relPath(outputRoot, assembledPathAbs),
    questionDescription: "",
    objects: [],
    yoloAnnotations: [],
    createdAt: parsed.createdAt,
  };
  const labelPath = path.join(labelsDir, `${sampleId}.json`);
  writeJson(labelPath, label);

  const missingGridImages = gridImages.filter((x) => x.missing).length;
  return {
    sampleId,
    outputRoot,
    rawPath,
    imagesDir,
    questionPath: questionPath ? path.join(outputRoot, questionPath) : "",
    questionRawPath: questionRawPath ? path.join(outputRoot, questionRawPath) : "",
    gridImageCount: gridImages.length - missingGridImages,
    missingGridImages,
    assembledPath: assembledPathAbs,
    labelPath,
    decryptErrors: decryptedMap.decryptErrors || [],
  };
}

module.exports = { ensureDir, writeJson, writeSample };
