"use strict";

/**
 * Generic grid CAPTCHA image assembler.
 *
 * Reference source: /Users/zest/myworks/youku-client/utils/image_assembler.cjs
 * Keeps the proven question-image left/right fold-overlap handling.
 */

const { createCanvas, Image: CanvasImage } = require("canvas");
const sharp = require("sharp");

const CELL = 117;
const GAP = 2;
const TOTAL_W = 375;

async function toPng(buf) {
  if (!buf || buf.length < 500) return buf;
  if (buf[0] === 0x52 && buf[1] === 0x49) return sharp(buf).png().toBuffer();
  return buf;
}

async function enhanceCell(buf) {
  let pngBuf = buf;
  if (buf[0] === 0x52 && buf[1] === 0x49) pngBuf = await sharp(buf).png().toBuffer();
  const meta = await sharp(pngBuf).metadata();
  return sharp(pngBuf)
    .resize({ width: Math.round((meta.width || CELL) * 3), height: Math.round((meta.height || CELL) * 3), kernel: "lanczos3" })
    .sharpen({ sigma: 1.5, m1: 1.0, m2: 0.5 })
    .png()
    .toBuffer();
}

async function cleanQuestion(questionBuf) {
  const png = await sharp(questionBuf).png().toBuffer();
  const meta = await sharp(png).metadata();
  const qImgW = meta.width || 0;
  const qImgH = meta.height || 0;
  if (qImgW < 2 || qImgH < 1) throw new Error(`invalid question size ${qImgW}x${qImgH}`);

  const dispW = Math.floor(qImgW / 2);
  const dispH = qImgH;
  const left = await sharp(png)
    .extract({ left: 0, top: 0, width: dispW, height: dispH })
    .ensureAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });
  const right = await sharp(png)
    .extract({ left: dispW, top: 0, width: qImgW - dispW, height: dispH })
    .resize(dispW, dispH)
    .ensureAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });

  const blended = Buffer.alloc(left.data.length);
  for (let i = 0; i < left.data.length; i++) {
    blended[i] = Math.round(left.data[i] * 0.5 + right.data[i] * 0.5);
  }
  return sharp(blended, { raw: { width: dispW, height: dispH, channels: 4 } })
    .png()
    .toBuffer();
}

async function drawCell(ctx, x, y, size, buf, label) {
  ctx.fillStyle = "#f5f5f5";
  ctx.fillRect(x, y, size, size);
  if (buf && buf.length > 500) {
    try {
      const enhanced = await enhanceCell(buf);
      const img = new CanvasImage();
      img.src = enhanced;
      const s = Math.min(size / img.width, size / img.height);
      const dw = Math.round(img.width * s), dh = Math.round(img.height * s);
      ctx.drawImage(img, x + Math.round((size - dw) / 2), y + Math.round((size - dh) / 2), dw, dh);
    } catch (_) {
      ctx.fillStyle = "#ff6a00";
      ctx.font = `bold ${Math.floor(size * 0.22)}px sans-serif`;
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText("[" + label + "]", x + size / 2, y + size / 2);
    }
  } else {
    ctx.fillStyle = "#ff6a00";
    ctx.font = `bold ${Math.floor(size * 0.22)}px sans-serif`;
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText("[" + label + "]", x + size / 2, y + size / 2);
  }
  ctx.strokeStyle = "#e0e0e0"; ctx.lineWidth = 1;
  ctx.strokeRect(x, y, size, size);
}

async function assemble(apiData, decryptedMap) {
  const get = (k) => decryptedMap?.get?.(k) ?? decryptedMap?.[k];
  const questionBuf = get("question") || null;
  const question = questionBuf ? await cleanQuestion(questionBuf).catch(() => toPng(questionBuf)) : null;

  const gridW = 3 * CELL + 2 * GAP;
  let qH = 0;
  const qMeta = question ? await sharp(question).metadata() : null;
  const qImgW = qMeta?.width || 0;
  const qImgH = qMeta?.height || 0;

  if (qImgW > 0) {
    const maxW = TOTAL_W - 40;
    const s = Math.min(maxW / qImgW, 1);
    qH = Math.round(qImgH * s) + 8;
  } else {
    qH = 48;
  }

  const totalH = qH + 8 + 3 * CELL + 2 * GAP + 8;
  const canvas = createCanvas(TOTAL_W, totalH);
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, TOTAL_W, totalH);

  let y = 8;

  if (question && qImgW > 0) {
    const s = Math.min((TOTAL_W - 40) / qImgW, 1);
    const drawW = Math.round(qImgW * s), drawH = Math.round(qImgH * s);
    const qImg = new CanvasImage();
    qImg.src = question;
    const qx = Math.round((TOTAL_W - drawW) / 2);
    ctx.strokeStyle = "#000"; ctx.lineWidth = 1;
    ctx.strokeRect(qx - 1, y - 1, drawW + 2, drawH + 2);
    ctx.drawImage(qImg, qx, y, drawW, drawH);
    y += drawH + 8;
  } else {
    y += qH;
  }

  y += 4;

  const gridX0 = Math.round((TOTAL_W - gridW) / 2);
  for (let i = 0; i < 9; i++) {
    const row = Math.floor(i / 3), col = i % 3;
    await drawCell(ctx, gridX0 + col * (CELL + GAP), y + row * (CELL + GAP), CELL, get("grid_" + i), i + 1);
  }

  return canvas.toBuffer("image/png");
}

module.exports = { CELL, GAP, TOTAL_W, cleanQuestion, assemble };
