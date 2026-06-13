"use strict";

/**
 * Generic grid CAPTCHA V0020 decryptor.
 *
 * Reference source: /Users/zest/myworks/youku-client/utils/v0020_decrypt.cjs
 * This module is intentionally site-neutral; it decrypts gridClick-style
 * image payloads where content/questionText are base64(4-byte header +
 * AES-128-CBC ciphertext) and plaintext is RIFF/WebP.
 */

const crypto = require("crypto");

const AES_KEY_HEX = "7204765b060ec53c193c85c3e2dc2898";
const DEFAULT_IV_HEX = "9a91dcdf69dcf52463dcb5f532b8d98b";

function _hex16(hex, name) {
  const buf = Buffer.from(hex || "", "hex");
  if (buf.length !== 16) {
    throw new Error(`${name} must be 16 bytes / 32 hex chars`);
  }
  return buf;
}

function _toBuffer(input) {
  return Buffer.isBuffer(input) ? input : Buffer.from(input, "base64");
}

function isRiffWebp(buf) {
  return (
    Buffer.isBuffer(buf) &&
    buf.length >= 12 &&
    buf[0] === 0x52 &&
    buf[1] === 0x49 &&
    buf[2] === 0x46 &&
    buf[3] === 0x46 &&
    buf[8] === 0x57 &&
    buf[9] === 0x45 &&
    buf[10] === 0x42 &&
    buf[11] === 0x50
  );
}

function trimRiffWebp(buf) {
  if (!isRiffWebp(buf)) throw new Error("decrypted payload is not RIFF/WebP");
  const riffSize = buf.readUInt32LE(4);
  const total = riffSize + 8;
  if (total > buf.length) {
    throw new Error("RIFF/WebP size exceeds decrypted payload");
  }
  return Buffer.from(buf.subarray(0, total));
}

function decryptOne(encryptedPayload, ivHex = DEFAULT_IV_HEX) {
  const encrypted = _toBuffer(encryptedPayload);
  if (encrypted.length % 16 !== 0) {
    throw new Error("encrypted payload length must be a multiple of 16 bytes");
  }

  const decipher = crypto.createDecipheriv(
    "aes-128-cbc",
    _hex16(AES_KEY_HEX, "AES key"),
    _hex16(ivHex, "AES-CBC IV"),
  );
  decipher.setAutoPadding(false);

  const plain = Buffer.concat([decipher.update(encrypted), decipher.final()]);
  return trimRiffWebp(plain);
}

function decryptContent(contentBase64, ivHex = DEFAULT_IV_HEX) {
  if (!contentBase64 || typeof contentBase64 !== "string") {
    throw new Error("contentBase64 must be a non-empty base64 string");
  }
  const raw = Buffer.from(contentBase64, "base64");
  if (raw.length <= 4) throw new Error("decoded content is too short");
  return decryptOne(raw.subarray(4), ivHex);
}

function decryptImages(gridClickData, ivHex = DEFAULT_IV_HEX) {
  const { images, questionText } = gridClickData || {};
  if (!Array.isArray(images) || images.length === 0) {
    throw new Error("No images in gridClickData");
  }

  const decrypted = new Map();
  const errors = [];

  for (const img of images) {
    if (!img || !img.content) continue;
    try {
      const webp = decryptContent(img.content, ivHex);
      if (img.imageId != null) decrypted.set(String(img.imageId), webp);
      if (img.index != null) decrypted.set(`grid_${img.index}`, webp);
    } catch (err) {
      errors.push({ index: img.index, imageId: img.imageId, error: err.message });
    }
  }

  if (questionText && questionText.length > 0) {
    try {
      decrypted.set("question", decryptContent(questionText, ivHex));
    } catch (err) {
      errors.push({ key: "question", error: err.message });
    }
  }

  Object.defineProperty(decrypted, "decryptErrors", {
    value: errors,
    enumerable: false,
  });
  return decrypted;
}

module.exports = {
  AES_KEY_HEX,
  DEFAULT_IV_HEX,
  decryptOne,
  decryptContent,
  decryptImages,
  isRiffWebp,
  trimRiffWebp,
};
