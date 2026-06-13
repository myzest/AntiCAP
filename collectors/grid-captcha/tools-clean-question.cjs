#!/usr/bin/env node
"use strict";

/**
 * Batch clean question.webp images by applying the same left/right overlap
 * logic used in lib/image_assembler.cjs, then write question_raw.png.
 *
 * Name follows user's request: question_raw.png is the cleaned/overlapped
 * question image for current samples.
 */

const fs = require("fs");
const path = require("path");
const { cleanQuestion } = require("./lib/image_assembler.cjs");

function parseArgs(argv) {
  const args = {
    outputRoot: path.resolve(__dirname, "output"),
    overwrite: false,
  };
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    const next = () => {
      if (i + 1 >= argv.length) throw new Error(`${a} requires a value`);
      return argv[++i];
    };
    if (a === "--output-root") args.outputRoot = path.resolve(next());
    else if (a === "--overwrite") args.overwrite = true;
    else if (a === "--help" || a === "-h") args.help = true;
    else throw new Error(`unknown argument: ${a}`);
  }
  return args;
}

function usage() {
  console.log(`Usage:
  node collectors/grid-captcha/tools-clean-question.cjs [--output-root DIR] [--overwrite]

Input:
  output/images/{sampleId}/question.webp

Output:
  output/images/{sampleId}/question_raw.png
`);
}

async function main() {
  const args = parseArgs(process.argv);
  if (args.help) {
    usage();
    return;
  }

  const imagesRoot = path.join(args.outputRoot, "images");
  if (!fs.existsSync(imagesRoot)) throw new Error(`images root not found: ${imagesRoot}`);
  const sampleDirs = fs.readdirSync(imagesRoot)
    .map((name) => path.join(imagesRoot, name))
    .filter((p) => fs.statSync(p).isDirectory());

  let ok = 0;
  let skipped = 0;
  let failed = 0;
  for (const dir of sampleDirs) {
    const input = path.join(dir, "question.webp");
    const output = path.join(dir, "question_raw.png");
    if (!fs.existsSync(input)) {
      skipped += 1;
      console.log(`[skip] missing ${input}`);
      continue;
    }
    if (fs.existsSync(output) && !args.overwrite) {
      skipped += 1;
      console.log(`[skip] exists ${output}`);
      continue;
    }
    try {
      const buf = fs.readFileSync(input);
      const clean = await cleanQuestion(buf);
      fs.writeFileSync(output, clean);
      ok += 1;
      console.log(`[ok] ${output}`);
    } catch (err) {
      failed += 1;
      console.error(`[fail] ${input}: ${err.message}`);
    }
  }

  console.log(`done ok=${ok} skipped=${skipped} failed=${failed}`);
  if (failed > 0) process.exitCode = 1;
}

main().catch((err) => {
  console.error(err.stack || err.message);
  process.exitCode = 1;
});
