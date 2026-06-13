#!/usr/bin/env python3
# coding: utf-8
"""Run a condition-aware tile model on a grid tile index.

The output contains model candidate selections only. It is not a human-confirmed
label file and it does not create bbox or YOLO annotations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

PROJECT = Path("/Users/zest/myworks/AntiCAP")
DEFAULT_INDEX = PROJECT / "work/grid_tile_recognition/tile_index.json"
DEFAULT_MODEL = PROJECT / "work/grid_tile_recognition/model_v1/best.pt"
DEFAULT_OUT = PROJECT / "work/grid_tile_recognition/model_v1_predictions.json"


def encode_rule(parsed: dict, meta: dict) -> torch.Tensor:
    dataset_meta = meta.get("datasetMeta", meta)
    objects = dataset_meta["objects"]
    colors = dataset_meta["colors"]
    operators = dataset_meta["operators"]
    obj = parsed.get("object")
    color = parsed.get("color")
    op = parsed.get("operator")
    count = int(parsed.get("count") or 0)
    vec = []
    vec += [1.0 if obj == x else 0.0 for x in objects]
    vec += [1.0 if color == x else 0.0 for x in colors]
    vec += [1.0 if op == x else 0.0 for x in operators]
    vec += [count / 9.0, 1.0 if color else 0.0]
    return torch.tensor(vec, dtype=torch.float32)


class ConditionModel(nn.Module):
    def __init__(self, rule_dim: int):
        super().__init__()
        base = models.mobilenet_v3_small(weights=None)
        feat_dim = base.classifier[0].in_features
        base.classifier = nn.Identity()
        self.image = base
        self.head = nn.Sequential(
            nn.Linear(feat_dim + rule_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
        )

    def forward(self, x, rule):
        return self.head(torch.cat([self.image(x), rule], dim=1)).squeeze(1)


def choose_device(name: str) -> torch.device:
    if name == "auto":
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict condition-aware tile positives on a grid tile index")
    parser.add_argument("--index", default=str(DEFAULT_INDEX))
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = choose_device(args.device)
    ckpt = torch.load(args.model, map_location=device)
    meta = ckpt["meta"]
    rule_dim = int(meta.get("ruleVectorSize") or meta.get("datasetMeta", {}).get("ruleVectorSize"))
    model = ConditionModel(rule_dim).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    tf = transforms.Compose(
        [
            transforms.Resize((meta["image_size"], meta["image_size"])),
            transforms.ToTensor(),
            transforms.Normalize(meta["normalize_mean"], meta["normalize_std"]),
        ]
    )
    index = json.loads(Path(args.index).read_text(encoding="utf-8"))
    result = {
        "kind": "grid_tile_condition_model_predictions",
        "version": 1,
        "source": "local_condition_model_candidate",
        "confirmed": False,
        "labelSemantics": "binary_tile_satisfies_full_question_rule",
        "modelPath": str(Path(args.model).resolve()),
        "indexPath": str(Path(args.index).resolve()),
        "threshold": args.threshold,
        "samples": {},
        "stats": {},
    }
    pos_total = 0
    with torch.no_grad():
        for sample_id, sample in sorted(index.get("samples", {}).items()):
            rule = encode_rule(sample.get("parsedQuestion", {}), meta).unsqueeze(0).to(device)
            tile_predictions = []
            selected = []
            for tile in sample.get("tiles", []):
                img = tf(Image.open(tile["path"]).convert("RGB")).unsqueeze(0).to(device)
                prob = float(torch.sigmoid(model(img, rule)).detach().cpu()[0])
                item = {
                    "tileNumber": tile["tileNumber"],
                    "tileIndex": tile["tileIndex"],
                    "imageId": tile["imageId"],
                    "path": tile["path"],
                    "score": prob,
                    "predictedPositive": prob >= args.threshold,
                }
                tile_predictions.append(item)
                if item["predictedPositive"]:
                    selected.append(tile["tileNumber"])
            pos_total += len(selected)
            result["samples"][sample_id] = {
                "sampleId": sample_id,
                "questionDescription": sample.get("questionDescription", ""),
                "parsedQuestion": sample.get("parsedQuestion", {}),
                "selectedTiles": selected,
                "tilePredictions": tile_predictions,
            }
    result["stats"] = {
        "totalSamples": len(result["samples"]),
        "totalSelectedTiles": pos_total,
        "avgSelectedPerSample": pos_total / max(1, len(result["samples"])),
    }
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(out)
    print(json.dumps(result["stats"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
