"""Phase C — resolution ablation + corruption robustness, saved to JSON.

Replaces the invalid tiling experiment: this VisDrone set is already cropped to
640 px, so slicing it further is degenerate. Resolution ablation tests the same
underlying hypothesis (are small objects resolution-limited?) without confounds.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import benchmark as b  # noqa: E402
from ultralytics import YOLO  # noqa: E402

ROOT = b.ROOT
MODELS = ["yolov8n", "yolov8s", "yolov8m"]
SIZES = [320, 480, 640, 800, 960]
CORRUPTIONS = [("blur", 1), ("blur", 2), ("noise", 1), ("noise", 2),
               ("jpeg", 1), ("jpeg", 2), ("dark", 1), ("dark", 2)]

OUT = f"{ROOT}/outputs/phaseC.json"
results = json.load(open(OUT)) if os.path.exists(OUT) else {}

gt = b.build_gt("val")
imgs, _ = b.list_split("val")
print(f"val images: {len(imgs)}", flush=True)

for m in MODELS:
    W = f"{ROOT}/outputs/{m}/weights/best.pt"
    if not os.path.exists(W):
        print(f"missing {W}", flush=True)
        continue
    results.setdefault(m, {})
    model = YOLO(W)

    # ---- resolution ablation
    if "resolution" not in results[m]:
        print(f"\n===== {m}: resolution ablation =====", flush=True)
        res = {}
        for s in SIZES:
            t0 = time.time()
            preds = b.predict_all(model, imgs, conf=0.001, imgsz=s)
            dt = b.build_dt(preds, f"{b.ANN}/dt_{m}_res{s}.json")
            r = b.coco_ap(gt, dt)
            os.remove(dt)
            res[str(s)] = r
            print(f"  imgsz={s:4d}  {b.fmt(r)}  ({time.time()-t0:.0f}s)", flush=True)
            results[m]["resolution"] = res
            json.dump(results, open(OUT, "w"), indent=2)

    # ---- corruption
    if "corruption" not in results[m]:
        print(f"\n===== {m}: corruption =====", flush=True)
        cor = {}
        for kind, level in CORRUPTIONS:
            preds = b.predict_corrupt(model, imgs, kind, level)
            dt = b.build_dt(preds, f"{b.ANN}/dt_{m}_{kind}{level}.json")
            r = b.coco_ap(gt, dt)
            os.remove(dt)
            cor[f"{kind}{level}"] = r
            print(f"  {kind}{level:1d}  {b.fmt(r)}", flush=True)
            results[m]["corruption"] = cor
            json.dump(results, open(OUT, "w"), indent=2)

print("\nPHASE_C_DONE")
print(json.dumps(results, indent=2))
