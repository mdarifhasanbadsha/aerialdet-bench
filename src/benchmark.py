"""AerialDet Bench — small-object detection under real-world conditions.

Experiments
  A. capacity : yolov8n / s / m trained identically, evaluated by object size
  B. tiling   : does sliced inference recover what capacity cannot?
  C. corrupt  : blur / noise / jpeg / low-light robustness, by object size

Usage
  python benchmark.py train    --models yolov8n yolov8s yolov8m --epochs 40
  python benchmark.py size     --weights outputs/yolov8n/weights/best.pt
  python benchmark.py tiled    --weights outputs/yolov8n/weights/best.pt
  python benchmark.py corrupt  --weights outputs/yolov8n/weights/best.pt
"""
import argparse
import glob
import json
import os
import time

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = "/data/hs/projects/aerialdet"
DATA = f"{ROOT}/data/visdrone"
ANN = f"{ROOT}/outputs/_ann"
CLASSES = ["pedestrian", "people", "bicycle", "car", "van", "truck",
           "tricycle", "awning-tricycle", "bus", "motor"]
os.makedirs(ANN, exist_ok=True)


# ----------------------------------------------------------------- data
def list_split(split="val"):
    imgs = sorted(glob.glob(f"{DATA}/{split}/images/*.jpg"))
    lbls = [f"{DATA}/{split}/labels/" + os.path.basename(p).replace(".jpg", ".txt")
            for p in imgs]
    return imgs, lbls


def build_gt(split="val", out=None):
    imgs, lbls = list_split(split)
    out = out or f"{ANN}/gt_{split}.json"
    if os.path.exists(out):
        return out
    images, annotations = [], []
    ann_id = 0
    for img_id, (ip, lp) in enumerate(zip(imgs, lbls), start=1):
        with Image.open(ip) as im:
            W, H = im.size
        images.append({"id": img_id, "file_name": os.path.basename(ip),
                       "width": W, "height": H})
        if not os.path.exists(lp):
            continue
        with open(lp) as f:
            for line in f:
                p = line.split()
                if len(p) < 5:
                    continue
                c = int(float(p[0]))
                xc, yc, w, h = map(float, p[1:5])
                bw, bh = w * W, h * H
                x1 = (xc * W) - bw / 2
                y1 = (yc * H) - bh / 2
                ann_id += 1
                annotations.append({
                    "id": ann_id, "image_id": img_id, "category_id": c + 1,
                    "bbox": [x1, y1, bw, bh], "area": bw * bh, "iscrowd": 0,
                })
    data = {"images": images, "annotations": annotations,
            "categories": [{"id": i + 1, "name": n} for i, n in enumerate(CLASSES)]}
    with open(out, "w") as f:
        json.dump(data, f)
    print(f"GT: {len(images)} images, {len(annotations)} boxes")
    return out


def build_dt(preds, out):
    anns, i = [], 0
    for img_id, boxes in preds.items():
        for (x, y, w, h, score, cls) in boxes:
            i += 1
            anns.append({"id": i, "image_id": img_id,
                         "category_id": int(cls) + 1,
                         "bbox": [float(x), float(y), float(w), float(h)],
                         "area": float(max(w, 1) * max(h, 1)),
                         "score": float(score)})
    with open(out, "w") as f:
        json.dump(anns, f)
    return out


# ----------------------------------------------------------------- eval
def coco_ap(gt_path, dt_path):
    """Default COCOeval already yields per-size buckets.

    stats: 0 AP, 1 AP50, 2 AP75, 3 AP_small, 4 AP_medium, 5 AP_large
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if not os.path.exists(dt_path):
        return None
    if not json.load(open(dt_path)):
        return None

    import contextlib
    import io

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gt = COCO(gt_path)
        dt = gt.loadRes(dt_path)
        ev = COCOeval(gt, dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        stats = list(ev.stats)

    def g(i):
        v = stats[i]
        return round(float(v), 4) if v > -1 else 0.0

    return {"AP": g(0), "AP50": g(1), "AP75": g(2),
            "AP_small": g(3), "AP_medium": g(4), "AP_large": g(5)}


def score_gt(gt):
    """Report how many GT boxes fall in each size bucket (context for the table)."""
    d = json.load(open(gt))
    areas = [a["area"] for a in d["annotations"]]
    n = len(areas)
    sm = sum(1 for a in areas if a < 32 ** 2)
    me = sum(1 for a in areas if 32 ** 2 <= a < 96 ** 2)
    lg = n - sm - me
    return {"n": n, "small": sm, "medium": me, "large": lg}


def predict_all(model, imgs, conf=0.001, imgsz=640, device=0):
    out = {}
    for img_id, p in enumerate(imgs, start=1):
        r = model.predict(p, conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
        b = r.boxes
        boxes = []
        if b is not None and len(b):
            for (x1, y1, x2, y2), s, c in zip(b.xyxy.cpu().numpy(),
                                              b.conf.cpu().numpy(),
                                              b.cls.cpu().numpy()):
                boxes.append((x1, y1, x2 - x1, y2 - y1, s, c))
        out[img_id] = boxes
    return out


def fmt(res):
    if not res:
        return "  (no detections)"
    return (f"AP50={res['AP50']:.4f}  AP={res['AP']:.4f}  "
            f"small={res['AP_small']:.4f}  med={res['AP_medium']:.4f}  "
            f"large={res['AP_large']:.4f}")


def model_tag(weights):
    """outputs/yolov8n/weights/best.pt -> yolov8n"""
    return os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(weights))))


# ----------------------------------------------------------------- tiling
def tiled_predict(model, imgs, tile=512, overlap=128, conf=0.05, device=0):
    from torchvision.ops import nms

    step = tile - overlap
    out = {}
    for img_id, p in enumerate(imgs, start=1):
        img = cv2.imread(p)
        H, W = img.shape[:2]
        tiles, offs = [], []
        for y in range(0, max(H - tile, 0) + 1, step):
            for x in range(0, max(W - tile, 0) + 1, step):
                crop = img[y:y + tile, x:x + tile]
                if crop.shape[0] < 16 or crop.shape[1] < 16:
                    continue
                tiles.append(crop)
                offs.append((x, y))
        if not tiles:
            out[img_id] = []
            continue
        results = model.predict(tiles, conf=conf, imgsz=tile, device=device, verbose=False)
        bxs, scs, cls_ = [], [], []
        for r, (ox, oy) in zip(results, offs):
            b = r.boxes
            if b is None or not len(b):
                continue
            for (x1, y1, x2, y2), s, c in zip(b.xyxy.cpu().numpy(),
                                              b.conf.cpu().numpy(),
                                              b.cls.cpu().numpy()):
                bxs.append([x1 + ox, y1 + oy, x2 + ox, y2 + oy])
                scs.append(float(s))
                cls_.append(int(c))
        if not bxs:
            out[img_id] = []
            continue
        bt = torch.tensor(bxs, dtype=torch.float32)
        st = torch.tensor(scs, dtype=torch.float32)
        keep = nms(bt, st, 0.5).tolist()
        out[img_id] = [(bt[i, 0].item(), bt[i, 1].item(),
                        (bt[i, 2] - bt[i, 0]).item(),
                        (bt[i, 3] - bt[i, 1]).item(),
                        scs[i], cls_[i]) for i in keep]
    return out


# -------------------------------------------------------------- corruption
def corrupt(img, kind, level):
    if kind == "blur":
        k = 2 * level + 1
        return cv2.GaussianBlur(img, (k, k), 0)
    if kind == "noise":
        n = np.random.normal(0, 8 * level, img.shape).astype(np.int16)
        return np.clip(img.astype(np.int16) + n, 0, 255).astype(np.uint8)
    if kind == "jpeg":
        q = max(10, 95 - 20 * level)
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        return cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else img
    if kind == "dark":
        return np.clip(img.astype(np.float32) * (1.0 - 0.25 * level), 0, 255).astype(np.uint8)
    return img


def predict_corrupt(model, imgs, kind, level, conf=0.001, imgsz=640, device=0):
    out = {}
    for img_id, p in enumerate(imgs, start=1):
        img = corrupt(cv2.imread(p), kind, level)
        r = model.predict(img, conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
        b = r.boxes
        boxes = []
        if b is not None and len(b):
            for (x1, y1, x2, y2), s, c in zip(b.xyxy.cpu().numpy(),
                                              b.conf.cpu().numpy(),
                                              b.cls.cpu().numpy()):
                boxes.append((x1, y1, x2 - x1, y2 - y1, s, c))
        out[img_id] = boxes
    return out


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "size", "tiled", "corrupt", "gt"])
    ap.add_argument("--models", nargs="+", default=["yolov8n", "yolov8s", "yolov8m"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--out", default=f"{ROOT}/outputs/results.json")
    args = ap.parse_args()

    from ultralytics import YOLO

    if args.cmd == "gt":
        gt = build_gt("val")
        print(json.dumps(score_gt(gt), indent=2))

    elif args.cmd == "train":
        results = {}
        if os.path.exists(args.out):
            results = json.load(open(args.out))
        for m in args.models:
            if m in results and results[m].get("size_ap"):
                print(f"skip {m} (already done)")
                continue
            print(f"\n===== training {m} =====", flush=True)
            t0 = time.time()
            YOLO(f"{ROOT}/weights/{m}.pt").train(
                data=f"{ROOT}/data.yaml", epochs=args.epochs, imgsz=args.imgsz,
                batch=args.batch, device=0, workers=2, seed=0,
                project=f"{ROOT}/outputs", name=m, exist_ok=True, plots=True)
            best = f"{ROOT}/outputs/{m}/weights/best.pt"
            res = eval_clean(YOLO(best), m)
            results[m] = {"size_ap": res, "train_min": round((time.time() - t0) / 60, 1)}
            with open(args.out, "w") as f:
                json.dump(results, f, indent=2)
            print(f"  {m}: {fmt(res)}", flush=True)
        print("\nDONE train")

    elif args.cmd == "size":
        gt = build_gt("val")
        imgs, _ = list_split("val")
        preds = predict_all(YOLO(args.weights), imgs)
        dt = build_dt(preds, f"{ANN}/dt_{model_tag(args.weights)}_size.json")
        res = coco_ap(gt, dt)
        os.remove(dt)
        print(fmt(res))

    elif args.cmd == "tiled":
        gt = build_gt("val")
        imgs, _ = list_split("val")
        model = YOLO(args.weights)
        t0 = time.time()
        preds = tiled_predict(model, imgs)
        dt = build_dt(preds, f"{ANN}/dt_{model_tag(args.weights)}_tiled.json")
        res = coco_ap(gt, dt)
        os.remove(dt)
        print("tiled:", fmt(res), f"({time.time()-t0:.0f}s)")

    elif args.cmd == "corrupt":
        gt = build_gt("val")
        imgs, _ = list_split("val")
        model = YOLO(args.weights)
        tag = model_tag(args.weights)
        for kind in ["blur", "noise", "jpeg", "dark"]:
            for level in [1, 2]:
                preds = predict_corrupt(model, imgs, kind, level)
                dt = build_dt(preds, f"{ANN}/dt_{tag}_{kind}{level}.json")
                res = coco_ap(gt, dt)
                os.remove(dt)
                print(f"  {kind}{level}: {fmt(res)}", flush=True)


def eval_clean(model, tag):
    gt = build_gt("val")
    imgs, _ = list_split("val")
    preds = predict_all(model, imgs)
    dt = build_dt(preds, f"{ANN}/dt_val_{tag}.json")
    return coco_ap(gt, dt)


if __name__ == "__main__":
    main()
