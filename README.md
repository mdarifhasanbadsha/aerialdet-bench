# AerialDet Bench — small-object detection under real-world conditions

An empirical study of **what actually helps when objects are small**: model capacity, inference resolution, or robustness to image degradation.

Trained and evaluated on **VisDrone** (7,253 train / 507 val images, 10 classes, **81% of objects fall below 32×32 px**) on a single RTX 4060 Ti.

---

## The finding

> **Resolution beats capacity for small objects.**

| Config | Params | AP_small |
|---|---|---|
| yolov8n @ 640 | 3.1 M | 0.1471 |
| **yolov8n @ 960** | **3.1 M** | **0.1822** |
| yolov8s @ 640 | 11.1 M | 0.1779 |
| **yolov8s @ 960** | **11.1 M** | **0.2155** |
| yolov8m @ 640 | 25.9 M | 0.1992 |

`yolov8n@960` **matches** `yolov8s@640` with **3.6× fewer parameters**.
`yolov8s@960` **beats** `yolov8m@640` with **2.3× fewer parameters**.

![Resolution vs capacity](assets/fig3_resolution_vs_capacity.png)

Raising inference resolution from 320 → 960 improves `AP_small` by **3.3×** on the *same* model — whereas tripling the parameter count (n → m) improves it by only **+35%**.

---

## Experiment A — does capacity help small objects?

All models: 40 epochs, `imgsz=640`, `batch=16`, seed 0, identical data pipeline.

| Model | Params | AP | AP50 | AP75 | **AP_small** | AP_medium | AP_large |
|---|---|---|---|---|---|---|---|
| yolov8n | 3.1 M | 0.2013 | 0.3653 | 0.1908 | 0.1471 | 0.3415 | 0.5829 |
| yolov8s | 11.1 M | 0.2258 | 0.4048 | 0.2097 | 0.1779 | 0.3643 | 0.4861 |
| yolov8m | 25.9 M | 0.2461 | 0.4319 | 0.2374 | 0.1992 | 0.3863 | 0.5354 |

**Yes, but with diminishing returns.** `AP_small` rises 0.147 → 0.178 → 0.199 (+35% total), while the parameter count grows 8×.

![Capacity](assets/fig5_capacity.png)

Note `AP_large` is **non-monotonic** (0.583 → 0.486 → 0.535). With only 189 large instances in the val split, that dip is noise — a single-seed artefact, not a real regression.

---

## Experiment B — resolution ablation

`AP_small` by inference resolution:

| imgsz | yolov8n | yolov8s | yolov8m |
|---|---|---|---|
| 320 | 0.0544 | 0.0714 | 0.0890 |
| 480 | 0.1044 | 0.1374 | 0.1580 |
| 640 | 0.1471 | 0.1779 | 0.1992 |
| 800 | 0.1712 | 0.2032 | 0.2232 |
| 960 | **0.1822** | **0.2155** | **0.2348** |

![AP_small vs resolution](assets/fig1_ap_small_vs_resolution.png)

### But resolution is not free

`AP_large` moves the *other* way:

| imgsz | yolov8n | yolov8s | yolov8m |
|---|---|---|---|
| 320 | 0.5204 | 0.6109 | 0.5668 |
| 640 | **0.5829** | 0.4861 | 0.5354 |
| 960 | **0.3474** | 0.4069 | 0.3968 |

![Trade-off](assets/fig2_tradeoff.png)

For yolov8n, `AP_large` falls **40%** between 640 and 960 while `AP_small` gains 24%. High resolution **reallocates** the detector's effective scale range toward small objects — it does not simply improve everything.

**Practical implication:** inference resolution should be chosen from the *object-size distribution* of your data, not maximised. If your scenes contain both tiny and large objects, a single resolution will under-serve one of them — that is the case for tiling or multi-scale inference.

---

## Experiment C — robustness to image degradation

AP50 (and AP_small) under synthetic corruption, `imgsz=640`:

| Corruption | yolov8n | yolov8s | yolov8m |
|---|---|---|---|
| clean | 0.3653 / 0.1471 | 0.4048 / 0.1779 | 0.4319 / 0.1992 |
| blur ×1 | 0.3417 / 0.1364 | 0.3834 / 0.1638 | 0.4062 / 0.1866 |
| blur ×2 | 0.3074 / 0.1193 | 0.3409 / 0.1363 | 0.3662 / 0.1598 |
| noise ×1 | 0.3245 / 0.1276 | 0.3631 / 0.1585 | 0.3974 / 0.1822 |
| **noise ×2** | **0.2337 / 0.0896** | **0.2711 / 0.1121** | **0.2896 / 0.1299** |
| jpeg ×1 | 0.3651 / 0.1463 | 0.4043 / 0.1786 | 0.4290 / 0.1957 |
| jpeg ×2 | 0.3271 / 0.1258 | 0.3637 / 0.1502 | 0.3763 / 0.1586 |
| dark ×1 | 0.3631 / 0.1462 | 0.4066 / 0.1776 | 0.4331 / 0.1993 |
| dark ×2 | 0.3563 / 0.1409 | 0.4018 / 0.1755 | 0.4322 / 0.1975 |

![Corruption](assets/fig4_corruption.png)

**Damage ranking:** sensor noise (−36%) > blur (−16%) > JPEG (−10%) >> brightness (−0.7%).

Two things worth noting:

1. **Sensor noise is the dominant failure mode** — a realistic aerial-camera condition, unlike JPEG artefacts which barely matter at moderate compression.
2. **Capacity does not buy robustness.** All three models lose 33–36% under `noise×2`. For reference, going n → m gains +22% AP — so a single step up in noise wipes out the entire benefit of an 8× larger model.

---

## Reproducing

```bash
pip install ultralytics pycocotools matplotlib

# data: VisDrone YOLO format
#   https://www.kaggle.com/datasets/alexiss2/visdrone-yolo-640px

python src/benchmark.py train --models yolov8n yolov8s yolov8m --epochs 40
python src/experiments.py        # resolution ablation + corruption
python src/make_plots.py
```

`src/benchmark.py` builds the ground truth in COCO format and reports **size-stratified AP** (`AP_small` / `AP_medium` / `AP_large`) via `pycocotools.COCOeval`'s standard area buckets — plain mAP hides the entire effect this study is about.

Raw numbers: [`results/results.json`](results/results.json), [`results/phaseC.json`](results/phaseC.json).

---

## Limitations (read before citing)

- **Single seed, 40 epochs.** Differences under ~0.02 AP are not meaningful. Only the resolution trend (3× effect) is far outside the noise band.
- **Pre-cropped data.** This VisDrone variant is already tiled to 640 px; absolute object sizes reflect those crops, not the raw 2000×1500 drone frames. A full-resolution rerun would likely show *larger* resolution effects.
- **`AP_large` is fragile** — 189 instances in 507 images. Treat that column as directional only.
- **Corruption is synthetic** (Gaussian blur, Gaussian noise, JPEG, gamma-like darkening). Real aerial degradation also includes haze, motion blur and sensor artefacts.
- No statistical significance testing was performed.

---

## License

MIT
