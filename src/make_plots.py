import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/data/hs/projects/aerialdet"
OUT = f"{ROOT}/outputs/figs"
os.makedirs(OUT, exist_ok=True)

tr = json.load(open(f"{ROOT}/outputs/results.json"))
ph = json.load(open(f"{ROOT}/outputs/phaseC.json"))

MODELS = ["yolov8n", "yolov8s", "yolov8m"]
PARAMS = {"yolov8n": 3.1, "yolov8s": 11.1, "yolov8m": 25.9}
SIZES = [320, 480, 640, 800, 960]
COL = {"yolov8n": "#1f77b4", "yolov8s": "#ff7f0e", "yolov8m": "#2ca02c"}

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})

# ---- Fig 1: AP_small vs resolution
fig, ax = plt.subplots(figsize=(7, 4.3))
for m in MODELS:
    ys = [ph[m]["resolution"][str(s)]["AP_small"] for s in SIZES]
    ax.plot(SIZES, ys, "o-", color=COL[m], lw=2, label=m, ms=6)
ax.set_xlabel("Inference resolution (px)")
ax.set_ylabel("AP$_{small}$")
ax.set_title("Small-object AP is resolution-limited")
ax.legend()
fig.tight_layout()
fig.savefig(f"{OUT}/fig1_ap_small_vs_resolution.png", dpi=170)
plt.close(fig)

# ---- Fig 2: the trade-off (AP_small up, AP_large down) for yolov8n
fig, ax = plt.subplots(figsize=(7, 4.3))
sm = [ph["yolov8n"]["resolution"][str(s)]["AP_small"] for s in SIZES]
lg = [ph["yolov8n"]["resolution"][str(s)]["AP_large"] for s in SIZES]
ax.plot(SIZES, sm, "o-", color="#1f77b4", lw=2, label="AP$_{small}$")
ax.plot(SIZES, lg, "s-", color="#d62728", lw=2, label="AP$_{large}$")
ax.set_xlabel("Inference resolution (px)")
ax.set_ylabel("AP")
ax.set_title("yolov8n: resolution trades large objects for small ones")
ax.legend()
fig.tight_layout()
fig.savefig(f"{OUT}/fig2_tradeoff.png", dpi=170)
plt.close(fig)

# ---- Fig 3: the headline comparison
cfgs = [("yolov8n", 640, "v8n@640"), ("yolov8n", 960, "v8n@960"),
        ("yolov8s", 640, "v8s@640"), ("yolov8s", 960, "v8s@960"),
        ("yolov8m", 640, "v8m@640"), ("yolov8m", 960, "v8m@960")]
labels, vals, cols = [], [], []
for m, s, lab in cfgs:
    v = ph[m]["resolution"][str(s)]["AP_small"]
    labels.append(f"{lab}\n{PARAMS[m]}M")
    vals.append(v)
    cols.append(COL[m] if s == 640 else "#8c8c8c")
fig, ax = plt.subplots(figsize=(8, 4.3))
bars = ax.bar(range(len(vals)), vals, color=cols)
for i, v in enumerate(vals):
    ax.text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=8.5)
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, fontsize=8.5)
ax.set_ylabel("AP$_{small}$")
ax.set_title("Resolution beats capacity: small models at high res win")
ax.set_ylim(0, max(vals) * 1.18)
fig.tight_layout()
fig.savefig(f"{OUT}/fig3_resolution_vs_capacity.png", dpi=170)
plt.close(fig)

# ---- Fig 4: corruption
KINDS = ["blur1", "blur2", "noise1", "noise2", "jpeg1", "jpeg2", "dark1", "dark2"]
fig, ax = plt.subplots(figsize=(8.5, 4.3))
w = 0.26
for i, m in enumerate(MODELS):
    ys = [ph[m]["corruption"][k]["AP50"] for k in KINDS]
    ax.bar([x + i * w for x in range(len(KINDS))], ys, w, label=m, color=COL[m])
    clean = tr[m]["size_ap"]["AP50"]
    ax.axhline(clean, color=COL[m], ls="--", lw=1, alpha=0.6)
ax.set_xticks([x + w for x in range(len(KINDS))])
ax.set_xticklabels(KINDS, fontsize=8.5)
ax.set_ylabel("AP50")
ax.set_title("Corruption robustness (dashed = clean baseline)")
ax.legend()
fig.tight_layout()
fig.savefig(f"{OUT}/fig4_corruption.png", dpi=170)
plt.close(fig)

# ---- Fig 5: capacity
fig, ax = plt.subplots(figsize=(7, 4.0))
xs = [PARAMS[m] for m in MODELS]
ys = [tr[m]["size_ap"]["AP_small"] for m in MODELS]
ax.plot(xs, ys, "o-", color="#1f77b4", lw=2, ms=8)
for m, x, y in zip(MODELS, xs, ys):
    ax.annotate(m, (x, y), textcoords="offset points", xytext=(6, -12), fontsize=9)
ax.set_xlabel("Parameters (M)")
ax.set_ylabel("AP$_{small}$")
ax.set_title("Capacity gains are real but diminishing")
fig.tight_layout()
fig.savefig(f"{OUT}/fig5_capacity.png", dpi=170)
plt.close(fig)

print("saved:")
for f in sorted(os.listdir(OUT)):
    print(" ", f, os.path.getsize(os.path.join(OUT, f)))
