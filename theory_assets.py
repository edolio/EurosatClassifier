"""Figures and numbers for the web app's "How it works" page (static/theory/), all from real data and models.

Run once after changing the dataset or the shipped models (needs the dataset and PyTorch):
    uv run --group roads theory_assets.py
Writes small PNGs (one pixel per tile pixel; the page enlarges them) and static/theory/theory.json.
"""
import json

import joblib
import numpy as np
import pandas as pd
import tifffile
import torch
from matplotlib import colormaps
from PIL import Image

from label_windows import EXCLUDED, OUT_CSV, SIZE, WATER, add_water_px, stretch
from prepare import BANDS, PROCESSED_DIR, PROJECT_DIR, data_root, features, find_root, nd
from train_labelled import predict_windows
from train_roads import predict_roads

OUT = PROJECT_DIR / "static" / "theory"
DEMO = "River_2031.tif"  # river, bridge, houses and gardens: every approach has something to show
SAMPLES = {"AnnualCrop": 67, "Forest": 23, "HerbaceousVegetation": 45, "Highway": 34, "Industrial": 56,
           "Pasture": 78, "PermanentCrop": 23, "Residential": 45, "River": 23, "SeaLake": 78}
# Wavelength order (B8A sits between B08 and B09; the file stores it last).
BY_WAVE = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12"]
INDEX_CMAPS = {"NDVI": "BrBG", "NDWI": "RdBu", "MNDWI": "RdBu", "NDBI": "PiYG_r", "NDMI": "BrBG"}
LIMIT = 0.8  # index colour scale: -0.8 .. +0.8


def save(arr, name):
    Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(OUT / f"{name}.png")


def gray(band):
    lo, hi = np.percentile(band, [2, 98])
    return (band - lo) / max(hi - lo, 1)


def index_maps(img):
    b = {n: img[..., BANDS.index(n)].astype(np.float32) for n in ("B03", "B04", "B08", "B11")}
    return {"NDVI": nd(b["B08"], b["B04"]), "NDWI": nd(b["B03"], b["B08"]), "MNDWI": nd(b["B03"], b["B11"]),
            "NDBI": nd(b["B11"], b["B08"]), "NDMI": nd(b["B08"], b["B11"])}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    root = find_root(data_root())
    for cls, k in SAMPLES.items():
        save(stretch(tifffile.imread(root / cls / f"{cls}_{k}.tif")), f"class_{cls}")

    img = tifffile.imread(root / DEMO.split("_")[0] / DEMO)
    save(stretch(img), "demo_rgb")
    for name in BANDS:
        save(gray(img[..., BANDS.index(name)].astype(float)), f"demo_{name}")
    for name, (r, g, b) in {"false": ("B08", "B04", "B03"), "swir": ("B12", "B08", "B04")}.items():
        save(np.dstack([gray(img[..., BANDS.index(x)].astype(float)) for x in (r, g, b)]), f"demo_{name}")
    idx = index_maps(img)
    for name, v in idx.items():
        save(colormaps[INDEX_CMAPS[name]]((v + LIMIT) / (2 * LIMIT))[..., :3], f"demo_{name}")

    # Approach 1: the whole tile.
    b1 = joblib.load(PROJECT_DIR / "models" / "model.joblib")
    f = pd.DataFrame([features(img)])[b1["features"]]
    p1 = b1["model"].predict_proba(f)[0]
    whole = sorted(zip(b1["model"].classes_, p1.round(3).tolist()), key=lambda t: -t[1])[:4]

    # Approach 2: windows. Image labels vs cleaned labels (window_labels.csv.gz) vs the model.
    wl = pd.read_csv(OUT_CSV)
    wl = add_water_px(wl[wl.file == DEMO], root).sort_values(["row", "col"])
    # The same rules as load_labelled: excluded classes and dry water labels are dropped.
    gone = wl.label.isin(EXCLUDED) | (wl.label.isin(WATER) & (wl.water_px == 0) & (wl.source != "human"))
    wl.loc[gone, "label"], wl.loc[gone, "source"] = None, "dropped"
    b2 = joblib.load(PROJECT_DIR / "models" / "labelled_window_model.joblib")
    grid, proba = predict_windows(b2, img)
    conf = proba.max(-1)
    windows = [{"r": int(w.row), "c": int(w.col), "label": w.label if w.source != "dropped" else None,
                "source": w.source, "water_px": int(w.water_px),
                "pred": str(grid[w.row, w.col]), "conf": round(float(conf[w.row, w.col]), 2)} for w in wl.itertuples()]

    # Approach 3: roads. OpenStreetMap target and the U-Net's answer as red overlays.
    z = np.load(PROCESSED_DIR / "road_masks.npz")
    target = z["mask"][list(z["name"]).index(DEMO)].astype(bool)
    b3 = torch.load(PROJECT_DIR / "models" / "road_unet.pt", weights_only=True)
    pred = predict_roads(b3, img) > b3["threshold"]
    for name, m in {"road_target": target, "road_pred": pred}.items():
        rgba = np.zeros((*m.shape, 4), np.uint8)
        rgba[m] = (229, 57, 53, 200)
        Image.fromarray(rgba).save(OUT / f"demo_{name}.png")

    # Mean reflectance of every band per class (whole-image features, 30% sample).
    feats = pd.read_csv(PROCESSED_DIR / "features.csv")
    spectra = {c: [round(float(g[f"{b}_mean"].mean()) / 10000, 4) for b in BY_WAVE]
               for c, g in feats.groupby("label")}
    counts = {c: len(list((root / c).glob("*.tif"))) for c in SAMPLES}
    ramps = {n: [colormaps[c](t)[:3] for t in np.linspace(0, 1, 5)] for n, c in INDEX_CMAPS.items()}
    ramps = {n: ["#%02x%02x%02x" % tuple(int(255 * x) for x in rgb) for rgb in v] for n, v in ramps.items()}

    data = {"demo": DEMO, "size": SIZE, "samples": SAMPLES, "counts": counts, "by_wave": BY_WAVE, "spectra": spectra,
            "index_mean": {n: round(float(v.mean()), 2) for n, v in idx.items()}, "ramps": ramps, "limit": LIMIT,
            "whole": whole, "windows": windows,
            "road": {"target": round(float(target.mean()), 3), "pred": round(float(pred.mean()), 3)},
            "metrics": {"whole": b1["metrics"], "windows": b2["metrics"], "road": b3["metrics"],
                        "road_threshold": b3["threshold"], "road_epochs": b3["epochs"],
                        "road_params": sum(t.numel() for k, t in b3["state"].items() if "running" not in k and "num_batches" not in k)}}
    (OUT / "theory.json").write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")
    print(f"wrote {len(list(OUT.iterdir()))} files to {OUT}")


if __name__ == "__main__":
    main()
