"""Approach 3, step 2: a small U-Net that marks road pixels, trained on the masks of road_masks.py.

A road is a line 1-3 px wide at 10 m per pixel, so the model labels every pixel instead of the tile:
a U-Net with 3 down/up levels (64 -> 32 -> 16 -> 8 px), whose skip connections keep full-resolution
detail. Input, 8 channels: B02, B03, B04, B08 (10 m), B11, B12 (short-wave infrared, where asphalt
stands out), NDVI and NDBI, each standardised with the training mean and spread.

Train / validation / test: the test tiles of road_masks.npz (20%, by image) are only scored at the
end; 10% of the training tiles pick the best epoch and the probability threshold. Loss: binary
cross-entropy + Dice (road pixels are a few % of all pixels: plain accuracy would reward "no road").
Flips and 90-degree turns of the training tiles add variety.

Reports per test pixel: IoU, precision, recall, F1, and relaxed F1 (a prediction within 1 px of an
OSM road counts: OSM lines are themselves off by about a pixel), overall and per tile class.
Saves models/road_unet.pt (weights + normalisation + threshold, ~2 MB) and road_results.png.

Usage: python train_roads.py [epochs, default 30]   (needs: uv sync --group roads)
"""
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
import torch
import torch.nn.functional as F
from torch import nn

from label_windows import stretch
from prepare import BANDS, PROCESSED_DIR, data_root, find_root, model_file

OUT_NPZ = PROCESSED_DIR / "road_masks.npz"  # written by road_masks.py; not imported from it, which needs pyproj and shapely

INPUT_BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]
EPOCHS, BATCH, LR, VAL_SHARE = 30, 64, 1e-3, 0.1
WIDTH = 16  # channels at full resolution; 32, 64, 128 below: ~0.47 M parameters
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(os.cpu_count())


def inputs(img):
    """(64, 64, 13) uint16 tile -> (8, 64, 64) float32: 6 bands (reflectance 0-1), NDVI, NDBI."""
    b = {n: img[..., BANDS.index(n)].astype(np.float32) / 10000 for n in INPUT_BANDS}
    nd = lambda x, y: (x - y) / (x + y + 1e-6)
    return np.stack([*b.values(), nd(b["B08"], b["B04"]), nd(b["B11"], b["B08"])])


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, c_in=len(INPUT_BANDS) + 2, w=WIDTH):
        super().__init__()
        self.down = nn.ModuleList([block(c_in, w), block(w, 2 * w), block(2 * w, 4 * w)])
        self.mid = block(4 * w, 8 * w)
        self.up = nn.ModuleList([nn.ConvTranspose2d(c, c // 2, 2, stride=2) for c in (8 * w, 4 * w, 2 * w)])
        self.dec = nn.ModuleList([block(c, c // 2) for c in (8 * w, 4 * w, 2 * w)])
        self.out = nn.Conv2d(w, 1, 1)

    def forward(self, x):
        skips = []
        for d in self.down:
            x = d(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.mid(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), skip], 1))
        return self.out(x)[:, 0]  # logits, (batch, 64, 64)


def loss_fn(logits, y):
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)  # over the batch: tiles without roads count too
    return F.binary_cross_entropy_with_logits(logits, y) + dice


def dilate(m):
    """Boolean (n, 64, 64) masks grown by 1 px in every direction (3x3)."""
    return F.max_pool2d(torch.as_tensor(m, dtype=torch.float32)[:, None], 3, 1, 1)[:, 0].numpy() > 0


def scores(pred, true):
    """Pixel scores of boolean masks; relaxed ones accept a 1 px offset."""
    tp, fp, fn = (pred & true).sum(), (pred & ~true).sum(), (~pred & true).sum()
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    r_prec = (pred & dilate(true)).sum() / max(pred.sum(), 1)
    r_rec = (true & dilate(pred)).sum() / max(true.sum(), 1)
    f1 = lambda a, b: 2 * a * b / max(a + b, 1e-9)
    return {"iou": tp / max(tp + fp + fn, 1), "precision": prec, "recall": rec, "f1": f1(prec, rec),
            "relaxed_precision": r_prec, "relaxed_recall": r_rec, "relaxed_f1": f1(r_prec, r_rec)}


# Self-check: a prediction 1 px beside a 1 px road is wrong pixel-wise but right with 1 px tolerance.
_t = np.zeros((1, 64, 64), bool)
_t[0, 10] = True
_s = scores(np.roll(_t, 1, axis=1), _t)
assert _s["f1"] == 0 and _s["relaxed_f1"] == 1, _s


def augment(x, y):
    """Random flips and 90-degree turns, the same for a tile and its mask."""
    k = np.random.randint(4)
    x, y = torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (1, 2))
    if np.random.rand() < .5:
        x, y = x.flip(3), y.flip(2)
    return x, y


@torch.no_grad()
def predict(net, X, batch=256):
    net.eval()
    return np.concatenate([torch.sigmoid(net(torch.as_tensor(X[i:i + batch]).float().to(DEVICE))).cpu().numpy()
                           for i in range(0, len(X), batch)])


def predict_roads(bundle, img):
    """img (64, 64, 13) -> (64, 64) road probability; bundle = torch.load("models/road_unet.pt")."""
    net = UNet()
    net.load_state_dict(bundle["state"])
    x = (inputs(img) - np.array(bundle["mean"], np.float32)[:, None, None]) / np.array(bundle["std"], np.float32)[:, None, None]
    return predict(net.to(DEVICE), x[None])[0]


def train(epochs=EPOCHS, out_model="road_unet", out_png="road_results.png"):
    epochs = int(epochs)
    torch.manual_seed(0), np.random.seed(0)
    d = np.load(OUT_NPZ)
    root = find_root(data_root())
    names, labels, split, Y = d["name"], d["label"], d["split"], d["mask"].astype(bool)
    print(f"Reading {len(names)} tiles...")
    X = np.stack([inputs(tifffile.imread(root / c / f)) for f, c in zip(names, labels)])

    test = split == "test"
    rng = np.random.default_rng(0)
    val = ~test & (rng.random(len(names)) < VAL_SHARE)
    tr = ~test & ~val
    mean, std = X[tr].mean((0, 2, 3)), X[tr].std((0, 2, 3)) + 1e-6
    X = ((X - mean[:, None, None]) / std[:, None, None]).astype(np.float16)  # half the memory; float32 per batch
    print(f"Tiles: {tr.sum()} train, {val.sum()} validation, {test.sum()} test; road pixels in train: "
          f"{Y[tr].mean():.2%}; device: {DEVICE}")

    net = UNet().to(DEVICE)
    opt = torch.optim.Adam(net.parameters(), LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xtr, Ytr = torch.as_tensor(X[tr]), torch.as_tensor(Y[tr], dtype=torch.float32)
    Xva, Yva = torch.as_tensor(X[val]).float().to(DEVICE), torch.as_tensor(Y[val], dtype=torch.float32).to(DEVICE)
    history, best = [], (np.inf, None)
    for ep in range(1, epochs + 1):
        t0, net = time.time(), net.train()
        order, total = torch.randperm(len(Xtr)), 0.0
        for i in range(0, len(order), BATCH):
            xb, yb = augment(Xtr[order[i:i + BATCH]].float(), Ytr[order[i:i + BATCH]])
            loss = loss_fn(net(xb.to(DEVICE)), yb.to(DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        sched.step()
        with torch.no_grad():
            v = loss_fn(net.eval()(Xva), Yva).item()
        history.append((total / len(Xtr), v))
        if v < best[0]:
            best = (v, {k: t.detach().cpu().clone() for k, t in net.state_dict().items()})
        print(f"  epoch {ep:>3}/{epochs}  train loss {history[-1][0]:.4f}  validation loss {v:.4f}"
              f"{'  (best)' if best[0] == v else ''}  {time.time() - t0:.0f}s", flush=True)
    net.load_state_dict(best[1])

    Pva = predict(net, X[val])  # threshold with the best relaxed F1 on validation tiles
    thr = max(np.arange(.1, .91, .05), key=lambda t: scores(Pva > t, Y[val])["relaxed_f1"])
    P = predict(net, X[test])
    pred = P > thr
    m = scores(pred, Y[test])
    per = pd.DataFrame({c: scores(pred[labels[test] == c], Y[test][labels[test] == c])
                        for c in np.unique(labels[test])}).T
    per.insert(0, "road px %", [100 * Y[test][labels[test] == c].mean() for c in per.index])

    line = "=" * 64
    print(f"\n{line}\n  ROAD U-NET ({sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters, "
          f"{len(INPUT_BANDS) + 2} input channels)\n{line}")
    print(f"  Threshold       : {thr:.2f} (best relaxed F1 on validation tiles)")
    print(f"  Test tiles      : {test.sum()}, road pixels {Y[test].mean():.2%}")
    for k, v in m.items():
        print(f"  {k:<16}: {v:.3f}")
    print(f"{line}\n\nPer tile class (test pixels):\n{per.round(3).to_string()}")

    bundle = {"state": net.state_dict(), "mean": mean.tolist(), "std": std.tolist(), "bands": INPUT_BANDS,
              "width": WIDTH, "threshold": float(thr), "metrics": {k: float(v) for k, v in m.items()},
              "epochs": epochs, "history": history, "trained": time.strftime("%Y-%m-%d %H:%M")}
    i = int(np.flatnonzero(test)[0])  # self-check: from pixels, the saved bundle predicts as evaluated
    p = predict_roads(bundle, tifffile.imread(root / labels[i] / names[i]))
    assert np.abs(p - P[0]).max() < 1e-2, "prediction path differs from evaluation"
    path = model_file(out_model).with_suffix(".pt")
    torch.save(bundle, path)
    print(f"Saved {path} ({path.stat().st_size / 1e6:.1f} MB)")

    # Loss curve on top; below, 8 test tiles with roads (4 Highway, 4 other classes): tile, OSM target, prediction.
    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(4, 8, height_ratios=[1.3, 1, 1, 1])
    ax = fig.add_subplot(gs[0, :])
    ax.plot(range(1, epochs + 1), [h[0] for h in history], color="#2a78d6", lw=2, label="Train tiles")
    ax.plot(range(1, epochs + 1), [h[1] for h in history], color="#eb6834", lw=2, label="Validation tiles")
    ax.set(title="Loss (BCE + Dice) per epoch", xlabel="Epoch", ylabel="Loss")
    ax.legend(frameon=False)
    ti = np.flatnonzero(test)
    with_road = ti[Y[ti].any((1, 2))]
    show = list(rng.choice(with_road[labels[with_road] == "Highway"], 4, replace=False))
    others = with_road[labels[with_road] != "Highway"]
    show += list(rng.choice(others, min(4, len(others)), replace=False))
    for k, j in enumerate(show):
        rgb = stretch(tifffile.imread(root / labels[j] / names[j]))
        over = rgb.copy()
        over[P[np.searchsorted(ti, j)] > thr] = [1, .15, .1]
        for r, (img, title) in enumerate([(rgb, labels[j]), (Y[j], "OSM roads (target)"), (over, f"U-Net: road > {thr:.2f}")]):
            a = fig.add_subplot(gs[r + 1, k])
            a.imshow(img, cmap="gray" if r == 1 else None, interpolation="nearest")
            a.set_xticks([]), a.set_yticks([])
            a.set_title(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    print(f"Saved {out_png}")
    return path


if __name__ == "__main__":
    try:
        train(*sys.argv[1:2])
    except FileNotFoundError as e:
        sys.exit(f"{e}\nRun road_masks.py first (see README).")
