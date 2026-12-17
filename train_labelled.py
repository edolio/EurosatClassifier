"""Approach 2, step 4: trains the final labelled window model, after label_windows.py and
grid_search_labelled.py, with the best params of cv_results_labelled.csv.

Besides a window's own features it sees how much water surrounds it (mean NDWI and share of water windows among the 24
windows around it, 5x5), so land on a bank is not pulled into River. For windows it calls water, a
second forest decides River vs SeaLake from the class probabilities of those 24 neighbours (a river
has banks around it). Like train_final.py but every number is per window: loss curve as trees are added, confusion matrix,
accuracy, macro-F1, log loss and per-class results. Train and test windows come from an 80/20 split
by image; test windows keep their cleaned labels and come from images the forest never trains on.
Saves labelled_results.png and models/labelled_window_model.joblib (the web app's window model).

Also holds predict_windows, the prediction path the web app uses.

Usage: python train_labelled.py [window_labels.csv.gz] [cv_results_labelled.csv] [window_features.csv]
"""
import ast
import sys
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from matplotlib.colors import LinearSegmentedColormap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score, log_loss)

from label_windows import (FEATURES_CSV, HUMAN_WEIGHT, OUT_CSV, WATER, forest_proba, load_labelled, make_forest,
                           water_pixels, window_X)
from prepare import PROJECT_DIR, data_root, features_batch, find_root, model_file
from prepare_windows import SIZE, STEP, windows

LOSS_SAMPLE = 20000  # windows per side used to draw the loss curve (scoring all at 25 sizes is slow)
MAX_MB = 90  # saved model size limit, below GitHub's 100 MB per file
MIN_LEAF = 8  # fixed: smaller leaves (the grid's pick) make the model too big, and each refit takes ~6 min
NEIGHBOUR_R = 2  # water context from the 24 windows within 2 steps (5x5): 3x3 often holds only more water
BYTES_PER_NODE = 16.5  # lzma-compressed size per tree node, measured on a saved model of 3 million nodes


def neighbour_mean(P, rows=7, cols=7, r=NEIGHBOUR_R):
    """P: (images * rows * cols, classes) in row-major grid order -> mean of each window's neighbours within r
    windows (a (2r+1) x (2r+1) square without the window itself)."""
    G = np.pad(P.reshape(-1, rows, cols, P.shape[-1]), ((0, 0), (r, r), (r, r), (0, 0)), constant_values=np.nan)
    shifts = [G[:, r + dy:r + dy + rows, r + dx:r + dx + cols]
              for dy in range(-r, r + 1) for dx in range(-r, r + 1) if dy or dx]
    return np.nanmean(shifts, axis=0).reshape(P.shape)  # edge windows: only the neighbours inside the tile


# Self-check: in a 2x2 grid every window's neighbours are the other three.
assert np.allclose(neighbour_mean(np.array([[0.], [3.], [6.], [9.]]), 2, 2, r=1).ravel(), [6, 5, 4, 3])


def water_context(F, rows=7, cols=7):
    """Per window: mean NDWI and share of water windows (NDWI > 0) among its neighbours within NEIGHBOUR_R.
    A water signal, not class probabilities: "next to water" says nothing about being River."""
    ndwi = F["NDWI_mean"].to_numpy()[:, None]
    return np.hstack([neighbour_mean(ndwi, rows, cols), neighbour_mean((ndwi > 0).astype(float), rows, cols)])


def water_gate(P, Pd, classes, d_classes, dry=None):
    """Where P's top class is River or SeaLake, split its water probability between the two as the
    decider (Pd) says. Land windows are left exactly as they are. dry (optional): windows without a
    water pixel; they lose River and SeaLake, and the land classes share the rest."""
    ri, si = list(classes).index("River"), list(classes).index("SeaLake")
    m = np.isin(np.asarray(classes)[P.argmax(1)], WATER)
    water = P[m, ri] + P[m, si]
    P = P.copy()
    P[m, ri], P[m, si] = water * Pd[m, list(d_classes).index("River")], water * Pd[m, list(d_classes).index("SeaLake")]
    if dry is not None:
        land = P.copy()
        land[:, [ri, si]] = 0
        s = land.sum(1)
        ok = np.asarray(dry) & (s > 0)  # a window the forest gives no land probability at all keeps water
        P[ok] = land[ok] / s[ok, None]
    return np.clip(P, 0, 1)  # products of two sums of floats can land at 1.0000000000000002


# Self-check: a water window follows the decider; a land window (top class Pasture) is untouched.
_P = water_gate(np.array([[.6, .3, .1], [.2, .2, .6]]), np.array([[.1, .9], [.9, .1]]),
                ["River", "SeaLake", "Pasture"], ["River", "SeaLake"])
assert np.allclose(_P, [[.09, .81, .1], [.2, .2, .6]]), _P
# A dry window loses its water probability: Pasture takes it all.
_P = water_gate(np.array([[.6, .3, .1]]), np.array([[.1, .9]]), ["River", "SeaLake", "Pasture"], ["River", "SeaLake"], [True])
assert np.allclose(_P, [[0, 0, 1]]), _P


def predict_windows(bundle, img):
    """img (64, 64, 13) -> (7, 7) predicted class and (7, 7, n_classes) probabilities, one per window."""
    w = windows(img, bundle["size"], bundle["step"])
    rows, cols = w.shape[:2]
    F = features_batch(w.reshape(rows * cols, -1, img.shape[-1]))
    X = window_X(F, bundle["scaler"], bundle["kmeans"])
    X1 = X
    if bundle.get("water_context"):  # + how much water surrounds each window
        X = np.hstack([X, water_context(F, rows, cols)])
    P = bundle["model"].predict_proba(X)
    if "decider" in bundle:  # River vs SeaLake from the neighbours' class probabilities
        X2 = np.hstack([X1, neighbour_mean(bundle["stage1"].predict_proba(X1), rows, cols)])
        dry = water_pixels(w.reshape(rows * cols, -1, img.shape[-1])) == 0 if bundle.get("dry_gate") else None
        P = water_gate(P, bundle["decider"].predict_proba(X2), bundle["model"].classes_, bundle["decider"].classes_, dry)
    return bundle["model"].classes_[P.argmax(1)].reshape(rows, cols), P.reshape(rows, cols, -1)


def train(labels_csv=OUT_CSV, cv_csv=PROJECT_DIR / "cv_results_labelled.csv", features_csv=FEATURES_CSV,
         out_png=PROJECT_DIR / "labelled_results.png", out_model="labelled_window_model", params=None, cv_score=None):
    """params (the web app's Train page): use these instead of the best of cv_csv; cv_score: their CV macro-F1."""
    out_model = model_file(out_model)
    if params is None:
        cv = pd.read_csv(cv_csv)
        best = ast.literal_eval(cv.loc[cv.rank_test_score.idxmin(), "params"])  # rank 1
        best["min_samples_leaf"] = MIN_LEAF
        cv_score = cv.mean_test_score.max()
    else:
        best = dict(params)
    # All windows (dropped ones too) so every window has its full neighbourhood; only used ones train or score.
    used, X1, y, w, scaler, km = load_labelled(labels_csv, features_csv, with_dropped=True)
    assert (used.groupby("file").size() == 49).all(), "every image needs all 49 windows"
    keep = (used.source != "dropped").to_numpy()
    tr, te = keep & (used.split == "train").to_numpy(), keep & (used.split == "test").to_numpy()
    y_train, y_test = y[tr], y[te]

    # A forest has no epochs: "training" = adding trees, so track loss as the forest grows.
    rng = np.random.default_rng(0)
    ltr = rng.choice(len(y_train), min(LOSS_SAMPLE, len(y_train)), replace=False)
    lte = rng.choice(len(y_test), min(LOSS_SAMPLE, len(y_test)), replace=False)
    n_total = best.pop("n_estimators")
    steps = sorted(set(range(10, n_total, max(n_total // 25, 1))) | {n_total})
    # Own features + water around the window (24 neighbours, 5x5): water in a river tile has banks nearby.
    X = np.hstack([X1, water_context(used)])
    X_train, X_test = X[tr], X[te]
    water_tr = tr & np.isin(y, WATER)
    while True:  # refit with bigger leaves until the saved model fits under MAX_MB (GitHub's limit is 100 MB)
        # River vs SeaLake decider: stage 1 (own features; out-of-bag on training windows, so the decider
        # doesn't learn from over-confident scores), then a forest on water windows that also sees the
        # 24 neighbours' stage-1 probabilities (a river has banks around it, a lake has more lake).
        s1, P1 = forest_proba(X1, y, w, tr, n_estimators=n_total, **best)
        X2 = np.hstack([X1, neighbour_mean(P1)])
        dec = make_forest(n_estimators=n_total, **best).fit(X2[water_tr], y[water_tr], sample_weight=w[water_tr])
        # Main model: own features + water context; decides land vs water and the land class.
        rf = RandomForestClassifier(max_features="sqrt", warm_start=True, n_jobs=-1, random_state=42, **best)
        train_loss, test_loss = [], []
        for n in steps:
            rf.set_params(n_estimators=n).fit(X_train, y_train, sample_weight=w[tr])
            train_loss.append(log_loss(y_train[ltr], rf.predict_proba(X_train[ltr]), labels=rf.classes_))
            test_loss.append(log_loss(y_test[lte], rf.predict_proba(X_test[lte]), labels=rf.classes_))
            print(f"\r  trees {n:>4}/{n_total}  train loss {train_loss[-1]:.4f}  test loss {test_loss[-1]:.4f}",
                  end="", flush=True)
        print()
        est_mb = sum(t.tree_.node_count for f in (rf, s1, dec) for t in f.estimators_) * BYTES_PER_NODE / 1e6
        if est_mb <= MAX_MB:
            break
        best["min_samples_leaf"] = 2 * rf.min_samples_leaf  # fewer, larger leaves: about half the nodes
        print(f"  Model would be ~{est_mb:.0f} MB (limit {MAX_MB} MB): refitting with "
              f"min_samples_leaf={best['min_samples_leaf']}")

    dry = (used.water_px == 0).to_numpy()  # windows without a water pixel: never River or SeaLake
    P = water_gate(rf.predict_proba(X_test), dec.predict_proba(X2[te]), rf.classes_, dec.classes_, dry[te])
    pred = rf.classes_[P.argmax(1)]
    src_tr, src_te = used.source[tr].value_counts(), used.source[te].value_counts()
    metrics = {"cv_macro_f1": cv_score,
               "window_accuracy": accuracy_score(y_test, pred),
               "window_macro_f1": f1_score(y_test, pred, average="macro"),
               "window_log_loss": log_loss(y_test, P, labels=rf.classes_),
               "n_train": int(tr.sum()), "n_test": int(te.sum())}
    human_te = (used.source[te] == "human").to_numpy()

    line = "=" * 64
    params = {"n_estimators": n_total, "max_features": "sqrt", **best}
    print(f"\n{line}\n  LABELLED WINDOW RANDOM FOREST ({SIZE}x{SIZE} px, step {STEP}, + {km.n_clusters} centroids)\n{line}")
    print("  Hyperparameters : " + ", ".join(f"{k}={v}" for k, v in params.items()))
    print(f"  Train windows   : {tr.sum()} from {used.file[tr].nunique()} images "
          f"({src_tr.get('human', 0)} yours ×{HUMAN_WEIGHT}, {src_tr.get('auto', 0)} relabelled by the forest)")
    print(f"  Test windows    : {te.sum()} from {used.file[te].nunique()} other images "
          f"({src_te.get('human', 0)} yours, {src_te.get('auto', 0)} relabelled by the forest)")
    if cv_score is not None:
        print(f"  CV macro-F1     : {cv_score:.4f}  (folds grouped by image)")
    print(f"  Test accuracy   : {metrics['window_accuracy']:.2%}")
    print(f"  Test macro-F1   : {metrics['window_macro_f1']:.4f}")
    print(f"  Test log loss   : {metrics['window_log_loss']:.4f}")
    if human_te.any():
        print(f"  On your labels  : {accuracy_score(y_test[human_te], pred[human_te]):.2%} "
              f"of {human_te.sum()} test windows you labelled")
    print(f"{line}\n\nPer-class results (test windows):\n")
    print(classification_report(y_test, pred, digits=3))

    bundle = {"model": rf, "water_context": True, "dry_gate": True, "stage1": s1, "decider": dec, "name": Path(out_model).stem, "scaler": scaler, "kmeans": km,
              "features": list(scaler.feature_names_in_), "size": SIZE, "step": STEP, "per_image": "all",
              "params": {**params, "k-means centroids": km.n_clusters,
                         "context": "water share + mean NDWI of the 24 neighbouring windows",
                         "River vs SeaLake": "decided from the 24 neighbours' class probabilities",
                         "no water pixel": "never River or SeaLake",
                         "human labels (weight)": f"{src_tr.get('human', 0)} (×{HUMAN_WEIGHT})",
                         "relabelled by the forest": int(src_tr.get("auto", 0))},
              "metrics": metrics, "trained": time.strftime("%Y-%m-%d %H:%M")}

    # Self-check: from pixels, the saved bundle predicts a test image exactly as evaluated here.
    f = used.file[te].iloc[0]
    rows = np.flatnonzero((used.file == f).to_numpy())  # its 49 windows, sorted by row and col
    grid, _ = predict_windows(bundle, tifffile.imread(find_root(data_root()) / used.image_label[rows[0]] / f))
    Pg = water_gate(rf.predict_proba(X[rows]), dec.predict_proba(X2[rows]), rf.classes_, dec.classes_, dry[rows])
    assert (grid.ravel() == rf.classes_[Pg.argmax(1)]).all(), "prediction path differs from evaluation"

    joblib.dump(bundle, out_model, compress=("lzma", 3))  # ~35% smaller than zlib, loads as fast
    size_mb = out_model.stat().st_size / 1e6
    print(f"Saved {out_model} ({size_mb:.0f} MB)")
    if size_mb > 100:
        print(f"  Warning: over GitHub's 100 MB limit; lower MAX_MB ({MAX_MB}) and train again.")

    # Same look as train_final.py: dataviz palette, loss curve + confusion matrix.
    BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw={"width_ratios": [1, 1.25]})
    for losses, color, name in [(train_loss, BLUE, "Train windows"), (test_loss, ORANGE, "Test windows")]:
        ax1.plot(steps, losses, color=color, lw=2, label=name)
        ax1.annotate(f"{losses[-1]:.3f}", (steps[-1], losses[-1]), xytext=(6, 0),
                     textcoords="offset points", va="center", color=INK, fontsize=9)
    ax1.set(title="Log loss as trees are added", xlabel="Number of trees", ylabel="Log loss")
    ax1.grid(axis="y", color="#e5e4e0", lw=0.8)
    ax1.legend(frameon=False)
    blues = LinearSegmentedColormap.from_list("blues", ["#f4f8fd", "#86b6ef", "#2a78d6", "#0d366b"])
    ConfusionMatrixDisplay.from_predictions(y_test, pred, normalize="true", values_format=".0%",
                                            cmap=blues, ax=ax2, colorbar=False)
    ax2.set_title("Confusion matrix, test windows (share of each true class)")
    ax2.tick_params(axis="x", labelrotation=45)
    plt.setp(ax2.get_xticklabels(), ha="right", rotation_mode="anchor")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print(f"Saved {out_png}")
    plt.show()
    return bundle


if __name__ == "__main__":
    try:
        train(*sys.argv[1:4])
    except FileNotFoundError as e:  # input from an earlier step is missing
        sys.exit(f"{e}\nRun the previous step first (see README).")
