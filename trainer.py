"""Background training/validation job for the web app's "Train & validate" page.

One job at a time runs in a thread; the page polls STATE through /train/status. Three approaches:
whole-image models (features cached per data share and test share, so repeated runs skip the slow
disk reads), the labelled window model (grid_search_labelled.py + train_labelled.py on the labels made
on the Label page) and the road U-Net (train_roads.py on ProcessedData4Train/road_masks.npz).
"""
import contextlib
import io
import re
import threading
import time
import traceback
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import ParameterGrid, StratifiedKFold, cross_val_score

import prepare
from grid_search import split

MODELS_DIR = prepare.MODELS_DIR
MAX_CANDIDATES = 100
STATE = {"running": False}
_cache = {}
_lock = threading.Lock()


def _log(msg):
    STATE["log"].append(f"{time.strftime('%H:%M:%S')}  {msg}")


def _stage(name, total):
    STATE.update(stage=name, done=0, total=total)
    _log(name)


def _tick(done, total=None):
    STATE["done"] = done
    if total is not None:
        STATE["total"] = total


class _Log(io.TextIOBase):
    """The scripts print their progress: keep each line for the page, and read "trees 50/100" or
    "epoch 3/30" as the stage's progress."""
    def write(self, s):
        for line in s.replace("\r", "\n").splitlines():
            if line.strip():
                _log(line.rstrip())
                if m := re.search(r"(?:trees|epoch)\s+(\d+)/(\d+)", line):
                    _tick(int(m[1]), int(m[2]))
        return len(s)


def _rows(r):
    """Validation rows for the page, best first."""
    return [{"rank": int(k), "params": str(p), "mean": float(m), "std": float(sd)}
            for k, p, m, sd in sorted(zip(r["rank_test_score"], r["params"], r["mean_test_score"], r["std_test_score"]),
                                      key=lambda t: t[0])]


def _windows(cfg):
    import grid_search_labelled
    import train_labelled
    best, cv_score = cfg["grid"], None
    if cfg["mode"] in ("validate", "both"):
        _stage(f"Grid search on the labelled windows ({cfg['folds']} folds, grouped by image)", 1)
        search = grid_search_labelled.run(param_grid=cfg["grid"], folds=cfg["folds"])
        STATE["cv"] = _rows(search.cv_results_)
        best, cv_score = search.best_params_, float(search.best_score_)
        _log(f"Best: {best} (macro-F1 {cv_score:.4f})")
    if cfg["mode"] in ("train", "both"):
        params = {k: (v[0] if isinstance(v, list) else v) for k, v in best.items()}
        _stage(f"Training the labelled window model {params}", params["n_estimators"])
        b = train_labelled.train(params=params, cv_score=cv_score, out_model=cfg["name"])
        m = b["metrics"]
        rows = [["Name", cfg["name"]], *[[k, str(v)] for k, v in b["params"].items()]]
        if m["cv_macro_f1"] is not None:
            rows.append(["Cross-validation macro-F1", f"{m['cv_macro_f1']:.4f}"])
        rows += [["Test window accuracy", f"{m['window_accuracy']:.1%}"], ["Test window macro-F1", f"{m['window_macro_f1']:.4f}"],
                 ["Train / test windows", f"{m['n_train']} / {m['n_test']}"]]
        path = MODELS_DIR / f"{cfg['name']}.joblib"
        STATE["model"] = {"path": str(path), "kind": "window", "rows": rows + [["Saved to", str(path)]]}


def _road(cfg):
    import torch
    import train_roads
    _stage(f"Training the road U-Net ({cfg['epochs']} epochs)", cfg["epochs"])
    path = train_roads.train(cfg["epochs"], out_model=cfg["name"], out_png=prepare.PROJECT_DIR / "road_results.png")
    b = torch.load(path, weights_only=True)
    m = b["metrics"]
    STATE["model"] = {"path": str(path), "kind": "road", "rows": [
        ["Name", cfg["name"]], ["Epochs", str(b["epochs"])], ["Road threshold", f"{b['threshold']:.2f}"],
        ["Test road-pixel F1", f"{m['f1']:.3f}"], ["Test F1 within 1 px", f"{m['relaxed_f1']:.3f}"],
        ["Test IoU", f"{m['iou']:.3f}"], ["Saved to", str(path)]]}


def _data(root, frac, test_size):
    """-> X_train, X_test, y_train, y_test."""
    key = (str(root), frac, test_size)
    if key in _cache:
        _log("Features loaded from cache")
        return _cache[key]
    _stage(f"Reading images and computing features ({frac:.0%} of the data)", 1)
    out = split(prepare.load(root, frac, progress=_tick), test_size)
    if out[0].empty or out[1].empty:
        raise ValueError("Not enough images for this data share and test share.")
    _cache.clear()  # keep only the latest feature set in memory
    _cache[key] = out
    _log(f"{len(out[0])} train / {len(out[1])} test images, {out[0].shape[1]} features")
    return out


def _validate(X, y, grid, folds):
    candidates = list(ParameterGrid(grid))
    _stage(f"Validating {len(candidates)} candidate(s) with {folds}-fold cross-validation", len(candidates))
    cv = StratifiedKFold(folds, shuffle=True, random_state=42)
    rows = []
    for i, params in enumerate(candidates, 1):
        t = time.time()
        s = cross_val_score(RandomForestClassifier(random_state=42, **params), X, y, cv=cv, scoring="f1_macro", n_jobs=-1)
        rows.append({"params": params, "mean": float(s.mean()), "std": float(s.std())})
        _tick(i)
        _log(f"  {i}/{len(candidates)} {params}: macro-F1 {s.mean():.4f} ± {s.std():.4f} ({time.time() - t:.0f}s)")
    rows.sort(key=lambda r: -r["mean"])
    for rank, r in enumerate(rows, 1):
        r["rank"] = rank
    return rows


def _train(data, params, cv_score, name):
    X_train, X_test, y_train, y_test = data
    n_total = params["n_estimators"]
    steps = sorted(set(range(10, n_total, max(n_total // 20, 1))) | {n_total})
    _stage(f"Training final model {params}", n_total)
    rest = {k: v for k, v in params.items() if k != "n_estimators"}
    rf = RandomForestClassifier(warm_start=True, n_jobs=-1, random_state=42, **rest)
    for n in steps:  # add trees in steps so the page can show progress
        rf.set_params(n_estimators=n).fit(X_train, y_train)
        _tick(n)
    pred = rf.predict(X_test)
    acc, f1 = accuracy_score(y_test, pred), f1_score(y_test, pred, average="macro")
    MODELS_DIR.mkdir(exist_ok=True)
    path = MODELS_DIR / f"{name}.joblib"
    if path.exists():  # appeared while training: never overwrite
        path = MODELS_DIR / f"{name}_{time.strftime('%Y%m%d-%H%M%S')}.joblib"
    metrics = {"test_accuracy": acc, "test_macro_f1": f1, "cv_macro_f1": cv_score,
               "n_train": len(X_train), "n_test": len(X_test)}
    joblib.dump({"model": rf, "name": name, "params": params, "features": list(X_train.columns),
                 "metrics": metrics, "trained": time.strftime("%Y-%m-%d %H:%M")}, path, compress=3)
    _log(f"Test accuracy {acc:.2%}, macro-F1 {f1:.4f}")
    _log(f"Saved {path}")
    rows = [["Name", name], *[[k, "None" if v is None else str(v)] for k, v in params.items()]]
    if cv_score is not None:
        rows.append(["Cross-validation macro-F1", f"{cv_score:.4f}"])
    rows += [["Test accuracy", f"{acc:.1%}"], ["Test macro-F1", f"{f1:.4f}"],
             ["Train / test images", f"{len(X_train)} / {len(X_test)}"], ["Saved to", str(path)]]
    return {"path": str(path), "kind": "image", "rows": rows}


def _run(cfg):
    try:
        t0 = time.time()
        if cfg["approach"] != "image":
            with contextlib.redirect_stdout(_Log()):  # the scripts print; their lines go to the page's log
                (_windows if cfg["approach"] == "window" else _road)(cfg)
            STATE.update(stage=f"Finished in {time.time() - t0:.0f}s", done=1, total=1)
            return
        data = _data(cfg["root"], cfg["frac"], cfg["test_size"])
        cv_rows, best, cv_score = None, cfg["grid"], None
        if cfg["mode"] in ("validate", "both"):
            cv_rows = _validate(data[0], data[2], cfg["grid"], cfg["folds"])
            STATE["cv"] = [{**r, "params": str(r["params"])} for r in cv_rows]
            best, cv_score = cv_rows[0]["params"], cv_rows[0]["mean"]
            _log(f"Best: {best} (macro-F1 {cv_score:.4f})")
        if cfg["mode"] in ("train", "both"):
            params = {k: (v[0] if isinstance(v, list) else v) for k, v in best.items()}
            STATE["model"] = _train(data, params, cv_score, cfg["name"])
        STATE.update(stage=f"Finished in {time.time() - t0:.0f}s", done=1, total=1)
    except Exception as e:  # show the error on the page instead of losing it in a thread
        STATE["error"] = str(e)
        _log("ERROR: " + str(e))
        traceback.print_exc()
    finally:
        STATE["running"] = False


def start(cfg):
    """Start a job; returns False if one is already running."""
    with _lock:
        if STATE.get("running"):
            return False
        n = len(ParameterGrid(cfg.get("grid", {})))
        if cfg.get("mode") in ("validate", "both") and n > MAX_CANDIDATES:
            raise ValueError(f"{n} combinations; the limit is {MAX_CANDIDATES}.")
        STATE.clear()
        STATE.update(running=True, cfg={k: str(v) if isinstance(v, Path) else v for k, v in cfg.items()},
                     log=[], stage="Starting", done=0, total=1, cv=None, model=None, error=None)
        threading.Thread(target=_run, args=(cfg,), daemon=True).start()
        return True
