"""Approach 3, step 1: road masks for the road U-Net, drawn from OpenStreetMap.

Every EuroSAT_MS tile is a GeoTIFF: its UTM zone, corner and 10 m pixel size are in its tags. This
script asks the ohsome API (HeiGIT, historical OpenStreetMap data) for the roads inside each tile as
they were mapped on ROADS_DATE
(EuroSAT imagery is from 2015-2017; today's OSM would add roads built since), and draws them into a
64x64 mask, wider for bigger roads:
  motorway, trunk: 3 px (~30 m)   primary, secondary: 2 px   *_link ramps: 1 px
Smaller roads (tertiary, residential, tracks) are left out: at 10 m most are not visible.

Tiles are the same 30% sample and 80/20 split (by image, stratified, seed 42) as the other models.
The ohsome API needs a free key (https://account.heigit.org): ohsome_api_key = "<key>" in
config.toml (git-ignored), or the OHSOME_API_KEY environment variable. Answers are cached in
osm_cache/ (one file per batch of tiles), so an interrupted run resumes where it stopped. (The public
Overpass API was tried first: it is meant for people, not batch jobs, and was often at capacity.)

Outputs: ProcessedData4Train/road_masks.npz (name, class, split and mask of every tile, a few MB)
and road_masks.png (sample tiles with their roads), plus statistics.

Usage: python road_masks.py [share of data, default 0.3]   (needs: uv sync --group roads)
"""
import hashlib
import http.client
import io
import json
import os
import re
import sys
import time
import tomllib
import urllib.error
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
import tifffile
from PIL import Image, ImageDraw
from pyproj import Transformer
from sklearn.model_selection import train_test_split

from label_windows import stretch
from prepare import CONFIG_FILE, PROCESSED_DIR, PROJECT_DIR, data_root, find_root, list_images

ROADS_DATE = "2017-06-01T00:00:00Z"
WIDTH = {"motorway": 3, "trunk": 3, "primary": 2, "secondary": 2}  # px; "*_link" ramps: 1 px
OHSOME_URL = "https://api.heigit.org/ohsome-api/v2/extraction/features.parquet"
FILTER = ("geometry:line and highway in (motorway, motorway_link, trunk, trunk_link, primary, primary_link, "
          "secondary, secondary_link)")
TRIES = 20  # per batch, waits up to 10 min each
CHUNK = 100  # tiles per request: 81 requests for 8,100 tiles, well inside the free quota (250)
CACHE = PROJECT_DIR / "osm_cache"
OUT_NPZ = PROCESSED_DIR / "road_masks.npz"
PROOF_PNG = PROJECT_DIR / "road_masks.png"
SIZE = 64


def tile_geo(path):
    """UTM zone (north), west and north edge (m) and pixel size (m) from the GeoTIFF tags."""
    with tifffile.TiffFile(path) as t:
        tags = t.pages[0].tags
        tie, scale = tags["ModelTiepointTag"].value, tags["ModelPixelScaleTag"].value
        zone = int(re.search(r"UTM zone (\d+)N", str(tags["GeoAsciiParamsTag"].value)).group(1))
    return zone, tie[3], tie[4], scale[0]


_TO_LATLON, _TO_UTM = {}, {}


def to_latlon(zone):
    return _TO_LATLON.setdefault(zone, Transformer.from_crs(32600 + zone, 4326, always_xy=True))


def to_utm(zone):
    return _TO_UTM.setdefault(zone, Transformer.from_crs(4326, 32600 + zone, always_xy=True))


def bbox(geo):
    """(south, west, north, east) in degrees around the tile."""
    zone, w, n, res = geo
    e, s = w + SIZE * res, n - SIZE * res
    lon, lat = to_latlon(zone).transform([w, e, w, e], [s, s, n, n])
    return min(lat), min(lon), max(lat), max(lon)


def api_key():
    """ohsome API key: OHSOME_API_KEY, else ohsome_api_key in config.toml (git-ignored). Free at account.heigit.org."""
    key = os.environ.get("OHSOME_API_KEY")
    try:
        key = key or tomllib.loads(CONFIG_FILE.read_text(encoding="utf-8")).get("ohsome_api_key")
    except FileNotFoundError:
        pass
    if not key:
        raise ConnectionError("No ohsome API key: get one free at https://account.heigit.org and put "
                              'ohsome_api_key = "<key>" in config.toml (or set OHSOME_API_KEY).')
    return key


def ohsome(boxes):
    """Roads touching any of the boxes, as mapped on ROADS_DATE, as {"tags", "bounds", "geometry"} dicts."""
    poly = lambda s, w, n, e: [[[w, s], [e, s], [e, n], [w, n], [w, s]]]
    body = json.dumps({"filter": FILTER, "time": ROADS_DATE, "clip": False,
                       "aoi": {"type": "MultiPolygon", "coordinates": [poly(*b) for b in boxes]}}).encode()
    headers = {"authorization": api_key(), "Content-Type": "application/json", "User-Agent": "eurosat-roads/0.1"}
    for attempt in range(TRIES):
        try:
            with urllib.request.urlopen(urllib.request.Request(OHSOME_URL, data=body, headers=headers), timeout=600) as r:
                df = pd.read_parquet(io.BytesIO(r.read()))
            break
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise ConnectionError(f"ohsome refused the API key (HTTP {e.code}): check ohsome_api_key in config.toml.")
            if e.code in (400, 422):
                raise ConnectionError(f"ohsome rejected the request (HTTP {e.code}): {e.read()[:300]!r}")
            reset = e.headers.get("x-ratelimit-reset") if e.code == 429 else None  # quota used up: wait for it
            wait = max(int(reset) - time.time(), 60) if reset else min(30 * 2 ** attempt, 600)
            msg = f"HTTP {e.code}"
        except (urllib.error.URLError, http.client.HTTPException, OSError) as e:  # incl. a reply cut off midway
            wait, msg = min(30 * 2 ** attempt, 600), str(e)[:80]
        print(f"  {time.strftime('%H:%M')} ohsome: {msg}; retrying in {wait:.0f}s", flush=True)
        time.sleep(wait)
    else:
        raise ConnectionError(f"ohsome did not answer after {TRIES} tries; run again later (finished batches are cached).")
    ways = []
    for tags, bb, geom in zip(df.tags, df.bbox, df.geom):
        g = shapely.from_wkb(geom)
        for line in getattr(g, "geoms", [g]):  # a MultiLineString becomes several lines
            ways.append({"tags": dict(tags), "geometry": [{"lon": x, "lat": y} for x, y in line.coords],
                         "bounds": {"minlat": bb["ymin"], "maxlat": bb["ymax"], "minlon": bb["xmin"], "maxlon": bb["xmax"]}})
    return ways


def draw(ways, geo):
    """64x64 uint8 mask (1 = road) of the ways inside one tile."""
    zone, w, n, res = geo
    img = Image.new("L", (SIZE, SIZE))
    d = ImageDraw.Draw(img)
    for way in sorted(ways, key=lambda x: WIDTH.get(x["tags"]["highway"], 1)):
        pts = [p for p in way.get("geometry", []) if p]  # attic data can miss a node
        if len(pts) < 2:
            continue
        x, y = to_utm(zone).transform([p["lon"] for p in pts], [p["lat"] for p in pts])
        px = [((xi - w) / res - .5, (n - yi) / res - .5) for xi, yi in zip(x, y)]  # pixel centres at .5
        d.line(px, fill=1, width=WIDTH.get(way["tags"]["highway"], 1), joint="curve")
    return np.asarray(img, np.uint8)


# Self-check: an east-west road through the middle of a tile is a 3 px band across it.
_m = draw([{"tags": {"highway": "motorway"}, "geometry": [
    dict(zip(("lon", "lat"), to_latlon(33).transform(x, 4824080 - 320))) for x in (376000, 377500)]}],
    (33, 376456, 4824080, 10))
assert _m.sum(1).tolist().count(64) == 3 and _m.sum() == 3 * 64, _m.sum(1)


def build(frac=0.3, root=None):
    frac = float(frac)
    root = find_root(root or data_root())
    paths = list_images(root, frac)
    labels = [p.parent.name for p in paths]
    _, test_p = train_test_split(paths, test_size=0.2, stratify=labels, random_state=42)  # as prepare_windows.py
    test = {p.name for p in test_p}
    geos = [tile_geo(p) for p in paths]
    boxes = [bbox(g) for g in geos]

    CACHE.mkdir(exist_ok=True)
    masks = np.zeros((len(paths), SIZE, SIZE), np.uint8)
    for start in range(0, len(paths), CHUNK):
        idx = range(start, min(start + CHUNK, len(paths)))
        key = hashlib.md5(("ohsome" + ROADS_DATE + "".join(paths[i].name for i in idx)).encode()).hexdigest()[:16]
        cache = CACHE / f"{key}.json"
        if cache.exists():
            ways = json.loads(cache.read_text())
        else:
            t0 = time.time()
            ways = ohsome([boxes[i] for i in idx])
            print(f"ohsome: tiles {start + 1}-{idx[-1] + 1} of {len(paths)}, {len(ways)} roads, {time.time() - t0:.0f}s", flush=True)
            cache.write_text(json.dumps(ways))
        for i in idx:
            s, w, n, e = boxes[i]
            inside = [x for x in ways if x.get("bounds") and x["bounds"]["minlat"] <= n and x["bounds"]["maxlat"] >= s
                      and x["bounds"]["minlon"] <= e and x["bounds"]["maxlon"] >= w]
            masks[i] = draw(inside, geos[i])

    names = np.array([p.name for p in paths])
    split = np.where(np.isin(names, list(test)), "test", "train")
    PROCESSED_DIR.mkdir(exist_ok=True)
    np.savez_compressed(OUT_NPZ, name=names, label=np.array(labels), split=split, mask=masks)
    print(f"Saved {OUT_NPZ} ({OUT_NPZ.stat().st_size / 1e6:.1f} MB, {len(paths)} tiles)")

    share = masks.reshape(len(masks), -1).mean(1)
    stats = pd.DataFrame({"class": labels, "has road": share > 0, "road pixels %": 100 * share})
    t = stats.groupby("class").agg(tiles=("has road", "size"), **{"with a road %": ("has road", "mean")},
                                   **{"road pixels %": ("road pixels %", "mean")})
    t["with a road %"] *= 100
    print(f"\nTiles with a road: {stats['has road'].mean():.1%}; road pixels: {share.mean():.2%} of all pixels")
    print(t.round(1).to_string())
    save_proof(paths, masks, labels)
    return masks


def save_proof(paths, masks, labels, per_class=4):
    """Sample tiles per class (those with roads first), roads drawn in red over true colour."""
    rng = np.random.default_rng(0)
    classes = sorted(set(labels))
    fig, axes = plt.subplots(len(classes), per_class * 2, figsize=(per_class * 2 * 1.2, len(classes) * 1.3))
    for r, c in enumerate(classes):
        idx = [i for i, l in enumerate(labels) if l == c]
        idx = sorted(rng.permutation(idx), key=lambda i: not masks[i].any())[:per_class]
        axes[r, 0].set_ylabel(c, rotation=0, ha="right", va="center", fontsize=8)
        for k, i in enumerate(idx):
            rgb = stretch(tifffile.imread(paths[i]))
            over = rgb.copy()
            over[masks[i] > 0] = [1, .1, .1]
            axes[r, 2 * k].imshow(rgb, interpolation="nearest")
            axes[r, 2 * k + 1].imshow(over, interpolation="nearest")
    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle(f"OpenStreetMap roads on {ROADS_DATE[:10]} (red), next to each tile", fontsize=11)
    fig.tight_layout()
    fig.savefig(PROOF_PNG, dpi=120)
    print(f"Saved {PROOF_PNG}")


if __name__ == "__main__":
    try:
        build(*sys.argv[1:2])
    except (FileNotFoundError, ConnectionError) as e:
        sys.exit(str(e))
