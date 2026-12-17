# EuroSAT land-cover classifier (Random Forest)

Classifies Sentinel-2 multispectral image patches from the
[EuroSAT dataset](https://zenodo.org/records/7711810) into 10 land-cover classes
(AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop,
Residential, River, SeaLake) with a scikit-learn Random Forest, and serves predictions
through a small local web page.

**Try it online: <https://eurosat-1011036200353.europe-west1.run.app>** — classify one of the
sample tiles or upload your own 13-band EuroSAT `.tif`, and read *How it works*. The hosted demo
only classifies; training and labelling run on your computer (see *Setup*). After a quiet spell
the first page can take 20–40 s while the app starts.

The project has two classification approaches. Both use the same 73 features (mean, standard
deviation and 10th/50th/90th percentiles of every band, plus mean and spread of four spectral
indices: NDVI, NDWI, NDBI, NDMI), computed over different areas:

| Approach | What is classified |
|---|---|
| 1. Whole image | each 64×64 px image: one class per tile (89.1% test accuracy on 30% of the data) |
| 2. Labelled windows | each 16×16 px window, every 8 px (7×7 = 49 windows per image), with window labels cleaned by the forest and by you; 9 classes, no Highway (roads are approach 3's job) |
| 3. Road U-Net | each pixel: road or not, by a small convolutional network (PyTorch) trained on OpenStreetMap roads |

EuroSAT has no per-pixel labels: a window starts with its image's label, so a field window inside
a "Highway" image is labelled Highway. Approach 2 fixes those labels before training (see
*Labelled window model* below) and leaves Highway out altogether: a road is a thin line, not the
land cover of a 160 m window, so the road U-Net (approach 3) draws roads instead.

## Project files

| File | What it does |
|---|---|
| `prepare.py` | Reads every image, computes the features, writes `ProcessedData4Train/features.csv` and prints a dataset description |
| `grid_search.py` | 5-fold grid search of Random Forest hyperparameters, writes `cv_results.csv` |
| `train_final.py` | Trains the final model with the best hyperparameters, prints the results, saves `final_results.png` (loss curve + confusion matrix) and `models/model.joblib` |
| `prepare_windows.py` | Approach 2, step 1: cuts images into 16×16 px windows (8 px step), computes their features, writes `window_features.csv` (its training windows fit the k-means centroids) |
| `label_windows.py` | Approach 2, labelling: builds the labelled window dataset (k-means distance features, forest relabelling, your labels for critical windows), writes `human_labels.csv`, `window_labels.csv.gz` (labels) and `window_labels_features.csv` (features) in `ProcessedData4Train/` |
| `grid_search_labelled.py` | Approach 2: 5-fold grid search grouped by image on the labelled windows, writes `cv_results_labelled.csv` |
| `train_labelled.py` | Approach 2, training (after `grid_search_labelled.py`): trains the final labelled window model, prints per-window results, saves `labelled_results.png` and `models/labelled_window_model.joblib`; holds `predict_windows`, used by the web app |
| `road_masks.py` | Approach 3, step 1: draws the OpenStreetMap roads (as mapped in mid-2017) of every tile into a 64×64 mask, writes `ProcessedData4Train/road_masks.npz` and `road_masks.png` |
| `train_roads.py` | Approach 3, step 2: trains the road U-Net, prints per-pixel results, saves `road_results.png` and `models/road_unet.pt`; holds `predict_roads` |
| `app.py` | Local web app. **Classify**: upload an image, see the whole-image prediction and the window map. **Train & validate**: train or cross-validate whole-image models from the browser. **Label windows**: label windows for approach 2. **How it works**: the theory of the data, the preprocessing and the three approaches, with interactive figures |
| `theory.py` | Text, diagrams and scripts of the **How it works** page |
| `theory_assets.py` | Makes that page's figures and numbers (`static/theory/`) from the dataset and the shipped models: `uv run --group roads theory_assets.py` |
| `labeller.py` | Background labelling job used by the Label windows page: runs `label_windows.py` with the browser as labeller |
| `trainer.py` | Background training/validation job used by the Train & validate page, for all three approaches; saves models to `models/` |
| `test_pipeline.py` | Quick end-to-end check of the whole-image steps on 30% of the data, plus the window features for approach 2; data and plots in `test_out/`, model as `models/test_model.joblib` |
| `smoke_test.py` | Fast check without the dataset: starts the app, loads both models, classifies a fake image. Run by GitHub Actions (`.github/workflows/ci.yml`) on every pull request into `main` |
| `samples/` | 30 sample tiles, 3 per class, for trying the app without the dataset: click one under *Or try a sample tile* on the Classify page. Real EuroSAT tiles from outside the 30% sample, so no shipped model trained or was tested on them; chosen at the 40th, 65th and 90th percentile of the whole-image model's confidence in their true class (typical tiles, not only easy ones). EuroSAT, Helber et al., [MIT license](https://zenodo.org/records/7711810) |
| `ProcessedData4Train/` | Training data kept in git: whole-image features, window labels and your labels (see *Training data* below) |
| `Dockerfile`, `.dockerignore`, `.github/workflows/docker.yml` | Docker image of the app, built on pull requests and published to GitHub Container Registry on every merge into `main` (see *Run with Docker*) |
| `pyproject.toml`, `uv.lock`, `.python-version` | Python version and exact package versions for uv |
| `models/model.joblib`, `models/labelled_window_model.joblib` | The two trained models included in the repo (see below) |

## Included models

The repo ships three trained models; the first two make the web app work right after setup without any training:

| File | Approach | Trained on | Hyperparameters | Test results |
|---|---|---|---|---|
| `models/model.joblib` | Whole image | 30% of EuroSAT (6,480 train / 1,620 test images) | 200 trees, `max_features=sqrt` (best of a 50/100/200-tree grid search) | 89.1% accuracy, macro-F1 0.885 |
| `models/labelled_window_model.joblib` | 16×16 px windows + distances to 40 k-means centroids, 9 classes without Highway (web app default) | `window_labels.csv.gz` (every training image of the same 30% split) without Highway tiles and without River/SeaLake labels on windows with no water pixel: 212,928 windows from 4,700 images for training, 53,247 windows from 1,176 images for test; 23 human labels | 100 trees, `max_features=sqrt`, `max_depth=None`, `min_samples_leaf=8` (fixed: smaller leaves make the file too big), human labels weighted ×5 | 92.9% of test windows, macro-F1 0.927 (River 0.958); 44 MB |
| `models/road_unet.pt` | Road U-Net, one road probability per pixel (road layer on the Classify map) | `road_masks.py` + `train_roads.py` on the same 30% split: 5,822 train, 658 validation, 1,620 test tiles; OpenStreetMap roads of June 2017 as targets | 3-level U-Net, 483,457 parameters, 8 inputs, 30 epochs (best: 27), Adam, BCE + Dice, threshold 0.10 | road pixels: F1 0.615, relaxed F1 0.760 (Highway tiles: 0.889) |

They were trained with the package versions in `uv.lock`, which `uv sync` installs. A model file
only loads with the scikit-learn version it was trained with.

Running `train_final.py` or `train_labelled.py` **replaces** these files with your own models,
and `git` will then show them as changed. To keep the shipped ones, give your models other names,
for example on the training page, or restore them with
`git checkout -- models/model.joblib models/labelled_window_model.joblib`.

## Training data (`ProcessedData4Train/`)

The processed data needed to retrain the models is kept in git in `ProcessedData4Train/`, so you
can retrain without recomputing it from the images. All four files describe the same 30% sample
of EuroSAT (8,100 tiles; train/test split 80/20 by image, stratified, seed 42).

| File | What it contains | Made by | Used by | For which model |
|---|---|---|---|---|
| `features.csv` | One row per tile (8,100 rows): file name, class, and the 73 features of the whole 64×64 tile (5 statistics per band + mean/spread of 4 indices). 5 MB. | `prepare.py` (or the quick check, as `test_out/features.csv`) | `grid_search.py`, `train_final.py` | **Whole image** (`models/model.joblib`) |
| `window_labels.csv.gz` | One row per 16×16 window of the training tiles (317,520 rows): file, window row/column, the tile's class, the window's final label, where that label comes from (`image`, `auto` = relabelled by the forest, `human` = yours, `dropped`), the forest's confidence and the round. Gzipped, 1.5 MB. Labels only: no features. | `label_windows.py` (or the web app's **Label windows** page) | `grid_search_labelled.py`, `train_labelled.py` | **Labelled windows** (`models/labelled_window_model.joblib`) |
| `road_masks.npz` | One 64×64 road mask per tile (8,100 tiles): tile name, class, train/test split and mask (1 = road). Compressed, a few MB. | `road_masks.py` | `train_roads.py` | **Road U-Net** (`models/road_unet.pt`) |
| `human_labels.csv` | Every window you labelled yourself: file, window row/column, the tile's class, your answer (a class or `Mixed`), the round and the time. 2 KB. The only file that cannot be recomputed. | your answers in `label_windows.py` or on the **Label windows** page, appended one at a time | `label_windows.py`: your labels override the tile labels, weigh 5× in training, and their tiles are always included in later rounds | **Labelled windows**, through `window_labels.csv.gz` |

Two more files are needed for the labelled window model but are **not** in git, because they are
large and can be rebuilt from the images:
- `ProcessedData4Train/window_labels_features.csv` (about 160 MB): the 73 features of the windows
  in `window_labels.csv.gz`, written next to it by `label_windows.py`.
- `window_features.csv` (or `test_out/window_features.csv` for 30% of the data): written by
  `prepare_windows.py`; its training windows fit the scaler and the 40 k-means centroids.

The dataset itself is **not** in the repo. You need it to train models, and you need at least
some 13-band `.tif` images from it to try the classifier.

## Run with Docker (no Python setup)

Every merge into `main` builds a Docker image with the app and the three shipped models (road layer included) and publishes it
to GitHub Container Registry. With [Docker](https://docs.docker.com/get-docker/) installed, one
command starts the app:
```
docker run --rm -p 5000:5000 ghcr.io/edolio/eurosatclassifier:latest
```
Then open <http://localhost:5000> and click a sample tile, or upload a 13-band EuroSAT `.tif`. Stop it with Ctrl+C.

The image holds no dataset. To train or label, mount the EuroSAT_MS folder at
`/app/data/EuroSAT_MS` (the app's default dataset folder):
```
docker run --rm -p 5000:5000 -v "D:\path\to\EuroSAT_MS:/app/data/EuroSAT_MS" ghcr.io/edolio/eurosatclassifier:latest
```
**Hosting it publicly:** start the container with `-e HOSTED_DEMO=1`. The app then shows only Classify
and How it works; Train & validate and Label windows are replaced by a page telling visitors to clone
the repository and run the app locally (their routes answer 403). Without the variable, as above,
everything is available.

Anything the container writes (new models, labels) disappears when it stops. To keep it, also mount
your own copies of `models/` and `ProcessedData4Train/`, for example from a clone of this repo:
`-v "${PWD}\models:/app/models" -v "${PWD}\ProcessedData4Train:/app/ProcessedData4Train"`.
A mounted folder replaces the one in the image, so mount folders that already hold the models.

How it is built: `Dockerfile` (Python 3.12 slim + the exact packages in `uv.lock`, plus the CPU-only
build of the locked PyTorch version for the road layer, which keeps the image about a third the size of
PyPI's CUDA build) and
`.github/workflows/docker.yml`. Pull requests build the image and run `smoke_test.py` inside it;
merges into `main` also push `:latest` and `:sha-<commit>`. The image is published as a private
package the first time; to let anyone run it, set it to public once on GitHub: your profile →
**Packages** → `eurosatclassifier` → **Package settings** → **Change visibility** → Public.

## Setup

1. **Install uv** (it also installs the right Python version for you):

   Windows (PowerShell):
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
   macOS / Linux:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **Create the environment** from the project folder. This installs Python 3.12 if needed
   and the exact package versions in `uv.lock` into `.venv/`:
   ```
   uv sync
   ```

3. **Download the data.** Get `EuroSAT_MS.zip` (2 GB, multispectral version) from
   <https://zenodo.org/records/7711810> and unzip it into `data/`, so the folders look like:
   ```
   data/EuroSAT_MS/AnnualCrop/AnnualCrop_1.tif
   data/EuroSAT_MS/Forest/...
   ...
   ```
   An extra level (`data/EuroSAT_MS/EuroSAT_MS/AnnualCrop/...`), which some unzip tools create,
   also works. **The data can live anywhere:** type its folder on the web app's training page
   and click **Save as default**. From then on, the app and all scripts use it when no folder is
   given. The choice is stored in `config.toml` in the project folder, which is personal and
   ignored by git. The RGB version (`EuroSAT_RGB.zip`) does **not** work: the model needs all 13 bands.

## Usage

Run the commands from the project folder: `uv run` then picks the project environment
automatically, so there is nothing to activate. All default paths (data, outputs, `models/`) are
relative to the project folder, not to where you run from, and no path is tied to a particular
computer. From another folder, use `uv run --project <project folder> <project folder>/prepare.py`.

If something is missing, the scripts say what to do: no data → where to unzip it; no
`features.csv` etc. → which step to run first. The web app starts with an empty `models/` folder,
which is the case right after cloning, and asks you to train a model.

**Quick check** that everything works (about 8 minutes, 30% of the data): the whole-image steps,
plus `test_out/window_features.csv` for approach 2:
```
uv run test_pipeline.py
```

**Full pipeline:**
```
uv run prepare.py
uv run grid_search.py
uv run train_final.py
```
`prepare.py` takes about 15 minutes for the full dataset (mostly disk reads), `grid_search.py`
roughly 15–30 minutes on 8 cores, `train_final.py` a minute or two.

**Labelled window model (approach 2, human in the loop):**
```
uv run prepare_windows.py
uv run label_windows.py all 1
uv run grid_search_labelled.py
uv run train_labelled.py
```
`prepare_windows.py` cuts the images into windows and computes their features (about 15 minutes
for the full dataset). It splits images into train and test exactly like approach 1 and writes
`window_features.csv`; `label_windows.py` fits its scaler and k-means centroids on the training
windows of that table. To use a share of the data: `uv run prepare_windows.py data/EuroSAT_MS 0.3`
(the quick check writes the 30% version to `test_out/window_features.csv`). Both prepare scripts
read the default dataset folder (the one saved in the web app, else `data/EuroSAT_MS`); give
another folder as the first argument to override it for one run.

`label_windows.py [images per class, or all] [rounds] [window_features.csv]` builds the dataset.
`all 1` labels every training image in one round, the same images as approach 1;
smaller runs such as `100 3` are quicker for labelling sessions.
Highway is not a window class (`EXCLUDED` in `label_windows.py`): Highway tiles are left out, and
a window of another tile labelled Highway is dropped. Both apply when labelling and when loading
the labelled dataset, so labels made before the change still work. Loading also drops River/SeaLake
labels on windows without a water pixel (see step 2 below), except yours; it reads every image to
count them, about 3 minutes.

EuroSAT labels whole images, so a window's label is only its image's label. This script builds a
window dataset in rounds (default 3 rounds of 100 training images per class, all 49 windows each,
plus every image you already labelled a window of). It needs `window_features.csv` from
`prepare_windows.py`: a scaler and k-means (40 centroids) are fitted once on its training windows,
never on test images, and reused in every round and for later predictions.
1. each window's 73 features are scaled and its distance to every saved centroid is added as a feature;
2. the forest trains on the image labels (your labels override them and weigh 5x more), using 8
   random windows per image plus all your labels (neighbouring windows overlap, so the rest add
   little but time). It scores every window with trees that did not train on it, relabels windows
   it is at least 80% sure belong to another class, drops windows below 40%, and retrains.
   Windows of River/SeaLake tiles that the forest sees as clearly land (water probability
   below 20%: banks, shores) are relabelled to that land class. A River/SeaLake window without a
   single water pixel (green above both near infrared and shortwave infrared, i.e. NDWI and MNDWI
   above 0) gets the forest's land class, or is dropped if the forest still says water: without
   this, riverside trees taught the model that dark woodland is River.
   Relabels are recomputed from the image labels every round, so mistakes don't build up;
3. it shows you about 30 critical windows, one per cluster: the window outlined on its image and
   enlarged. Type the class number (0–8) in the terminal, `m` for mixed / unsure (the window is dropped), `s` to skip,
   `q` to stop the round. Before your answers are used, it prints how often the automatic label
   matched yours.

Your answers go to `ProcessedData4Train/human_labels.csv` straight away and are reused on every run; the final label
and source (`image`, `auto`, `human`, `dropped`) of every window go to `ProcessedData4Train/window_labels.csv.gz`, the
labelled dataset (gzipped labels only, about 1.5 MB for 317,520 windows, small enough for git). Their
73 features go to `window_labels_features.csv` (about 160 MB, ignored by git); `grid_search_labelled.py`
and `train_labelled.py` read both. At the end, `window_labels.png`
shows sample training windows for each label, framed by where the label came from (your label,
relabelled by the forest, or the image label). Before that it prints statistics: windows used and dropped,
per-class counts before and after relabelling, a table of label changes, and how your labels
compare with the image labels and with the automatic ones.

- The labelled images are split 80/20 by image (stratified by class, seed 42), like the
  whole-image model. Test windows keep their cleaned labels: yours, the forest's relabels, or the
  image label; dropped windows are left out.
- `grid_search_labelled.py` searches `n_estimators` and `max_depth` with `min_samples_leaf` fixed at 8 (4 combinations) with 5-fold
  cross-validation grouped by image and macro-F1, on 8 random windows per training image plus all
  your labelled ones (your labels weigh 5×). Writes `cv_results_labelled.csv`.
- `train_labelled.py` trains the final model with the grid search's best parameters, except
  `min_samples_leaf`, fixed at 8 (`MIN_LEAF`): smaller leaves make the file too big. Three forests are saved together:
  - the **main forest** sees each window's own features plus a **water context**: the mean NDWI and
    the share of water windows among the 24 windows around it (5×5). It decides land vs water and
    the land class, so land on a riverbank is not pulled into River;
  - for windows it calls water, a **River/SeaLake decider** chooses between the two from the class
    probabilities of the same 24 neighbours (from a third, stage-1 forest): a river has banks
    around it, a lake has more lake;
  - a window **without a water pixel** is never River or SeaLake: its water probability goes to the
    land classes, in evaluation and in the web app alike.

  It reports everything per window: loss curve and confusion matrix (`labelled_results.png`), test accuracy, macro-F1, log
  loss, per-class results, and accuracy on the test windows you labelled. It saves
  `models/labelled_window_model.joblib` with the scaler and the 40 centroids. It does not predict
  whole tiles.
  The model is kept under 90 MB (GitHub refuses files over 100 MB): it is saved with lzma
  compression, and if its trees would still be too large, it is refitted with `min_samples_leaf`
  doubled until it fits. The printed hyperparameters show the value used.

The web app uses `models/labelled_window_model.joblib` as its default window model. In Python, a new
image is classified window by window without refitting k-means:
```python
import joblib, tifffile
from train_labelled import predict_windows
grid, proba = predict_windows(joblib.load("models/labelled_window_model.joblib"), tifffile.imread("some_tile.tif"))
# grid: 7x7 array with the class of each window
```

**Road U-Net (approach 3, roads and highways per pixel):**
```
uv sync --group roads
uv run --group roads road_masks.py
uv run --group roads train_roads.py
```
The `roads` group adds PyTorch, pyproj, pyarrow and shapely. The web app needs only PyTorch, for the
road layer: the Docker image installs its CPU-only build, and CI leaves the group out.

EuroSAT has no road labels, but every tile is a GeoTIFF that knows where it is: its UTM zone,
corner and 10 m pixel size are in its tags. `road_masks.py` asks the
[ohsome API](https://docs.ohsome.org/ohsome-api/v2/) (historical OpenStreetMap data) for the roads
inside each tile as mapped on 1 June 2017, the time of the EuroSAT images, and draws them into a
64×64 mask: motorways and trunk roads 3 px wide (about 30 m), primary and secondary roads 2 px, ramps
1 px. Smaller roads are left out because most are not visible at 10 m. It needs a free ohsome API
key from <https://account.heigit.org>: put `ohsome_api_key = "<key>"` in `config.toml` (ignored by
git), or set `OHSOME_API_KEY`. Answers are cached in `osm_cache/`, so a stopped run resumes. It
writes `ProcessedData4Train/road_masks.npz` and `road_masks.png` (sample tiles with their roads in
red). The public Overpass API was tried first, but it is meant for people rather than batch jobs
and was often at capacity.

`train_roads.py` trains a small U-Net (3 down/up levels, about 0.5 M parameters) on 8 inputs:
B02, B03, B04, B08, B11, B12, NDVI and NDBI. It uses the same 80/20 split by image as the other
models, with 10% of the training tiles kept apart to choose the best epoch and the probability
threshold. The loss is binary cross-entropy + Dice, and training tiles are randomly flipped and
turned. It reports, per test pixel, IoU, precision, recall, F1 and a *relaxed* F1 that accepts
a prediction within 1 px of an OpenStreetMap road (the lines themselves are about a pixel off),
overall and per tile class. It saves `models/road_unet.pt` and `road_results.png` (loss curve and
example test tiles: image, OSM roads, prediction). About 90 s per epoch on 8 CPU cores, 45 min in all.

Results on the 1,620 test tiles (1.5% of their pixels are road):

| Test pixels | IoU | Precision | Recall | F1 | Relaxed F1 (1 px tolerance) |
|---|---|---|---|---|---|
| All tiles | 0.444 | 0.602 | 0.629 | 0.615 | 0.760 |
| Highway tiles (11.3% road) | 0.565 | 0.652 | 0.808 | 0.722 | 0.889 |
| Industrial | 0.208 | 0.390 | 0.309 | 0.345 | 0.451 |
| River | 0.226 | 0.509 | 0.288 | 0.368 | 0.474 |
| Residential | 0.075 | 0.317 | 0.089 | 0.139 | 0.199 |

Motorways and main roads in open country are found well: on Highway tiles 88% of the road pixels
are found within a pixel, and 90% of what the model marks is a road. Roads inside towns are mostly
missed. There, many visible streets are smaller roads that are left out of the target, so the model
has learnt to ignore street-like lines in built-up areas. The model also draws roads a little wider
than the target (14% of Highway pixels against 11%). Tiles with no road in the target rarely get a
false road: 5 of 180 HerbaceousVegetation tiles, none of the Forest tiles. The probabilities are
almost all close to 0 or 1, so the threshold barely matters (relaxed F1 0.754–0.760 for 0.02–0.5).
Possible next steps: add `tertiary` roads to the target, or train longer.

**Labelling in the browser:** the web app's **Label windows** page runs the same labelling loop
as `label_windows.py`, with you answering in the browser instead of the terminal. Choose
the images per class (`all` or a number), the rounds and the window features file, then press
Start. Each question shows the tile with the window outlined and the window enlarged; answer with
the class buttons or keys `0`–`8`, `m` (mixed / unsure), `s` (skip) or `q` (stop the round). Every
answer goes straight to `ProcessedData4Train/human_labels.csv`. The log shows each message with the clock time and the
time since the start. At the end the page shows the statistics as tables (totals, per class, a
heat table of label changes, your labels) and the `window_labels.png` sample figure.

**Web interface:**
```
uv run app.py
```
Then open <http://127.0.0.1:5000> and upload a `.tif` from `data/EuroSAT_MS`, or click one of the sample tiles below the upload button. The top of the
page shows the whole-image prediction. Below it is the window map: each coloured square is one
window's class (hover for its confidence; a square split along the diagonal has two likely classes:
top under 60% and runner-up at least 25%, both shown on hover), with window counts per class and the averaged
prediction. If the road model is available, its roads are drawn in translucent red over the tile (with a
*Show roads* switch), and a third block gives the share of the tile marked as road.

The app loads `models/model.joblib` and, for windows, `models/labelled_window_model.joblib` by
default, plus `models/road_unet.pt` when PyTorch is installed. Start it with
`uv run --group roads app.py` to get the road layer (the Docker image has it too); plain `uv run app.py`
leaves PyTorch out, and the road block then says how to add it. If a model is missing, its section
shows how to build one. To start with other models,
give their names (files in `models/`), for example the quick-check whole-image model:
```
uv run app.py test_model
```
Stop it with Ctrl+C.

**Train & validate page** (<http://127.0.0.1:5000/train>): trains all three approaches from the browser.
- **Approach:**
  - *1 · Whole image:* the settings below.
  - *2 · Labelled windows:* grid search (`grid_search_labelled.py`) and/or training
    (`train_labelled.py`) on the labels made on the Label windows page, with their 80/20 split by
    image. Only `n_estimators`, `max_depth` and `min_samples_leaf` (default 8) are set here. It
    needs `window_features.csv`, `window_labels.csv.gz` and `window_labels_features.csv`, and reads the
    default dataset folder. A grid search run here also rewrites `cv_results_labelled.csv`.
  - *3 · Road U-Net:* `train_roads.py` for the given number of epochs (default 30, about 90 s each on
    CPU). It needs PyTorch (start the app with `uv run --group roads app.py`) and
    `ProcessedData4Train/road_masks.npz`, and reads the default dataset folder.

  An approach that can't run is greyed out, with what is missing.
- **Mode** (not for the road U-Net):
  - *Train only:* one value per hyperparameter.
  - *Validate only:* comma-separated values; every combination is cross-validated (up to 100).
  - *Validate, then train the best.*
- **Data used (%)** (whole image only): share of the images in each class to use.
- **Test share (%):** how much of that data is held out for testing (5–50%); the rest is used
  for training and cross-validation.
- **Hyperparameters:** `n_estimators`, `max_depth`, `max_features`, `min_samples_split`,
  `min_samples_leaf`, plus the number of cross-validation folds.

- **Model name** (when training): shown in the Classify page and used as the file name
  `models/<name>.joblib` (`.pt` for the road U-Net). It defaults to `image_model`, `window_model` or
  `road_unet` plus date and time. An existing file is never overwritten: the page asks for another name.

The page shows each stage's progress, a live log, the validation ranking and the trained model's
test scores. **Use in classifier** loads the new model into the Classify page (for the road
U-Net: its road layer).

**Choosing models on the Classify page:** the *Models* card at the top has one list for
whole-image models and one for labelled window models. It lists every model in `models/`. Picking one loads it immediately. The name of the model in use is shown in each
section heading and parameter table. The choice lasts until the app restarts. Features
from the last run are kept in memory, so a second run with the same data settings skips
reading the images.

**Default dataset folder:** the training page's *Dataset folder* field starts with the default.
That is `data/EuroSAT_MS` until you type another folder and click **Save as default**. The
folder is checked for images before it is saved, and the scripts use the same default.

## Notes

- **All models are saved in `models/` only**, by the scripts and by the web app. Where a script
  takes a model file name, any folder in it is ignored.
- A model file only loads with the scikit-learn version it was trained with. If you change
  package versions, re-run `train_final.py`.
- Train and test sets are split once (80/20, stratified, seed 42) and shared by
  `grid_search.py` and `train_final.py`, so test images are never used for tuning.
- Ordinary RGB photos cannot be classified; only 13-band EuroSAT_MS GeoTIFFs are accepted.
