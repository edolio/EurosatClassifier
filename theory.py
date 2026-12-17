"""The "How it works" page: theory of the data, the preprocessing and the three approaches.

Figures and numbers come from static/theory/ (made by theory_assets.py from the real data and the
shipped models). app.py wraps STYLE and BODY with the shared CSS and top bar.
"""
import json
from pathlib import Path

DATA_FILE = Path(__file__).resolve().parent / "static" / "theory" / "theory.json"

# Sentinel-2 bands: name, region, centre wavelength (nm), native resolution (m), what it shows.
BANDS = [
    ("B01", "Coastal aerosol", 443, 60, "Haze and fine particles in the air. Recorded at 60 m, so it looks blurred: EuroSAT enlarges every band to 10 m pixels."),
    ("B02", "Blue", 490, 10, "Blue light. The air scatters it the most, which is why raw images look hazy. Water and shadows are dark, roofs and roads bright."),
    ("B03", "Green", 560, 10, "Green light. Plants reflect a little more green than red, and clear water reflects more green than infrared: the basis of NDWI."),
    ("B04", "Red", 665, 10, "Red light. Chlorophyll absorbs it, so vegetation is dark here and bare soil, roofs and roads are bright."),
    ("B05", "Red edge 1", 705, 20, "The start of the red edge: the steep rise in plant reflectance between red and infrared. Sensitive to chlorophyll content."),
    ("B06", "Red edge 2", 740, 20, "Middle of the red edge. Healthy vegetation is already much brighter here than in red."),
    ("B07", "Red edge 3", 783, 20, "Top of the red edge, close to the near infrared plateau."),
    ("B08", "Near infrared", 842, 10, "Leaves reflect near infrared strongly; water absorbs it almost completely. Vegetation is bright and the river is black."),
    ("B8A", "Narrow near infrared", 865, 20, "A narrower near infrared band, less disturbed by water vapour. Stored last in the EuroSAT files."),
    ("B09", "Water vapour", 945, 60, "Measures water vapour in the atmosphere. Says little about the ground and is coarse (60 m)."),
    ("B10", "Cirrus", 1375, 60, "Detects thin high clouds. Water vapour absorbs this wavelength, so the ground is almost invisible."),
    ("B11", "Shortwave infrared 1", 1610, 20, "Sensitive to moisture in soil and leaves. Built-up areas and bare soil are bright, vegetation darker, water black."),
    ("B12", "Shortwave infrared 2", 2190, 20, "Like B11, further into the infrared. Separates bare soil, rock and roofs from vegetation."),
]
COMPOSITES = [
    ("rgb", "True colour", "B04 · B03 · B02", "Red, green and blue bands shown as red, green and blue: roughly what your eyes would see from above."),
    ("false", "False colour", "B08 · B04 · B03", "Near infrared shown as red. Vegetation glows red, water turns black, and built-up areas look grey-cyan."),
    ("swir", "Shortwave", "B12 · B08 · B04", "Shortwave infrared shown as red. Bare soil and roofs stand out from vegetation; water stays very dark."),
]
INDICES = [
    ("NDVI", "B08", "B04", "Vegetation", "Green plants reflect much more near infrared than red: dense vegetation is +0.6 to +0.9, soil and roofs near 0, water below 0."),
    ("NDWI", "B03", "B08", "Water", "Clear water reflects more green than near infrared, so it is above 0. On its own it also fires on some roofs and asphalt."),
    ("MNDWI", "B03", "B11", "Water (shortwave)", "Like NDWI with shortwave infrared. A pixel counts as water in this project only when NDWI and MNDWI are both above 0. Used for that test only, not as a feature."),
    ("NDBI", "B11", "B08", "Built-up", "Roofs, roads and bare soil reflect more shortwave than near infrared: they are above 0, vegetation below."),
    ("NDMI", "B08", "B11", "Moisture", "Water content of vegetation: moist canopies are high, dry or built-up surfaces low."),
]
# U-Net blocks: id, x, y, width, height, label, description (geometry in SVG units; height ~ tile size, width ~ channels).
UNET = [
    ("in", 24, 40, 10, 128, "8 × 64×64", "Input: 8 maps of 64 × 64 pixels. Six bands (B02, B03, B04, B08, B11, B12) as reflectance, plus NDVI and NDBI, each normalised with the training mean and spread."),
    ("e0", 92, 40, 18, 128, "16 × 64×64", "Level 1, encoder: two 3 × 3 convolutions (each with batch normalisation and ReLU) turn the 8 inputs into 16 feature maps at full resolution. They respond to edges and thin lines."),
    ("e1", 182, 208, 26, 64, "32 × 32×32", "Level 2, encoder: max pooling halves the size to 32 × 32, then two convolutions make 32 feature maps. Each value now sees a wider area of the tile."),
    ("e2", 276, 300, 36, 32, "64 × 16×16", "Level 3, encoder: 16 × 16 pixels, 64 feature maps. Patterns here span tens of pixels: road crossings, river banks, built-up blocks."),
    ("mid", 418, 352, 50, 16, "128 × 8×8", "Bottleneck: 8 × 8 pixels, 128 feature maps. The widest view of the tile: each value summarises an area of about 160 × 160 m and more."),
    ("d2", 576, 300, 36, 32, "64 × 16×16", "Level 3, decoder: a transposed convolution doubles the size back to 16 × 16; the encoder's level-3 maps are copied across (skip connection) and two convolutions merge them."),
    ("d1", 672, 208, 26, 64, "32 × 32×32", "Level 2, decoder: back to 32 × 32, merged with the encoder's level-2 maps, which still know exactly where each edge was."),
    ("d0", 762, 40, 18, 128, "16 × 64×64", "Level 1, decoder: full resolution again, merged with the first encoder maps. Thin roads need these sharp, pixel-exact details."),
    ("out", 846, 40, 10, 128, "1 × 64×64", "Output: a 1 × 1 convolution and a sigmoid give one road probability per pixel. Pixels above the threshold (0.10, chosen on validation tiles) are drawn as road."),
]
GLOSSARY = [
    ("sentinel", "Sentinel-2", "A pair of European Space Agency satellites (2A and 2B) that photograph all land on Earth about every 5 days in 13 spectral bands, at 10 to 60 m per pixel."),
    ("band", "Spectral band", "One range of wavelengths a sensor records, stored as one grey-level image. Sentinel-2 has 13: visible light, red edge, near infrared and shortwave infrared."),
    ("reflectance", "Reflectance", "The share of incoming sunlight a surface sends back, from 0 to 1. EuroSAT stores it multiplied by 10,000 as whole numbers."),
    ("resolution", "Spatial resolution", "The ground size of one pixel. In EuroSAT every pixel is 10 × 10 m, so a 64 × 64 tile covers 640 × 640 m."),
    ("tile", "Tile", "One EuroSAT image: 64 × 64 pixels, 13 bands, one land-cover class."),
    ("geotiff", "GeoTIFF", "An image file that also stores where on Earth it lies: its coordinate system, corner position and pixel size."),
    ("utm", "UTM", "Universal Transverse Mercator: a map grid that splits the Earth into 60 zones and gives positions in metres east and north. EuroSAT tiles use it."),
    ("index", "Spectral index", "A number computed per pixel from two bands, usually (a − b) / (a + b), between −1 and +1, that highlights one kind of surface."),
    ("rf", "Random Forest", "Many decision trees, each trained on a random sample of the data and of the features. The share of trees voting for a class is its probability."),
    ("cv", "Cross-validation", "Splitting the training data into k parts and training k times, each time testing on the part left out. Used to compare settings without touching the test set."),
    ("f1", "Macro-F1", "F1 is the balance of precision and recall for one class; macro-F1 is its average over the classes, so a rare class counts as much as a common one."),
    ("logloss", "Log loss", "How far the predicted probabilities are from the truth. Low when the model is confident and right; it punishes confident mistakes hard."),
    ("kmeans", "k-means", "An unsupervised method that places k centres (centroids) among the data so every point is close to one of them. Needs no labels."),
    ("oob", "Out-of-bag", "Each tree of a Random Forest skips about a third of the training rows. Scoring a row only with the trees that skipped it gives an honest prediction for training data."),
    ("cnn", "Convolution", "A small filter (here 3 × 3 pixels) slid over an image; it learns to respond to local patterns such as edges and lines."),
    ("unet", "U-Net", "A convolutional network that first shrinks the image to see context, then grows it back to full size, copying details across with skip connections. Gives one answer per pixel."),
    ("iou", "IoU", "Intersection over union: road pixels found by both model and target, divided by pixels marked by either. 1 is perfect."),
    ("osm", "OpenStreetMap", "A free world map made by volunteers. Its road lines, as mapped in June 2017, are the road targets here."),
]


def _spectra(d, colors):
    """SVG geometry of the mean spectrum of every class (x: wavelength, y: reflectance)."""
    waves = {b[0]: b[2] for b in BANDS}
    w, h, left, right, top, bottom = 720, 310, 52, 16, 30, 40
    top_val = max(max(v) for v in d["spectra"].values())
    ymax = -(-top_val // 0.05) * 0.05
    x = lambda nm: left + (nm - 400) / (2250 - 400) * (w - left - right)
    y = lambda r: top + (1 - r / ymax) * (h - top - bottom)
    lines = [{"cls": c, "color": colors.get(c, "#888"),
              "points": " ".join(f"{x(waves[b]):.1f},{y(v):.1f}" for b, v in zip(d["by_wave"], vals)),
              "end": (x(waves[d["by_wave"][-1]]), y(vals[-1]))}
             for c, vals in d["spectra"].items()]
    yticks = [{"y": y(t), "label": f"{t:.2f}"} for t in [i * 0.05 for i in range(int(round(ymax / 0.05)) + 1)]]
    xticks = [{"x": x(waves[b]), "band": b} for b in d["by_wave"]]
    return {"w": w, "h": h, "lines": lines, "yticks": yticks, "xticks": xticks, "left": left, "right": w - right,
            "base": h - bottom, "top": top, "visible": (x(400), x(700))}


def context(colors):
    """Template variables, or None when theory_assets.py has not been run."""
    try:
        d = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    return {"d": d, "bands": BANDS, "composites": COMPOSITES, "indices": INDICES, "unet": UNET,
            "glossary": GLOSSARY, "chart": _spectra(d, colors), "total": sum(d["counts"].values())}


STYLE = """<style>
.doc{display:grid;grid-template-columns:236px minmax(0,1fr)}
.toc{position:sticky;top:0;align-self:start;max-height:100vh;overflow:auto;padding:36px 20px 36px 40px;border-right:1px solid var(--rule)}
.toc ol{list-style:none;margin:12px 0 0;padding:0}
.toc ol ol{margin:2px 0 6px}
.toc li li a{padding-left:14px;font-size:var(--s-small)}
.toc a{display:block;padding:5px 0;color:var(--collar);text-decoration:none;transition:color .2s}
.toc a:hover{color:var(--ink)}
.toc a[aria-current]{color:var(--ink);font-weight:600}
.toc a[aria-current]::before{content:"";display:inline-block;width:6px;height:6px;margin:0 8px 2px -14px;background:var(--purple)}
.toc li li a[aria-current]::before{margin-left:-14px}
.read{padding:36px 48px 96px;max-width:1120px;min-width:0}
.read h1{font:700 26px/1.15 var(--narrow);margin-bottom:14px}
.read h2{font:700 26px/1.15 var(--narrow);margin-bottom:6px;scroll-margin-top:24px}
.read h3{font:600 15px/1.3 Archivo,sans-serif;margin:34px 0 0;scroll-margin-top:24px}
.read section{border-top:1px solid var(--rule);padding:44px 0 8px;margin-top:44px}
.read p,.read ul,.read ol.steps{max-width:70ch;margin-top:12px}
.read ul,.read ol.steps{padding-left:20px}.read li{margin-top:6px}.read li::marker{color:var(--collar)}
.lede{color:var(--ink);max-width:70ch}
.read table{max-width:880px;margin-top:16px}
.read td,.read th{padding-right:16px}
.read figure{margin:24px 0 0}
.read figcaption{font-size:var(--s-small);color:var(--collar);margin-top:10px;max-width:80ch}
.answer{color:var(--purple);font-weight:600}
.term{color:var(--ink);text-decoration:underline dotted var(--collar);text-underline-offset:3px;cursor:help}
.term:hover{text-decoration-color:var(--purple)}
#tip{position:fixed;z-index:20;max-width:min(320px,calc(100vw - 24px));background:var(--ink);color:var(--ground);font-size:var(--s-small);line-height:1.45;padding:8px 11px;border-radius:3px;box-shadow:0 6px 18px rgba(0,0,0,.45);pointer-events:none;opacity:0;transition:opacity .12s}
#tip.on{opacity:1}#tip b{display:block}
.px{image-rendering:pixelated;display:block;width:100%;height:auto}
.frame{outline:1px solid var(--ink);box-shadow:0 0 0 4px var(--ground),0 0 0 5px var(--collar)}
/* class gallery */
.gallery{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:22px 18px;margin-top:20px;max-width:880px}
.gallery figure{margin:0}.gallery img{border:1px solid var(--rule2)}
.gallery figcaption{margin-top:8px;color:var(--ink);font-size:var(--s-small);display:grid;grid-template-columns:10px 1fr;column-gap:7px;align-items:center;overflow-wrap:anywhere}
.gallery figcaption span{grid-column:2;color:var(--collar)}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;flex:none}
/* band deck */
.deck{position:relative;width:290px;height:220px;margin:22px 0 0}
.deck img{position:absolute;width:160px;left:0;top:0;border:1px solid var(--ground);transform:translate(calc(var(--k) * 4px),calc(var(--k) * 3px));transition:transform .5s cubic-bezier(.16,1,.3,1)}
.deck:hover img,.deck:focus-within img{transform:translate(calc(var(--k) * 10px),calc(var(--k) * 7px))}
.deck-row{display:grid;grid-template-columns:300px minmax(0,1fr);gap:40px;align-items:start}
/* explorers */
.explorer{display:grid;grid-template-columns:340px minmax(0,1fr);gap:40px;margin-top:22px;align-items:start}
.explorer .view{position:relative}
.chips{display:flex;flex-wrap:wrap;gap:6px}
.chips+.chips{margin-top:14px}
.chip{font:500 var(--s-small)/1.2 Archivo,sans-serif;color:var(--ink);background:transparent;border:1px solid var(--rule);border-radius:4px;padding:8px 11px;cursor:pointer;text-align:left;transition:border-color .15s,background .15s}
.chip small{display:block;color:var(--collar);font-size:13px;margin-top:2px;font-weight:400}
.chip:hover{border-color:var(--collar)}
.chip[aria-pressed=true]{border-color:var(--purple);background:color-mix(in srgb,var(--purple) 13%,transparent)}
.group{margin-top:16px}.group .caps{display:block;margin-bottom:8px}
.cap{margin-top:18px;max-width:62ch;min-height:72px}.cap b{display:block}
.ramp{display:grid;grid-template-columns:auto 1fr auto;gap:10px;align-items:center;margin-top:12px;font-size:var(--s-small);color:var(--collar);max-width:340px}
.ramp i{height:8px;border-radius:2px}
.formula{font:13px/1.4 ui-monospace,Consolas,monospace;color:var(--ink)}
/* spectra */
.chart{display:grid;grid-template-columns:minmax(0,720px) 220px;gap:24px;margin-top:20px;align-items:start}
.chart svg{width:100%;height:auto;overflow:visible}
.chart text{fill:var(--collar);font:13px Archivo,sans-serif}
.chart .grid{stroke:var(--rule2)}.chart .axis{stroke:var(--rule)}
.chart polyline{fill:none;stroke-width:2;stroke-linejoin:round;transition:opacity .2s,stroke-width .2s}
.chart.focus polyline{opacity:.12}.chart.focus polyline.on{opacity:1;stroke-width:3}
.legend{list-style:none;margin:0;padding:0}
.legend button{display:flex;align-items:center;gap:8px;width:100%;font:inherit;font-size:var(--s-small);color:var(--ink);background:none;border:0;border-bottom:1px solid var(--rule2);padding:6px 0;cursor:pointer;text-align:left}
.legend button:hover,.legend button[aria-pressed=true]{color:var(--purple)}
/* flow */
.flow{display:flex;align-items:stretch;flex-wrap:wrap;gap:0;margin:22px 0 0;padding:0;list-style:none;max-width:980px}
.flow li{flex:1 1 0;min-width:150px;padding:12px 14px;border:1px solid var(--rule);margin:0}
.flow li+li{border-left:0;position:relative}
.flow li+li::before{content:"";position:absolute;left:-6px;top:50%;width:10px;height:10px;background:var(--ground);border-top:1px solid var(--collar);border-right:1px solid var(--collar);transform:translateY(-50%) rotate(45deg)}
.flow b{display:block;font-weight:600}.flow span{font-size:var(--s-small);color:var(--collar)}
.flow li.out b{color:var(--purple)}
.stats{display:flex;gap:0;margin-top:20px;max-width:880px;border-top:1px solid var(--rule);border-bottom:1px solid var(--rule)}
.stats div{flex:1;padding:12px 16px 12px 0}.stats div+div{padding-left:16px;border-left:1px solid var(--rule2)}
.stats b{display:block;font:600 15px/1.3 Archivo,sans-serif;color:var(--purple)}.stats span{font-size:var(--s-small);color:var(--collar)}
/* window explorer */
.wtile{position:relative;width:340px;aspect-ratio:1}
.wtile>img{position:absolute;inset:0}
.wcell{position:absolute;width:12.5%;height:12.5%;opacity:.62;border:0;padding:0;cursor:pointer;box-shadow:inset 0 0 0 .5px rgba(14,21,19,.8);transition:opacity .2s,background-color .25s}
.wcell.none{background:repeating-linear-gradient(135deg,transparent 0 3px,rgba(219,228,222,.55) 3px 4px)!important;opacity:.8}
.wcell:hover,.wcell:focus-visible,.wcell.cur{opacity:.95;outline:2px solid var(--ink);outline-offset:-1px;z-index:3}
.wtile.ctx .wcell{opacity:.18}.wtile.ctx .wcell.near{opacity:.62}.wtile.ctx .wcell.cur{opacity:.95}
.foot{position:absolute;border:2px dashed var(--purple);pointer-events:none;z-index:4;display:none}
.wtile.ctx .foot{display:block}
.wlegend{display:flex;flex-wrap:wrap;gap:6px 14px;margin-top:14px;font-size:var(--s-small);color:var(--collar)}
.wlegend span{display:inline-flex;align-items:center;gap:6px}
dl.info{display:grid;grid-template-columns:150px 1fr;gap:4px 12px;margin:16px 0 0;font-size:var(--s-small);max-width:520px}
dl.info dt{color:var(--collar)}dl.info dd{margin:0}
/* roads */
.roads{display:grid;grid-template-columns:repeat(3,220px);gap:28px;margin-top:22px}
.roads figure{margin:0}.roads .stack{position:relative}.roads .stack img+img{position:absolute;inset:0}
.toggle{display:inline-flex;align-items:center;gap:8px;margin-top:14px;font-size:var(--s-small);cursor:pointer}
/* U-Net */
.unet svg{width:100%;max-width:900px;height:auto;display:block;margin-top:20px}
.unet text{fill:var(--collar);font:13px Archivo,sans-serif}
.unet .blk rect{fill:var(--raise);stroke:var(--collar);stroke-width:1;transition:fill .15s,stroke .15s}
.unet .blk{cursor:pointer;outline:none}
.unet .blk:hover rect,.unet .blk:focus rect,.unet .blk.on rect{fill:color-mix(in srgb,var(--purple) 22%,var(--raise));stroke:var(--purple)}
.unet .blk.out rect{fill:color-mix(in srgb,var(--purple) 40%,var(--raise));stroke:var(--purple)}
.unet .blk.in rect{fill:var(--ink)}
.unet path{fill:none;stroke:var(--collar);stroke-width:1.3;marker-end:url(#arr)}
.unet marker path{marker-end:none}
.unet path.skip{stroke-dasharray:4 4;stroke:var(--collar);opacity:.7}
.unet .key{display:flex;gap:22px;flex-wrap:wrap;font-size:var(--s-small);color:var(--collar);margin-top:6px}
.unet .key i{display:inline-block;width:22px;height:0;border-top:1.5px solid var(--collar);vertical-align:middle;margin-right:7px}
.unet .key i.d{border-top-style:dashed}
/* glossary */
dl.gloss{display:grid;grid-template-columns:190px minmax(0,62ch);gap:0;margin:18px 0 0}
dl.gloss dt,dl.gloss dd{padding:9px 0;border-bottom:1px solid var(--rule2);margin:0}
dl.gloss dt{font-weight:600;scroll-margin-top:24px}
dl.gloss dt:target,dl.gloss dt:target+dd{color:var(--purple)}
.scrollfig{max-width:100%}
@media (max-width:1100px){
.doc{grid-template-columns:1fr}
.toc{position:sticky;top:0;z-index:10;max-height:none;display:flex;overflow-x:auto;padding:0 16px;border-right:0;border-bottom:1px solid var(--rule);background:var(--ground);scrollbar-width:none}
.toc>.caps,.toc ol ol{display:none}
.toc ol{display:flex;gap:20px;margin:0}
.toc a{white-space:nowrap;padding:12px 0}
.toc a[aria-current],.toc a.in{color:var(--ink);font-weight:600;box-shadow:inset 0 -2px 0 var(--purple)}
.toc a[aria-current]::before{display:none}
.read{padding:32px 32px 80px}
.read [id],dl.gloss dt{scroll-margin-top:60px}
}
@media (max-width:760px){
.top{padding:0 16px;gap:4px 24px}.top nav{gap:20px}
.read{padding:28px 16px 64px}
.read section{padding-top:36px;margin-top:36px}
.read table{display:block;overflow-x:auto}
.read td,.read th{min-width:104px}
.gallery{grid-template-columns:repeat(2,minmax(0,1fr));gap:18px 14px}
.deck-row,.explorer,.chart{grid-template-columns:minmax(0,1fr);gap:20px}
.deck{height:210px}.deck-row p{margin-top:0!important}
.explorer .view{max-width:340px}.wtile{width:100%}
.explorer[data-switch] .view{max-width:230px}  /* image and chips fit one screen */
.cap{min-height:0}
.legend{display:grid;grid-template-columns:1fr 1fr;column-gap:16px}
.scrollfig,.unet{overflow-x:auto}
.scrollfig svg{min-width:600px}.unet svg{min-width:720px}
.flow{flex-direction:column}
.flow li{min-width:0}.flow li+li{border-left:1px solid var(--rule);border-top:0}
.flow li+li::before{left:50%;top:-6px;transform:translateX(-50%) rotate(135deg)}
.stats{display:grid;grid-template-columns:1fr 1fr}
.stats div,.stats div+div{padding:12px 12px 12px 0;border-left:0}
.stats div:nth-child(even){padding-left:12px;border-left:1px solid var(--rule2)}
.stats div:nth-child(n+3){border-top:1px solid var(--rule2)}
.roads{grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}
dl.info{grid-template-columns:110px 1fr}
dl.gloss{grid-template-columns:minmax(0,1fr)}
dl.gloss dt{border-bottom:0;padding-bottom:0}
}
.miss{padding:40px}
</style>"""

BODY = """
{% macro t(id, text) %}<a class="term" href="#g-{{ id }}" data-g="{{ id }}">{{ text }}</a>{% endmacro %}
{% macro cls(c) %}{% if c in water %}<span class="water">{{ c }}</span>{% else %}{{ c }}{% endif %}{% endmacro %}
{% if not d %}<main class="miss"><h1>How it works</h1><p class="muted">The figures for this page are missing. Run <code>uv run --group roads theory_assets.py</code> (needs the dataset) and reload.</p></main>{% else %}
{% set m = d.metrics %}
<div class="doc">
<nav class="toc" aria-label="On this page"><span class="caps">On this page</span>
<ol>
<li><a href="#overview">Overview</a></li>
<li><a href="#data">The data</a><ol><li><a href="#classes">Ten classes</a></li><li><a href="#bands">Thirteen bands</a></li><li><a href="#spectra">Spectral signatures</a></li><li><a href="#geo">Where a tile lies</a></li></ol></li>
<li><a href="#prep">Preprocessing</a><ol><li><a href="#indices">Spectral indices</a></li><li><a href="#features">73 features</a></li><li><a href="#split">Sample and split</a></li></ol></li>
<li><a href="#a1">1 · Whole image</a></li>
<li><a href="#a2">2 · Labelled windows</a><ol><li><a href="#a2-windows">Windows</a></li><li><a href="#a2-labels">Cleaning the labels</a></li><li><a href="#a2-model">The model</a></li></ol></li>
<li><a href="#a3">3 · Road U-Net</a><ol><li><a href="#a3-target">Road targets</a></li><li><a href="#a3-net">The network</a></li><li><a href="#a3-train">Training and scores</a></li></ol></li>
<li><a href="#glossary">Glossary</a></li>
</ol></nav>

<main class="read">
<div id="overview" data-spy>
<h1>How it works</h1>
<p class="lede">This project looks at small satellite images of Europe and says what covers the ground: fields, forest, houses, water. It does so in three ways, each answering a finer question than the one before. This page explains the data, how it is prepared, and the idea behind each approach. Underlined terms are explained when you point at them, and again in the <a href="#glossary">glossary</a>.</p>
<p>All pictures on this page come from the real dataset, and one tile, <code>{{ d.demo }}</code>, is followed through every approach. All scores are those of the models shipped with the project.</p>
<table>
<thead><tr><th>Approach</th><th>Looks at</th><th>Answers</th><th>Model</th><th class="num">Test score</th></tr></thead>
<tbody>
<tr><td><a href="#a1">1 · Whole image</a></td><td>the whole 64 × 64 px tile</td><td>one class for the tile</td><td>{{ t("rf", "Random Forest") }} on 73 numbers</td><td class="num">{{ "%.1f"|format(m.whole.test_accuracy*100) }}% of tiles</td></tr>
<tr><td><a href="#a2">2 · Labelled windows</a></td><td>16 × 16 px windows, 49 per tile</td><td>one class per window: a map</td><td>Random Forest with neighbour context</td><td class="num">{{ "%.1f"|format(m.windows.window_accuracy*100) }}% of windows</td></tr>
<tr><td><a href="#a3">3 · Road U-Net</a></td><td>every pixel</td><td>road or not road</td><td>{{ t("unet", "U-Net") }} (neural network)</td><td class="num">road F1 {{ "%.2f"|format(m.road.f1) }}</td></tr>
</tbody></table>
</div>

<section id="data" data-spy>
<h2>The data: EuroSAT</h2>
<p>EuroSAT is a public dataset of {{ "{:,}".format(total) }} small images taken by the {{ t("sentinel", "Sentinel-2") }} satellites over 34 European countries. Each image, called a {{ t("tile", "tile") }}, is 64 × 64 pixels. One pixel covers 10 × 10 m of ground (the {{ t("resolution", "spatial resolution") }}), so a tile shows a square of 640 × 640 m: about the size of a village centre or a few large fields.</p>
<p>Every tile has exactly one label, the land cover that dominates it. Nobody labelled individual pixels: a <span class="water">River</span> tile also contains the banks, the bridge and the houses next to the river. This detail shapes approaches 2 and 3.</p>

<h3 id="classes" data-spy>Ten classes</h3>
<p>The ten classes and how many tiles each has. A sample tile of each, in true colour:</p>
<div class="gallery">{% for c, k in d.samples.items() %}
<figure><img class="px" src="/static/theory/class_{{ c }}.png" alt="Sample {{ c }} tile, {{ c }}_{{ k }}.tif" width="64" height="64">
<figcaption><i class="sw" style="background:{{ colors[c] }}"></i>{{ cls(c) }}<span>{{ "{:,}".format(d.counts[c]) }} tiles</span></figcaption></figure>{% endfor %}
</div>

<h3 id="bands" data-spy>Thirteen bands, not three colours</h3>
<p>A phone camera records three colours: red, green and blue. Sentinel-2 records thirteen {{ t("band", "spectral bands") }}, from blue light to shortwave infrared that no eye can see. Each band is one grey-level image of how much sunlight the ground sends back at that wavelength (its {{ t("reflectance", "reflectance") }}). A tile is therefore a stack of 13 images, 64 × 64 × 13 numbers.</p>
<div class="deck-row">
<div class="deck" tabindex="0" aria-label="The 13 bands of {{ d.demo }} stacked; hover to fan them out">{% for b in bands|reverse %}<img class="px" src="/static/theory/demo_{{ b[0] }}.png" alt="" style="--k:{{ loop.revindex0 }}" width="64" height="64">{% endfor %}</div>
<p class="muted small" style="margin-top:30px">The 13 bands of <code>{{ d.demo }}</code>, stacked. Point at or tap the stack to fan it out. Different materials are bright in different bands, and that difference is what the models learn from: below, pick a band to see what it shows.</p>
</div>
<div class="explorer" data-switch>
<div class="view"><img class="px frame" id="bandimg" src="/static/theory/demo_rgb.png" alt="{{ d.demo }} in true colour" width="64" height="64"></div>
<div>
<div class="group"><span class="caps">Colour composites</span><div class="chips">{% for k, name, sub, text in composites %}
<button type="button" class="chip" data-src="/static/theory/demo_{{ k }}.png" data-title="{{ name }} ({{ sub }})" data-text="{{ text }}" aria-pressed="{{ 'true' if loop.first else 'false' }}">{{ name }}<small>{{ sub }}</small></button>{% endfor %}</div></div>
<div class="group"><span class="caps">Single bands</span><div class="chips">{% for b, name, nm, res, text in bands %}
<button type="button" class="chip" data-src="/static/theory/demo_{{ b }}.png" data-title="{{ b }} · {{ name }} · {{ nm }} nm · recorded at {{ res }} m" data-text="{{ text }}" aria-pressed="false">{{ b }}<small>{{ name }}</small></button>{% endfor %}</div></div>
<p class="cap" aria-live="polite"><b>{{ composites[0][1] }} ({{ composites[0][2] }})</b><span>{{ composites[0][3] }}</span></p>
</div></div>

<h3 id="spectra" data-spy>Spectral signatures</h3>
<p>Average the reflectance of every band over all tiles of a class and you get its spectral signature. Vegetation is dark in red and jumps up in near infrared; water is dark everywhere beyond green; built-up areas are bright and flat. These curves come from the {{ "{:,}".format(m.whole.n_train + m.whole.n_test) }} tiles used for training. Pick a class to highlight it.</p>
<div class="chart" id="chart">
<div class="scrollfig"><svg viewBox="0 0 {{ chart.w }} {{ chart.h }}" role="img" aria-label="Mean reflectance per band for each class">
<rect x="{{ chart.visible[0] }}" y="{{ chart.top }}" width="{{ chart.visible[1] - chart.visible[0] }}" height="{{ chart.base - chart.top }}" fill="#1a2522"/>
<text x="{{ (chart.visible[0] + chart.visible[1]) / 2 }}" y="{{ chart.top + 14 }}" text-anchor="middle">visible light</text>
{% for t_ in chart.yticks %}<line class="grid" x1="{{ chart.left }}" x2="{{ chart.right }}" y1="{{ t_.y }}" y2="{{ t_.y }}"/><text x="{{ chart.left - 8 }}" y="{{ t_.y + 4 }}" text-anchor="end">{{ t_.label }}</text>{% endfor %}
{% for t_ in chart.xticks %}<line class="axis" x1="{{ t_.x }}" x2="{{ t_.x }}" y1="{{ chart.base }}" y2="{{ chart.base + 5 }}"/>{% endfor %}
{% for t_ in chart.xticks %}{% if t_.band not in ("B02", "B05", "B07", "B8A") %}<text x="{{ t_.x }}" y="{{ chart.base + 18 }}" text-anchor="middle">{{ t_.band }}</text>{% endif %}{% endfor %}
<text x="{{ chart.right }}" y="{{ chart.base + 34 }}" text-anchor="end">wavelength: 400 → 2,250 nm</text>
<text x="{{ chart.left - 44 }}" y="{{ chart.top - 16 }}">reflectance</text>
{% for l in chart.lines %}<polyline data-cls="{{ l.cls }}" stroke="{{ l.color }}" points="{{ l.points }}"/>{% endfor %}
</svg></div>
<ul class="legend">{% for l in chart.lines %}<li><button type="button" data-cls="{{ l.cls }}" aria-pressed="false"><i class="sw" style="background:{{ l.color }}"></i>{{ cls(l.cls) }}</button></li>{% endfor %}</ul>
</div>

<h3 id="geo" data-spy>Where a tile lies</h3>
<p>Each tile is a {{ t("geotiff", "GeoTIFF") }}: besides the pixels it stores its position on Earth, as metres east and north in a {{ t("utm", "UTM") }} zone, and its 10 m pixel size. The Classify page prints these numbers around the tile. Approach 3 uses them to fetch the roads that a map of that exact spot shows.</p>
</section>

<section id="prep" data-spy>
<h2>Preprocessing</h2>
<p>The files are read as they are: 13 bands of whole numbers, reflectance × 10,000 (EuroSAT has already enlarged the 20 m and 60 m bands to 10 m pixels, so all bands line up). No pixel is changed or cleaned; instead each approach turns a tile into the inputs its model needs. Two steps are shared.</p>

<h3 id="indices" data-spy>Spectral indices</h3>
<p>A {{ t("index", "spectral index") }} combines two bands as (a − b) / (a + b). The result lies between −1 and +1 and does not depend on how bright the scene is, only on the material: a good way to point the model at vegetation, water or buildings directly. Pick an index to see it on <code>{{ d.demo }}</code>.</p>
<div class="explorer" data-switch>
<div class="view"><img class="px frame" id="idximg" src="/static/theory/demo_NDVI.png" alt="NDVI of {{ d.demo }}" width="64" height="64">
<div class="ramp"><span>−{{ d.limit }}</span><i id="ramp" style="background:linear-gradient(90deg,{{ d.ramps.NDVI|join(',') }})"></i><span>+{{ d.limit }}</span></div></div>
<div>
<div class="chips">{% for n, a, b, what, text in indices %}
<button type="button" class="chip" data-src="/static/theory/demo_{{ n }}.png" data-ramp="linear-gradient(90deg,{{ d.ramps[n]|join(',') }})" data-title="{{ n }} = ({{ a }} − {{ b }}) / ({{ a }} + {{ b }}) · mean on this tile {{ '%+.2f'|format(d.index_mean[n]) }}" data-text="{{ text }}" aria-pressed="{{ 'true' if loop.first else 'false' }}">{{ n }}<small>{{ what }}</small></button>{% endfor %}</div>
<p class="cap" aria-live="polite"><b>NDVI = (B08 − B04) / (B08 + B04) · mean on this tile {{ '%+.2f'|format(d.index_mean.NDVI) }}</b><span>{{ indices[0][4] }}</span></p>
</div></div>

<h3 id="features" data-spy>From pixels to 73 numbers</h3>
<p>A Random Forest cannot look at an image; it needs a fixed list of numbers. Approaches 1 and 2 describe an area (the whole tile or one window) with 73 of them:</p>
<ul>
<li>for each of the 13 bands, 5 statistics of its pixels: the mean, the standard deviation (how varied it is), and the 10th, 50th and 90th percentiles (the darkest tenth, the middle, the brightest tenth): <b>65 numbers</b>;</li>
<li>for each of 4 indices (NDVI, NDWI, NDBI, NDMI), the mean and the standard deviation: <b>8 numbers</b>.</li>
</ul>
<p>The statistics forget <i>where</i> a pixel is, only <i>how many</i> pixels look a certain way. That is enough to tell a forest from a lake, but not to find a road crossing a field. Approach 3 keeps the pixels instead.</p>

<h3 id="split" data-spy>Sample and split</h3>
<p>The shipped models use 30% of each class ({{ "{:,}".format(m.whole.n_train + m.whole.n_test) }} tiles), to keep training times short. These tiles are split once into 80% for training and 20% for testing, in the same proportions per class and with a fixed random seed (42). All three approaches use the same split, and test tiles are never used to choose settings: the test score shows how the model does on tiles it has never seen.</p>
</section>

<section id="a1" data-spy>
<h2>Approach 1 · Whole image</h2>
<p>The simplest question: what is this tile? The 73 numbers of the whole tile go into a Random Forest, which returns a probability for each of the 10 classes.</p>
<ol class="flow" aria-label="Pipeline of approach 1">
<li><b>Tile</b><span>64 × 64 px, 13 bands</span></li>
<li><b>73 features</b><span>band statistics + indices</span></li>
<li><b>Random Forest</b><span>{{ "{:,}".format(200) }} trees vote</span></li>
<li class="out"><b>One class</b><span>with a probability per class</span></li>
</ol>
<h3>How a Random Forest decides</h3>
<p>A decision tree asks a chain of yes/no questions about the features, such as "is the mean NDVI above 0.4?" then "is B11 darker than 0.12?", until it reaches an answer. One tree learns the training data too closely. A {{ t("rf", "Random Forest") }} grows many trees, each on a random resample of the training tiles and choosing, at every question, among a random 8 of the 73 features (the square root). The trees make different mistakes, and their vote is far more reliable than any one of them. The share of trees voting for a class is the probability shown on the Classify page.</p>
<div class="scrollfig"><svg viewBox="0 0 760 170" role="img" aria-label="Three trees vote: two say River, one says Highway; the forest answers River with 2 of 3 votes" style="width:100%;max-width:760px;margin-top:18px">
<g fill="none" stroke="#93a69d" stroke-width="1.2">
{% for x0, vote in [(60, "River"), (260, "River"), (460, "Highway")] %}
<path d="M{{ x0 + 60 }} 20 L{{ x0 + 25 }} 60 M{{ x0 + 60 }} 20 L{{ x0 + 95 }} 60 M{{ x0 + 25 }} 60 L{{ x0 + 5 }} 100 M{{ x0 + 25 }} 60 L{{ x0 + 45 }} 100 M{{ x0 + 95 }} 60 L{{ x0 + 75 }} 100 M{{ x0 + 95 }} 60 L{{ x0 + 115 }} 100"/>
{% endfor %}</g>
{% for x0, vote in [(60, "River"), (260, "River"), (460, "Highway")] %}
<g fill="#1a2522" stroke="#93a69d">{% for cx, cy in [(60, 20), (25, 60), (95, 60), (5, 100), (45, 100), (75, 100), (115, 100)] %}<circle cx="{{ x0 + cx }}" cy="{{ cy }}" r="6"/>{% endfor %}</g>
<text x="{{ x0 + 60 }}" y="132" text-anchor="middle" fill="{{ '#5cb8ec' if vote == 'River' else '#dbe4de' }}" font-size="13" font-style="{{ 'italic' if vote == 'River' else 'normal' }}" font-family="Archivo">{{ vote }}</text>
{% endfor %}
<text x="640" y="72" fill="#93a69d" font-size="13" font-family="Archivo">2 of 3 votes</text>
<text x="640" y="94" font-size="15" font-weight="600" font-family="Archivo"><tspan fill="#5cb8ec" font-style="italic">River</tspan><tspan fill="#b994f5"> 67%</tspan></text>
<text x="380" y="162" text-anchor="middle" fill="#93a69d" font-size="13" font-family="Archivo">each tree: random resample of tiles, 8 random features per question</text>
</svg></div>
<h3>Choosing the settings</h3>
<p>The number of trees, their depth and the smallest allowed leaf are chosen by a grid search with 5-fold {{ t("cv", "cross-validation") }} on the training tiles only, scored by {{ t("f1", "macro-F1") }}. The shipped model uses 200 trees.</p>
<div class="stats">
<div><b>{{ "%.1f"|format(m.whole.test_accuracy*100) }}%</b><span>test tiles right</span></div>
<div><b>{{ "%.3f"|format(m.whole.test_macro_f1) }}</b><span>test macro-F1</span></div>
<div><b>{{ "%.3f"|format(m.whole.cv_macro_f1) }}</b><span>cross-validation macro-F1</span></div>
<div><b>{{ "{:,}".format(m.whole.n_train) }} / {{ "{:,}".format(m.whole.n_test) }}</b><span>training / test tiles</span></div>
</div>
<p>On <code>{{ d.demo }}</code> it answers {% for c, p in d.whole[:2] %}{% if not loop.first %}, then {% endif %}<span class="answer">{{ cls(c) }} {{ "%.0f"|format(p*100) }}%</span>{% endfor %}. Correct, but it says nothing about the bridge, the houses or the gardens in the same tile. That is the limit of one label per tile.</p>
</section>

<section id="a2" data-spy>
<h2>Approach 2 · Labelled windows</h2>
<p>To see where each class lies inside a tile, approach 2 classifies small windows instead of whole tiles, and draws the answers as a map. The hard part is not the model: it is that nobody labelled the windows.</p>

<h3 id="a2-windows" data-spy>Windows</h3>
<p>A window is 16 × 16 pixels (160 × 160 m). Windows start every 8 pixels, so they overlap by half and a tile holds 7 × 7 = 49 of them. Each window is described with the same 73 features as a whole tile.</p>
<p>At first a window can only inherit its tile's label, so every window of a <span class="water">River</span> tile is <span class="water">River</span>, even the ones full of houses. Below, the 49 windows of <code>{{ d.demo }}</code>; each square marks the centre of one window. Switch between the label it inherits, the cleaned label used for training, and what the shipped model predicts. Point at or tap a square to see the window's full footprint and the 24 neighbours the model also looks at.</p>
<div class="explorer">
<div class="view"><div class="wtile frame" id="wtile"><img class="px" src="/static/theory/demo_rgb.png" alt="{{ d.demo }} with its 49 windows" width="64" height="64">
{% for w in d.windows %}<button type="button" class="wcell" style="top:{{ (w.r * 8 + 4) / 64 * 100 }}%;left:{{ (w.c * 8 + 4) / 64 * 100 }}%" data-r="{{ w.r }}" data-c="{{ w.c }}" data-label="{{ w.label or '' }}" data-source="{{ w.source }}" data-pred="{{ w.pred }}" data-conf="{{ w.conf }}" data-water="{{ w.water_px }}" aria-label="Window row {{ w.r + 1 }}, column {{ w.c + 1 }}"></button>{% endfor %}
<div class="foot" id="foot"></div></div></div>
<div>
<div class="chips" role="group" aria-label="Labels shown">
<button type="button" class="chip" data-view="image" aria-pressed="false">Tile label<small>what EuroSAT gives</small></button>
<button type="button" class="chip" data-view="label" aria-pressed="true">Cleaned label<small>used for training</small></button>
<button type="button" class="chip" data-view="pred" aria-pressed="false">Model<small>shipped window model</small></button>
</div>
<div class="wlegend" id="wlegend"></div>
<dl class="info" id="winfo" aria-live="polite"><dt>Window</dt><dd class="muted">point at or tap a square</dd></dl>
<p class="muted small" style="margin-top:14px">This tile was in the training set, so the model has seen its cleaned labels; the scores below are measured on test tiles only.</p>
</div></div>

<h3 id="a2-labels" data-spy>Cleaning the labels</h3>
<p>The labelling script (<code>label_windows.py</code>, or the Label windows page) repairs the inherited labels in rounds:</p>
<ol class="steps">
<li><b>Grouping similar windows.</b> {{ t("kmeans", "k-means") }} places 40 centroids among the training windows without looking at labels. Each window's distance to every centroid becomes 40 extra features: "this window looks like group 12".</li>
<li><b>Letting the forest disagree.</b> A Random Forest trains on the inherited labels and scores every window with the trees that never saw it ({{ t("oob", "out-of-bag") }}). Where it is at least 80% sure of another class, the window is relabelled; below 40% sure of anything, it is dropped. Most windows of a class look like that class, so the majority corrects the minority.</li>
<li><b>Banks are land.</b> A window of a <span class="water">River</span> or <span class="water">SeaLake</span> tile that the forest sees as clearly land (water under 20%) takes that land class.</li>
<li><b>No water, no water label.</b> A pixel is water when its green band is brighter than both near and shortwave infrared (NDWI and MNDWI above 0). A window without a single water pixel can never be <span class="water">River</span> or <span class="water">SeaLake</span>: otherwise dark riverside trees teach the model that woodland is a river.</li>
<li><b>You decide the hard cases.</b> About 30 critical windows per round, one per group, are shown to a person. Their answers override everything and count 5 times in training.</li>
</ol>
<p>Highway is not a window class: a road is a thin line, not the land cover of a 160 m window. Highway tiles are left out and approach 3 draws roads instead, so approach 2 has 9 classes.</p>

<h3 id="a2-model" data-spy>The model</h3>
<p>A window seen alone is ambiguous: dark, wet ground could be a river bank or a lake shore. So the final model also looks at the 24 windows around each window (a 5 × 5 block):</p>
<ul>
<li>the <b>main forest</b> gets the window's 73 features, its 40 centroid distances, and the water around it: the mean NDWI and the share of water windows among its neighbours. It decides land or water, and which land class;</li>
<li>for windows it calls water, a second <b><span class="water">River</span> / <span class="water">SeaLake</span> forest</b> decides from the neighbours' class probabilities: a river has banks around it, a lake has more lake;</li>
<li>a window without a water pixel is never called <span class="water">River</span> or <span class="water">SeaLake</span>; its water probability goes to the land classes.</li>
</ul>
<p>Settings are chosen by 5-fold cross-validation grouped by tile: overlapping windows of one tile must not sit on both sides of a fold, or the score would be flattering. Leaves keep at least 8 windows, which keeps the file under GitHub's 100 MB limit.</p>
<div class="stats">
<div><b>{{ "%.1f"|format(m.windows.window_accuracy*100) }}%</b><span>test windows right</span></div>
<div><b>{{ "%.3f"|format(m.windows.window_macro_f1) }}</b><span>test macro-F1</span></div>
<div><b>{{ "%.3f"|format(m.windows.window_log_loss) }}</b><span>test {{ t("logloss", "log loss") }}</span></div>
<div><b>{{ "{:,}".format(m.windows.n_train) }} / {{ "{:,}".format(m.windows.n_test) }}</b><span>training / test windows</span></div>
</div>
<p>The windows are scored against their cleaned labels, so this number says how well the model learnt the cleaned labels, not how right those labels are. The Classify page averages the windows covering each 8 × 8 px block to draw the map.</p>
</section>

<section id="a3" data-spy>
<h2>Approach 3 · Road U-Net</h2>
<p>A main road is 1 to 3 pixels wide. Statistics over a window wash it out, so approach 3 answers per pixel: is this pixel a road? For that it uses a convolutional neural network, which looks at pixels together with their surroundings.</p>

<h3 id="a3-target" data-spy>Road targets from OpenStreetMap</h3>
<p>EuroSAT has no road labels, but every tile knows where it is. For each tile, <code>road_masks.py</code> asks the ohsome service for the {{ t("osm", "OpenStreetMap") }} roads inside it as they were mapped on 1 June 2017 (around when the images were taken) and draws them into a 64 × 64 mask: motorways and trunk roads 3 px wide (about 30 m), primary and secondary roads 2 px, ramps 1 px. Smaller roads are left out, as most are invisible at 10 m.</p>
<div class="roads">
<figure><img class="px frame" src="/static/theory/demo_rgb.png" alt="{{ d.demo }} in true colour" width="64" height="64"><figcaption>The tile</figcaption></figure>
<figure><div class="stack frame"><img class="px" src="/static/theory/demo_rgb.png" alt="" width="64" height="64"><img class="px" id="rt" src="/static/theory/demo_road_target.png" alt="OpenStreetMap roads of the tile in red" width="64" height="64"></div><figcaption>OpenStreetMap roads: the target ({{ "%.1f"|format(d.road.target*100) }}% of pixels)</figcaption></figure>
<figure><div class="stack frame"><img class="px" src="/static/theory/demo_rgb.png" alt="" width="64" height="64"><img class="px" id="rp" src="/static/theory/demo_road_pred.png" alt="Roads found by the U-Net in red" width="64" height="64"></div><figcaption>What the U-Net marks ({{ "%.1f"|format(d.road.pred*100) }}% of pixels)</figcaption></figure>
</div>
<label class="toggle"><input type="checkbox" id="roadson" checked> Show the roads in red</label>

<h3 id="a3-net" data-spy>The network: a small U-Net</h3>
<p>A {{ t("unet", "U-Net") }} has two halves. The <b>encoder</b> (left) applies {{ t("cnn", "convolutions") }} and halves the image three times, so it sees more and more context but loses the exact position. The <b>decoder</b> (right) doubles it back to 64 × 64. The <b>skip connections</b> copy the sharp early maps across, so the output knows both what a road looks like in context and exactly which pixels it covers. Each time the image is halved, the number of feature maps doubles, keeping the amount of information per layer roughly balanced. Point at or tap a block to read what it does.</p>
<figure class="unet">
<svg viewBox="0 0 880 400" role="group" aria-label="U-Net structure">
<defs><marker id="arr" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L8 4 L0 8" fill="none" stroke="#93a69d" stroke-width="1.3"/></marker></defs>
{% set by = {} %}{% for b in unet %}{% set _ = by.update({b[0]: b}) %}{% endfor %}
<path d="M34 104 H92"/>
{% for a, c in [("e0", "d0"), ("e1", "d1"), ("e2", "d2")] %}<path class="skip" d="M{{ by[a][1] + by[a][3] }} {{ by[a][2] + by[a][4] / 2 }} H{{ by[c][1] }}"/>{% endfor %}
{% for a, c in [("e0", "e1"), ("e1", "e2"), ("e2", "mid")] %}<path d="M{{ by[a][1] + by[a][3] / 2 }} {{ by[a][2] + by[a][4] }} V{{ by[c][2] + by[c][4] / 2 }} H{{ by[c][1] }}"/>{% endfor %}
{% for a, c in [("mid", "d2"), ("d2", "d1"), ("d1", "d0")] %}<path d="M{{ by[a][1] + by[a][3] }} {{ by[a][2] + by[a][4] / 2 }} H{{ by[c][1] + by[c][3] / 2 }} V{{ by[c][2] + by[c][4] }}"/>{% endfor %}
<path d="M780 104 H846"/>
{% for id, x, y, w, h, label, info in unet %}<g class="blk {{ id }}" tabindex="0" data-info="{{ info }}" role="button" aria-label="{{ label }}: {{ info }}"><rect x="{{ x }}" y="{{ y }}" width="{{ w }}" height="{{ h }}" rx="1"/>
<text x="{{ x + w / 2 }}" y="{{ y - 8 }}" text-anchor="middle">{{ label }}</text></g>{% endfor %}
<text x="130" y="392" fill="#93a69d">encoder: sees more context</text><text x="750" y="392" text-anchor="end">decoder: back to every pixel</text>
</svg>
<div class="key"><span><i></i>max pooling (halve) or transposed convolution (double)</span><span><i class="d"></i>skip connection: maps copied across</span><span>labels: feature maps × height × width</span></div>
<p class="cap" id="uinfo" aria-live="polite"><b>Point at or tap a block</b><span>{{ "{:,}".format(m.road_params) }} trainable weights in all; the whole model file is about 2 MB.</span></p>
</figure>

<h3 id="a3-train" data-spy>Training and scores</h3>
<ul>
<li><b>Inputs:</b> 8 maps per tile: B02, B03, B04, B08, B11, B12 as reflectance, plus NDVI and NDBI, normalised with the training mean and spread.</li>
<li><b>Loss:</b> only about 1.5% of pixels are road, so a model that never draws a road would be 98.5% right. The loss adds Dice, which scores the overlap of predicted and true roads, to the usual pixel-by-pixel binary cross-entropy, so missing roads costs a lot.</li>
<li><b>Training:</b> {{ m.road_epochs }} passes over the training tiles (Adam optimiser), each tile randomly flipped and turned so the network learns that a road can run in any direction. 10% of the training tiles are kept apart to pick the best pass and the probability threshold ({{ m.road_threshold }}).</li>
<li><b>Scores:</b> per test pixel, {{ t("iou", "IoU") }}, precision (how much of what it marks is road), recall (how much road it finds) and F1. OpenStreetMap lines are often a pixel off the road in the image, so a <i>relaxed</i> F1 also accepts a prediction within 1 pixel of a mapped road.</li>
</ul>
<table>
<thead><tr><th>Test pixels</th><th class="num">IoU</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th><th class="num">Relaxed F1</th></tr></thead>
<tbody>
<tr><td>All 1,620 test tiles</td><td class="num">{{ "%.3f"|format(m.road.iou) }}</td><td class="num">{{ "%.3f"|format(m.road.precision) }}</td><td class="num">{{ "%.3f"|format(m.road.recall) }}</td><td class="num">{{ "%.3f"|format(m.road.f1) }}</td><td class="num">{{ "%.3f"|format(m.road.relaxed_f1) }}</td></tr>
<tr><td>Highway tiles</td><td class="num">0.565</td><td class="num">0.652</td><td class="num">0.808</td><td class="num">0.722</td><td class="num">0.889</td></tr>
<tr><td>Industrial tiles</td><td class="num">0.208</td><td class="num">0.390</td><td class="num">0.309</td><td class="num">0.345</td><td class="num">0.451</td></tr>
<tr><td>Residential tiles</td><td class="num">0.075</td><td class="num">0.317</td><td class="num">0.089</td><td class="num">0.139</td><td class="num">0.199</td></tr>
</tbody></table>
<p>Main roads in open country are found well: on Highway tiles, 89% relaxed F1. In towns most visible streets are the smaller roads left out of the target, so the network has learnt to ignore street-like lines there. Adding smaller roads to the targets is the obvious next step.</p>
</section>

<section id="glossary" data-spy>
<h2>Glossary</h2>
<dl class="gloss">{% for id, term, text in glossary %}<dt id="g-{{ id }}">{{ term }}</dt><dd>{{ text }}</dd>{% endfor %}</dl>
</section>
</main></div>
<div id="tip" role="tooltip"></div>
<script>
const COLORS = {{ colors|tojson }}, WATER = {{ water|list|tojson }};
// Table of contents: mark the section in view.
const links = new Map([...document.querySelectorAll(".toc a")].map(a => [a.hash.slice(1), a]));
const seen = new Set();
const spy = new IntersectionObserver(es => {
  es.forEach(e => e.isIntersecting ? seen.add(e.target.id) : seen.delete(e.target.id));
  let cur = null;
  for (const id of links.keys()) if (seen.has(id)) cur = id;  // the deepest heading in view wins
  links.forEach(a => a.removeAttribute("aria-current"));
  document.querySelectorAll(".toc a.in").forEach(a => a.classList.remove("in"));
  if (cur) {
    const a = links.get(cur), top = a.parentElement.parentElement.closest("li")?.querySelector("a") || a;
    a.setAttribute("aria-current", "true");
    top.classList.add("in");  // the phone bar shows top-level sections only
    const toc = document.querySelector(".toc");
    if (toc.scrollWidth > toc.clientWidth) toc.scrollTo({left: top.offsetLeft - 16, behavior: "smooth"});
  }
}, {rootMargin: "-10% 0px -60% 0px"});
document.querySelectorAll("[data-spy]").forEach(el => spy.observe(el));
// Image switchers (bands, indices): a chip sets the image, caption and colour ramp.
document.querySelectorAll("[data-switch]").forEach(box => {
  const img = box.querySelector(".view img"), cap = box.querySelector(".cap"), ramp = box.querySelector(".ramp i");
  box.querySelectorAll(".chip").forEach(b => b.addEventListener("click", () => {
    box.querySelectorAll(".chip").forEach(x => x.setAttribute("aria-pressed", x === b));
    img.src = b.dataset.src; img.alt = b.dataset.title;
    cap.querySelector("b").textContent = b.dataset.title; cap.querySelector("span").textContent = b.dataset.text;
    if (ramp && b.dataset.ramp) ramp.style.background = b.dataset.ramp;
  }));
});
// Spectral chart: highlight one class.
const chart = document.getElementById("chart");
chart.querySelectorAll(".legend button").forEach(b => b.addEventListener("click", () => {
  const on = b.getAttribute("aria-pressed") !== "true";
  chart.querySelectorAll(".legend button").forEach(x => x.setAttribute("aria-pressed", on && x === b));
  chart.classList.toggle("focus", on);
  chart.querySelectorAll("polyline").forEach(p => p.classList.toggle("on", on && p.dataset.cls === b.dataset.cls));
}));
// Window explorer.
const wt = document.getElementById("wtile"), cells = [...wt.querySelectorAll(".wcell")], foot = document.getElementById("foot");
const info = document.getElementById("winfo"), wleg = document.getElementById("wlegend");
const SOURCE = {image: "the tile's label", auto: "relabelled by the forest", human: "your label", dropped: "dropped: not used for training"};
const IMAGE = "{{ d.demo.split('_')[0] }}";
let view = "label";
const name = c => WATER.includes(c) ? `<span class="water">${c}</span>` : c;
function paint() {
  const counts = {};
  cells.forEach(el => {
    const c = view === "image" ? IMAGE : view === "pred" ? el.dataset.pred : el.dataset.label;
    el.classList.toggle("none", !c);
    el.style.backgroundColor = c ? COLORS[c] : "transparent";
    const k = c || "dropped"; counts[k] = (counts[k] || 0) + 1;
  });
  wleg.innerHTML = Object.entries(counts).sort((a, b) => b[1] - a[1]).map(([c, n]) =>
    `<span><i class="sw" style="${c === "dropped" ? "border:1px solid var(--collar)" : "background:" + COLORS[c]}"></i>${c === "dropped" ? "dropped" : name(c)} ${n}</span>`).join("");
}
function show(el) {
  const r = +el.dataset.r, c = +el.dataset.c;
  wt.classList.add("ctx");
  cells.forEach(x => { const dr = Math.abs(x.dataset.r - r), dc = Math.abs(x.dataset.c - c);
    x.classList.toggle("near", dr <= 2 && dc <= 2); x.classList.toggle("cur", x === el); });
  Object.assign(foot.style, {top: r * 12.5 + "%", left: c * 12.5 + "%", width: "25%", height: "25%"});
  const lab = el.dataset.label, w = +el.dataset.water;
  info.innerHTML = `<dt>Window</dt><dd>row ${r + 1}, column ${c + 1} · pixels ${r * 8}–${r * 8 + 16} down, ${c * 8}–${c * 8 + 16} across</dd>
    <dt>Tile label</dt><dd>${name(IMAGE)}</dd>
    <dt>Cleaned label</dt><dd>${lab ? name(lab) + " · " : ""}${SOURCE[el.dataset.source]}</dd>
    <dt>Water pixels</dt><dd>${w} of 256</dd>
    <dt>Model</dt><dd class="answer">${name(el.dataset.pred)} ${Math.round(el.dataset.conf * 100)}%</dd>`;
}
function hide() { wt.classList.remove("ctx"); cells.forEach(x => x.classList.remove("cur", "near")); }
cells.forEach(el => { el.addEventListener("mouseenter", () => show(el)); el.addEventListener("focus", () => show(el)); el.addEventListener("click", () => show(el)); });
wt.addEventListener("mouseleave", hide);
document.querySelectorAll("[data-view]").forEach(b => b.addEventListener("click", () => {
  view = b.dataset.view;
  document.querySelectorAll("[data-view]").forEach(x => x.setAttribute("aria-pressed", x === b));
  paint();
}));
paint();
// Roads on/off.
document.getElementById("roadson").addEventListener("change", e => ["rt", "rp"].forEach(id => document.getElementById(id).style.visibility = e.target.checked ? "visible" : "hidden"));
// U-Net blocks.
const uinfo = document.getElementById("uinfo");
document.querySelectorAll(".unet .blk").forEach(g => {
  const on = () => { document.querySelectorAll(".unet .blk").forEach(x => x.classList.toggle("on", x === g));
    uinfo.querySelector("b").textContent = g.getAttribute("aria-label").split(":")[0]; uinfo.querySelector("span").textContent = g.dataset.info; };
  g.addEventListener("mouseenter", on); g.addEventListener("focus", on); g.addEventListener("click", on);
});
// Glossary tooltips on underlined terms.
const tip = document.getElementById("tip");
document.querySelectorAll(".term").forEach(a => {
  const dt = document.getElementById("g-" + a.dataset.g);
  const open = () => { tip.innerHTML = `<b>${dt.textContent}</b>${dt.nextElementSibling.textContent}`;
    const r = a.getBoundingClientRect(); tip.classList.add("on");
    tip.style.left = Math.max(12, Math.min(r.left, innerWidth - tip.offsetWidth - 12)) + "px";
    tip.style.top = (r.top > tip.offsetHeight + 16 ? r.top - tip.offsetHeight - 8 : r.bottom + 8) + "px"; };
  const close = () => tip.classList.remove("on");
  a.addEventListener("mouseenter", open); a.addEventListener("focus", open);
  a.addEventListener("mouseleave", close); a.addEventListener("blur", close);
});
</script>
{% endif %}"""
