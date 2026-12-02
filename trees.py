"""Trees from LiDAR vegetation + OSM tree nodes: canopy height model -> treetops -> low-poly trees."""

import math

import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree
from shapely import contains_xy

from terrain import rasterize

VEGETATION_CLASSES = (3, 4, 5)
CELL = 0.5
MIN_HEIGHT = 3.0
MIN_SPACING = 4.0  # metres between detected treetops

PALM_GENERA = ("phoenix", "washingtonia", "syagrus", "trachycarpus", "butia", "archontophoenix", "arecaceae", "palm")
CONIFER_WORDS = ("pinus", "pine", "cedrus", "cedar", "sequoia", "redwood", "cupressus", "cypress", "abies", "picea", "juniper", "araucaria")

_ICO = trimesh.creation.icosphere(subdivisions=1)


def detect_trees(points, dtm, buildings_mask=None):
    """Treetops as an (N, 4) array: x, y, height above ground, crown radius."""
    v = np.isin(points["classification"], VEGETATION_CLASSES)
    x, y, z = points["x"][v], points["y"][v], points["z"][v]
    if buildings_mask is not None:
        keep = ~contains_xy(buildings_mask, x, y)
        x, y, z = x[keep], y[keep], z[keep]

    surface = rasterize(x, y, z, dtm.extent, CELL, "max")
    gx, gy = np.meshgrid(
        np.linspace(dtm.extent[0], dtm.extent[2], surface.shape[1]),
        np.linspace(dtm.extent[1], dtm.extent[3], surface.shape[0]),
    )
    chm = np.nan_to_num(surface - dtm.sample(gx, gy), nan=0.0)
    chm = gaussian_filter(np.clip(chm, 0, None), sigma=1.0)

    size = int(MIN_SPACING / CELL) | 1
    peaks = (chm == maximum_filter(chm, size=size)) & (chm >= MIN_HEIGHT)
    iy, ix = np.nonzero(peaks)
    radii = _crown_radii(chm, iy, ix)
    return np.column_stack([gx[iy, ix], gy[iy, ix], chm[iy, ix], radii])


def _crown_radii(chm, iy, ix, max_r=9.0):
    """Mean distance, over 8 directions, until the canopy drops below 55% of the top or rises again."""
    steps = np.arange(1, int(max_r / CELL) + 1)
    out = np.empty(len(iy))
    for k, (r0, c0) in enumerate(zip(iy, ix)):
        top = chm[r0, c0]
        dists = []
        for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            rr = np.clip((r0 + np.sin(a) * steps).round().astype(int), 0, chm.shape[0] - 1)
            cc = np.clip((c0 + np.cos(a) * steps).round().astype(int), 0, chm.shape[1] - 1)
            prof = chm[rr, cc]
            stop = (prof < 0.55 * top) | (np.r_[False, np.diff(prof) > 0.3])
            dists.append((np.argmax(stop) if stop.any() else len(steps)) * CELL)
        out[k] = np.mean(dists)
    return np.clip(out, 1.2, 8.0)


def classify(tops, osm_trees, project):
    """Tree kind per treetop: OSM species tags where a mapped tree is within 3 m, else crown shape."""
    kinds = np.array(["broadleaf"] * len(tops), dtype=object)
    slender = (tops[:, 2] > 11) & (tops[:, 3] / tops[:, 2] < 0.12)
    kinds[slender] = "palm"
    if osm_trees and len(tops):
        xy = project(np.array([(n["lon"], n["lat"]) for n in osm_trees]))
        dist, idx = cKDTree(xy).query(tops[:, :2], distance_upper_bound=3.0)
        for k, (d, i) in enumerate(zip(dist, idx)):
            if np.isfinite(d):
                kind = osm_kind(osm_trees[i].get("tags", {}))
                if kind:
                    kinds[k] = kind
    return kinds


def osm_kind(tags):
    text = " ".join(str(tags.get(k, "")) for k in ("genus", "species", "taxon", "species:en", "name", "leaf_type")).lower()
    if any(g in text for g in PALM_GENERA):
        return "palm"
    if "needleleaved" in text or any(w in text for w in CONIFER_WORDS):
        return "conifer"
    if "broadleaved" in text or text.strip():
        return "broadleaf"
    return None


def crown_colors(tops, image, extent):
    """Foliage colour per tree: the aerial photo's hue around the treetop, at a consistent brightness."""
    arr = np.asarray(image.convert("RGB"), dtype=float)
    h, w = arr.shape[:2]
    col = ((tops[:, 0] - extent[0]) / (extent[2] - extent[0]) * (w - 1)).astype(int)
    row = ((extent[3] - tops[:, 1]) / (extent[3] - extent[1]) * (h - 1)).astype(int)
    out = np.zeros((len(tops), 3))
    for k, (r, c) in enumerate(zip(row, col)):
        patch = arr[max(r - 2, 0):r + 3, max(c - 2, 0):c + 3].reshape(-1, 3)
        out[k] = patch.mean(axis=0) if len(patch) else (70, 95, 60)
    mixed = 0.4 * out + 0.6 * np.array([96, 128, 66])
    luminance = mixed @ [0.2126, 0.7152, 0.0722]
    return np.clip(mixed * (108.0 / np.maximum(luminance, 1))[:, None], 0, 255)


# ---------------------------------------------------------------------------- models

def _prism(mb, x, y, z0, z1, r0, r1, sides, color, lean=(0.0, 0.0)):
    angs = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    bot = [(x + r0 * math.cos(a), y + r0 * math.sin(a), z0) for a in angs]
    top = [(x + lean[0] + r1 * math.cos(a), y + lean[1] + r1 * math.sin(a), z1) for a in angs]
    for i in range(sides):
        j = (i + 1) % sides
        mb.quad(bot[i], bot[j], top[j], top[i], color)


def _blob(mb, center, radii, color, rng):
    jitter = 1 + rng.uniform(-0.13, 0.13, size=(len(_ICO.vertices), 1))
    v = _ICO.vertices * jitter * radii + center
    for f in _ICO.faces:
        mb.tri(v[f[0]], v[f[1]], v[f[2]], color)


def _cone(mb, x, y, z0, z1, r, color, sides=8):
    angs = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = [(x + r * math.cos(a), y + r * math.sin(a), z0) for a in angs]
    for i in range(sides):
        j = (i + 1) % sides
        mb.tri(ring[i], ring[j], (x, y, z1), color)
        mb.tri(ring[j], ring[i], (x, y, z0), color)


def broadleaf(mb, x, y, gz, h, r, leaf, trunk, rng, pal):
    crown_h = max(h * 0.62, 2.0)
    _prism(mb, x, y, gz - 0.3, gz + h - crown_h * 0.55, 0.14 + 0.02 * h, 0.1 + 0.012 * h, 6, trunk)
    cz = gz + h - crown_h / 2
    _blob(mb, (x, y, cz + crown_h * 0.08), (r * 0.82, r * 0.82, crown_h * 0.46), leaf, rng)
    for _ in range(rng.integers(2, 5)):
        a = rng.uniform(0, 2 * np.pi)
        d = r * rng.uniform(0.35, 0.55)
        s = rng.uniform(0.5, 0.68)
        shade = pal(np.clip(np.asarray(pal.entries[leaf][0]) * rng.uniform(0.85, 1.1), 0, 255))
        _blob(mb, (x + d * math.cos(a), y + d * math.sin(a), cz - crown_h * rng.uniform(0.0, 0.18)),
              (r * s, r * s, crown_h * s * 0.6), shade, rng)


def conifer(mb, x, y, gz, h, r, leaf, trunk, rng, pal):
    _prism(mb, x, y, gz - 0.3, gz + h * 0.35, 0.15 + 0.015 * h, 0.1, 6, trunk)
    for k, (lo, hi, rr) in enumerate([(0.2, 0.62, 1.0), (0.42, 0.84, 0.74), (0.64, 1.0, 0.48)]):
        _cone(mb, x, y, gz + h * lo, gz + h * hi, r * rr, leaf)


def palm(mb, x, y, gz, h, r, leaf, trunk, rng, pal):
    lean = rng.uniform(-0.04, 0.04, size=2) * h
    _prism(mb, x, y, gz - 0.3, gz + h - 0.4, 0.28, 0.2, 6, trunk, lean=lean)
    tx, ty, tz = x + lean[0], y + lean[1], gz + h - 0.5
    frond_len = max(r * 1.15, 2.5)
    n = int(rng.integers(10, 14))
    for k in range(n):
        a = 2 * np.pi * k / n + rng.uniform(-0.15, 0.15)
        rise = rng.uniform(-0.2, 0.6)
        ca, sa = math.cos(a), math.sin(a)
        px, py = -sa, ca
        pts = []
        for t in np.linspace(0, 1, 4):
            d = frond_len * t
            z = tz + rise * frond_len * t - 1.3 * frond_len * t * t * 0.6
            wdt = 0.55 * math.sin(math.pi * min(t + 0.15, 1.0)) + 0.05
            pts.append(((tx + ca * d, ty + sa * d, z), wdt))
        for (p0, w0), (p1, w1) in zip(pts[:-1], pts[1:]):
            a0 = (p0[0] - px * w0, p0[1] - py * w0, p0[2])
            b0 = (p0[0] + px * w0, p0[1] + py * w0, p0[2])
            a1 = (p1[0] - px * w1, p1[1] - py * w1, p1[2])
            b1 = (p1[0] + px * w1, p1[1] + py * w1, p1[2])
            mb.quad(a0, b0, b1, a1, leaf)
            mb.quad(a1, b1, b0, a0, leaf)  # both sides
    _blob(mb, (tx, ty, tz + 0.2), (0.5, 0.5, 0.6), trunk, rng)


MODELS = {"broadleaf": broadleaf, "conifer": conifer, "palm": palm}


def build(tops, kinds, ground_z, colors, pal, seed=0):
    """MeshBuilder with every tree (z-up), and per tree [first triangle, triangle count, x, y]."""
    from palette import MeshBuilder

    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    trunk = pal((112, 88, 66))
    palm_trunk = pal((150, 128, 100))
    index = []
    for (x, y, h, r), kind, gz, color in zip(tops, kinds, ground_z, colors):
        leaf = pal(color if kind != "palm" else np.clip(np.asarray(color) * [0.9, 1.0, 0.85], 0, 255))
        start = len(mb)
        MODELS[kind](mb, x, y, gz, h, r, leaf, palm_trunk if kind == "palm" else trunk, rng, pal)
        index.append([start, len(mb) - start, round(float(x), 2), round(float(y), 2)])
    return mb, index
