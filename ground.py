"""Stylized ground texture: aerial photo posterized into a few land-cover colours, with OSM areas,
paths, roads, lane markings and soft building contact shadows drawn on top."""

import numpy as np
import shapely
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import median_filter
from shapely.ops import substring

import roads as roads_mod

COLORS = {
    "dry": (196, 184, 140),  # summer-dry grass / bare ground, the default
    "lawn": (128, 162, 88),
    "wood": (104, 134, 78),
    "paved": (214, 206, 190),
    "plaza": (222, 210, 186),
    "parking": (150, 150, 148),
    "pitch": (112, 170, 92),
    "track": (176, 92, 70),
    "water": (96, 148, 178),
    "sand": (222, 204, 160),
    "road": (98, 100, 104),
    "path": (226, 214, 190),
    "marking": (238, 236, 226),
    "marking_yellow": (226, 188, 72),
}


def classify_area(tags):
    lu, le, na, am = tags.get("landuse"), tags.get("leisure"), tags.get("natural"), tags.get("amenity")
    if na == "water" or tags.get("water") or tags.get("waterway") == "riverbank" or le == "swimming_pool":
        return "water"
    if le == "track":
        return "track"
    if le in ("pitch", "stadium"):
        return "pitch"
    if am == "parking" and tags.get("parking", "surface") == "surface":
        return "parking"
    if tags.get("highway") in ("pedestrian", "footway") or tags.get("place") == "square" or tags.get("area:highway"):
        return "plaza"
    if na in ("wood", "scrub") or lu == "forest":
        return "wood"
    if na in ("sand", "beach", "bare_rock") or lu == "construction":
        return "sand"
    if lu in ("grass", "meadow", "recreation_ground", "village_green", "cemetery") or le in ("park", "garden", "golf_course") or na == "grassland":
        return "lawn"
    return None


AREA_ORDER = ["lawn", "wood", "sand", "pitch", "track", "plaza", "parking", "water"]


def render(extent, resolution, rgb, nir, area_elements, highway_elements, building_polys, project, element_polygon):
    """Return a PIL image covering `extent` (local metres, north up)."""
    w = int(round((extent[2] - extent[0]) / resolution))
    h = int(round((extent[3] - extent[1]) / resolution))

    # 1. Land cover from the aerial photo: NDVI for vegetation, brightness for paving.
    photo = np.asarray(rgb.convert("RGB").resize((w, h), Image.BILINEAR), dtype=float)
    infra = np.asarray(nir.resize((w, h), Image.BILINEAR), dtype=float)
    red = photo[..., 0]
    ndvi = (infra - red) / np.maximum(infra + red, 1)
    bright = photo.mean(axis=-1)
    cls = np.zeros((h, w), dtype=np.uint8)  # 0 dry, 1 lawn, 2 paved
    cls[ndvi > 0.28] = 1
    cls[(ndvi < 0.08) & (bright > 150)] = 2
    cls = median_filter(cls, size=int(3 / resolution) | 1)
    base = np.empty((h, w, 3), dtype=float)
    for k, name in enumerate(["dry", "lawn", "paved"]):
        base[cls == k] = COLORS[name]
    # Keep a little of the photo's luminance so large areas aren't perfectly flat.
    lum = photo.mean(axis=-1, keepdims=True)
    base *= 0.88 + 0.24 * (lum / max(lum.mean(), 1) - 1).clip(-0.5, 0.5)
    img = Image.fromarray(base.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)

    def to_px(coords):
        c = np.asarray(coords)
        return list(zip((c[:, 0] - extent[0]) / resolution, (extent[3] - c[:, 1]) / resolution))

    def fill(geom, color):
        for poly in getattr(geom, "geoms", [geom]):
            if poly.geom_type != "Polygon" or poly.is_empty:
                continue
            draw.polygon(to_px(poly.exterior.coords), fill=color)
            for hole in poly.interiors:
                draw.polygon(to_px(hole.coords), fill=tuple(int(c) for c in base[0, 0]))

    # 2. OSM land-cover areas, in painter's order.
    by_class = {k: [] for k in AREA_ORDER}
    for el in area_elements:
        kind = classify_area(el.get("tags", {}))
        if kind is None:
            continue
        poly = element_polygon(el)
        if poly is None or poly.is_empty:
            continue
        by_class[kind].append(shapely.transform(poly, project))
    for kind in AREA_ORDER:
        for poly in by_class[kind]:
            fill(poly, COLORS[kind])

    # 3. Paths, then roads, then lane markings.
    polys = roads_mod.road_polygons(highway_elements, project, extent)
    if "path" in polys:
        fill(polys["path"], COLORS["path"])
    if "road" in polys:
        fill(polys["road"], COLORS["road"])
    for line, width in roads_mod.centerlines(highway_elements, project, extent):
        if width < 6:
            continue
        color = COLORS["marking_yellow"] if width >= 8 else COLORS["marking"]
        for seg in _dashes(line, 3.0, 4.5):
            draw.line(to_px(seg.coords), fill=color, width=max(int(0.15 / resolution), 1))

    # 4. Soft contact shadows around buildings.
    shadow = Image.new("L", (w, h), 0)
    sdraw = ImageDraw.Draw(shadow)
    for poly in building_polys:
        for part in getattr(poly.buffer(1.5), "geoms", [poly.buffer(1.5)]):
            sdraw.polygon(to_px(part.exterior.coords), fill=110)
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=2.0 / resolution))
    dark = np.asarray(shadow, dtype=float)[..., None] / 255.0
    out = np.asarray(img, dtype=float) * (1 - 0.45 * dark)
    image = Image.fromarray(out.clip(0, 255).astype(np.uint8))
    image.format = "JPEG"
    return image


def _dashes(line, dash, gap):
    out, d = [], 0.0
    while d < line.length:
        seg = substring(line, d, min(d + dash, line.length))
        if seg.length > 0.1:
            out.append(seg)
        d += dash + gap
    return out
