"""Per-building style: roof shape and colour, walls, base, cornice, windows.

Defaults come from data (LiDAR roof summary, aerial-photo roof colour, OSM tags); an LLM can then
refine the parts the data can't see (wall material and colour, window pattern).
"""

import colorsys
import copy
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import requests
from shapely import contains_xy

LLM_CACHE = Path(".cache/llm")
WINDOW_TYPES = ("punched", "arched", "ribbon", "curtain", "none")
LLM_BATCH = 30

OSM_ROOF_SHAPES = {
    "hipped": "hip", "hip": "hip", "half-hipped": "hip", "pyramidal": "hip",
    "gabled": "gable", "gable": "gable", "saltbox": "gable",
    "flat": "flat_parapet", "skillion": "flat",
}

TRADITIONAL = {
    "walls": {"color": "#d8c29a", "material": "sandstone"},
    "base": {"height_m": 0.9, "color": "#bda47a"},
    "cornice": {"height_m": 0.45, "color": "#e4d3ae"},
    "windows": {"type": "punched", "width_m": 1.2, "height_m": 1.9, "spacing_m": 3.0, "sill_m": 0.9,
                "color": "#3d4654", "frame": "#5d4a38"},
}
MODERN = {
    "walls": {"color": "#d7d3ca", "material": "concrete"},
    "base": {"height_m": 0.5, "color": "#b9b4aa"},
    "cornice": {"height_m": 0.3, "color": "#e6e2da"},
    "windows": {"type": "ribbon", "width_m": 1.5, "height_m": 1.7, "spacing_m": 1.8, "sill_m": 0.9,
                "color": "#46566a", "frame": "#7d8288"},
}


PROMPT = """You are styling buildings for a stylized low-poly 3D model of a real place, near
latitude {lat:.5f}, longitude {lon:.5f}. Geometry (footprint, heights, roof shape) is already
measured from LiDAR and must not change. Your job is what the data can't see: what the walls
and windows look like. Use your knowledge of the actual buildings where you have it (many are
well-known campus or city buildings); otherwise infer from the name, use, era, neighbours and
the measured roof colour, keeping the area's dominant architectural style consistent.

Buildings (heights in metres above ground; roof colour is sampled from aerial photos):
{buildings}

Return only a JSON object mapping each building id to:
{{
  "floors": int,
  "walls": {{"color": "#rrggbb", "material": "sandstone|stucco|brick|concrete|glass|metal|wood|stone"}},
  "base": {{"height_m": number, "color": "#rrggbb"}},
  "cornice": {{"height_m": number, "color": "#rrggbb"}},
  "windows": {{"type": "punched|arched|ribbon|curtain|none", "width_m": number, "height_m": number,
               "spacing_m": number, "sill_m": number, "color": "#rrggbb", "frame": "#rrggbb"}},
  "roof_color": "#rrggbb or null (only to correct a clearly wrong aerial colour)",
  "note": "one short sentence on what the building looks like"
}}
Use realistic dimensions: punched windows ~1.0-1.6 m wide on 2.5-4.5 m spacing; ribbon windows
are continuous horizontal bands; curtain is a fully glazed facade with mullions."""


def _describe(node, info):
    tags, stats, style = info["tags"], info["stats"] or {}, info["style"]
    keep = ("name", "building", "amenity", "building:material", "building:colour", "start_date",
            "architect", "addr:street", "addr:housenumber", "operator", "description", "wikipedia")
    fp = info["footprint"]
    mrr = fp.minimum_rotated_rectangle
    edges = np.diff(np.asarray(mrr.exterior.coords)[:3], axis=0)
    dims = sorted(float(np.hypot(*e)) for e in edges)
    return json.dumps({
        "id": node,
        "tags": {k: v for k, v in tags.items() if k in keep},
        "footprint_m": [round(dims[1]), round(dims[0])],
        "eave_height": round(stats.get("eave", 0), 1) or None,
        "ridge_height": round(stats.get("ridge", 0), 1) or None,
        "roof_shape": style["roof"]["shape"],
        "roof_colour": style["roof"]["color"],
    })


def _pick_model(key):
    override = os.environ.get("LATLON2MESH_LLM_MODEL")
    if override:
        return override
    try:
        resp = requests.get("https://api.anthropic.com/v1/models",
                            headers={"x-api-key": key, "anthropic-version": "2023-06-01"}, timeout=20)
        resp.raise_for_status()
        ids = [m["id"] for m in resp.json().get("data", [])]
        for family in ("sonnet", "opus"):
            for mid in ids:  # newest first
                if family in mid:
                    return mid
    except requests.RequestException:
        pass
    return "claude-sonnet-4-5"


def _call_llm(prompt, key, model):
    cache = LLM_CACHE / (hashlib.sha1((model + prompt).encode()).hexdigest()[:20] + ".json")
    if cache.exists():
        return json.loads(cache.read_text())
    resp = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
        json={"model": model, "max_tokens": 16000, "messages": [{"role": "user", "content": prompt}]},
        timeout=300,
    )
    resp.raise_for_status()
    text = "".join(b.get("text", "") for b in resp.json()["content"])
    match = re.search(r"\{.*\}", text, re.S)
    result = json.loads(match.group(0)) if match else {}
    LLM_CACHE.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(result, indent=1))
    return result


HEX = re.compile(r"^#[0-9a-fA-F]{6}$")


def _clean(patch):
    """Keep only well-formed fields, clamped to plausible ranges."""
    out = {}

    def num(v, lo, hi):
        try:
            return float(np.clip(float(v), lo, hi))
        except (TypeError, ValueError):
            return None

    def col(v):
        return v if isinstance(v, str) and HEX.match(v) else None

    if isinstance(patch.get("floors"), (int, float)):
        out["floors"] = int(np.clip(patch["floors"], 1, 60))
    walls = patch.get("walls") or {}
    out["walls"] = {"color": col(walls.get("color")), "material": walls.get("material") if isinstance(walls.get("material"), str) else None}
    for part, (lo, hi) in (("base", (0.0, 2.5)), ("cornice", (0.0, 1.5))):
        p = patch.get(part) or {}
        out[part] = {"height_m": num(p.get("height_m"), lo, hi), "color": col(p.get("color"))}
    w = patch.get("windows") or {}
    out["windows"] = {
        "type": w.get("type") if w.get("type") in WINDOW_TYPES else None,
        "width_m": num(w.get("width_m"), 0.5, 4.0),
        "height_m": num(w.get("height_m"), 0.6, 4.0),
        "spacing_m": num(w.get("spacing_m"), 1.0, 8.0),
        "sill_m": num(w.get("sill_m"), 0.0, 1.5),
        "color": col(w.get("color")),
        "frame": col(w.get("frame")),
    }
    if col(patch.get("roof_color")):
        out["roof"] = {"color": patch["roof_color"]}
    if isinstance(patch.get("note"), str):
        out["note"] = patch["note"][:200]
    return out


def refine_with_llm(infos, lat, lon, log=print):
    """Ask an LLM for wall/window styles. Returns {id: style patch}; empty if no API key."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        log("llm: ANTHROPIC_API_KEY not set, using data-only styles")
        return {}
    model = _pick_model(key)
    nodes = list(infos)
    patches = {}
    for i in range(0, len(nodes), LLM_BATCH):
        batch = nodes[i:i + LLM_BATCH]
        prompt = PROMPT.format(lat=lat, lon=lon, buildings="\n".join(_describe(n, infos[n]) for n in batch))
        try:
            result = _call_llm(prompt, key, model)
        except (requests.RequestException, ValueError) as err:
            log(f"llm: request failed ({err}), using data-only styles for {len(batch)} buildings")
            continue
        for node in batch:
            if isinstance(result.get(node), dict):
                patches[node] = _clean(result[node])
    log(f"llm: styled {len(patches)}/{len(nodes)} buildings with {model}")
    return patches


def merge(style, patch):
    """Recursively overlay `patch` onto `style` in place."""
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(style.get(key), dict):
            merge(style[key], value)
        elif value is not None:
            style[key] = value
    return style


def roof_color(image, extent, poly, erode=1.5):
    """Median aerial-photo colour inside the footprint (eroded to avoid walls and shadows)."""
    arr = np.asarray(image.convert("RGB"))
    h, w = arr.shape[:2]
    inner = poly.buffer(-erode)
    if inner.is_empty or inner.area < 4:
        inner = poly
    minx, miny, maxx, maxy = inner.bounds
    c0 = int(max((minx - extent[0]) / (extent[2] - extent[0]) * w, 0))
    c1 = int(min((maxx - extent[0]) / (extent[2] - extent[0]) * w + 1, w))
    r0 = int(max((extent[3] - maxy) / (extent[3] - extent[1]) * h, 0))
    r1 = int(min((extent[3] - miny) / (extent[3] - extent[1]) * h + 1, h))
    if c1 <= c0 or r1 <= r0:
        return None
    cols, rows = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
    x = extent[0] + (cols + 0.5) / w * (extent[2] - extent[0])
    y = extent[3] - (rows + 0.5) / h * (extent[3] - extent[1])
    mask = contains_xy(inner, x, y)
    if mask.sum() < 4:
        return None
    rgb = np.median(arr[rows[mask], cols[mask]], axis=0) / 255.0
    # Aerial photos are hazy; restore some saturation so tile roofs read as tile.
    hh, ll, ss = colorsys.rgb_to_hls(*rgb)
    if ss > 0.15:  # coloured roofs (tile, copper): deepen; grey and white roofs stay as they are
        rgb = colorsys.hls_to_rgb(hh, min(ll * 0.8, 0.5), min(ss * 1.45, 0.6))
    else:
        rgb = colorsys.hls_to_rgb(hh, min(ll, 0.8), ss)
    return "#{:02x}{:02x}{:02x}".format(*(int(c * 255) for c in rgb))


def is_tile(color):
    if not color:
        return False
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return r > 110 and r > g * 1.18 and r > b * 1.35


def default_style(tags, stats, roof_rgb):
    stats = stats or {}
    shape = OSM_ROOF_SHAPES.get(tags.get("roof:shape")) or stats.get("shape") or "flat"
    if shape == "flat":
        shape = "flat_parapet"
    tile = is_tile(roof_rgb) or tags.get("roof:material") in ("roof_tiles", "tile")
    template = TRADITIONAL if tile or shape in ("hip", "gable") else MODERN
    style = copy.deepcopy(template)

    eave = stats.get("eave")
    levels = tags.get("building:levels")
    try:
        floors = int(float(levels))
    except (TypeError, ValueError):
        floors = max(int(round((eave or 8) / 3.8)), 1)
    style["floors"] = floors
    if eave:
        style["floor_height_m"] = float(np.clip(eave / floors, 3.0, 5.5))

    style["roof"] = {
        "shape": shape,
        "color": tags.get("roof:colour") or roof_rgb or ("#b4573a" if tile else "#a3a29c"),
        "pitch_deg": stats.get("pitch", 26),
        "overhang_m": 0.8 if shape in ("hip", "gable") else 0.0,
    }
    if tags.get("building:colour"):
        style["walls"]["color"] = tags["building:colour"]
    if tags.get("building:material"):
        style["walls"]["material"] = tags["building:material"]
    return style
