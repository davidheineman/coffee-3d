"""Minimal reader for Entwine Point Tile (EPT) datasets over HTTP, e.g. USGS 3DEP on AWS."""

import hashlib
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import laspy
import numpy as np
import requests
from shapely.geometry import Point, shape

USGS_RESOURCES = "https://raw.githubusercontent.com/hobuinc/usgs-lidar/master/boundaries/resources.geojson"
CACHE_DIR = Path(".cache/ept")

_session = requests.Session()
_session.headers["User-Agent"] = "latlon2mesh/0.1"


def _get(url, binary=False):
    path = CACHE_DIR / hashlib.sha1(url.encode()).hexdigest()
    if path.exists():
        data = path.read_bytes()
    else:
        resp = _session.get(url, timeout=120)
        resp.raise_for_status()
        data = resp.content
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data if binary else json.loads(data)


def find_usgs_datasets(lon, lat):
    """USGS 3DEP EPT datasets whose boundary contains the point, newest survey first."""
    resources = _get(USGS_RESOURCES)
    pt = Point(lon, lat)
    hits = [f["properties"] for f in resources["features"] if shape(f["geometry"]).contains(pt)]
    return sorted(hits, key=lambda p: (_survey_year(p["name"]), p["name"]), reverse=True)


def _survey_year(name):
    """Year from names like CA_SantaClaraCounty_2020 or CA_CaliforniaGaps_3_B23 (B23 = 2023)."""
    years = [int(y) for y in re.findall(r"(?<!\d)(20\d\d)(?!\d)", name)]
    years += [2000 + int(y) for y in re.findall(r"_B(\d\d)\b", name)]
    return max(years, default=0)


def _intersects(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def read_bbox(ept_url, bbox):
    """Return all points of the EPT dataset inside bbox = (xmin, ymin, xmax, ymax) in its native SRS.

    Result is a dict of numpy arrays: x, y, z, classification.
    """
    base = ept_url.rsplit("/", 1)[0]
    meta = _get(ept_url)
    cube = meta["bounds"]
    root_size = cube[3] - cube[0]

    def node_bounds(d, x, y):
        size = root_size / 2**d
        return (cube[0] + x * size, cube[1] + y * size, cube[0] + (x + 1) * size, cube[1] + (y + 1) * size)

    hierarchy = {}

    def load_page(key):
        for k, count in _get(f"{base}/ept-hierarchy/{key}.json").items():
            hierarchy[k] = count

    load_page("0-0-0-0")
    keys, stack = [], ["0-0-0-0"]
    while stack:
        key = stack.pop()
        count = hierarchy.get(key)
        if count is None:
            continue
        d, x, y, z = map(int, key.split("-"))
        if not _intersects(node_bounds(d, x, y), bbox):
            continue
        if count == -1:
            load_page(key)
            count = hierarchy[key]
        if count > 0:
            keys.append(key)
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    stack.append(f"{d + 1}-{2 * x + dx}-{2 * y + dy}-{2 * z + dz}")

    def fetch(key):
        las = laspy.read(io.BytesIO(_get(f"{base}/ept-data/{key}.laz", binary=True)))
        x, y = np.asarray(las.x), np.asarray(las.y)
        m = (x >= bbox[0]) & (x <= bbox[2]) & (y >= bbox[1]) & (y <= bbox[3])
        return {
            "x": x[m],
            "y": y[m],
            "z": np.asarray(las.z)[m],
            "classification": np.asarray(las.classification)[m],
        }

    with ThreadPoolExecutor(max_workers=16) as pool:
        parts = list(pool.map(fetch, keys))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, len(keys)
