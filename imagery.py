"""USDA NAIP aerial imagery from Microsoft Planetary Computer, resampled onto a local UTM grid."""

import hashlib
import os
from pathlib import Path

import numpy as np
import rasterio
import requests
from PIL import Image
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT

STAC_SEARCH = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
SAS_TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/naip"
CACHE_DIR = Path(".cache/naip")

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")


def _search(lonlat_bbox):
    resp = requests.post(STAC_SEARCH, json={
        "collections": ["naip"],
        "bbox": list(lonlat_bbox),
        "sortby": [{"field": "datetime", "direction": "desc"}],
        "limit": 50,
    }, timeout=60)
    resp.raise_for_status()
    return resp.json()["features"]


def fetch_naip(extent, srs, resolution=0.4):
    """Return (RGB image, near-infrared image, acquisition date) covering `extent` in `srs`. North is up."""
    width = int(round((extent[2] - extent[0]) / resolution))
    height = int(round((extent[3] - extent[1]) / resolution))
    key = hashlib.sha1(f"{extent}{srs}{resolution}".encode()).hexdigest()[:16]
    cache = CACHE_DIR / f"{key}.jpg"
    cache_nir = CACHE_DIR / f"{key}_nir.png"

    to_ll = Transformer.from_crs(srs, "EPSG:4326", always_xy=True)
    lons, lats = to_ll.transform([extent[0], extent[2], extent[0], extent[2]], [extent[1], extent[1], extent[3], extent[3]])
    items = _search((min(lons), min(lats), max(lons), max(lats)))
    if not items:
        raise RuntimeError("no NAIP imagery at this location")
    # Use only the newest acquisition year so the mosaic is consistent.
    year = items[0]["properties"]["datetime"][:4]
    items = [i for i in items if i["properties"]["datetime"][:4] == year]
    date = items[0]["properties"]["datetime"][:10]

    if cache.exists() and cache_nir.exists():
        return Image.open(cache), Image.open(cache_nir), date

    token = requests.get(SAS_TOKEN, timeout=30).json()["token"]
    dst_transform = from_bounds(*extent, width, height)
    rgbn = np.zeros((4, height, width), dtype=np.uint8)
    filled = np.zeros((height, width), dtype=bool)
    for item in items:
        href = f"{item['assets']['image']['href']}?{token}"
        with rasterio.open(href) as src, WarpedVRT(
            src, crs=srs, transform=dst_transform, width=width, height=height,
            resampling=Resampling.bilinear, src_nodata=0, nodata=0,
        ) as vrt:
            data = vrt.read(indexes=[1, 2, 3, 4][:src.count])
        valid = (data[:3].sum(axis=0) > 0) & ~filled
        rgbn[:len(data), valid] = data[:, valid]
        filled |= valid
        if filled.all():
            break

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.moveaxis(rgbn[:3], 0, -1)).save(cache, quality=90)
    Image.fromarray(rgbn[3]).save(cache_nir)
    return Image.open(cache), Image.open(cache_nir), date
