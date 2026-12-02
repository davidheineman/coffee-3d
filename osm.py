"""OpenStreetMap data via the Overpass API, cached on disk."""

import json
import time
from pathlib import Path

import requests
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union

OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
CACHE_DIR = Path(".cache")


def overpass(query, cache_name):
    cache = CACHE_DIR / f"{cache_name}.json"
    if cache.exists():
        return json.loads(cache.read_text())

    last_err = None
    for attempt in range(2):
        for url in list(OVERPASS_URLS):
            try:
                resp = requests.post(
                    url,
                    data={"data": query},
                    headers={"User-Agent": "latlon2mesh/0.1"},
                    timeout=(10, 45),
                )
                resp.raise_for_status()
                elements = resp.json()["elements"]
            except (requests.RequestException, ValueError) as err:
                last_err = err
                continue
            # Try the endpoint that just worked first next time.
            OVERPASS_URLS.remove(url)
            OVERPASS_URLS.insert(0, url)
            CACHE_DIR.mkdir(exist_ok=True)
            cache.write_text(json.dumps(elements))
            return elements
        time.sleep(2 ** attempt)
    raise RuntimeError(f"all Overpass endpoints failed: {last_err}")


def fetch_buildings(lat, lon, radius):
    query = f"""
    [out:json][timeout:60];
    (
      way["building"](around:{radius},{lat},{lon});
      relation["building"](around:{radius},{lat},{lon});
      way["building:part"](around:{radius},{lat},{lon});
    );
    out geom;
    """
    return overpass(query, f"osm_{lat:.5f}_{lon:.5f}_{radius:g}")


def fetch_highways(lat, lon, radius):
    query = f"""
    [out:json][timeout:60];
    way["highway"](around:{radius},{lat},{lon});
    out geom;
    """
    return overpass(query, f"roads_{lat:.5f}_{lon:.5f}_{radius:g}")


POINT_FEATURES = [
    '"natural"="tree"', '"highway"="street_lamp"', '"amenity"="bench"', '"amenity"="waste_basket"',
    '"amenity"="bicycle_parking"', '"emergency"="phone"', '"amenity"="drinking_water"',
    '"leisure"="picnic_table"', '"highway"="bus_stop"', '"tourism"="artwork"', '"man_made"="flagpole"',
]
AREA_KEYS = ["landuse", "leisure", "natural", "amenity", "place", "highway", "surface", "water", "waterway"]


def fetch_features(lat, lon, radius):
    """Land-cover areas (ways/relations) and point features (nodes) around a location."""
    nodes = "".join(f"node[{f}](around:{radius},{lat},{lon});" for f in POINT_FEATURES)
    areas = "".join(
        f'way["{k}"]["building"!~"."](around:{radius},{lat},{lon});'
        f'relation["{k}"]["type"="multipolygon"](around:{radius},{lat},{lon});'
        for k in AREA_KEYS
    )
    query = f"[out:json][timeout:90];({nodes}{areas});out geom;"
    return overpass(query, f"features_{lat:.5f}_{lon:.5f}_{radius:g}")


def element_polygon(el):
    """Return a lon/lat shapely polygon for a closed OSM way or multipolygon relation."""
    if el["type"] == "way":
        coords = [(p["lon"], p["lat"]) for p in el.get("geometry", [])]
        if len(coords) < 4 or coords[0] != coords[-1]:
            return None
        return Polygon(coords).buffer(0)
    if el["type"] != "relation":
        return None
    outers, inners = [], []
    for m in el.get("members", []):
        if m["type"] != "way" or "geometry" not in m:
            continue
        line = LineString([(p["lon"], p["lat"]) for p in m["geometry"]])
        (inners if m.get("role") == "inner" else outers).append(line)
    outer = unary_union(list(polygonize(outers)))
    if outer.is_empty:
        return None
    if inners:
        outer = outer.difference(unary_union(list(polygonize(inners))))
    return outer
