"""Street furniture from OSM point features, as low-poly props (z-up, palette colours)."""

import math

import numpy as np

from palette import MeshBuilder

LAMP_GLOW = (255, 214, 150)
BLUE_GLOW = (90, 150, 255)


def kind_of(tags):
    if tags.get("highway") == "street_lamp":
        return "lamp"
    if tags.get("emergency") == "phone":
        return "bluephone"
    if tags.get("man_made") == "flagpole":
        return "flagpole"
    if tags.get("highway") == "bus_stop":
        return "busstop"
    if tags.get("tourism") == "artwork":
        return "artwork"
    return {"bench": "bench", "waste_basket": "bin", "bicycle_parking": "bikerack",
            "drinking_water": "fountain", "picnic_table": "picnic"}.get(tags.get("amenity") or tags.get("leisure"))


def _yaw(tags, rng):
    try:
        return math.radians(90 - float(tags["direction"]))
    except (KeyError, ValueError):
        return rng.uniform(0, 2 * math.pi)


def build(nodes, project, dtm, extent, pal, seed=0):
    """Returns (MeshBuilder, {kind: count}, [(x, y, z) lamp light positions],
    [[first triangle, triangle count, x, y] per prop])."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    metal = pal((64, 68, 72))
    wood = pal((140, 104, 70))
    green = pal((58, 84, 66))
    lamp_head = pal((250, 236, 205), emissive=LAMP_GLOW)
    blue = pal((40, 80, 170))
    blue_light = pal((150, 190, 255), emissive=BLUE_GLOW)
    stone = pal((190, 184, 172))
    bronze = pal((122, 96, 66))

    counts, lights, index = {}, [], []
    for node in nodes:
        tags = node.get("tags", {})
        kind = kind_of(tags)
        if kind is None:
            continue
        x, y = project(np.array([[node["lon"], node["lat"]]]))[0]
        if not (extent[0] <= x <= extent[2] and extent[1] <= y <= extent[3]):
            continue
        z = float(dtm.sample(x, y)) if dtm is not None else 0.0
        yaw = _yaw(tags, rng)
        start = len(mb)
        c, s = math.cos(yaw), math.sin(yaw)

        def off(dx, dy):
            return x + dx * c - dy * s, y + dx * s + dy * c

        if kind == "lamp":
            mb.box((x, y, z + 2.2), (0.12, 0.12, 4.4), metal)
            mb.box((x, y, z + 4.55), (0.42, 0.42, 0.3), lamp_head)
            mb.box((x, y, z + 4.75), (0.5, 0.5, 0.08), metal)
            lights.append((x, y, z + 4.4))
        elif kind == "bluephone":
            mb.box((x, y, z + 1.2), (0.35, 0.35, 2.4), blue)
            mb.box((x, y, z + 2.6), (0.28, 0.28, 0.4), blue_light)
        elif kind == "bench":
            mb.box((x, y, z + 0.45), (1.7, 0.45, 0.07), wood, yaw)
            bx, by = off(0, -0.22)
            mb.box((bx, by, z + 0.75), (1.7, 0.06, 0.4), wood, yaw)
            for dx in (-0.7, 0.7):
                lx, ly = off(dx, 0)
                mb.box((lx, ly, z + 0.22), (0.07, 0.42, 0.45), metal, yaw)
        elif kind == "bin":
            mb.box((x, y, z + 0.45), (0.5, 0.5, 0.9), green, yaw)
        elif kind == "bikerack":
            for k in range(-2, 3):
                lx, ly = off(k * 0.8, 0)
                mb.box((lx, ly, z + 0.4), (0.06, 0.7, 0.8), metal, yaw)
        elif kind == "fountain":
            mb.box((x, y, z + 0.45), (0.45, 0.45, 0.9), stone, yaw)
        elif kind == "picnic":
            mb.box((x, y, z + 0.75), (1.8, 0.8, 0.06), wood, yaw)
            for dy in (-0.65, 0.65):
                lx, ly = off(0, dy)
                mb.box((lx, ly, z + 0.45), (1.8, 0.3, 0.05), wood, yaw)
        elif kind == "flagpole":
            mb.box((x, y, z + 5), (0.12, 0.12, 10), pal((220, 220, 220)))
        elif kind == "busstop":
            mb.box((x, y, z + 1.3), (0.1, 0.1, 2.6), metal)
            mb.box((x, y, z + 2.5), (0.5, 0.05, 0.5), pal((40, 110, 70)), yaw)
        elif kind == "artwork":
            mb.box((x, y, z + 0.3), (1.2, 1.2, 0.6), stone, yaw)
            mb.box((x, y, z + 1.3), (0.6, 0.6, 1.4), bronze, yaw + 0.4)
        counts[kind] = counts.get(kind, 0) + 1
        index.append([start, len(mb) - start, round(float(x), 2), round(float(y), 2)])
    return mb, counts, lights, index
