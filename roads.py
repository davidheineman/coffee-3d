"""OpenStreetMap roads and paths, buffered to their width and draped on the terrain."""

import numpy as np
import shapely
import trimesh
from shapely.geometry import LineString, box
from shapely.ops import unary_union

# Approximate carriageway width in meters per OSM highway type.
ROAD_WIDTHS = {
    "motorway": 14, "trunk": 12, "primary": 10, "secondary": 9, "tertiary": 8,
    "unclassified": 6, "residential": 6, "living_street": 5, "service": 4.5,
}
PATH_WIDTHS = {"pedestrian": 4, "cycleway": 2.5, "footway": 2.2, "path": 2, "bridleway": 2, "track": 3, "steps": 2}

LIFT = 0.12  # meters above terrain, to avoid z-fighting


def overpass_query(lat, lon, radius):
    return f"""
    [out:json][timeout:60];
    way["highway"](around:{radius},{lat},{lon});
    out geom;
    """


def road_polygons(elements, project, extent):
    """Return {"road": geometry, "path": geometry} in local coordinates, clipped to extent."""
    clip = box(*extent)
    groups = {"road": [], "path": []}
    for el in elements:
        tags = el.get("tags", {})
        kind = tags.get("highway")
        if kind in ROAD_WIDTHS:
            group, width = "road", ROAD_WIDTHS[kind]
        elif kind in PATH_WIDTHS:
            group, width = "path", PATH_WIDTHS[kind]
        else:
            continue
        if tags.get("tunnel") == "yes" or tags.get("layer", "0").startswith("-") or tags.get("area") == "yes":
            continue
        coords = np.array([(p["lon"], p["lat"]) for p in el.get("geometry", [])])
        if len(coords) < 2:
            continue
        line = LineString(project(coords))
        groups[group].append(line.buffer(width / 2, cap_style="flat", join_style="round"))

    out = {}
    roads = unary_union(groups["road"]).intersection(clip) if groups["road"] else None
    for group, polys in groups.items():
        if not polys:
            continue
        geom = unary_union(polys).intersection(clip)
        if group == "path" and roads is not None:
            geom = geom.difference(roads)
        out[group] = geom
    return out


def centerlines(elements, project, extent):
    """(LineString, width) for every drivable road, clipped to extent, for lane markings."""
    clip = box(*extent)
    out = []
    for el in elements:
        tags = el.get("tags", {})
        width = ROAD_WIDTHS.get(tags.get("highway"))
        if width is None or tags.get("tunnel") == "yes" or tags.get("area") == "yes":
            continue
        if tags.get("oneway") == "yes" and width < 8:
            continue
        coords = np.array([(p["lon"], p["lat"]) for p in el.get("geometry", [])])
        if len(coords) < 2:
            continue
        line = LineString(project(coords)).intersection(clip)
        for part in getattr(line, "geoms", [line]):
            if part.geom_type == "LineString" and part.length > 2:
                out.append((part, width))
    return out


def drape(geom, dtm, lift=LIFT, max_segment=3.0):
    """Triangulate a (multi)polygon and set each vertex on the terrain."""
    meshes = []
    for poly in getattr(geom, "geoms", [geom]):
        if poly.geom_type != "Polygon" or poly.area < 0.5:
            continue
        poly = shapely.segmentize(poly.simplify(0.1), max_segment)
        verts2, faces = trimesh.creation.triangulate_polygon(poly)
        if len(faces) == 0:
            continue
        z = dtm.sample(verts2[:, 0], verts2[:, 1]) + lift
        meshes.append(trimesh.Trimesh(np.column_stack([verts2, z]), faces, process=False))
    return trimesh.util.concatenate(meshes) if meshes else None
