"""Build a stylized glTF scene of the area around a lat/lon from public data.

  buildings  OSM footprints + a LiDAR roof summary per building (Roofer on USGS 3DEP) + a style
             (roof colour from NAIP aerial photos, defaults from OSM tags, optionally refined by
             an LLM) -> parametric walls, windows, cornices and hip/gable/flat roofs.
  terrain    Digital terrain model from LiDAR ground points, textured with a stylized ground map
             (land cover from NAIP + OSM areas, paths, roads and lane markings).
  trees      Treetops and crown sizes from the LiDAR canopy; palm/conifer/broadleaf models.
  props      Street furniture from OSM point features.

Usage:
    python latlon2mesh.py --lat 37.43005 --lon -122.17325 --radius 150 --out viewer/gates
"""

import argparse
import json
from pathlib import Path

import numpy as np
import shapely
import shapely.affinity
import trimesh
from pyproj import Transformer
from shapely.geometry import Point, box
from shapely.ops import unary_union

import buildings as bld
import osm
import styles
from palette import Palette

TERRAIN_MARGIN = 30.0  # metres of terrain beyond the building search radius
LIDAR_MARGIN = 20.0  # metres of point cloud kept around footprints that stick out of the terrain
GROUND_RESOLUTION = 0.25  # metres per pixel of the ground texture


def utm_srs(lon, lat):
    zone = int((lon + 180) // 6) + 1
    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


def fetch_lidar(lon, lat, bounds, srs):
    """Fetch USGS 3DEP points inside `bounds` (xmin, ymin, xmax, ymax in `srs`), reprojected to `srs`."""
    import ept

    datasets = ept.find_usgs_datasets(lon, lat)
    if not datasets:
        raise RuntimeError("no USGS 3DEP LiDAR coverage at this location")

    # A dataset's published boundary can be much looser than its actual coverage, so take the
    # newest survey that really has ground points here.
    area = (bounds[2] - bounds[0]) * (bounds[3] - bounds[1])
    for dataset in datasets:
        meta_srs = ept._get(dataset["url"]).get("srs", {})
        ept_srs = f"{meta_srs.get('authority', 'EPSG')}:{meta_srs.get('horizontal', '3857')}"
        bx, by = Transformer.from_crs(srs, ept_srs, always_xy=True).transform(
            *np.array(box(*bounds).exterior.coords).T
        )
        points, _ = ept.read_bbox(dataset["url"], (min(bx), min(by), max(bx), max(by)))
        if (points["classification"] == 2).sum() > 0.2 * area:
            points["x"], points["y"] = Transformer.from_crs(ept_srs, srs, always_xy=True).transform(points["x"], points["y"])
            return points, dataset["name"]
    raise RuntimeError(f"no classified LiDAR ground points here in {[d['name'] for d in datasets]}")


def classify_unlabelled(local, dtm, buildings, rgb, nir, extent, log=print):
    """Some surveys (e.g. CA_CaliforniaGaps) classify only ground. Label the unclassified points
    above ground as building (inside OSM footprints) or high vegetation (green in NAIP), in place.
    Unmapped buildings stay unclassified."""
    c = local["classification"]
    if np.isin(c, (3, 4, 5, 6)).sum() > 0.02 * len(c):
        return
    x, y = local["x"], local["y"]
    hag = local["z"] - dtm.sample(x, y)
    inside = shapely.contains_xy(buildings.buffer(-0.5), x, y)

    red = np.asarray(rgb.convert("RGB"), dtype=float)[..., 0]
    infra = np.asarray(nir.resize(rgb.size), dtype=float)
    ndvi_img = (infra - red) / np.maximum(infra + red, 1)
    h, w = ndvi_img.shape
    col = np.round((x - extent[0]) / (extent[2] - extent[0]) * (w - 1)).astype(int)
    row = np.round((extent[3] - y) / (extent[3] - extent[1]) * (h - 1)).astype(int)
    in_img = (col >= 0) & (col < w) & (row >= 0) & (row < h)
    ndvi = np.full(len(c), -1.0)
    ndvi[in_img] = ndvi_img[row[in_img], col[in_img]]

    unlabelled = c == 1
    green = ndvi > 0.2
    c[unlabelled & inside & ~green & (hag > 1.5)] = 6
    c[unlabelled & green & (hag > 2.0)] = 5
    log(f"lidar: labelled {(c == 6).sum():,} building / {(c == 5).sum():,} vegetation points from OSM footprints")


def build_scene(lat, lon, radius, use_llm=True, log=print):
    import ground
    import imagery
    import props
    import roofer_backend
    import terrain
    import trees

    srs = utm_srs(lon, lat)
    to_utm = Transformer.from_crs("EPSG:4326", srs, always_xy=True)
    cx, cy = to_utm.transform(lon, lat)

    def project(coords):
        ux, uy = to_utm.transform(coords[:, 0], coords[:, 1])
        return np.column_stack([ux - cx, uy - cy])

    half = radius + TERRAIN_MARGIN
    extent = (-half, -half, half, half)

    # --- OSM
    elements = [el for el in osm.fetch_buildings(lat, lon, radius) if "building" in el.get("tags", {})]
    footprints = []
    for el in elements:
        poly = osm.element_polygon(el)
        if poly is not None and not poly.is_empty:
            footprints.append((f"osm_{el['type']}_{el['id']}", el.get("tags", {}), shapely.transform(poly, project)))
    target_node = min(footprints, key=lambda b: b[2].distance(Point(0, 0)))[0]
    features = osm.fetch_features(lat, lon, half * 1.42)
    highways = osm.fetch_highways(lat, lon, half * 1.42)
    log(f"osm: {len(footprints)} buildings, {len(features)} features, {len(highways)} ways")

    # --- LiDAR, terrain, Roofer
    footprints_utm = {node: shapely.affinity.translate(fp, cx, cy) for node, _, fp in footprints}
    region = unary_union([box(cx - half, cy - half, cx + half, cy + half),
                          unary_union(list(footprints_utm.values())).buffer(LIDAR_MARGIN)])
    points, lidar_name = fetch_lidar(lon, lat, region.bounds, srs)
    log(f"lidar: {len(points['x']):,} points from {lidar_name}")
    local = dict(points, x=points["x"] - cx, y=points["y"] - cy)
    dtm = terrain.build_dtm(local, extent)
    rgb, nir, naip_date = imagery.fetch_naip((cx - half, cy - half, cx + half, cy + half), srs)
    log(f"imagery: NAIP {naip_date}")
    classify_unlabelled(local, dtm, unary_union([fp for _, _, fp in footprints]), rgb, nir, extent, log)
    z0 = float(dtm.sample(0.0, 0.0))
    dtm.values -= z0
    local["z"] = points["z"] - z0
    reconstructed = roofer_backend.run(points, footprints_utm, srs)
    log(f"roofer: {sum(bool(r[1]) for r in reconstructed.values())} buildings reconstructed")

    # --- styles
    infos = {}
    for node, tags, fp in footprints:
        attrs, surfaces, parts = reconstructed.get(node, ({}, [], []))
        h_ground = attrs.get("rf_h_ground")
        ground_z = h_ground - z0 if h_ground is not None else float(dtm.sample(*np.array(fp.exterior.coords).T).min())
        stats = bld.roof_stats(surfaces, ground_z + z0) if surfaces else None
        style = styles.default_style(tags, stats, styles.roof_color(rgb, extent, fp))
        infos[node] = {
            "tags": tags, "footprint": fp, "ground_z": ground_z, "stats": stats, "style": style,
            "parts": [(shapely.affinity.translate(p, -cx, -cy), top - z0) for p, top in parts],
        }
    if use_llm:
        refined = styles.refine_with_llm(infos, lat, lon, log=log)
        for node, patch in refined.items():
            styles.merge(infos[node]["style"], patch)

    # --- geometry
    pal = Palette()
    rng = np.random.default_rng(0)
    builders = {}
    meta = {
        "center": {"lat": lat, "lon": lon},
        "radius": radius,
        "srs": srs,
        "extent": extent,
        "elevation_origin_m": round(z0, 2),
        "terrain": {"min": round(float(dtm.values.min()), 2), "max": round(float(dtm.values.max()), 2)},
        "sources": ["OpenStreetMap", f"USGS 3DEP {lidar_name}", f"USDA NAIP {naip_date}"],
        "buildings": {},
    }
    for node, info in infos.items():
        stats, style = info["stats"], info["style"]
        if stats is None:
            # No usable LiDAR: fall back to OSM height tags for a flat-roofed block.
            levels = info["tags"].get("building:levels")
            height = float(levels) * 3.5 if levels else 8.0
            stats = {"shape": "flat", "eave": height, "ridge": height}
        builders[node] = bld.build(info["footprint"], style, info["ground_z"], stats, info["parts"], pal, rng)
        tags = info["tags"]
        meta["buildings"][node] = {
            "name": tags.get("name"),
            "address": " ".join(filter(None, [tags.get("addr:housenumber"), tags.get("addr:street")])) or None,
            "footprint_m2": round(info["footprint"].area, 1),
            "height_m": round(stats.get("ridge", 0), 1),
            "eave_m": round(stats.get("eave", 0), 1),
            "lidar": info["stats"] is not None,
            "style": style,
            "target": node == target_node,
        }
    to_wgs84 = Transformer.from_crs(srs, "EPSG:4326", always_xy=True)
    for node, info in infos.items():
        c = info["footprint"].representative_point() if not info["footprint"].centroid.within(info["footprint"]) else info["footprint"].centroid
        blon, blat = to_wgs84.transform(c.x + cx, c.y + cy)
        meta["buildings"][node].update(lat=round(blat, 6), lon=round(blon, 6))
    log(f"buildings: {len(builders)}")

    building_mask = unary_union([i["footprint"] for i in infos.values()]).buffer(1.0)
    tops = trees.detect_trees(local, dtm, building_mask)
    osm_trees = [f for f in features if f["type"] == "node" and f.get("tags", {}).get("natural") == "tree"]
    kinds = trees.classify(tops, osm_trees, project)
    tree_mb, meta["tree_index"] = trees.build(
        tops, kinds, dtm.sample(tops[:, 0], tops[:, 1]), trees.crown_colors(tops, rgb, extent), pal)
    meta["trees"] = {k: int((kinds == k).sum()) for k in ("broadleaf", "conifer", "palm")}
    log(f"trees: {meta['trees']}")

    prop_mb, prop_counts, lights, meta["prop_index"] = props.build(
        [f for f in features if f["type"] == "node"], project, dtm, extent, pal)
    meta["props"] = prop_counts
    meta["lights"] = [[round(v, 2) for v in p] for p in lights]
    log(f"props: {prop_counts}")

    ground_img = ground.render(extent, GROUND_RESOLUTION, rgb, nir,
                               [f for f in features if f["type"] != "node"], highways,
                               [i["footprint"] for i in infos.values()], project, osm.element_polygon)

    # --- assemble (z-up -> glTF y-up)
    z_to_y = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
    scene = trimesh.Scene()
    material = pal.material()

    def add(name, mesh):
        mesh.apply_transform(z_to_y)
        scene.add_geometry(mesh, node_name=name, geom_name=name)

    ground_mesh = terrain.terrain_mesh(dtm)
    ground_mesh.visual = trimesh.visual.TextureVisuals(
        uv=ground_mesh.metadata.pop("uv"),
        material=trimesh.visual.material.PBRMaterial(
            name="ground", baseColorTexture=ground_img, roughnessFactor=1.0, metallicFactor=0.0),
    )
    add("terrain", ground_mesh)
    for name, mb in [*builders.items(), ("trees", tree_mb), ("props", prop_mb)]:
        if len(mb):
            mesh = mb.to_trimesh(pal)
            mesh.visual.material = material
            add(name, mesh)
    return scene, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--radius", type=float, default=150, help="metres")
    ap.add_argument("--no-llm", action="store_true", help="use data-only building styles")
    ap.add_argument("--out", default="viewer/scene", help="output path prefix (writes .glb and .json)")
    args = ap.parse_args()

    scene, meta = build_scene(args.lat, args.lon, args.radius, use_llm=not args.no_llm)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    scene.export(out.with_suffix(".glb"), include_normals=False)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"-> {out.with_suffix('.glb')} ({out.with_suffix('.glb').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
