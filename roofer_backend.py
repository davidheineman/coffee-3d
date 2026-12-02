"""Run the Roofer LoD2.2 reconstruction CLI and parse its CityJSONSeq output into triangle meshes."""

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import laspy
import mapbox_earcut as earcut
import numpy as np
from shapely.geometry import Polygon, mapping

ROOFER_HOME = Path(__file__).parent / "tools"
ROOFER_BIN = ROOFER_HOME / "bin" / "roofer"

BUILDING_CLASS = 6
GROUND_CLASS = 2


def write_inputs(workdir, points, footprints, srs):
    """points: dict of x, y, z, classification arrays in `srs`. footprints: {id: shapely polygon in `srs`}."""
    keep = np.isin(points["classification"], [BUILDING_CLASS, GROUND_CLASS])
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = [0.001, 0.001, 0.001]
    header.offsets = [float(points["x"].min()), float(points["y"].min()), float(points["z"].min())]
    las = laspy.LasData(header)
    las.x, las.y, las.z = points["x"][keep], points["y"][keep], points["z"][keep]
    las.classification = points["classification"][keep]
    las.write(workdir / "points.laz")

    features = [
        {"type": "Feature", "properties": {"fid_str": fid}, "geometry": mapping(poly)}
        for fid, poly in footprints.items()
    ]
    (workdir / "footprints.geojson").write_text(json.dumps({
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": f"urn:ogc:def:crs:{srs.replace(':', '::')}"}},
        "features": features,
    }))


def run(points, footprints, srs, keep_workdir=None):
    """Reconstruct buildings at LoD2.2 and LoD1.3.

    Returns {id: (attributes, surfaces, parts)} where surfaces is the LoD2.2 model as
    [(vertices Nx3, triangles Mx3, surface_type), ...] and parts is the LoD1.3 model as
    [(shapely polygon, roof elevation), ...]: one flat-roofed block per roof height.
    """
    if not ROOFER_BIN.exists():
        raise FileNotFoundError(f"roofer binary not found at {ROOFER_BIN}")
    workdir = Path(tempfile.mkdtemp(prefix="roofer_"))
    try:
        write_inputs(workdir, points, footprints, srs)
        env = dict(os.environ, PROJ_DATA=str(ROOFER_HOME / "share/proj"), GDAL_DATA=str(ROOFER_HOME / "share/gdal"))
        subprocess.run(
            [
                str(ROOFER_BIN),
                "--srs", srs,
                "--id-attribute", "fid_str",
                "--lod22",
                "--lod13",
                "--no-lod12",
                str(workdir / "points.laz"),
                str(workdir / "footprints.geojson"),
                str(workdir / "out"),
            ],
            check=True,
            env=env,
            capture_output=True,
            text=True,
        )
        results = {}
        for path in (workdir / "out").rglob("*.city.jsonl"):
            results.update(parse_cityjsonseq(path))
        return results
    except subprocess.CalledProcessError as err:
        raise RuntimeError(f"roofer failed:\n{err.stdout}\n{err.stderr}") from err
    finally:
        if keep_workdir:
            shutil.copytree(workdir, keep_workdir, dirs_exist_ok=True)
        shutil.rmtree(workdir, ignore_errors=True)


def parse_cityjsonseq(path):
    lines = path.read_text().splitlines()
    header = json.loads(lines[0])
    scale = np.array(header["transform"]["scale"])
    translate = np.array(header["transform"]["translate"])

    results = {}
    for line in lines[1:]:
        feature = json.loads(line)
        verts = np.array(feature["vertices"], dtype=float) * scale + translate
        objects = feature["CityObjects"]
        building = objects[feature["id"]]
        attrs = building.get("attributes", {})
        fid = attrs.get("fid_str", feature["id"])

        surfaces, parts = [], []
        for obj in objects.values():
            for geom in obj.get("geometry", []):
                lod = str(geom.get("lod"))
                if lod == "2.2":
                    surfaces.extend(_triangulate_geometry(geom, verts))
                elif lod == "1.3":
                    parts.extend(_roof_polygons(geom, verts))
        results[fid] = (attrs, surfaces, parts)
    return results


def _roof_polygons(geom, verts):
    """Horizontal roof faces of a solid as (2D shapely polygon, elevation)."""
    if geom["type"] != "Solid":
        return []
    sem = geom.get("semantics", {})
    sem_types = [s["type"] for s in sem.get("surfaces", [])]
    out = []
    for shell, shell_values in zip(geom["boundaries"], sem.get("values", [])):
        for face, s in zip(shell, shell_values):
            if s is None or sem_types[s] != "RoofSurface":
                continue
            rings = [verts[r] for r in face if len(r) >= 3]
            poly = Polygon(rings[0][:, :2], [r[:, :2] for r in rings[1:]]).buffer(0)
            if poly.area > 1.0:
                out.append((poly, float(rings[0][:, 2].mean())))
    return out


def _triangulate_geometry(geom, verts):
    if geom["type"] == "Solid":
        shells = geom["boundaries"]
        values = geom.get("semantics", {}).get("values", [[None] * len(s) for s in shells])
    elif geom["type"] == "MultiSurface":
        shells = [geom["boundaries"]]
        values = [geom.get("semantics", {}).get("values", [None] * len(geom["boundaries"]))]
    else:
        return []
    sem_types = [s["type"] for s in geom.get("semantics", {}).get("surfaces", [])]

    by_type = {}
    for shell, shell_values in zip(shells, values):
        for face, sem in zip(shell, shell_values):
            surface_type = sem_types[sem] if sem is not None else "WallSurface"
            tris = _triangulate_face(face, verts)
            if tris is not None:
                by_type.setdefault(surface_type, []).append(tris)

    out = []
    for surface_type, faces in by_type.items():
        all_v, all_f, offset = [], [], 0
        for v, f in faces:
            all_v.append(v)
            all_f.append(f + offset)
            offset += len(v)
        out.append((np.vstack(all_v), np.vstack(all_f), surface_type))
    return out


def _triangulate_face(rings, verts):
    """Triangulate a planar polygon (outer ring + holes, as vertex index lists)."""
    pts3 = [verts[r] for r in rings if len(r) >= 3]
    if not pts3:
        return None
    outer = pts3[0]
    normal = np.zeros(3)
    for i in range(len(outer)):  # Newell's method
        a, b = outer[i], outer[(i + 1) % len(outer)]
        normal += [(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]), (a[0] - b[0]) * (a[1] + b[1])]
    if np.linalg.norm(normal) < 1e-9:
        return None
    normal /= np.linalg.norm(normal)
    u = np.cross(normal, [0, 0, 1] if abs(normal[2]) < 0.9 else [1, 0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)

    all3 = np.vstack(pts3)
    centered = all3 - all3.mean(axis=0)
    pts2 = np.column_stack([centered @ u, centered @ v])
    ring_ends = np.cumsum([len(p) for p in pts3]).astype(np.uint32)
    tri = np.asarray(earcut.triangulate_float64(pts2, ring_ends), dtype=np.int64).reshape(-1, 3)
    if len(tri) == 0:
        return None
    # Keep the CityJSON winding (outward normals) regardless of the 2D basis orientation.
    a, b, c = all3[tri[:, 0]], all3[tri[:, 1]], all3[tri[:, 2]]
    flip = np.einsum("ij,j->i", np.cross(b - a, c - a), normal) < 0
    tri[flip] = tri[flip][:, ::-1]
    return all3, tri
