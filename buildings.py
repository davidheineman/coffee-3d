"""Parametric building geometry: footprint + LiDAR roof summary + style -> clean low-poly building.

Pitched roofs are built per rectangle of a rectangle cover of the footprint: on rectilinear
footprints, the upper envelope of per-rectangle hip roofs is the usual hipped roof of the whole
outline (an L-shape is two overlapping hipped boxes), and rendering the overlapping pieces lets
the depth buffer compute that envelope for free.
"""

import math

import numpy as np
import shapely
from shapely import contains_xy
from shapely.affinity import rotate
from shapely.geometry import Polygon, box

from palette import MeshBuilder, hex_rgb, orient

FLAT_SLOPE = 10.0  # degrees; roof faces below this count as flat
MAX_RECTS = 12


# ---------------------------------------------------------------------------- LiDAR roof summary

def roof_stats(surfaces, ground_z):
    """Summarize a Roofer LoD2.2 model: roof type, pitch, eave and ridge height above `ground_z`."""
    roof_tris, wall_tris = [], []
    for verts, faces, kind in surfaces:
        tris = np.asarray(verts)[np.asarray(faces)]
        (roof_tris if kind == "RoofSurface" else wall_tris if kind == "WallSurface" else []).append(tris)
    if not roof_tris:
        return None
    tris = np.vstack(roof_tris)
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area = np.linalg.norm(normals, axis=1) / 2
    keep = area > 1e-6
    tris, normals, area = tris[keep], normals[keep], area[keep]
    nz = np.abs(normals[:, 2]) / np.linalg.norm(normals, axis=1)
    slope = np.degrees(np.arccos(np.clip(nz, 0, 1)))
    total = area.sum()
    sloped = (slope >= FLAT_SLOPE) & (slope < 75)
    flat_frac = area[slope < FLAT_SLOPE].sum() / total

    def wpct(values, weights, q):
        order = np.argsort(values)
        cum = np.cumsum(weights[order])
        return float(values[order][np.searchsorted(cum, q / 100 * cum[-1])])

    stats = {"flat_fraction": round(float(flat_frac), 2)}
    zmax = tris[:, :, 2].max(axis=1)
    if flat_frac > 0.55 or not sloped.any():
        stats.update(shape="flat", eave=wpct(zmax, area, 60) - ground_z, ridge=wpct(zmax, area, 95) - ground_z)
        return stats

    zmin = tris[:, :, 2].min(axis=1)
    eave = wpct(zmin[sloped], area[sloped], 8)
    ridge = wpct(zmax[sloped], area[sloped], 97)
    pitch = wpct(slope[sloped], area[sloped], 50)

    # Gable ends are vertical wall area above the eaves; hip roofs have none.
    gable_area = 0.0
    for wt in wall_tris:
        w_area = np.linalg.norm(np.cross(wt[:, 1] - wt[:, 0], wt[:, 2] - wt[:, 0]), axis=1) / 2
        above = wt[:, :, 2].min(axis=1) > eave + 0.5
        gable_area += w_area[above].sum()
    shape = "gable" if gable_area / area[sloped].sum() > 0.06 else "hip"
    stats.update(shape=shape, eave=eave - ground_z, ridge=ridge - ground_z, pitch=float(pitch))
    return stats


# ---------------------------------------------------------------------------- footprint analysis

def dominant_angle(poly):
    """Orientation (radians, in [0, pi/2)) that most of the outline's edges align with."""
    pts = np.asarray(orient(poly).exterior.coords)
    d = np.diff(pts, axis=0)
    lengths = np.hypot(d[:, 0], d[:, 1])
    angles = np.mod(np.arctan2(d[:, 1], d[:, 0]), np.pi / 2)
    bins = np.zeros(90)
    np.add.at(bins, (np.degrees(angles).astype(int)) % 90, lengths)
    smooth = bins + np.roll(bins, 1) + np.roll(bins, -1)
    return math.radians(int(np.argmax(smooth)) + 0.5)


def rectilinearity(poly, angle, tol_deg=8):
    pts = np.asarray(poly.exterior.coords)
    d = np.diff(pts, axis=0)
    lengths = np.hypot(d[:, 0], d[:, 1])
    rel = np.degrees(np.mod(np.arctan2(d[:, 1], d[:, 0]) - angle, np.pi / 2))
    aligned = (rel < tol_deg) | (rel > 90 - tol_deg)
    return float(lengths[aligned].sum() / max(lengths.sum(), 1e-9))


def _cluster(values, tol):
    values = np.sort(values)
    out = [values[0]]
    for v in values[1:]:
        if v - out[-1] > tol:
            out.append(v)
        else:
            out[-1] = (out[-1] + v) / 2
    return np.array(out)


def rectangle_cover(poly, angle, tol=1.0):
    """Cover a rectilinear polygon (in a frame rotated by -angle) with maximal axis-aligned rectangles."""
    rot = rotate(poly, -angle, origin=(0, 0), use_radians=True).simplify(0.3)
    coords = np.vstack([np.asarray(r.coords) for r in [rot.exterior, *rot.interiors]])
    xs, ys = _cluster(coords[:, 0], tol), _cluster(coords[:, 1], tol)
    if len(xs) < 2 or len(ys) < 2:
        return []
    nx, ny = len(xs) - 1, len(ys) - 1
    cx = (xs[:-1] + xs[1:]) / 2
    cy = (ys[:-1] + ys[1:]) / 2
    gx, gy = np.meshgrid(cx, cy, indexing="ij")
    inside = contains_xy(rot, gx, gy)

    def grow(i, j, x_first):
        i0 = i1 = i
        j0 = j1 = j
        for axis in ("x", "y") if x_first else ("y", "x"):
            if axis == "x":
                while i1 + 1 < nx and inside[i1 + 1, j0:j1 + 1].all():
                    i1 += 1
                while i0 - 1 >= 0 and inside[i0 - 1, j0:j1 + 1].all():
                    i0 -= 1
            else:
                while j1 + 1 < ny and inside[i0:i1 + 1, j1 + 1].all():
                    j1 += 1
                while j0 - 1 >= 0 and inside[i0:i1 + 1, j0 - 1].all():
                    j0 -= 1
        return i0, i1, j0, j1

    covered = np.zeros_like(inside)
    rects = []
    # Seed from the largest cells first so the main wings come out as single rectangles.
    cell_area = np.outer(np.diff(xs), np.diff(ys))
    for flat in np.argsort(-(cell_area * inside), axis=None):
        i, j = np.unravel_index(flat, inside.shape)
        if not inside[i, j] or covered[i, j]:
            continue
        cands = [grow(i, j, True), grow(i, j, False)]
        area = lambda r: (xs[r[1] + 1] - xs[r[0]]) * (ys[r[3] + 1] - ys[r[2]])
        for r in sorted(cands, key=area, reverse=True):
            if not covered[r[0]:r[1] + 1, r[2]:r[3] + 1].all():
                covered[r[0]:r[1] + 1, r[2]:r[3] + 1] = True
                rects.append((xs[r[0]], ys[r[2]], xs[r[1] + 1], ys[r[3] + 1]))
        if len(rects) > MAX_RECTS:
            return []
    return rects


# ---------------------------------------------------------------------------- geometry helpers

def _face(mb, pts, color, facing):
    """Add a planar convex polygon, flipping it so its normal points along `facing`."""
    pts = [np.asarray(p, dtype=float) for p in pts]
    # drop duplicate consecutive points (degenerate hip quads)
    uniq = [p for k, p in enumerate(pts) if not np.allclose(p, pts[k - 1])]
    if len(uniq) < 3:
        return
    n = np.cross(uniq[1] - uniq[0], uniq[2] - uniq[0])
    if np.dot(n, facing) < 0:
        uniq = uniq[::-1]
    for k in range(1, len(uniq) - 1):
        mb.tri(uniq[0], uniq[k], uniq[k + 1], color)


def _rotate_builder(mb, angle):
    c, s = math.cos(angle), math.sin(angle)
    for t in mb.tris:
        x, y = t[:, 0].copy(), t[:, 1].copy()
        t[:, 0], t[:, 1] = x * c - y * s, x * s + y * c
    return mb


def pitched_roof(rect, eave_z, max_rise, pitch_deg, overhang, shape, roof_c, fascia_c, gable_c):
    """Hip or gable roof over an axis-aligned rectangle. Rise is capped at max_rise above the eave."""
    mb = MeshBuilder()
    t = math.tan(math.radians(pitch_deg))
    x0, y0, x1, y1 = rect[0] - overhang, rect[1] - overhang, rect[2] + overhang, rect[3] + overhang
    zb = eave_z - overhang * t
    w, l = x1 - x0, y1 - y0
    rise = min(min(w, l) / 2 * t, max(max_rise, 0.3) + overhang * t)
    d = rise / t
    zt = zb + rise
    up = (0, 0, 1)

    if shape == "gable":
        along_y = w <= l  # ridge along the long axis
        if along_y:
            _face(mb, [(x0, y0, zb), (x0 + d, y0, zt), (x0 + d, y1, zt), (x0, y1, zb)], roof_c, (-1, 0, 1))
            _face(mb, [(x1, y0, zb), (x1 - d, y0, zt), (x1 - d, y1, zt), (x1, y1, zb)], roof_c, (1, 0, 1))
            if x1 - d - (x0 + d) > 0.01:
                _face(mb, [(x0 + d, y0, zt), (x1 - d, y0, zt), (x1 - d, y1, zt), (x0 + d, y1, zt)], roof_c, up)
            for y, f in ((y0 + overhang, (0, -1, 0)), (y1 - overhang, (0, 1, 0))):
                _face(mb, [(x0 + overhang, y, zb + overhang * t), (x1 - overhang, y, zb + overhang * t),
                           (x1 - d, y, zt), (x0 + d, y, zt)], gable_c, f)
        else:
            _face(mb, [(x0, y0, zb), (x0, y0 + d, zt), (x1, y0 + d, zt), (x1, y0, zb)], roof_c, (0, -1, 1))
            _face(mb, [(x0, y1, zb), (x0, y1 - d, zt), (x1, y1 - d, zt), (x1, y1, zb)], roof_c, (0, 1, 1))
            if y1 - d - (y0 + d) > 0.01:
                _face(mb, [(x0, y0 + d, zt), (x1, y0 + d, zt), (x1, y1 - d, zt), (x0, y1 - d, zt)], roof_c, up)
            for x, f in ((x0 + overhang, (-1, 0, 0)), (x1 - overhang, (1, 0, 0))):
                _face(mb, [(x, y0 + overhang, zb + overhang * t), (x, y1 - overhang, zb + overhang * t),
                           (x, y1 - d, zt), (x, y0 + d, zt)], gable_c, f)
    else:
        ix0, ix1 = (x0 + d, x1 - d) if x1 - x0 > 2 * d else ((x0 + x1) / 2,) * 2
        iy0, iy1 = (y0 + d, y1 - d) if y1 - y0 > 2 * d else ((y0 + y1) / 2,) * 2
        outer = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        inner = [(ix0, iy0), (ix1, iy0), (ix1, iy1), (ix0, iy1)]
        out_dirs = [(0, -1, 1), (1, 0, 1), (0, 1, 1), (-1, 0, 1)]
        for k in range(4):
            a, b = outer[k], outer[(k + 1) % 4]
            c, e = inner[(k + 1) % 4], inner[k]
            _face(mb, [(*a, zb), (*b, zb), (*c, zt), (*e, zt)], roof_c, out_dirs[k])
        if ix1 - ix0 > 0.01 and iy1 - iy0 > 0.01:
            _face(mb, [(ix0, iy0, zt), (ix1, iy0, zt), (ix1, iy1, zt), (ix0, iy1, zt)], roof_c, up)

    # Fascia and soffit so the roof reads as a slab and isn't see-through from below.
    fz = zb - 0.25
    outer = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    dirs = [(0, -1, 0), (1, 0, 0), (0, 1, 0), (-1, 0, 0)]
    for k in range(4):
        a, b = outer[k], outer[(k + 1) % 4]
        _face(mb, [(*a, fz), (*b, fz), (*b, zb), (*a, zb)], fascia_c, dirs[k])
    _face(mb, [(x0, y0, fz), (x1, y0, fz), (x1, y1, fz), (x0, y1, fz)], fascia_c, (0, 0, -1))
    return mb


def _ring_band(mb, poly, z0, z1, outset, color):
    """A horizontal band (base course, cornice) slightly proud of the wall."""
    band = poly.buffer(outset, join_style="mitre", mitre_limit=3)
    mb.walls(band, z0, z1, color)
    mb.polygon(band.difference(poly.buffer(-0.01)), z1, color, up=True)
    mb.polygon(band.difference(poly.buffer(-0.01)), z0, color, up=False)


# ---------------------------------------------------------------------------- facades

def facade(mb, poly, z_ground, z_top, style, pal, rng, occluders=()):
    """Window geometry on every edge of `poly` between z_ground and z_top."""
    win = style["windows"]
    kind = win.get("type", "punched")
    if kind == "none":
        return
    fh = style.get("floor_height_m", 3.8)
    w, h = win.get("width_m", 1.3), win.get("height_m", 1.8)
    spacing = max(win.get("spacing_m", 3.0), w + 0.4)
    sill = win.get("sill_m", 0.9)
    base_h = style["base"].get("height_m", 0.6)
    glass = win.get("color", "#3d4654")
    frame_c = pal(win.get("frame", "#5d564c"))
    glass_c = pal(glass)
    lit_c = pal(_shade(glass, 1.6), emissive=(255, 196, 120))
    lit_frac = 0.3
    n_floors = max(int((z_top - z_ground - 0.8) // fh), 1)
    simplified = orient(poly.simplify(0.6))
    sill_c = pal(style["cornice"].get("color", "#e3d2ad"))

    for part in getattr(simplified, "geoms", [simplified]):
        pts = np.asarray(part.exterior.coords)[:, :2]
        for p, q in zip(pts[:-1], pts[1:]):
            L = float(np.hypot(*(q - p)))
            if L < w + 1.2:
                continue
            u = (q - p) / L
            n = np.array([u[1], -u[0]])  # outward for CCW rings
            mid = (p + q) / 2 + n * 0.6
            if any(contains_xy(o, mid[0], mid[1]) for o, _ in occluders):
                hidden_below = max(top for o, top in occluders if contains_xy(o, mid[0], mid[1]))
            else:
                hidden_below = -np.inf

            def at(s, off):
                return p + u * s + n * off

            if kind in ("ribbon", "curtain"):
                for f in range(n_floors):
                    if kind == "curtain":
                        z0 = z_ground + max(base_h, 0.3) + f * fh
                        z1 = z0 + fh - (0.15 if f < n_floors - 1 else 0.5)
                    else:
                        z0 = z_ground + f * fh + sill
                        z1 = min(z0 + h, z_ground + (f + 1) * fh - 0.3)
                    if z1 <= hidden_below:
                        continue
                    s0, s1 = 0.5, L - 0.5
                    c = lit_c if rng.random() < lit_frac else glass_c
                    a, b = at(s0, 0.04), at(s1, 0.04)
                    mb.quad((*a, z0), (*b, z0), (*b, z1), (*a, z1), c)
                    n_mull = max(int((s1 - s0) // spacing), 1)
                    for k in range(n_mull + 1):
                        s = s0 + k * (s1 - s0) / n_mull
                        a, b = at(s - 0.05, 0.07), at(s + 0.05, 0.07)
                        mb.quad((*a, z0), (*b, z0), (*b, z1), (*a, z1), frame_c)
                    a, b = at(s0, 0.07), at(s1, 0.07)
                    mb.quad((*a, z1 - 0.08), (*b, z1 - 0.08), (*b, z1), (*a, z1), frame_c)
                continue

            count = max(int((L - 1.0) // spacing), 1)
            start = (L - (count - 1) * spacing) / 2
            for f in range(n_floors):
                z0 = z_ground + f * fh + sill
                z1 = min(z0 + h, z_ground + (f + 1) * fh - 0.3)
                if z1 - z0 < 0.6 or z1 <= hidden_below or z1 > z_top - 0.2:
                    continue
                for k in range(count):
                    s = start + k * spacing
                    c = lit_c if rng.random() < lit_frac else glass_c
                    a, b = at(s - w / 2 - 0.1, 0.02), at(s + w / 2 + 0.1, 0.02)
                    mb.quad((*a, z0 - 0.1), (*b, z0 - 0.1), (*b, z1 + 0.1), (*a, z1 + 0.1), frame_c)
                    a, b = at(s - w / 2, 0.04), at(s + w / 2, 0.04)
                    if kind == "arched":
                        r = w / 2
                        spring = z1 - r
                        arc = [at(s - r * math.cos(t), 0.04) for t in np.linspace(0, math.pi, 9)]
                        zs = [spring + r * math.sin(t) for t in np.linspace(0, math.pi, 9)]
                        mb.quad((*a, z0), (*b, z0), (*b, spring), (*a, spring), c)
                        centre = at(s, 0.04)
                        for m in range(8):
                            mb.tri((*centre, spring), (*arc[m], zs[m]), (*arc[m + 1], zs[m + 1]), c)
                    else:
                        mb.quad((*a, z0), (*b, z0), (*b, z1), (*a, z1), c)
                    centre = at(s, 0.1)
                    mb.box((centre[0], centre[1], z0 - 0.14), (w + 0.3, 0.2, 0.08), sill_c,
                           yaw=math.atan2(u[1], u[0]))


def _shade(color, factor):
    return tuple(int(min(255, c * factor)) for c in hex_rgb(color))


# ---------------------------------------------------------------------------- whole building

def build(footprint, style, ground_z, stats, parts, pal, rng):
    """Return a MeshBuilder (z-up, local coords) for one building."""
    mb = MeshBuilder()
    roof = style["roof"]
    shape = roof.get("shape", "flat")
    wall_c = pal(style["walls"].get("color", "#d9c39a"))
    base_c = pal(style["base"].get("color", "#c2a77a"))
    cornice_c = pal(style["cornice"].get("color", "#e3d2ad"))
    roof_c = pal(roof.get("color", "#9a9a96"))
    fascia_c = pal(_shade(roof.get("color", "#9a9a96"), 0.75))
    base_h = style["base"].get("height_m", 0.6)
    cornice_h = style["cornice"].get("height_m", 0.4)
    footprint = footprint.buffer(0)
    z0 = ground_z - 1.5  # bury the plinth so sloping terrain never shows a gap

    eave = ground_z + (stats or {}).get("eave", style.get("height_m", 10))
    ridge = ground_z + (stats or {}).get("ridge", eave - ground_z + 3)

    rects, angle = [], 0.0
    if shape in ("hip", "gable"):
        angle = dominant_angle(footprint)
        if rectilinearity(footprint, angle) > 0.85:
            rects = rectangle_cover(footprint, angle)
        else:
            mrr = footprint.minimum_rotated_rectangle
            if footprint.area / max(mrr.area, 1e-9) > 0.85:
                angle = dominant_angle(mrr)
                rects = rectangle_cover(mrr, angle)
        if not rects:
            shape = "flat"

    if shape in ("hip", "gable"):
        mb.walls(footprint, z0, eave, wall_c)
        _ring_band(mb, footprint, z0, ground_z + base_h, 0.08, base_c)
        _ring_band(mb, footprint, eave - cornice_h, eave, 0.18, cornice_c)
        facade(mb, footprint, ground_z, eave - cornice_h, style, pal, rng)
        pitch = roof.get("pitch_deg") or (stats or {}).get("pitch", 25)
        roof_mb = MeshBuilder()
        for r in rects:
            roof_mb.extend(pitched_roof(r, eave, ridge - eave, pitch, roof.get("overhang_m", 0.6),
                                        shape, roof_c, fascia_c, wall_c))
        mb.extend(_rotate_builder(roof_mb, angle))
        return mb

    # Flat roofs: one block per LoD1.3 part (or the whole footprint), each with a parapet.
    blocks = [(p.intersection(footprint), top) for p, top in parts] if parts else []
    blocks = [(p, top) for p, top in blocks if p.area > 2.0]
    if not blocks:
        blocks = [(footprint, eave)]
    parapet = 0.9 if roof.get("shape") in ("flat_parapet", "flat", None) else 0.0
    for k, (poly, top) in enumerate(blocks):
        others = [(o, t) for j, (o, t) in enumerate(blocks) if j != k and t > top - 0.5]
        mb.walls(poly, z0, top + parapet, wall_c)
        _ring_band(mb, poly, z0, ground_z + base_h, 0.08, base_c)
        facade(mb, poly, ground_z, top - 0.3, style, pal, rng, occluders=others)
        if parapet:
            inner = poly.buffer(-0.35, join_style="mitre")
            mb.polygon(poly.difference(inner), top + parapet, cornice_c)
            if not inner.is_empty:
                for part in getattr(inner, "geoms", [inner]):
                    _inward_walls(mb, part, top, top + parapet, wall_c)
                mb.polygon(inner, top, roof_c)
        else:
            mb.polygon(poly, top, roof_c)
    return mb


def _inward_walls(mb, poly, z0, z1, color):
    poly = orient(poly)
    pts = np.asarray(poly.exterior.coords)[:, :2]
    for p, q in zip(pts[:-1], pts[1:]):
        mb.quad((*q, z0), (*p, z0), (*p, z1), (*q, z1), color)
