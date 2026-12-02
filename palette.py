"""Flat-colored, flat-shaded meshes that share one palette texture.

Every face gets a palette entry (base color, optional emissive color). Meshes are exported with
UVs pointing at that entry's swatch, so a whole scene uses a single matte material instead of
one material per color (and avoids glTF's metallic default for untextured vertex colors).
"""

import numpy as np
import trimesh
from PIL import Image

SWATCH = 4  # pixels per palette entry, so mipmapping doesn't bleed neighbouring colors
PER_ROW = 64


def hex_rgb(value, default=(200, 200, 200)):
    if value is None:
        return tuple(default)
    if isinstance(value, str):
        v = value.lstrip("#")
        if len(v) == 3:
            v = "".join(c * 2 for c in v)
        try:
            return tuple(int(v[i:i + 2], 16) for i in (0, 2, 4))
        except ValueError:
            return tuple(default)
    return tuple(int(c) for c in value[:3])


class Palette:
    def __init__(self):
        self.entries = []
        self.index = {}

    def __call__(self, color, emissive=None):
        key = (hex_rgb(color), hex_rgb(emissive, (0, 0, 0)) if emissive is not None else (0, 0, 0))
        if key not in self.index:
            self.index[key] = len(self.entries)
            self.entries.append(key)
        return self.index[key]

    def images(self):
        n = max(len(self.entries), 1)
        rows = (n + PER_ROW - 1) // PER_ROW
        base = np.zeros((rows * SWATCH, PER_ROW * SWATCH, 3), dtype=np.uint8)
        emissive = np.zeros_like(base)
        for i, (color, glow) in enumerate(self.entries):
            r, c = divmod(i, PER_ROW)
            base[r * SWATCH:(r + 1) * SWATCH, c * SWATCH:(c + 1) * SWATCH] = color
            emissive[r * SWATCH:(r + 1) * SWATCH, c * SWATCH:(c + 1) * SWATCH] = glow
        base_img, emissive_img = Image.fromarray(base), Image.fromarray(emissive)
        base_img.format = emissive_img.format = "PNG"
        return base_img, emissive_img

    def uv(self, idx):
        idx = np.asarray(idx)
        rows = (max(len(self.entries), 1) + PER_ROW - 1) // PER_ROW
        r, c = np.divmod(idx, PER_ROW)
        # trimesh UVs have v up; row 0 is the top of the image.
        return np.column_stack([(c + 0.5) / PER_ROW, 1 - (r + 0.5) / rows])

    def material(self, name="palette"):
        base, emissive = self.images()
        has_glow = any(glow != (0, 0, 0) for _, glow in self.entries)
        return trimesh.visual.material.PBRMaterial(
            name=name,
            baseColorTexture=base,
            emissiveTexture=emissive if has_glow else None,
            emissiveFactor=[1.0, 1.0, 1.0] if has_glow else None,
            roughnessFactor=0.9,
            metallicFactor=0.0,
        )


class MeshBuilder:
    """Accumulates flat-shaded triangles, each tagged with a palette index."""

    def __init__(self):
        self.tris = []  # (3, 3) arrays
        self.colors = []

    def tri(self, a, b, c, color):
        self.tris.append(np.array([a, b, c], dtype=float))
        self.colors.append(color)

    def quad(self, a, b, c, d, color):
        """Counter-clockwise (seen from the front) quad a-b-c-d."""
        self.tri(a, b, c, color)
        self.tri(a, c, d, color)

    def polygon(self, poly, z, color, up=True):
        """Horizontal (multi)polygon at height z, facing up or down."""
        for part in getattr(poly, "geoms", [poly]):
            if part.is_empty or part.area < 1e-3:
                continue
            verts2, faces = trimesh.creation.triangulate_polygon(part)
            for f in faces:
                pts = [(*verts2[i], z) for i in f]
                if not up:
                    pts = pts[::-1]
                self.tri(*pts, color)

    def walls(self, poly, z0, z1, color, offset=0.0):
        """Vertical walls around a (multi)polygon's rings from z0 to z1, facing outwards."""
        for part in getattr(poly, "geoms", [poly]):
            part = orient(part)
            for ring in [part.exterior, *part.interiors]:
                pts = np.asarray(ring.coords)[:, :2]
                for p, q in zip(pts[:-1], pts[1:]):
                    if np.allclose(p, q):
                        continue
                    self.quad((*p, z0), (*q, z0), (*q, z1), (*p, z1), color)

    def box(self, center, size, color, yaw=0.0):
        cx, cy, cz = center
        sx, sy, sz = (s / 2 for s in size)
        c, s = np.cos(yaw), np.sin(yaw)
        corners = [(-sx, -sy), (sx, -sy), (sx, sy), (-sx, sy)]
        ring = [(cx + x * c - y * s, cy + x * s + y * c) for x, y in corners]
        lo, hi = cz - sz, cz + sz
        for i in range(4):
            p, q = ring[i], ring[(i + 1) % 4]
            self.quad((*p, lo), (*q, lo), (*q, hi), (*p, hi), color)
        self.tri((*ring[0], hi), (*ring[1], hi), (*ring[2], hi), color)
        self.tri((*ring[0], hi), (*ring[2], hi), (*ring[3], hi), color)

    def extend(self, other):
        self.tris.extend(other.tris)
        self.colors.extend(other.colors)

    def __len__(self):
        return len(self.tris)

    def to_trimesh(self, palette, transform=None):
        verts = np.vstack(self.tris) if self.tris else np.zeros((0, 3))
        if transform is not None:
            verts = transform(verts)
        faces = np.arange(len(verts)).reshape(-1, 3)
        mesh = trimesh.Trimesh(verts, faces, process=False)
        uv = palette.uv(np.repeat(self.colors, 3)) if self.colors else np.zeros((0, 2))
        mesh.visual = trimesh.visual.TextureVisuals(uv=uv)
        # Share vertices with identical position and colour; export without normals so viewers
        # fall back to flat shading (three.js GLTFLoader does this automatically).
        mesh.merge_vertices(merge_tex=False, merge_norm=True)
        return mesh


def orient(poly):
    from shapely.geometry.polygon import orient as _orient

    return _orient(poly, 1.0)
