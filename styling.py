"""Procedural wall texture and UV mapping for building meshes."""

import numpy as np
from PIL import Image, ImageDraw

FLOOR_HEIGHT = 3.8  # meters per texture repeat vertically
BAY_WIDTH = 3.4  # meters per texture repeat horizontally


def window_tile(size=128, wall=(226, 212, 186), glass=(62, 74, 88), frame=(196, 182, 156)):
    """One facade bay x one floor: plaster wall with a recessed window."""
    img = Image.new("RGB", (size, size), wall)
    d = ImageDraw.Draw(img)
    x0, x1 = int(size * 0.22), int(size * 0.78)
    y0, y1 = int(size * 0.22), int(size * 0.80)
    d.rectangle([x0 - 4, y0 - 4, x1 + 4, y1 + 4], fill=frame)
    d.rectangle([x0, y0, x1, y1], fill=glass)
    d.line([(size // 2, y0), (size // 2, y1)], fill=frame, width=3)
    d.rectangle([0, size - 6, size, size], fill=tuple(int(c * 0.92) for c in wall))  # floor band
    return img


def unmerge(verts, faces):
    """Give every triangle its own three vertices so per-face UVs don't conflict."""
    return verts[faces].reshape(-1, 3), np.arange(len(faces) * 3).reshape(-1, 3)


def wall_uv(verts, faces, base_z):
    """UVs for unmerged wall triangles (faces == arange): u runs along the wall, v up from `base_z`."""
    tri = verts[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    horiz = np.column_stack([-normals[:, 1], normals[:, 0], np.zeros(len(normals))])
    norm = np.linalg.norm(horiz, axis=1, keepdims=True)
    horiz = np.where(norm > 1e-9, horiz / np.maximum(norm, 1e-9), [1.0, 0.0, 0.0])
    u = np.einsum("ij,ij->i", verts, np.repeat(horiz, 3, axis=0)) / BAY_WIDTH
    v = (verts[:, 2] - base_z) / FLOOR_HEIGHT
    return np.column_stack([u, v])
