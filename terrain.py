"""Digital terrain model (DTM) from classified LiDAR ground points, and a textured terrain mesh."""

from dataclasses import dataclass

import numpy as np
import trimesh
from scipy.interpolate import NearestNDInterpolator, RegularGridInterpolator, griddata
from scipy.ndimage import gaussian_filter
from scipy.stats import binned_statistic_2d

GROUND_CLASS = 2


@dataclass
class Grid:
    """A raster over extent (xmin, ymin, xmax, ymax); values[i, j] is at x = xs[j], y = ys[i]."""

    values: np.ndarray
    extent: tuple

    @property
    def xs(self):
        return np.linspace(self.extent[0], self.extent[2], self.values.shape[1])

    @property
    def ys(self):
        return np.linspace(self.extent[1], self.extent[3], self.values.shape[0])

    def sample(self, x, y):
        interp = RegularGridInterpolator((self.ys, self.xs), self.values, bounds_error=False, fill_value=None)
        return interp(np.column_stack([np.ravel(y), np.ravel(x)])).reshape(np.shape(x))


def rasterize(x, y, z, extent, cell, statistic):
    nx = int(round((extent[2] - extent[0]) / cell)) + 1
    ny = int(round((extent[3] - extent[1]) / cell)) + 1
    half = cell / 2
    stat, _, _, _ = binned_statistic_2d(
        y, x, z, statistic=statistic, bins=[ny, nx],
        range=[[extent[1] - half, extent[3] + half], [extent[0] - half, extent[2] + half]],
    )
    return stat


def build_dtm(points, extent, cell=1.0):
    """Median ground elevation per cell; gaps (under buildings, dense canopy) are interpolated."""
    g = points["classification"] == GROUND_CLASS
    values = rasterize(points["x"][g], points["y"][g], points["z"][g], extent, cell, "median")

    known = ~np.isnan(values)
    iy, ix = np.nonzero(known)
    gy, gx = np.mgrid[0:values.shape[0], 0:values.shape[1]]
    filled = griddata((iy, ix), values[known], (gy, gx), method="linear")
    holes = np.isnan(filled)
    if holes.any():
        filled[holes] = NearestNDInterpolator((iy, ix), values[known])(gy[holes], gx[holes])
    return Grid(gaussian_filter(filled, sigma=1.0), extent)


def terrain_mesh(dtm, step=2):
    """Regular-grid triangle mesh of the DTM (z-up), with UVs spanning the extent."""
    z = dtm.values[::step, ::step]
    xs, ys = dtm.xs[::step], dtm.ys[::step]
    gx, gy = np.meshgrid(xs, ys)
    verts = np.column_stack([gx.ravel(), gy.ravel(), z.ravel()])

    ny, nx = z.shape
    idx = np.arange(ny * nx).reshape(ny, nx)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    faces = np.vstack([
        np.column_stack([a.ravel(), b.ravel(), d.ravel()]),
        np.column_stack([a.ravel(), d.ravel(), c.ravel()]),
    ])
    mesh = trimesh.Trimesh(verts, faces, process=False)
    mesh.metadata["uv"] = planar_uv(verts, dtm.extent)
    return mesh


def planar_uv(verts, extent):
    """Top-down UVs mapping `extent` to [0, 1]^2 (OpenGL convention, v up = north)."""
    u = (verts[:, 0] - extent[0]) / (extent[2] - extent[0])
    v = (verts[:, 1] - extent[1]) / (extent[3] - extent[1])
    return np.clip(np.column_stack([u, v]), 0, 1)
