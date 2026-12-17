"""Cast sun rays through the voxel scene."""
from __future__ import annotations
import numpy as np

from .scene import Scene

# Light kept after passing one 0.5 m cell of tree canopy. A crown ~6 cells thick keeps ~15%.
CANOPY_TRANSMIT = 0.72


def sunlight_at_points(scene: Scene, pts: np.ndarray, sun_vec: np.ndarray, max_dist: float = 150.0,
                       canopy_transmit: float = CANOPY_TRANSMIT) -> np.ndarray:
    """Fraction of direct sun (0..1) reaching each point (M,3) in tile metres.

    Marches all rays toward the sun at once, half a cell per step, until each ray is above the
    tallest voxel or leaves the tile. 0 = full shade, 1 = full sun.
    """
    d = np.asarray(sun_vec, float)
    d = d / np.linalg.norm(d)
    light = np.ones(len(pts), np.float32)
    if d[2] <= 0.01:
        return light * 0
    nx, ny, nz = scene.shape
    c = scene.cell
    p = (pts - scene.origin) / c                      # in cell units
    alive = np.ones(len(pts), bool)
    step = 0.5                                        # cells
    top = nz
    n_steps = int(min(max_dist / c, (top - p[:, 2].min()) / d[2]) / step) + 1
    has_canopy = scene.canopy > 0
    keep = np.float32(np.sqrt(canopy_transmit))       # half-cell steps
    idx = np.arange(len(pts))
    for s in range(1, n_steps):
        if not len(idx):
            break
        t = s * step
        q = p[idx] + d * t
        ix, iy, iz = q[:, 0].astype(np.int32), q[:, 1].astype(np.int32), q[:, 2].astype(np.int32)
        inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
        gone = ~inside & ((ix < 0) | (ix >= nx) | (iy < 0) | (iy >= ny) | (iz >= nz))
        ii, ixs, iys, izs = idx[inside], ix[inside], iy[inside], iz[inside]
        hit = scene.solid[ixs, iys, izs]
        light[ii[hit]] = 0
        alive[ii[hit]] = False
        can = ~hit & has_canopy[ixs, iys, izs]
        light[ii[can]] *= keep
        alive[ii[can][light[ii[can]] < 0.02]] = False
        alive[idx[gone]] = False
        idx = idx[alive[idx]]
    return light


def ground_points(scene: Scene, height: float = 1.5, mask: np.ndarray | None = None):
    """(M,3) points `height` m above ground at the centre of each grid column (or only where mask)."""
    nx, ny = scene.ground.shape
    gx, gy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    if mask is None:
        mask = np.ones((nx, ny), bool)
    x = scene.origin[0] + (gx[mask] + 0.5) * scene.cell
    y = scene.origin[1] + (gy[mask] + 0.5) * scene.cell
    z = scene.ground[mask] + height
    return np.c_[x, y, z], mask


def sunlight_on_ground(scene: Scene, sun_vec, height: float = 1.5, mask=None, **kw) -> np.ndarray:
    """Sun fraction on a (nx, ny) grid, `height` m above the ground (1.5 m ~ a walker's head/shoulders).
    Cells outside `mask` are NaN."""
    pts, mask = ground_points(scene, height, mask)
    out = np.full(scene.ground.shape, np.nan, np.float32)
    out[mask] = sunlight_at_points(scene, pts, sun_vec, **kw)
    return out


def canopy_only_sun(scene: Scene) -> np.ndarray:
    """What a 2D canopy map says (the original CoolPath): shade only directly under a crown or roof,
    the same at every hour."""
    covered = scene.canopy.any(2) | scene.solid.any(2)
    return np.where(covered, 0.15, 1.0).astype(np.float32)
