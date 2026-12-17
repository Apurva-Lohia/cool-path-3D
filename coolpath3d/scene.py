"""Turn a voxel table into a 3D scene for shadow casting: ground height, blockers, canopy."""
from __future__ import annotations
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

# Class groups (indices from data/classes.json)
SOLID = {12, 13, 14}          # habitat, complex, annex: buildings block the sun fully
CANOPY = {5}                  # tree: lets some light through
GROUND = {0, 1}               # ground, low vegetation: walkable surface
THIN = {3, 4, 10, 11, 9}      # powerline, fence, poles: we ignore (too thin to shade much)


@dataclass
class Scene:
    cell: float                      # grid size in metres (x, y and z)
    origin: np.ndarray               # (x0, y0, z0) of cell (0,0,0)
    ground: np.ndarray               # (nx, ny) ground height in metres
    solid: np.ndarray                # (nx, ny, nz) bool, building voxels
    canopy: np.ndarray               # (nx, ny, nz) uint8, count of tree voxels in the cell
    meta: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.solid.shape

    def xy_of(self, ix, iy):
        return self.origin[0] + (ix + 0.5) * self.cell, self.origin[1] + (iy + 0.5) * self.cell


def ground_surface(xyz: np.ndarray, is_ground: np.ndarray, cell: float, shape, origin) -> np.ndarray:
    """Lowest ground voxel per column, holes filled from the nearest known cell, lightly smoothed."""
    nx, ny = shape
    ix = np.clip(((xyz[:, 0] - origin[0]) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((xyz[:, 1] - origin[1]) / cell).astype(int), 0, ny - 1)
    g = np.full((nx, ny), np.inf, dtype=np.float32)
    sel = is_ground if is_ground.any() else np.ones(len(xyz), bool)
    np.minimum.at(g, (ix[sel], iy[sel]), xyz[sel, 2])
    known = np.isfinite(g)
    if not known.all():
        _, (jx, jy) = ndimage.distance_transform_edt(~known, return_indices=True)
        g = g[jx, jy]
    return ndimage.median_filter(g, size=3)


def build_scene(xyz: np.ndarray, cls: np.ndarray, cell: float = 0.5, tile_size: float | None = None) -> Scene:
    """xyz: (N,3) voxel centres. cls: (N,) class index per voxel (true or predicted)."""
    origin = np.array([0.0, 0.0, float(xyz[:, 2].min())])
    if tile_size is None:
        tile_size = float(max(xyz[:, 0].max(), xyz[:, 1].max()))
    nx = ny = int(np.ceil(tile_size / cell)) + 1
    nz = int(np.ceil((xyz[:, 2].max() - origin[2]) / cell)) + 2
    ix = np.clip(((xyz[:, 0] - origin[0]) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((xyz[:, 1] - origin[1]) / cell).astype(int), 0, ny - 1)
    iz = np.clip(((xyz[:, 2] - origin[2]) / cell).astype(int), 0, nz - 1)

    solid = np.zeros((nx, ny, nz), bool)
    m = np.isin(cls, list(SOLID))
    solid[ix[m], iy[m], iz[m]] = True
    # Buildings are hollow in LiDAR (roof + some walls). Fill each column from ground up to the roof,
    # so a low sun cannot shine "through" a house.
    ground = ground_surface(xyz, np.isin(cls, list(GROUND)), cell, (nx, ny), origin)
    # Few-shot classes are noisy: a stray 'building' voxel in a tree would become a solid pillar.
    # Keep only footprints that look like buildings (opened, at least ~10 m2); the rest count as canopy.
    foot = ndimage.binary_opening(solid.any(2), np.ones((3, 3)))
    lab, n = ndimage.label(foot)
    if n:
        sizes = ndimage.sum(foot, lab, range(1, n + 1)) * cell * cell
        foot = np.isin(lab, 1 + np.flatnonzero(sizes >= 10.0))
    stray = solid & ~foot[:, :, None]
    solid &= foot[:, :, None]
    top = np.where(solid.any(2), nz - 1 - np.argmax(solid[:, :, ::-1], axis=2), -1)
    gz = ((ground - origin[2]) / cell).astype(int)
    zz = np.arange(nz)[None, None, :]
    solid |= (zz >= gz[:, :, None]) & (zz <= top[:, :, None]) & (top[:, :, None] >= 0)

    canopy = np.zeros((nx, ny, nz), np.uint8)
    m = np.isin(cls, list(CANOPY))
    np.add.at(canopy, (ix[m], iy[m], iz[m]), 1)
    canopy[stray] += 1
    return Scene(cell, origin, ground, solid, canopy)
