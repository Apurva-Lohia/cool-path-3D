"""Shadiest walking route on the ground grid."""
from __future__ import annotations
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def grid_route(walkable: np.ndarray, sun: np.ndarray, start: tuple[int, int], goal: tuple[int, int],
               sun_penalty: float = 3.0, cell: float = 0.5):
    """Least-cost 8-connected path. Cost of a step = length * (1 + sun_penalty * sunlight).

    sun_penalty=0 gives the shortest path. 3 means a metre in full sun 'feels' like 4 m in shade.
    Returns (list of (ix, iy), length_m, mean sunlight along the path).
    """
    nx, ny = walkable.shape
    idx = np.arange(nx * ny).reshape(nx, ny)
    rows, cols, w = [], [], []
    for dx, dy in [(1, 0), (0, 1), (1, 1), (1, -1)]:
        a = (slice(max(0, -dx), nx - max(0, dx)), slice(max(0, -dy), ny - max(0, dy)))
        b = (slice(a[0].start + dx, a[0].stop + dx), slice(a[1].start + dy, a[1].stop + dy))
        ok = walkable[a] & walkable[b]
        length = cell * np.hypot(dx, dy)
        cost = length * (1 + sun_penalty * 0.5 * (sun[a] + sun[b]))
        rows.append(idx[a][ok]); cols.append(idx[b][ok]); w.append(cost[ok])
    r, c, w = map(np.concatenate, (rows, cols, w))
    g = coo_matrix((np.r_[w, w], (np.r_[r, c], np.r_[c, r])), shape=(nx * ny, nx * ny)).tocsr()
    s, t = idx[start], idx[goal]
    dist, pred = dijkstra(g, indices=s, return_predecessors=True)
    if not np.isfinite(dist[t]):
        return [], float("inf"), float("nan")
    path = [t]
    while path[-1] != s:
        path.append(pred[path[-1]])
    path = [divmod(int(p), ny) for p in path[::-1]]
    p = np.array(path)
    length = float(np.sum(np.hypot(*np.diff(p, axis=0).T)) * cell)
    return path, length, float(sun[p[:, 0], p[:, 1]].mean())


def nearest_walkable(walkable: np.ndarray, ix: int, iy: int) -> tuple[int, int]:
    w = np.argwhere(walkable)
    k = np.argmin((w[:, 0] - ix) ** 2 + (w[:, 1] - iy) ** 2)
    return int(w[k, 0]), int(w[k, 1])
