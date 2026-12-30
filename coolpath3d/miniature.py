"""Turn the scan into a list of miniature models: trees, buildings, cars, hedges.

Everything comes from the same few-shot classes as the shade engine, never from the labels:
  building  each LiDAR footprint is covered with a few rectangles; wall and ridge heights are read off the roof
  tree      the canopy height map is split at its peaks, one model per peak (height, crown width, crown base)
  car       a few car-sized blobs are the exemplars, then every similar voxel (96-D features) is a vehicle
  hedge     leftover low greenery
`check()` compares the counts with the labels. It is only a report.
"""
from __future__ import annotations

import numpy as np
import shapely
from scipy import ndimage

VEHICLES = (2, 6, 7, 8)


def _unit_mean(features, idx, most=20000):
    if len(idx) > most:
        idx = idx[:: len(idx) // most + 1]
    f = features[idx].astype(np.float32)
    f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-8
    m = f.mean(0)
    return m / (np.linalg.norm(m) + 1e-8)


def _box(xy, pad=0.0):
    """Tightest rotated rectangle: centre x, y, angle of the long side, length, width."""
    r = shapely.minimum_rotated_rectangle(shapely.MultiPoint(xy))
    if r.geom_type != "Polygon":
        return None
    c = np.asarray(r.exterior.coords)
    a, b = c[1] - c[0], c[2] - c[1]
    if np.hypot(*a) < np.hypot(*b):
        a, b = b, a
    mid = c[:4].mean(0)
    return mid[0], mid[1], float(np.arctan2(a[1], a[0])), float(np.hypot(*a)) + pad, float(np.hypot(*b)) + pad


# ---------- cars ----------
def find_vehicles(tile, k: int = 5):
    """(vehicle mask per voxel, list of car boxes). Exemplars are chosen by size alone, then matched by feature."""
    c = 0.25
    hag, xyz, pred = tile.height_above_ground(), tile.xyz, tile.pred_cls
    n = int(tile.size / c) + 2
    ix, iy = (xyz[:, 0] / c).astype(int), (xyz[:, 1] / c).astype(int)
    band = (hag > 0.4) & (hag < 3.5)
    low, tall = np.zeros((n, n), bool), np.zeros((n, n), bool)
    low[ix[band], iy[band]] = True
    tall[ix[hag > 3], iy[hag > 3]] = True
    lab, _ = ndimage.label(low & ~tall, np.ones((3, 3)))
    vox_lab = np.where(band, lab[ix, iy], 0)
    top = ndimage.maximum(hag * band, vox_lab, np.arange(lab.max() + 1))
    cand = []
    for i, s in enumerate(ndimage.find_objects(lab), 1):
        cells = np.argwhere(lab[s] == i) * c
        if not 60 <= len(cells) <= 260 or not 1.1 < top[i] < 2.3:
            continue
        b = _box(cells, c)
        if b and 3.6 < b[3] < 5.8 and 1.5 < b[4] < 2.7:
            cand.append((abs(b[3] - 4.6) + abs(b[4] - 2.0) + 3 * (1 - len(cells) * c * c / (b[3] * b[4])), i))
    none = np.zeros(len(xyz), bool)
    if not cand:
        return none, [], 0
    picks = [i for _, i in sorted(cand)[:k * 3]]
    protos = {i: _unit_mean(tile.features, np.flatnonzero(vox_lab == i)) for i in picks}
    # keep the k blobs that look most like each other, so one odd shrub cannot spoil the exemplars
    P = np.stack(list(protos.values()))
    order = np.argsort(-np.median(P @ P.T, axis=1))[:k]
    seed_ids = [picks[i] for i in order]
    car = P[order].mean(0)
    car /= np.linalg.norm(car)
    is_seed = np.isin(vox_lab, seed_ids)
    others = [(pred == 5) & (hag > 4), (pred == 12) & (hag > 3), hag < 0.2,
              band & ~is_seed & (pred == 5), band & ~is_seed & (pred == 12)]
    others = np.stack([_unit_mean(tile.features, np.flatnonzero(m)) for m in others if m.any()])
    idx = np.flatnonzero(band)
    f = tile.features[idx].astype(np.float32)
    f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-8
    veh = none.copy()
    veh[idx[f @ car - (f @ others.T).max(1) > 0.05]] = True

    grid = np.zeros((n, n), np.int32)
    np.add.at(grid, (ix[veh], iy[veh]), 1)
    foot = ndimage.binary_opening(ndimage.binary_closing(grid > 0, np.ones((3, 3))), np.ones((3, 3)))
    lab, _ = ndimage.label(foot)
    vl = np.where(veh, lab[ix, iy], 0)
    cars = []
    order = np.argsort(vl)
    cuts = np.searchsorted(vl[order], np.arange(1, lab.max() + 2))
    for i in range(lab.max()):
        vi = order[cuts[i]:cuts[i + 1]]
        if len(vi) < 40:
            continue
        cells = np.argwhere(lab == i + 1) * c + c / 2
        for part in _split_cars(cells):
            b = _box(part, c)
            if b is None or b[3] < 2.4 or b[4] < 1.1:
                continue
            h = float(np.percentile(hag[vi], 98))
            cars.append(dict(x=b[0], y=b[1], angle=b[2], length=float(np.clip(b[3], 3.4, 9)),
                             width=float(np.clip(b[4], 1.6, 2.6)), height=float(np.clip(h, 1.35, 3.4))))
    return veh, cars, len(seed_ids)


def _split_cars(cells):
    """Cars parked side by side or nose to tail merge into one blob: cut the blob into car-sized parts."""
    b = _box(cells, 0.25)
    if b is None:
        return []
    nl, nw = max(1, round(b[3] / 5.2)) if b[3] > 7.5 else 1, max(1, round(b[4] / 2.4)) if b[4] > 3.4 else 1
    if nl * nw == 1 or nl * nw > 12:
        return [cells] if nl * nw == 1 else []
    ca, sa = np.cos(b[2]), np.sin(b[2])
    d = cells - np.array(b[:2])
    u = np.clip(((d @ [ca, sa]) / b[3] + 0.5) * nl, 0, nl - 1e-6).astype(int)
    v = np.clip(((d @ [-sa, ca]) / b[4] + 0.5) * nw, 0, nw - 1e-6).astype(int)
    return [cells[(u == i) & (v == j)] for i in range(nl) for j in range(nw) if ((u == i) & (v == j)).sum() > 30]


# ---------- buildings ----------
def _rectangles(mask, min_cells, max_rects=6):
    """Cover a mask with a few large all-filled rectangles (they may overlap, like the wings of a house)."""
    nx, ny = mask.shape
    cum = np.cumsum(np.vstack([np.zeros((1, ny), int), mask]), 0)
    found = []
    for i in range(nx):
        for j in range(i + 3, nx + 1):
            full = np.r_[0, (cum[j] - cum[i]) == j - i, 0].astype(int)
            d = np.flatnonzero(np.diff(full))
            found += [(i, j, a, b) for a, b in zip(d[::2], d[1::2]) if b - a >= 3]
    if not found:
        return []
    R = np.array(found)
    left, out, first = mask.astype(int), [], mask.sum()
    while len(out) < max_rects:
        S = np.zeros((nx + 1, ny + 1), int)
        S[1:, 1:] = left.cumsum(0).cumsum(1)
        gain = S[R[:, 1], R[:, 3]] - S[R[:, 0], R[:, 3]] - S[R[:, 1], R[:, 2]] + S[R[:, 0], R[:, 2]]
        area = (R[:, 1] - R[:, 0]) * (R[:, 3] - R[:, 2])
        best = np.argmax(gain + 0.02 * np.minimum(area, first))
        if gain[best] < max(min_cells, 0.07 * first):
            break
        i, j, a, b = R[best]
        out.append((i, j, a, b))
        left[i:j, a:b] = 0
    return out


def find_buildings(tile, veh, cell=0.5):
    """Rectangular wings with wall height, ridge height and roof type, from the engine's building footprints."""
    sc = tile.scene
    n = sc.solid.shape[0]
    hag = tile.height_above_ground()
    roof = np.zeros((n, n), np.float32)
    m = (tile.pred_cls == 12) & ~veh
    ix, iy = (np.clip((tile.xyz[:, a] / sc.cell).astype(int), 0, n - 1) for a in (0, 1))
    np.maximum.at(roof, (ix[m], iy[m]), hag[m])
    foot = sc.solid.any(2) & (roof > 1.8)
    foot = ndimage.binary_fill_holes(ndimage.binary_closing(np.pad(foot, 3), np.ones((3, 3)), iterations=2))[3:-3, 3:-3]
    foot = ndimage.binary_opening(foot, np.ones((4, 4)))
    lab, _ = ndimage.label(foot)
    osm = [f.geom for f in tile.osm.buildings()] if tile.osm else []
    wings, owner = [], np.zeros((n, n), np.int32)
    for i, s in enumerate(ndimage.find_objects(lab), 1):
        cells = np.argwhere(lab == i)
        if len(cells) * sc.cell ** 2 < 12:
            continue
        xy = (cells + 0.5) * sc.cell
        ang = _box(xy)[2]
        # walls in the map are straighter than walls in the scan, so borrow the map's angle where there is one
        for g in osm:
            if g.area > 15 and shapely.contains_xy(g, xy[:, 0], xy[:, 1]).mean() > 0.4:
                c = np.asarray(max(getattr(g, "geoms", [g]), key=lambda p: p.area).exterior.coords)[:, :2]
                e = np.diff(c, axis=0)
                e = e[np.argmax(np.hypot(*e.T))]
                ang = float(np.arctan2(e[1], e[0]))
                break
        ca, sa = np.cos(ang), np.sin(ang)
        mid = xy.mean(0)
        uv = (xy - mid) @ np.array([[ca, -sa], [sa, ca]])
        lo = uv.min(0) - 1
        gu, gv = (np.arange(int(np.ceil((uv[:, a].max() + 1 - lo[a]) / cell))) for a in (0, 1))
        U, V = np.meshgrid(lo[0] + (gu + 0.5) * cell, lo[1] + (gv + 0.5) * cell, indexing="ij")
        X, Y = mid[0] + U * ca - V * sa, mid[1] + U * sa + V * ca
        gx, gy = (np.clip((q / sc.cell).astype(int), 0, n - 1) for q in (X, Y))
        inside = (lab[gx, gy] == i) & (X >= 0) & (Y >= 0) & (X < tile.size) & (Y < tile.size)
        inside = ndimage.binary_opening(ndimage.binary_closing(np.pad(inside, 3), np.ones((5, 5)))[3:-3, 3:-3], np.ones((4, 4)))
        H = np.where(lab[gx, gy] == i, roof[gx, gy], np.nan)
        for a0, a1, b0, b1 in _rectangles(inside, 6 / cell ** 2):
            h = H[a0:a1, b0:b1]
            L, W = (a1 - a0) * cell, (b1 - b0) * cell
            cu, cv = lo[0] + (a0 + a1) / 2 * cell, lo[1] + (b0 + b1) / 2 * cell
            if L < W:
                h, L, W, turn = h.T, W, L, np.pi / 2
            else:
                turn = 0.0
            if np.isfinite(h).sum() < 8:
                continue
            q, e = max(1, h.shape[1] // 4), max(1, h.shape[0] // 8)
            midstrip = h[:, h.shape[1] // 2 - 1: h.shape[1] // 2 + 1]
            ridge = float(np.nanpercentile(h, 92))
            edge = np.c_[h[:, :max(1, q // 2)], h[:, -max(1, q // 2):]]
            eave = float(np.nanmedian(edge)) if np.isfinite(edge).any() else ridge
            ends = np.r_[midstrip[:e].ravel(), midstrip[-e:].ravel()]
            end = float(np.nanmedian(ends)) if np.isfinite(ends).any() else ridge
            eave = float(np.clip(eave, 2.2, ridge))
            kind = "flat" if ridge - eave < 0.6 else "gable" if end > eave + 0.6 * (ridge - eave) else "hip"
            wings.append(dict(b=i, x=mid[0] + cu * ca - cv * sa, y=mid[1] + cu * sa + cv * ca, angle=ang + turn,
                              length=L, width=W, eave=eave, ridge=ridge, roof=kind,
                              z=float(np.percentile(sc.ground[gx[a0:a1, b0:b1], gy[a0:a1, b0:b1]], 20))))
            owner[gx[a0:a1, b0:b1], gy[a0:a1, b0:b1]] = i
    return wings, owner > 0


# ---------- trees and hedges ----------
def _climb(height, crown, reach=5):
    """Every crown cell walks uphill (highest cell within reach) until it stands on a treetop. Same top = same tree."""
    n = height.shape[0]
    best, goal = height.copy(), np.arange(n * n).reshape(n, n)
    ids = goal.copy()
    for dx in range(-reach, reach + 1):
        for dy in range(-reach, reach + 1):
            if not 0 < dx * dx + dy * dy <= reach * reach + 1:
                continue
            a = tuple(slice(max(0, -d), n - max(0, d)) for d in (dx, dy))
            b = tuple(slice(max(0, d), n - max(0, -d)) for d in (dx, dy))
            better = height[b] > best[a]
            best[a] = np.where(better, height[b], best[a])
            goal[a] = np.where(better, ids[b], goal[a])
    goal = goal.ravel()
    while True:
        nxt = goal[goal]
        if (nxt == goal).all():
            break
        goal = nxt
    out = np.zeros(n * n, np.int32)
    tops, lab = np.unique(goal[crown.ravel()], return_inverse=True)
    out[crown.ravel()] = lab + 1
    return out.reshape(n, n), len(tops)


def find_trees(tile, veh, roofs):
    sc = tile.scene
    n = sc.solid.shape[0]
    hag, xyz = tile.height_above_ground(), tile.xyz
    m = (tile.pred_cls == 5) & ~veh
    ix, iy = (np.clip((xyz[:, a] / sc.cell).astype(int), 0, n - 1) for a in (0, 1))
    chm = np.zeros((n, n), np.float32)
    np.maximum.at(chm, (ix[m], iy[m]), hag[m])
    # powerlines are thin: an opening removes them, crowns stay
    crown = ndimage.binary_opening(chm > 2.5, np.ones((4, 4)))
    sm = ndimage.gaussian_filter(np.where(crown, chm, 0), 1.6)
    ws, n_peaks = _climb(sm, crown)
    vl = np.where(m & (hag > 0.7), ws[ix, iy], 0)
    order = np.argsort(vl, kind="stable")
    cuts = np.searchsorted(vl[order], np.arange(1, n_peaks + 2))
    trees, on_roof = [], 0
    for i in range(n_peaks):
        vi = order[cuts[i]:cuts[i + 1]]
        cells = np.argwhere(ws == i + 1)
        area = len(cells) * sc.cell ** 2
        if area < 4 or len(vi) < 40:
            continue
        x, y = ((cells + 0.5) * sc.cell).mean(0)
        h = hag[vi]
        height, base = float(np.percentile(h, 99)), float(np.percentile(h, 6))
        r = float(np.sqrt(area / np.pi))
        d = np.hypot(xyz[vi, 0] - x, xyz[vi, 1] - y)
        up, lo = h > base + 0.66 * (height - base), h < base + 0.5 * (height - base)
        taper = np.mean(d[up]) / max(np.mean(d[lo]), 0.1) if up.sum() > 5 and lo.sum() > 5 else 1.0
        gx, gy = int(x / sc.cell), int(y / sc.cell)
        if roofs[gx, gy]:
            on_roof += 1      # DALES 2 shuffles trees, so some land on houses; keep them, flagged
        trees.append(dict(x=float(x), y=float(y), z=float(sc.ground[gx, gy]), height=height,
                          base=float(np.clip(base, 0.3, 0.6 * height)), r=float(np.clip(r, 0.8, 7)),
                          conifer=bool(height / (2 * r) > 1.7 or (taper < 0.6 and height > 8)), roof=bool(roofs[gx, gy])))
    # hedges and shrubs: what is left between knee height and 2.5 m, in 1 m tufts
    low = (chm > 0.6) & (chm <= 3.0) & (ws == 0) & ~roofs
    low = ndimage.binary_opening(low, np.ones((2, 2)))
    k = 2
    nn = n // k * k
    share = low[:nn, :nn].reshape(nn // k, k, nn // k, k).mean((1, 3))
    hh = np.where(low, chm, 0)[:nn, :nn].reshape(nn // k, k, nn // k, k).max((1, 3))
    gi, gj = np.nonzero(share >= 0.5)
    hedges = np.c_[(gi + 0.5) * k * sc.cell, (gj + 0.5) * k * sc.cell,
                   sc.ground[gi * k, gj * k], np.clip(hh[gi, gj], 0.6, 2.6)].round(2)
    return trees, hedges.tolist(), on_roof


def build(tile) -> dict:
    """The whole miniature set, ready to send to the browser (tile metres, z up)."""
    veh, cars, seeds = find_vehicles(tile)
    wings, roofs = find_buildings(tile, veh)
    trees, hedges, on_roof = find_trees(tile, veh, roofs)
    g, c = tile.scene.ground, tile.scene.cell
    for v in cars:
        v["z"] = float(g[int(np.clip(v["x"] / c, 0, len(g) - 1)), int(np.clip(v["y"] / c, 0, len(g) - 1))])
    r = lambda d: {k: round(float(v), 3) if isinstance(v, (float, np.floating)) else v for k, v in d.items()}
    return {"trees": [r(t) for t in trees], "buildings": [r(b) for b in wings], "cars": [r(v) for v in cars],
            "hedges": hedges,
            "counts": {"trees": len(trees), "trees_on_roofs": on_roof, "buildings": len({b["b"] for b in wings}),
                       "cars": len(cars), "car_exemplars": seeds}}


def check(tile, mini) -> dict | None:
    """Counts against the labels (train tiles only): how many real objects have a model within reach."""
    if tile.true_cls is None or "instance" not in tile.vox:
        return None
    ins, out = tile.vox["instance"].to_numpy(), {}
    for name, classes, items, reach in (("trees", (5,), mini["trees"], 3.0), ("cars", VEHICLES, mini["cars"], 2.0)):
        m = np.isin(tile.true_cls, classes) & (ins >= 0)
        ids, inv, cnt = np.unique(ins[m], return_inverse=True, return_counts=True)
        P = np.c_[np.bincount(inv, tile.xyz[m, 0]), np.bincount(inv, tile.xyz[m, 1])] / cnt[:, None]
        P = P[cnt >= 60]
        Q = np.array([[o["x"], o["y"]] for o in items]).reshape(-1, 2)
        D = np.hypot(*(P[:, None] - Q[None]).transpose(2, 0, 1)) if len(P) and len(Q) else np.full((len(P), len(Q)), 9e9)
        from scipy.optimize import linear_sum_assignment
        a, b = linear_sum_assignment(np.minimum(D, 1e3))
        hit = int((D[a, b] < reach).sum())
        out[name] = {"real": len(P), "models": len(Q), "matched": hit}
    return out
