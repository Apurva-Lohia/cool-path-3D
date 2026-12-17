"""CoolPath 3D: one tile, one shade engine, two questions (shadiest route, sunlight audit)."""
from __future__ import annotations
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import shapely
from scipy import ndimage
from shapely.geometry import LineString, Point

from . import fewshot, route as routing
from .osm import OSMLayer
from .scene import Scene, build_scene
from .shadow import canopy_only_sun, sunlight_at_points, sunlight_on_ground
from .sun import SURREY, local_time, solar_position, sun_vector_in_tile

CLASS_NAMES = ["ground", "vegetation", "car", "powerline", "fence", "tree", "pickup", "van_truck", "heavy_duty",
               "utility_pole", "light_pole", "traffic_pole", "habitat", "complex", "annex"]


@dataclass
class SunAt:
    date: str
    time: str
    azimuth: float
    elevation: float
    vec: np.ndarray


class Tile:
    def __init__(self, kit: str, tile: str, cell: float = 0.5):
        self.kit, self.tile, self.cell = kit, tile, cell
        d = os.path.join(kit, "data")
        split = "train" if os.path.exists(os.path.join(d, "train", f"{tile}.parquet")) else "test"
        self.vox = pd.read_parquet(os.path.join(d, split, f"{tile}.parquet"))
        self.features = np.load(os.path.join(d, split, f"{tile}.features.npy"), mmap_mode="r")
        self.xyz = self.vox[["x", "y", "z"]].to_numpy(np.float32)
        self.true_cls = self.vox["label"].to_numpy() if "label" in self.vox else None
        north = pd.read_csv(os.path.join(d, "maps", "north.csv")).set_index("tile").loc[tile]
        self.north = (float(north["north_x"]), float(north["north_y"]))
        gj = os.path.join(d, "maps", f"{tile}.geojson")
        self.osm = OSMLayer(gj) if os.path.exists(gj) else None
        self.size = float(np.ceil(max(self.xyz[:, 0].max(), self.xyz[:, 1].max())))
        self.pred_cls = None
        self.scene: Scene | None = None
        self._sun_cache: dict = {}

    # ---------- grid helpers ----------
    @property
    def grid_shape(self):
        n = int(np.ceil(self.size / self.cell)) + 1
        return n, n

    def cell_of(self, x, y):
        return int(np.clip(x / self.cell, 0, self.grid_shape[0] - 1)), int(np.clip(y / self.cell, 0, self.grid_shape[1] - 1))

    def cell_centres(self):
        nx, ny = self.grid_shape
        g = (np.arange(nx) + 0.5) * self.cell
        return np.meshgrid(g, (np.arange(ny) + 0.5) * self.cell, indexing="ij")

    def rasterize(self, geom) -> np.ndarray:
        gx, gy = self.cell_centres()
        if geom is None or geom.is_empty:
            return np.zeros(gx.shape, bool)
        return shapely.contains_xy(geom, gx, gy)

    def height_above_ground(self):
        """Rough ground from the lowest voxel in 2 m columns, smoothed; used before any classes exist."""
        if not hasattr(self, "_hag"):
            c = 2.0
            n = int(np.ceil(self.size / c)) + 1
            ix = np.clip((self.xyz[:, 0] / c).astype(int), 0, n - 1)
            iy = np.clip((self.xyz[:, 1] / c).astype(int), 0, n - 1)
            g = np.full((n, n), np.inf, np.float32)
            np.minimum.at(g, (ix, iy), self.xyz[:, 2])
            from scipy import ndimage
            g[~np.isfinite(g)] = np.nanmedian(g[np.isfinite(g)])
            g = ndimage.grey_opening(g, size=5)     # removes roofs that fill a whole 2 m cell
            g = ndimage.uniform_filter(g, 3)
            self._hag = self.xyz[:, 2] - g[ix, iy]
        return self._hag

    # ---------- step 1: few-shot classes ----------
    def seed_exemplars(self, k: int = 5, seed: int = 0) -> dict[str, list[int]]:
        """Pick k exemplar voxels per group using only the map and geometry (no labels).

        building: high voxels well inside an OSM building outline (shrunk 2 m to beat the 1-2 m OSM drift)
        ground:   low voxels well inside the road corridors
        tree:     voxels 4-20 m up, at least 4 m away from any OSM building
        """
        rng = np.random.default_rng(seed)
        hag = self.height_above_ground()
        x, y = self.xyz[:, 0], self.xyz[:, 1]
        groups = {}
        b = self.osm.union(self.osm.buildings())
        roads = self.osm.union(self.osm.ways(walk_only=False), buffer=2.0)
        inside_b = shapely.contains_xy(b.buffer(-2.0), x, y) if b is not None else np.zeros(len(x), bool)
        near_b = shapely.contains_xy(b.buffer(4.0), x, y) if b is not None else np.zeros(len(x), bool)
        on_road = shapely.contains_xy(roads, x, y) if roads is not None else np.zeros(len(x), bool)
        cand = {
            "building": np.flatnonzero(inside_b & (hag > 2.5)),
            "ground": np.flatnonzero(on_road & ~near_b & (np.abs(hag) < 0.15)),
            "tree": np.flatnonzero(~near_b & ~on_road & (hag > 4) & (hag < 20)),
        }
        for name, idx in cand.items():
            if len(idx) == 0:
                continue
            # pick from the most typical candidates: closest to their own mean feature
            sub = rng.choice(idx, min(len(idx), 4000), replace=False)
            f = self.features[np.sort(sub)].astype(np.float32)
            sub = np.sort(sub)
            m = f.mean(0)
            score = (f @ m) / (np.linalg.norm(f, axis=1) * np.linalg.norm(m) + 1e-8)
            groups[name] = sub[np.argsort(-score)[:k * 20]][rng.choice(k * 20, k, replace=False)].tolist() \
                if len(sub) >= k * 20 else sub[:k].tolist()
        return groups

    def classify(self, exemplars: dict[str, list[int]]):
        hag = self.height_above_ground()
        groups, names, margin = fewshot.classify(self.features, exemplars, low=hag < 0.5)
        self.pred_cls = fewshot.to_scene_classes(groups, names)
        self.exemplars = exemplars
        self.scene = None
        self._sun_cache.clear()
        return self.class_report()

    def class_report(self):
        """If labels exist (train tiles), score the few-shot classes against them. Honest numbers."""
        if self.true_cls is None or self.pred_cls is None:
            return None
        grp = {0: "ground", 1: "ground", 5: "tree", 12: "building", 13: "building", 14: "building"}
        t = np.array([grp.get(c, "other") for c in range(15)])[self.true_cls]
        p = np.array([grp.get(c, "other") for c in range(15)])[self.pred_cls]
        rep = {}
        for g in ["ground", "tree", "building"]:
            inter = np.sum((t == g) & (p == g))
            union = np.sum((t == g) | (p == g))
            rep[g] = round(float(inter / max(union, 1)), 3)
        rep["accuracy"] = round(float(np.mean(t == p)), 3)
        return rep

    def build(self, use_labels: bool = False):
        cls = self.true_cls if use_labels else self.pred_cls
        assert cls is not None, "classify() first, or use_labels=True on a train tile"
        self.scene = build_scene(self.xyz, cls, self.cell, self.size)
        self._sun_cache.clear()
        return self.scene

    # ---------- step 2: sun + shade ----------
    def sun(self, date: str, time: str) -> SunAt:
        az, el = solar_position(local_time(date, time), SURREY["lat"], SURREY["lon"])
        return SunAt(date, time, az, el, sun_vector_in_tile(az, el, self.north))

    def sun_map(self, date: str, time: str, height: float = 1.5, mask=None) -> np.ndarray:
        key = (date, time, height, None if mask is None else mask.tobytes().__hash__())
        if key not in self._sun_cache:
            self._sun_cache[key] = sunlight_on_ground(self.scene, self.sun(date, time).vec, height, mask)
        return self._sun_cache[key]

    def walkable(self, streets_only: bool = True, corridor: float = 6.0):
        nx, ny = self.grid_shape
        solid_col = self.scene.solid.any(2)
        ok = ~solid_col
        if streets_only and self.osm is not None:
            ok &= self.rasterize(self.osm.union(self.osm.ways(), buffer=corridor))
        return ok

    # ---------- question A: shadiest route ----------
    def shadiest_route(self, start_xy, goal_xy, date, time, sun_penalty=3.0, streets_only=True):
        walk = self.walkable(streets_only)
        sun3d = self.sun_map(date, time, mask=walk)
        sun3d = np.nan_to_num(sun3d, nan=1.0)
        flat = canopy_only_sun(self.scene)
        s = routing.nearest_walkable(walk, *self.cell_of(*start_xy))
        g = routing.nearest_walkable(walk, *self.cell_of(*goal_xy))
        out = {}
        # Streets cut by the tile edge can leave small islands of path that touch nothing else.
        # If A and B are on different islands, move both onto the main street network.
        lab, _ = ndimage.label(walk, np.ones((3, 3)))
        if lab[s] != lab[g]:
            main = lab == np.bincount(lab.ravel())[1:].argmax() + 1
            s2 = routing.nearest_walkable(main, *self.cell_of(*start_xy))
            g2 = routing.nearest_walkable(main, *self.cell_of(*goal_xy))
            moved = [round(float(np.hypot(*np.subtract(o, n))) * self.cell) for o, n in ((s, s2), (g, g2))]
            which = " and ".join(f"{n} by {m} m" for n, m in zip("AB", moved) if m >= 1) or "A and B slightly"
            out["note"] = ("A and B are not on connected paths inside this tile (a street is cut off at the tile "
                           f"edge or ends in a private lot), so I moved {which} to the nearest connected street.")
            s, g = s2, g2
        for name, cost in [("shortest", None), ("canopy_2d", flat), ("shade_3d", sun3d)]:
            path, length, _ = routing.grid_route(walk, sun3d if cost is None else cost, s, g,
                                                 0.0 if cost is None else sun_penalty, self.cell)
            if not path:
                return {"error": "There is no walkable route between these two places on this tile."}
            p = np.array(path)
            real_sun = float(sun3d[p[:, 0], p[:, 1]].mean()) if len(p) else float("nan")
            out[name] = {"path_xy": ((p + 0.5) * self.cell).round(2).tolist(), "length_m": round(length, 1),
                         "sun_fraction_real": round(real_sun, 3),
                         "metres_in_sun": round(real_sun * length, 1)}
        sun = self.sun(date, time)
        out["sun"] = {"azimuth": round(sun.azimuth, 1), "elevation": round(sun.elevation, 1)}
        return out

    # ---------- question B: sunlight audit ----------
    def building_sides(self, query: str, dates_times: list[tuple[str, str]], offset: float = 0.8):
        """Direct sun on each side of a building (by compass facing), at 1.5 m, just outside the walls."""
        hits = self.osm.search(query)
        if not hits:
            return {"error": f"no building matches '{query}'", "candidates": self.osm.search(query)}
        poly = min(self.osm.buildings(), key=lambda f: f.geom.distance(Point(hits[0]["x"], hits[0]["y"]))).geom
        ring = poly.exterior if poly.geom_type == "Polygon" else max(poly.geoms, key=lambda p: p.area).exterior
        n = np.asarray(self.north) / np.linalg.norm(self.north)
        e = np.array([n[1], -n[0]])
        pts, facing = [], []
        coords = np.asarray(ring.coords)
        ccw = shapely.Polygon(coords).exterior.is_ccw
        for a, b in zip(coords[:-1], coords[1:]):
            seg = b - a
            L = np.linalg.norm(seg)
            if L < 1:
                continue
            out = np.array([seg[1], -seg[0]]) / L * (1 if ccw else -1)   # outward normal
            bearing = (np.degrees(np.arctan2(out @ e, out @ n)) + 360) % 360
            for t in np.arange(0.5, L, 1.0):
                xy = a + seg * (t / L) + out * offset
                pts.append(xy); facing.append(bearing)
        pts = np.array(pts); facing = np.array(facing)
        gz = self.scene.ground[np.clip((pts[:, 0] / self.cell).astype(int), 0, self.grid_shape[0] - 1),
                               np.clip((pts[:, 1] / self.cell).astype(int), 0, self.grid_shape[1] - 1)]
        P = np.c_[pts, gz + 1.5]
        label = np.array(["N", "E", "S", "W"])[((facing + 45) % 360 // 90).astype(int)]
        res = {"building": hits[0]["name"], "times": {}}
        for d, t in dates_times:
            s = self.sun(d, t)
            L = sunlight_at_points(self.scene, P, s.vec)
            # A wall only gets direct sun when the sun is in front of it.
            out_dir = np.c_[np.sin(np.radians(facing)), np.cos(np.radians(facing))]  # (east, north) parts
            sun_en = np.array([np.sin(np.radians(s.azimuth)), np.cos(np.radians(s.azimuth))])
            # cos(84 deg) = 0.1: a sun that only grazes the wall (within ~6 degrees) gives no real direct light
            L = L * ((out_dir @ sun_en) > 0.1) * (s.elevation > 0)
            res["times"][f"{d} {t}"] = {k: round(float(L[label == k].mean()), 2) for k in "NESW" if (label == k).any()}
        res["points_xy"] = pts.round(2).tolist()
        return res

    # ---------- question C: is this street shady now? ----------
    def street_sun(self, query: str, date: str, time: str, side_width: float = 6.0):
        """Share of each side of a named street (the strip 0-6 m left and right of its centre line) in direct sun."""
        feats = [f for f in self.osm.ways(walk_only=False) if f.name and f.name.lower() == query.lower().strip()]
        if not feats:
            feats = [f for f in self.osm.ways(walk_only=False) if f.name and query.lower() in f.name.lower()]
        if not feats:
            return {"error": f"no street matches '{query}'"}
        n = np.asarray(self.north) / np.linalg.norm(self.north)
        e = np.array([n[1], -n[0]])
        open_ground = ~self.scene.solid.any(2)
        sides = {}
        for f in feats:
            lines = [f.geom] if f.geom.geom_type == "LineString" else list(f.geom.geoms)
            for ln in lines:
                c = np.asarray(ln.coords)[:, :2]
                d = c[-1] - c[0]
                left = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)      # left of travel direction
                bearing = (np.degrees(np.arctan2(left @ e, left @ n)) + 360) % 360
                for side, sign in (("left", 1), ("right", -1)):
                    b = (bearing if sign > 0 else bearing + 180) % 360
                    name = ["north", "east", "south", "west"][int(((b + 45) % 360) // 90)] + " side"
                    m = self.rasterize(ln.buffer(sign * side_width, single_sided=True)) & open_ground
                    sides.setdefault(name, np.zeros_like(m))
                    sides[name] |= m
        sm = self.sun_map(date, time)
        s = self.sun(date, time)
        out = {"street": feats[0].name, "sun": {"azimuth": round(s.azimuth, 1), "elevation": round(s.elevation, 1)},
               "sides": {}}
        allm = np.zeros(self.grid_shape, bool)
        for name, m in sides.items():
            v = sm[m]
            v = v[np.isfinite(v)]
            allm |= m
            out["sides"][name] = {"sun_fraction": round(float(v.mean()), 3) if len(v) else None,
                                  "share_in_shade": round(float((v < 0.5).mean()), 3) if len(v) else None,
                                  "cells": int(m.sum())}
        v = sm[allm]
        v = v[np.isfinite(v)]
        out["whole_street"] = {"sun_fraction": round(float(v.mean()), 3), "share_in_shade": round(float((v < 0.5).mean()), 3)}
        ix, iy = np.nonzero(allm)
        out["cells_xy_sun"] = np.c_[(ix + .5) * self.cell, (iy + .5) * self.cell, np.nan_to_num(sm[ix, iy], nan=1)][::4].round(2).tolist()
        return out

    def sun_hours(self, date: str, start="06:00", end="20:00", step_min=30, mask=None):
        """Hours of direct sun per grid cell over a day."""
        t0 = pd.Timestamp(f"{date} {start}")
        times = pd.date_range(t0, pd.Timestamp(f"{date} {end}"), freq=f"{step_min}min")
        total = np.zeros(self.grid_shape, np.float32)
        for t in times:
            m = sunlight_on_ground(self.scene, self.sun(date, t.strftime("%H:%M")).vec, 1.5, mask)
            total += np.nan_to_num(m) * step_min / 60
        if mask is not None:
            total[~mask] = np.nan
        return total

    def spot_in_area(self, query: str, date: str, time: str | None = None, want="shadiest"):
        """Sunniest/shadiest spot in a named park or area, now (time) or over the whole day."""
        hits = [f for f in self.osm.features if f.name and query.lower() in f.name.lower() and f.geom.area > 0]
        if not hits:
            return {"error": f"no area matches '{query}'"}
        mask = self.rasterize(hits[0].geom) & ~self.scene.solid.any(2)
        val = self.sun_map(date, time, mask=mask) if time else self.sun_hours(date, mask=mask)
        v = np.where(mask, val, np.nan)
        i = np.nanargmin(v) if want == "shadiest" else np.nanargmax(v)
        ix, iy = np.unravel_index(i, v.shape)
        return {"area": hits[0].name, "x": (ix + .5) * self.cell, "y": (iy + .5) * self.cell,
                "value": float(v[ix, iy]), "unit": "sun fraction" if time else "sun hours",
                "area_mean": float(np.nanmean(v))}
