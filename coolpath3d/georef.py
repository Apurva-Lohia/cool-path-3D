"""Put the tile on the real world map (for OpenStreetMap tiles under the routes).

The kit's map is in tile metres, but each point keeps its OpenStreetMap node id. We look up the real
lat/lon of a few of those nodes once (needs internet), fit tile x/y -> lon/lat, and cache the result in
out/georef_<tile>.json. With no internet the app still works: it draws its own street map instead.
"""
from __future__ import annotations
import json
import os
import urllib.request

import numpy as np


def georef(geojson_path: str, tile: str, outdir: str, max_nodes: int = 40) -> dict | None:
    cache = os.path.join(outdir, f"georef_{tile}.json")
    if os.path.exists(cache):
        with open(cache) as f:
            return json.load(f)
    if not os.path.exists(geojson_path):
        return None
    with open(geojson_path) as f:
        gj = json.load(f)
    xy = {}
    for ft in gj.get("features", []):
        oid = str((ft.get("properties") or {}).get("osm_id", ""))
        if oid.startswith("node/") and (ft.get("geometry") or {}).get("type") == "Point":
            xy[oid[5:]] = ft["geometry"]["coordinates"][:2]
        if len(xy) >= max_nodes:
            break
    if len(xy) < 3:
        return None
    url = "https://api.openstreetmap.org/api/0.6/nodes.json?nodes=" + ",".join(xy)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "coolpath3d-demo"})
        with urllib.request.urlopen(req, timeout=8) as r:
            els = json.load(r)["elements"]
    except Exception as e:  # offline: the app draws its own map
        print("georef: no internet for OpenStreetMap tiles, using the built-in map", f"({e.__class__.__name__})")
        return None
    pairs = [(xy[str(e["id"])], (e["lon"], e["lat"])) for e in els if str(e["id"]) in xy and "lat" in e]
    if len(pairs) < 3:
        return None
    A = np.array([[1, x, y] for (x, y), _ in pairs])
    B = np.array([ll for _, ll in pairs])
    coef, *_ = np.linalg.lstsq(A, B, rcond=None)           # lon, lat = [1, x, y] @ coef
    err_m = float(np.abs(A @ coef - B).max() * 111_000)
    out = {"lon": coef[:, 0].tolist(), "lat": coef[:, 1].tolist(), "nodes": len(pairs), "max_err_m": round(err_m, 1)}
    if err_m > 15:  # the fit is off; better no tiles than tiles in the wrong place
        print(f"georef: fit error {err_m:.0f} m, using the built-in map")
        return None
    os.makedirs(outdir, exist_ok=True)
    with open(cache, "w") as f:
        json.dump(out, f)
    return out
