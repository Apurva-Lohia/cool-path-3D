"""Local demo server for the booth.

    python -m coolpath3d.server --kit C:/data/neara-kit --tile kit_0c1ece
    then open http://localhost:8000

GET  /                 the 3D viewer
GET  /scene.bin        points (float32 x,y,z + uint8 class), one per 0.5 m cell
GET  /meta.json        tile info, ground grid, map lines
GET  /miniature.json   trees, buildings, cars and hedges as model sizes and positions (for the Walk view)
GET  /shade?date=&time= sun fraction on the ground grid (no LLM; for the time slider)
GET  /places           every named street / address / park with x, y (for the From / To boxes)
GET  /route?from=&to=&date=&time=&penalty=   routes by place name, or ?ax=&ay=&bx=&by= for clicked points (no LLM)
POST /ask {question}   runs the LLM agent, returns its reply and layers
"""
from __future__ import annotations
import argparse
import json
import os
import struct
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

from . import agent, miniature
from .engine import Tile
from .georef import georef

WEB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")
STATE: dict = {}


def scene_points(tile: Tile, cell: float = 0.5) -> bytes:
    key = np.floor(tile.xyz / cell).astype(np.int64)
    k = (key[:, 0] * 1_000_003 + key[:, 1]) * 4093 + key[:, 2]
    _, first = np.unique(k, return_index=True)
    xyz = tile.xyz[first]
    cls = (tile.pred_cls if tile.pred_cls is not None else np.zeros(len(tile.xyz), int))[first].astype(np.uint8)
    return struct.pack("<I", len(first)) + xyz.astype(np.float32).tobytes() + cls.tobytes()


def meta(tile: Tile) -> dict:
    lines = []
    for f in tile.osm.features if tile.osm else []:
        g = f.geom
        parts = [g] if g.geom_type in ("LineString", "Polygon") else list(getattr(g, "geoms", []))
        for p in parts:
            c = p.exterior.coords if p.geom_type == "Polygon" else p.coords
            lines.append({"kind": f.kind, "name": f.name, "xy": np.round(np.asarray(c)[:, :2], 2).tolist()})
    s = 2  # ground grid sent at 1 m
    rows = lambda m: ["".join("1" if v else "0" for v in r) for r in m]  # compact 0/1 rows
    return {"canopy": rows(tile.scene.canopy.any(2)[::s, ::s]), "roofs": rows(tile.scene.solid.any(2)[::s, ::s]),
            "tile": tile.tile, "size": tile.size, "north": tile.north, "cell": tile.cell,
            "ground_step": s, "ground": np.round(tile.scene.ground[::s, ::s], 2).tolist(),
            "classes_check": tile.class_report(), "map": lines}


def places(tile: Tile) -> list[dict]:
    """One entry per distinct name, for the From / To autocomplete."""
    seen, out = set(), []
    for f in tile.osm.features if tile.osm else []:
        if f.name and f.name not in seen:
            seen.add(f.name)
            c = f.geom.representative_point()
            out.append({"name": f.name, "kind": f.kind, "x": round(c.x, 1), "y": round(c.y, 1)})
    return sorted(out, key=lambda p: (not p["kind"].startswith("highway"), p["name"]))


def place_xy(tile: Tile, q: dict, name_key: str, xk: str, yk: str):
    """A place from the query string: a typed name, or clicked x/y."""
    if q.get(name_key):
        hits = tile.osm.search(q[name_key], 1)
        if not hits:
            raise ValueError(f"No place called '{q[name_key]}' on this tile")
        return (hits[0]["x"], hits[0]["y"]), hits[0]["name"]
    x, y = float(q[xk]), float(q[yk])
    return (x, y), f"Point ({x:.0f}, {y:.0f})"


def to_json(obj) -> bytes:
    """JSON the browser can always parse: Infinity / NaN become null."""
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (float, np.floating)):
            return float(o) if np.isfinite(o) else None
        if isinstance(o, np.integer):
            return int(o)
        return o
    return json.dumps(clean(obj), allow_nan=False).encode()


class H(BaseHTTPRequestHandler):
    def _send(self, body: bytes, ctype="application/json", code=200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        t: Tile = STATE["tile"]
        if u.path in ("/", "/index.html"):
            with open(os.path.join(WEB, "index.html"), "rb") as f:
                return self._send(f.read(), "text/html; charset=utf-8")
        if u.path in ("/walk.js", "/family.js", "/neighbours.js", "/scenery.js"):
            with open(os.path.join(WEB, u.path[1:]), "rb") as f:
                return self._send(f.read(), "text/javascript; charset=utf-8")
        if u.path.startswith("/vendor/") and u.path.endswith((".js", ".css")):
            p = os.path.join(WEB, "vendor", os.path.basename(u.path))
            if os.path.exists(p):
                with open(p, "rb") as f:
                    return self._send(f.read(), "text/css" if p.endswith(".css") else "text/javascript")
        if u.path == "/scene.bin":
            return self._send(STATE["points"], "application/octet-stream")
        if u.path == "/meta.json":
            return self._send(to_json(STATE["meta"]))
        if u.path == "/miniature.json":
            return self._send(to_json(STATE["mini"]))
        if u.path == "/shade":
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            m = t.sun_map(q["date"], q["time"])
            s = t.sun(q["date"], q["time"])
            body = {"azimuth": s.azimuth, "elevation": s.elevation,
                    "sun": np.nan_to_num(m, nan=-1).round(2)[::2, ::2].tolist(), "step": 2}
            return self._send(to_json(body))
        if u.path == "/places":
            return self._send(to_json(STATE["places"]))
        if u.path == "/route":  # no LLM: names or clicked points -> routes (also the fallback if the API is down)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                a, a_name = place_xy(t, q, "from", "ax", "ay")
                b, b_name = place_xy(t, q, "to", "bx", "by")
            except ValueError as e:
                return self._send(to_json({"error": str(e)}))
            r = t.shadiest_route(a, b, q["date"], q["time"], float(q.get("penalty", 3.0)))
            if "error" in r:
                return self._send(to_json({"error": f"No walkable route between {a_name} and {b_name}. "
                                                    "Try a nearby street or house number."}))
            layer = {"kind": "route", "question": f"{a_name} -> {b_name} @ {q['date']} {q['time']}",
                     "from": {"name": a_name, "xy": list(a)}, "to": {"name": b_name, "xy": list(b)}, **r}
            return self._send(to_json({"text": "", "layers": [layer]}))
        if u.path == "/answer.json" and os.path.exists(os.path.join(STATE["out"], "answer.json")):
            with open(os.path.join(STATE["out"], "answer.json"), "rb") as f:
                return self._send(f.read())
        self._send(b"{}", code=404)

    def do_POST(self):
        if urlparse(self.path).path != "/ask":
            return self._send(b"{}", code=404)
        q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["question"]
        n0 = len(agent.S.layers) if agent.S else 0
        try:
            text = agent.ask(q, STATE["tile"], STATE["out"])
            layers = agent.S.layers[n0:]
        except Exception as e:  # show errors on the page, honestly
            text, layers = f"Error: {e}", []
        self._send(to_json({"text": text, "layers": layers}))

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", required=True)
    ap.add_argument("--tile", required=True)
    ap.add_argument("--out", default="out")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--k", type=int, default=5, help="exemplar voxels per class")
    ap.add_argument("--osm-tiles", action="store_true",
                    help="put real OpenStreetMap tiles under the map (needs internet); default is the built-in map")
    a = ap.parse_args()
    t = Tile(a.kit, a.tile)
    print("few-shot classes vs labels:", t.classify(t.seed_exemplars(a.k)))
    t.build()
    agent.S = agent.Session(t, a.out)
    m = meta(t)
    m["georef"] = georef(os.path.join(a.kit, "data", "maps", f"{a.tile}.geojson"), a.tile, a.out) if a.osm_tiles else None
    mini = miniature.build(t)
    print("miniature models:", mini["counts"], "vs labels:", miniature.check(t, mini))
    STATE.update(mini=mini, tile=t, out=a.out, points=scene_points(t), meta=m, places=places(t))
    print(f"CoolPath 3D on {a.tile}: http://localhost:{a.port}")
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
