"""The OpenStreetMap layer of a tile (already in tile metres)."""
from __future__ import annotations
import json
import re
from dataclasses import dataclass

from shapely.geometry import shape, Point
from shapely.ops import unary_union

WALK_HIGHWAYS = {"footway", "path", "pedestrian", "cycleway", "steps", "living_street", "track", "service",
                 "residential", "unclassified", "tertiary", "secondary", "primary", "trunk"}


@dataclass
class Feature:
    geom: object
    tags: dict

    @property
    def name(self):
        t = self.tags
        if t.get("name"):
            return t["name"]
        if t.get("addr:housenumber"):
            return f'{t["addr:housenumber"]} {t.get("addr:street", "")}'.strip()
        return None

    @property
    def kind(self):
        t = self.tags
        for k in ("building", "highway", "leisure", "landuse", "natural", "amenity", "barrier"):
            if k in t:
                return f"{k}={t[k]}"
        return "other"


class OSMLayer:
    def __init__(self, path: str):
        with open(path) as f:
            gj = json.load(f)
        self.features = []
        for ft in gj.get("features", []):
            if not ft.get("geometry"):
                continue
            props = ft.get("properties") or {}
            tags = props.get("tags", props) if isinstance(props.get("tags"), dict) else props
            self.features.append(Feature(shape(ft["geometry"]), tags))

    def buildings(self):
        return [f for f in self.features if "building" in f.tags and f.geom.geom_type in ("Polygon", "MultiPolygon")]

    def ways(self, walk_only=True):
        return [f for f in self.features if "highway" in f.tags and f.geom.geom_type in ("LineString", "MultiLineString")
                and (not walk_only or f.tags["highway"] in WALK_HIGHWAYS)]

    def search(self, query: str, limit: int = 8):
        """Fuzzy find features by name or address. Returns dicts the LLM can read."""
        q = query.lower().strip()
        words = [w for w in re.split(r"\W+", q) if w]
        num = re.match(r"^(\d+)\s+(.+)$", q)          # "13240 92 avenue" -> house number + street
        hits = []
        for f in self.features:
            n = (f.name or "").lower()
            if not n:
                continue
            nw = set(re.split(r"\W+", n))
            # whole words, so '92' does not match '92b'; a bare word can still be a prefix ('green' -> 'green timbers')
            score = sum((w in nw) or (len(words) == 1 and n.startswith(w)) for w in words) / max(1, len(words))
            if q == n:
                score += 1
            elif num and n.endswith(" " + num.group(2)) and re.match(r"^\d+ ", n):
                # same street, other house number: closer numbers score higher (an address the map lacks)
                gap = abs(int(n.split()[0]) - int(num.group(1)))
                score += 0.5 * max(0.0, 1 - gap / 200)
            if score > 0:
                hits.append((score, f))
        # equal scores: prefer the bigger feature (a street's main stretch, not a short stub at the tile edge)
        hits.sort(key=lambda h: (-h[0], -(h[1].geom.length if h[1].geom.area == 0 else h[1].geom.area)))
        out = []
        for s, f in hits[:limit]:
            c = f.geom.representative_point()
            out.append({"name": f.name, "kind": f.kind, "x": round(c.x, 1), "y": round(c.y, 1),
                        "length_m" if f.geom.length and f.geom.area == 0 else "area_m2":
                            round(f.geom.length if f.geom.area == 0 else f.geom.area, 1), "match": round(s, 2)})
        return out

    def names(self):
        """Distinct names in the tile, grouped by kind — a cheap 'what is here' summary for the LLM."""
        d = {}
        for f in self.features:
            if f.name:
                d.setdefault(f.kind, set()).add(f.name)
        return {k: sorted(v)[:40] for k, v in d.items()}

    def union(self, feats, buffer=0.0):
        return unary_union([f.geom.buffer(buffer) for f in feats]) if feats else None
