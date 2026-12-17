"""The LLM agent: turns a plain-English question into calls on the shade engine.

Usage:
    python -m coolpath3d.agent --kit C:/data/neara-kit --tile kit_0c1ece \
        "Shadiest way from 6491 to 6514 at 3:30pm on 15 July?"
Credentials: set COOLPATH_KEY (or ANTHROPIC_API_KEY), or `ant auth login`.
"""
from __future__ import annotations
import argparse
import contextlib
import datetime
import io
import json
import os
import traceback

import anthropic
import numpy as np
from anthropic import beta_tool

from .engine import Tile

MODEL = "claude-opus-5-5"

SYSTEM = """You are CoolPath 3D, a shade-and-sun assistant for one 250 m x 250 m LiDAR tile in
Surrey, British Columbia (49.19 N). You answer with tools, never from guesses.

What you have:
- A voxel scene (0.2 m voxels, 96-D foundation-model features, no labels used) and an
  OpenStreetMap layer in the same x/y metres. OSM can be 1-2 m off the LiDAR.
- Voxel classes come from a few exemplar voxels picked with the map (few-shot, no training).
- A sun model for Surrey and a ray-caster: buildings block the sun, tree crowns let some through.

How to work:
1. If classes are not set up yet, call set_up_classes first.
2. Resolve places with find_place. Pick the candidate that fits the user's words; say which you used.
3. Turn times into a date (YYYY-MM-DD) and 24 h local time. "Summer" = 2026-07-15, "winter" =
   2026-01-15, "today" = the date you are given. If no time is given, ask for one or use 15:30.
4. Answer with the right tool: shadiest_route (A to B), building_sun_audit (sides of a house),
   street_sun (is a street / which side is shady), spot_in_area (parks). Use run_python only for
   questions the other tools cannot answer (counting objects, heights, custom maps).
   If an exact address is not in the map, say so and use the nearest one on the same street.
5. Reply short, in plain language. The screen already shows route and audit numbers as cards,
   so do not repeat every number. Format:
   Line 1: a one-sentence answer with the single most useful number (shown as a headline).
   Then a blank line and at most 3 short "- " bullets: which places you used, why, and one honest
   caveat when the result is shaky (OSM drift, few voxels, sun very low, scrambled objects)."""


class Session:
    def __init__(self, tile: Tile, outdir: str):
        self.tile, self.outdir, self.layers = tile, outdir, []
        os.makedirs(outdir, exist_ok=True)

    def add_layer(self, kind: str, data: dict):
        self.layers.append({"kind": kind, **data})
        with open(os.path.join(self.outdir, "answer.json"), "w") as f:
            json.dump({"tile": self.tile.tile, "layers": self.layers}, f, default=float)


S: Session | None = None


def _xy(place: str):
    """'x,y' or a place name -> (x, y)."""
    try:
        x, y = (float(v) for v in place.split(","))
        return x, y
    except ValueError:
        hits = S.tile.osm.search(place, 1)
        if not hits:
            raise ValueError(f"no place matches '{place}'")
        return hits[0]["x"], hits[0]["y"]


@beta_tool
def set_up_classes(k: int = 5) -> str:
    """Pick k exemplar voxels each for ground, tree and building using the map, classify every voxel
    by nearest exemplar in the 96-D feature space, and build the 3D shade scene. Returns how well the
    few-shot classes match the hidden labels (IoU per class), when the tile has labels.

    Args:
        k: Exemplars per class (3-10).
    """
    ex = S.tile.seed_exemplars(k)
    rep = S.tile.classify(ex)
    S.tile.build()
    S.add_layer("exemplars", {"voxels": {g: [S.tile.xyz[i].tolist() for i in v] for g, v in ex.items()}})
    return json.dumps({"exemplars_per_class": {g: len(v) for g, v in ex.items()}, "check_vs_labels": rep})


@beta_tool
def find_place(query: str) -> str:
    """Find streets, paths, parks and building addresses in the map by name.

    Args:
        query: A name or address, e.g. '134 Street', '6491', 'Green Timbers'.
    """
    return json.dumps(S.tile.osm.search(query))


@beta_tool
def list_places() -> str:
    """List the named things in this tile's map, grouped by kind."""
    return json.dumps(S.tile.osm.names())


@beta_tool
def sun_position(date: str, time: str) -> str:
    """Sun azimuth (degrees clockwise from north) and elevation in Surrey at a local date and time.

    Args:
        date: YYYY-MM-DD.
        time: HH:MM, 24 h local time.
    """
    s = S.tile.sun(date, time)
    return json.dumps({"azimuth": round(s.azimuth, 1), "elevation": round(s.elevation, 1)})


@beta_tool
def shadiest_route(start: str, goal: str, date: str, time: str, sun_penalty: float = 3.0) -> str:
    """Walking route on streets and paths that avoids direct sun, compared with the shortest route
    and with a 2D canopy-map route (shade = under a crown, at any hour).

    Args:
        start: Place name/address, or 'x,y' in tile metres.
        goal: Place name/address, or 'x,y' in tile metres.
        date: YYYY-MM-DD.
        time: HH:MM local.
        sun_penalty: How much to avoid sun. 3 = a metre in full sun costs like 4 m in shade.
    """
    r = S.tile.shadiest_route(_xy(start), _xy(goal), date, time, sun_penalty)
    if "error" in r:
        return json.dumps(r)
    S.add_layer("route", {"question": f"{start} -> {goal} @ {date} {time}", **r})
    return json.dumps({k: {a: b for a, b in v.items() if a != "path_xy"} if isinstance(v, dict) and "path_xy" in v else v
                       for k, v in r.items()})


@beta_tool
def building_sun_audit(address: str, date: str, times: list[str]) -> str:
    """Direct sun at head height just outside each side (N/E/S/W) of a building, at several times.

    Args:
        address: Building address or name, e.g. '6491 134 Street' or just '6491'.
        date: YYYY-MM-DD.
        times: Local times, e.g. ['09:00', '12:00', '15:00', '18:00'].
    """
    r = S.tile.building_sides(address, [(date, t) for t in times])
    S.add_layer("building_audit", r)
    return json.dumps({k: v for k, v in r.items() if k != "points_xy"})


@beta_tool
def street_sun(street: str, date: str, time: str) -> str:
    """How much of a street is in direct sun at one time, for each side (e.g. east side vs west side)
    and for the whole street. Use for "is X Street shady at 9am?" or "which sidewalk is shadier?".

    Args:
        street: Street name, e.g. '134 Street'.
        date: YYYY-MM-DD.
        time: HH:MM local.
    """
    r = S.tile.street_sun(street, date, time)
    if "error" not in r:
        S.add_layer("street", {"question": f"{street} @ {date} {time}", **r})
    return json.dumps({k: v for k, v in r.items() if k != "cells_xy_sun"})


@beta_tool
def spot_in_area(area: str, date: str, time: str = "", want: str = "shadiest") -> str:
    """Shadiest or sunniest spot in a named park or area, at one time, or over the day if time is ''.

    Args:
        area: Park or area name.
        date: YYYY-MM-DD.
        time: HH:MM local, or '' for sun hours over the whole day.
        want: 'shadiest' or 'sunniest'.
    """
    r = S.tile.spot_in_area(area, date, time or None, want)
    S.add_layer("spot", r)
    return json.dumps(r, default=float)


@beta_tool
def run_python(code: str) -> str:
    """Run Python against the tile for questions the other tools cannot answer. Variables: `tile`, `np`, `ndimage`
    (scipy.ndimage), `shapely`. Useful parts of `tile` (an engine.Tile, x/y/z in metres):
      tile.xyz (N,3) voxel centres (0.2 m voxels); tile.pred_cls (N,) few-shot class per voxel:
        0 ground, 5 tree, 12 building (other ids unused); tile.height_above_ground() (N,) metres;
      tile.osm.search(name) -> [{name, x, y, ...}]; tile.osm.buildings() -> features with .geom (shapely) and .name;
      tile.scene.ground (nx,ny) ground height on a 0.5 m grid; tile.sun_map(date, time) (nx,ny) sun fraction.
    Do NOT use tile.true_cls or any label column: answers must come from the few-shot classes.
    Print what you need; set `layer = {"points": [[x,y,z],...]}` or `{"lines": [[[x,y],...],...]}` to show
    things in the 3D view.

    Args:
        code: Python source.
    """
    import shapely
    from scipy import ndimage
    env = {"tile": S.tile, "np": np, "ndimage": ndimage, "shapely": shapely}
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(code, env)
    except Exception:
        return buf.getvalue()[-2000:] + "\nERROR:\n" + traceback.format_exc()[-2000:]
    if isinstance(env.get("layer"), dict):
        S.add_layer("custom", env["layer"])
    return buf.getvalue()[-4000:] or "(no output)"


TOOLS = [set_up_classes, find_place, list_places, sun_position, shadiest_route, building_sun_audit,
         street_sun, spot_in_area, run_python]


def _client() -> anthropic.Anthropic:
    key = os.environ.get("COOLPATH_KEY") or os.environ.get("ANTHROPIC_API_KEY")
    return anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()


def ask(question: str, tile: Tile, outdir: str, history: list | None = None, today: str | None = None):
    global S
    today = today or datetime.date.today().isoformat()
    if S is None or S.tile is not tile:
        S = Session(tile, outdir)
    client = _client()
    ready = " Classes are already set up." if tile.scene is not None else ""
    messages = (history or []) + [{"role": "user", "content": f"(Today is {today}.{ready}) {question}"}]
    runner = client.beta.messages.tool_runner(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM,
        tools=TOOLS,
        messages=messages,
        thinking={"type": "adaptive"},
        output_config={"effort": "medium"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        max_iterations=12,
    )
    final = None
    for msg in runner:
        final = msg
        for b in msg.content:
            if b.type == "tool_use":
                print(f"  -> {b.name}({json.dumps(b.input)[:160]})")
    if final.stop_reason == "refusal":
        return "The model declined this request."
    text = "".join(b.text for b in final.content if b.type == "text")
    S.add_layer("reply", {"question": question, "text": text})
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", required=True)
    ap.add_argument("--tile", required=True)
    ap.add_argument("--out", default="out")
    ap.add_argument("question", nargs="*")
    a = ap.parse_args()
    tile = Tile(a.kit, a.tile)
    if a.question:
        print(ask(" ".join(a.question), tile, a.out))
        return
    while True:
        q = input("\nAsk CoolPath 3D> ").strip()
        if q in ("", "quit", "exit"):
            break
        print(ask(q, tile, a.out))


if __name__ == "__main__":
    main()
