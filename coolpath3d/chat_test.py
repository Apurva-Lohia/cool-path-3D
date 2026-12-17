"""Run the 5 demo questions through the LLM agent and save a transcript.

    python -m coolpath3d.chat_test --kit C:/data/neara-kit --out screens/agent_transcripts_llm.md
Needs COOLPATH_KEY or ANTHROPIC_API_KEY (never printed or saved).
"""
from __future__ import annotations
import argparse
import contextlib
import io
import time

from . import agent
from .engine import Tile

QUESTIONS = {
    "kit_0c1ece": ["Shadiest walk from 6441 to 6543 at 6:30pm on 15 July?",
                   "Which side of 6491 134 Street gets afternoon sun in summer?",
                   "Is 134 Street shady at 9am in July?",
                   "How many trees are taller than the house at 6491?"],
    "kit_3f9b24": ["Shadiest way along 92 Avenue from 13240 to 13346 at 9am in July"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", required=True)
    ap.add_argument("--out", default="screens/agent_transcripts_llm.md")
    a = ap.parse_args()
    lines = ["# CoolPath 3D: LLM chat transcripts", "", f"Model: {agent.MODEL}", ""]
    for tile_id, qs in QUESTIONS.items():
        tile = Tile(a.kit, tile_id)
        agent.S = None
        lines += [f"## {tile_id}", ""]
        for q in qs:
            buf = io.StringIO()
            t0 = time.time()
            with contextlib.redirect_stdout(buf):
                try:
                    reply = agent.ask(q, tile, f"out/{tile_id}")
                except Exception as e:
                    reply = f"ERROR: {e}"
            calls = buf.getvalue().strip()
            lines += [f"**Q: {q}**", "", "Tool calls:", "```", calls or "(none)", "```", "",
                      f"Reply ({time.time() - t0:.0f} s):", "", reply, ""]
            print(f"\n=== {q}\n{calls}\n--> {reply}")
            with open(a.out, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))


if __name__ == "__main__":
    main()
