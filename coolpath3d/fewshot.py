"""Few-shot voxel classes from a handful of exemplar voxels, using the 96-D foundation features.

No trained head: each group is the mean feature of its exemplars (a prototype), and every voxel
takes the group of its most similar prototype (cosine similarity).
"""
from __future__ import annotations
import numpy as np

GROUP_TO_CLASS = {"ground": 0, "tree": 5, "building": 12, "other": 2}


def prototypes(features: np.ndarray, exemplars: dict[str, list[int]]) -> tuple[list[str], np.ndarray]:
    names, protos = [], []
    for name, idx in exemplars.items():
        if len(idx) == 0:
            continue
        p = features[np.asarray(idx)].astype(np.float32).mean(0)
        protos.append(p / (np.linalg.norm(p) + 1e-8))
        names.append(name)
    return names, np.stack(protos)


def classify(features: np.ndarray, exemplars: dict[str, list[int]], chunk: int = 500_000,
             low: np.ndarray | None = None):
    """Return (group index per voxel, group names, similarity margin per voxel).

    low: optional bool mask of voxels near the ground. Those can only be 'ground' and the rest can't,
    a geometric prior that fixes the main confusion (lawns and low shrubs look like tree crowns).
    """
    names, P = prototypes(features, exemplars)
    gi = names.index("ground") if "ground" in names else None
    out = np.empty(len(features), np.int16)
    margin = np.empty(len(features), np.float32)
    for s in range(0, len(features), chunk):
        f = features[s:s + chunk].astype(np.float32)
        f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-8
        sim = f @ P.T
        if low is not None and gi is not None:
            lo = low[s:s + chunk]
            sim[lo] = -9
            sim[lo, gi] = 9
            sim[~lo, gi] = -9
        top2 = np.sort(sim, 1)[:, -2:] if sim.shape[1] > 1 else np.c_[sim, sim]
        out[s:s + chunk] = sim.argmax(1)
        margin[s:s + chunk] = top2[:, 1] - top2[:, 0]
    return out, names, margin


def to_scene_classes(groups: np.ndarray, names: list[str]) -> np.ndarray:
    lut = np.array([GROUP_TO_CLASS.get(n, 2) for n in names])
    return lut[groups]
