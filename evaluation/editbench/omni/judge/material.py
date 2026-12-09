"""Local band-by-time spectral contrast for preserving identity under mild filtering and shifts."""

import numpy as np
from .spectral import analyze
from .temporal_evidence import deletion as removed_interval


def fingerprints(x):
    a = analyze(x)
    if not len(a.patches):
        return np.empty((0, 3), dtype="f")
    v = a.patches.reshape(len(a.patches), 10, -1)
    # Suppress broadband onsets/offsets shared by unrelated clips.
    v = v - v.mean(axis=2, keepdims=True)
    flat = v.reshape(len(v), -1)
    mask = np.linalg.norm(flat, axis=1) > 0.17
    flat = flat[mask]
    return flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-9)


def relationship(x, y):
    if min(len(x), len(y)) < 2:
        return None
    m = x @ y.T
    # Use many independent windows; an accidental matching onset cannot establish provenance.
    best = m.max(axis=1)
    return [
        round(float(np.median(best)), 3),
        round(float(np.mean(best >= 0.6)), 3),
        round(float(np.quantile(best, 0.85)), 3),
    ]


def material_veto(item):
    u, k, c, s, y, g, paths = item
    fs, fy, fg = map(fingerprints, (s, y, g))
    sg, gy, sy = relationship(fg, fs), relationship(fg, fy), relationship(fs, fy)
    info = dict(source_goal=sg, goal_candidate=gy, source_candidate=sy)

    def weak(v):
        return v is not None and v[1] < 0.10 and v[2] < 0.58

    if weak(gy) and (
        weak(sy)
        or (
            sg is not None
            and sg[1] >= 0.35
            and c.get("acoustics", {}).get("check_retained_material")
        )
    ):
        return "no_corroborating_recording_content", info
    interval = removed_interval(c)
    if interval:
        a, b = map(lambda t: int(t * 16000), interval)
        if 0 <= a < b <= len(s) + 1600:
            removed = fingerprints(s[a:b])
            original_left = relationship(removed, fg)
            candidate_left = relationship(removed, fy)
            info["removed_in_goal"] = original_left
            info["removed_in_candidate"] = candidate_left
            if (
                weak(original_left)
                and candidate_left
                and candidate_left[1] >= 0.45
                and candidate_left[2] >= 0.72
            ):
                return "deleted_material_still_present", info
    return None, info
