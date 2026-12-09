"""Detect a requested speech replacement that still matches the original recording."""

import numpy as np


def retained_quote(it):
    from .codec_guard import aligned, diff_stats
    from .temporal_evidence import scope

    _, _, c, s, y, g, _ = it
    if c.get("acoustics", {}).get("operation") != "replace_speech":
        return False
    _, spans, _ = scope(c)
    if len(spans) != 1 or spans[0][1] - spans[0][0] < 0.5:
        return False
    pair = aligned(s, y)
    if pair is None:
        return False
    stats = diff_stats(*pair)
    if stats is None or stats[0] > 0.035 or stats[1] > 0.50:
        return False
    lo, hi = (int(t * 16000) for t in spans[0])
    lo = max(0, lo)
    hi = min(hi, len(s), len(g), len(pair[0]))
    if hi - lo < 8000:
        return False

    def match(a, b):
        n = (hi - lo) // 320
        a = a[lo : lo + n * 320].reshape(n, 320).astype("float64")
        b = b[lo : lo + n * 320].reshape(n, 320).astype("float64")
        pa = np.sum(a * a, axis=1)
        pb = np.sum(b * b, axis=1)
        keep = pa > max(1e-8, pa.max() * 0.005)
        if keep.sum() < 15:
            return None
        corr = np.sum(a * b, axis=1) / np.sqrt(np.maximum(1e-20, pa * pb))
        return float(np.mean(corr[keep] > 0.94))

    sy = match(*pair)
    sg = match(s, g)
    return sy is not None and sg is not None and sy > 0.94 and sg < 0.5
