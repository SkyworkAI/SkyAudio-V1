"""Reject an effectively unchanged input despite encoder padding, with local and stereo checks."""

import numpy as np
from scipy.signal import correlate
import subprocess
from .waveform import explicit_nochange


def aligned(s, y):
    if min(len(s), len(y)) < 1536 or abs(len(s) - len(y)) > 1280:
        return None
    w = min(4096, len(s) // 3)
    step = max(1, (len(s) - w) // 12)
    pos = max(range(0, len(s) - w + 1, step), key=lambda i: float(s[i : i + w] @ s[i : i + w]))
    low = max(0, pos - 960)
    up = min(len(y), pos + w + 960)
    if up - low < w:
        return None
    search = y[low:up]
    ref = s[pos : pos + w]
    score = correlate(search, ref, mode="valid", method="fft")
    energies = np.r_[0, np.cumsum(search.astype("float64") ** 2)]
    score = score / np.sqrt(np.maximum((energies[w:] - energies[:-w]) * float(ref @ ref), 1e-20))
    idx = int(np.argmax(score))
    lag = idx + low - pos
    if score[idx] < 0.94:
        return None
    a = s[max(-lag, 0) :]
    b = y[max(lag, 0) :]
    n = min(len(a), len(b))
    overall = max(float(s @ s) / len(s), 1e-16)
    for lost in (s[: max(-lag, 0)], y[: max(lag, 0)], a[n:], b[n:]):
        if len(lost) > 128 and np.mean(lost**2) > max(1e-11, 0.08 * overall):
            return None
    return a[:n], b[:n]


def diff_stats(a, b):
    n = (len(a) // 320) * 320
    if n < 960:
        return None
    a = a[:n].reshape(-1, 320).astype("float64")
    b = b[:n].reshape(-1, 320).astype("float64")
    ref = np.sum(a * a, axis=1)
    err = np.sum((a - b) ** 2, axis=1)
    den = max(ref.sum(), 1e-18)
    total = err.sum() / den
    # A newly inserted event in a previously quiet interval must also disqualify a no-op.
    power = np.maximum(ref, 0.001 * ref.max() + 1e-18)
    # Use short aggregates as well as the whole recording to protect local edits.
    w = min(4, len(ref))
    kernel = np.ones(w)
    worst = np.max(np.convolve(err, kernel, "valid") / np.convolve(power, kernel, "valid"))
    return float(total), float(worst)


def native(path):
    pcm = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-ac",
            "2",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "pipe:1",
        ]
    )
    return np.frombuffer(pcm, "<f4").reshape(-1, 2).T


def unchanged(item):
    row_number, k, c, s, y, g, paths = item
    sf, cf, gf = c["source_audio"], (paths[0] if paths else None), c["target_audio"]
    if explicit_nochange(c):
        return None
    ab = aligned(s, y)
    if ab is None:
        return None
    sy = diff_stats(*ab)
    if sy is None or sy[0] > 0.045 or sy[1] > 0.30:
        return None

    def distinct(s, g, d):
        if abs(len(s) - len(g)) > 1280:
            return True
        match = aligned(s, g)
        if match is None:
            return True
        sg = diff_stats(*match)
        return sg is not None and (sg[0] > max(0.018, 4 * d[0]) or sg[1] > max(0.17, 3 * d[1]))

    if c.get("acoustics", {}).get("native_channels"):
        if cf is None:
            return None
        a, b, t = map(native, (sf, cf, gf))
        changed = False
        for aa, bb, gg in zip(a, b, t):
            pair = aligned(aa, bb)
            if pair is None:
                return None
            d = diff_stats(*pair)
            if d is None or d[0] > 0.045 or d[1] > 0.30:
                return None
            changed |= distinct(aa, gg, d)
        if not changed:
            return None
    elif not distinct(s, g, sy):
        return None
    return dict(error_power=round(sy[0], 5), worst_local_error=round(sy[1], 5))


def finish_codec(item, rec):
    if not rec["accepted"]:
        return rec
    meas = unchanged(item)
    if meas is None:
        return rec
    return dict(
        rec, accepted=False, codec_veto="source_unchanged_after_codec_alignment", codec_measurements=meas
    )
