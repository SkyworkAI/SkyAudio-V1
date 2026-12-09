"""Additional rejection checks for inaudible content and near-identical input recordings."""

import re
import numpy as np
from .waveform import explicit_nochange
from .levels import levels


def contradiction(record, case, goal_peak=None, candidate_peak=None):
    if not record["accepted"]:
        return None
    y, s, g = record["facts_YSG"]
    db = "rms_dbfs"
    hi = "high_low_energy_db"
    ds = "duration_seconds"
    cmd = case["instruction"].lower()
    full_quiet = bool(
        re.search(
            r"silence (the )?(entire|whole)|remove all (audio|sound)|\u5168\u7a0b\u9759\u97f3|\u6574\u6bb5\u9759\u97f3|\u53bb\u9664\u6240\u6709\u58f0\u97f3|\u5b8c\u5168\u9759\u97f3",
            cmd,
        )
    )
    if not full_quiet and y[db] < -70 and candidate_peak is not None and goal_peak is not None:
        if g[db] - y[db] >= 22 and goal_peak - candidate_peak >= 16 and candidate_peak < -52:
            return "inaudible_relative_to_required_content"
    if explicit_nochange(case) or abs(y[ds] - s[ds]) > 0.013:
        return None
    # Native stereo needs additional inter-channel evidence, including phase; mono cannot certify its absence.
    if case.get("acoustics", {}).get("native_channels"):
        return None
    m = record.get("measurements", {})
    sy = m.get("source_candidate_coherence")
    sg = m.get("source_goal_coherence")
    sytrace = m.get("source_candidate")
    if sy is None or sy < 0.985 or not sytrace or sytrace[0] < 0.99 or sytrace[1] < 0.99:
        return None
    if abs(y[db] - s[db]) > 0.3 or abs(y[hi] - s[hi]) > 0.7:
        return None
    # Same source at codec precision is inconsistent when G demonstrably changes duration, envelope or material.
    if abs(g[ds] - s[ds]) > 0.2 or abs(g[db] - s[db]) > 2 or (sg is not None and sg < sy - 0.045):
        return "only_codec_scale_change_to_source"
    return None


def veto_live(item, rec):
    if not rec["accepted"]:
        return None
    c, s, y, g = item[2:6]
    if rec["facts_YSG"][0]["rms_dbfs"] < -70:
        return contradiction(rec, c, levels(g)["loudest_20ms"], levels(y)["loudest_20ms"])
    return contradiction(rec, c)


def wrong_join(case, source, candidate):
    from .material import removed_interval

    interval = removed_interval(case)
    if not interval:
        return False
    lo, hi = (round(16000 * v) for v in interval)
    length = min(hi, len(source)) - lo
    if min(lo, length) < 0 or length < 1600 or abs(len(source) - length - len(candidate)) > 800:
        return False
    n = 1024
    count = min(len(candidate), len(source) - length) // n
    if count < 6:
        return False

    def frames(z):
        b = z[: count * n].reshape(count, n).astype("float64")
        return b - b.mean(axis=1, keepdims=True)

    y, f, b = map(frames, (candidate, source, source[length:]))

    def sim(x, z):
        return (x * z).sum(axis=1) / np.maximum(1e-15, np.sqrt((x * x).sum(axis=1) * (z * z).sum(axis=1)))

    early = (np.arange(count) + 0.5) * n < lo
    a, b = sim(y, f), sim(y, b)
    expected, other = np.where(early, a, b), np.where(early, b, a)
    energetic = (y * y).mean(axis=1) > max(1e-10, (y * y).mean(axis=1).max() * 0.001)
    bad = (other > 0.92) & (expected < 0.55) & energetic
    return bool(bad.sum() >= 4 and np.max(np.convolve(bad.astype(float), np.ones(5), mode="valid")) >= 3)


def finalize(item, rec):
    reason = veto_live(item, rec)
    if not reason and rec["accepted"] and wrong_join(item[2], item[3], item[4]):
        reason = "removed_wrong_time_interval"
    return dict(rec, accepted=bool(rec["accepted"] and not reason), extra_veto=reason)
