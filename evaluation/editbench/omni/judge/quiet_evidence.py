"""Require observable evidence before accepting a near-silent candidate."""

import numpy as np
from .levels import levels


def envelope(x):
    v = np.asarray(x, dtype=np.float64)
    v = np.pad(v, (0, max(0, 512 - len(v))))
    frames = np.lib.stride_tricks.sliding_window_view(v, 512)[::256]
    spec = abs(np.fft.rfft(frames * np.hanning(512), axis=1)) ** 2
    return np.stack(
        [np.sum(spec[:, a:b], axis=1) for a, b in ((2, 10), (10, 32), (32, 96), (96, 257))], axis=1
    )


def quiet_evidence(case, s, y, g):
    ly, lg = levels(y), levels(g)
    if ly["ac_rms"] >= -70:
        return None, {}
    # A conspicuously quieter sound contradicts an explicit event-level or background-preservation request.
    cmd = case["instruction"].lower()
    keep = any(
        w in cmd
        for w in (
            "same loudness",
            "loudness of",
            "loudness unchanged",
            "slightly louder",
            "clearly louder",
            "slightly quieter",
            "everything else",
            "unchanged",
            "\u97f3\u91cf\u4e0d\u53d8",
            "\u54cd\u5ea6\u4e0d\u53d8",
            "\u4fdd\u6301",
            "\u4e0d\u53d8",
        )
    )
    dr = lg["ac_rms"] - ly["ac_rms"]
    dp = lg["loudest_20ms"] - ly["loudest_20ms"]
    facts = dict(rms_gap=round(dr, 2), peak_gap=round(dp, 2))
    if keep and dr > 9 and dp > 9:
        return "quiet_required_content_too_faint", facts
    if case.get("acoustics", {}).get("spatial_balance"):
        return None, facts
    # Project the observed change on the source-to-goal change in local time–frequency energy.
    # Different realizations are allowed; identical waveforms do not award a positive decision.
    a, b, c = map(envelope, (s, y, g))

    def resize(z, n):
        x = np.linspace(0, 1, len(z))
        t = np.linspace(0, 1, n)
        return np.stack([np.interp(t, x, v) for v in z.T], axis=1)

    n = min(200, len(c))
    a, b, c = [resize(z, n) for z in (a, b, c)]
    scale = max(np.quantile(a, 0.99), np.quantile(c, 0.99), a.max() * 0.03, c.max() * 0.03, 1e-16)
    a, b, c = [10 * np.log10(np.maximum(z, scale * 1e-4)) for z in (a, b, c)]
    delta = c - a
    actual = b - a
    mask = (abs(delta) >= 5) & (np.maximum(a, c) > 10 * np.log10(scale) - 25)
    if mask.sum() < 3:
        return "quiet_no_resolved_edit_evidence", facts
    weight = np.minimum(abs(delta[mask]), 24)
    # Check edit direction, and whether the reference requested a subtle change versus total erasure.
    agreement = np.average(
        (np.sign(delta[mask]) * actual[mask] >= 1.5)
        & (abs(actual[mask] - delta[mask]) <= np.maximum(9, 0.8 * abs(delta[mask]))),
        weights=weight,
    )
    facts["changed_cells_agree"] = round(float(agreement), 3)
    if agreement < 0.50:
        return "quiet_edit_lacks_time_frequency_support", facts
    return None, facts


def finish(item, rec):
    if not rec["accepted"] or rec["facts_YSG"][0]["rms_dbfs"] >= -69.9:
        return rec
    if (
        rec["facts_YSG"][0]["rms_dbfs"] < -70
        and rec["facts_YSG"][2]["rms_dbfs"] < -90
        and np.ptp(item[4]) == 0
        and np.ptp(item[5]) == 0
    ):
        return rec
    reason, facts = quiet_evidence(item[2], *item[3:6])
    return dict(rec, accepted=not reason, low_level_veto=reason, low_level_measurements=facts)
