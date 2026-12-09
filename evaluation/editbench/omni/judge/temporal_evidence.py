"""Ground absolute edit locations on the source timeline. An acoustic veto never awards a pass."""

import re
import unicodedata
from functools import lru_cache

import numpy as np
from scipy.signal import correlate

SR = 16000
NUM = r"\d+(?:\.\d+)?"
UNIT = r"(?:\u79d2|seconds?\b|secs?\b|s\b)"
RANGE = re.compile(
    rf"(?:between\s+({NUM})\s*(?:{UNIT})?\s+and\s+({NUM})\s*{UNIT}|({NUM})\s*(?:{UNIT})?\s*(?:\u81f3|\u5230|to|[–—~～-])\s*(?:\u7b2c\s*)?({NUM})\s*{UNIT})",
    re.I,
)
POINT = re.compile(rf"({NUM})\s*{UNIT}", re.I)
QUOTES = re.compile(r'“[^”]*”|"[^"]*"|<\|audio:\d+\|>')


@lru_cache(maxsize=4096)
def parse_times(instruction):
    clean = QUOTES.sub(" ", instruction)
    marks = []
    for m in RANGE.finditer(clean):
        lo, hi = map(float, [v for v in m.groups() if v is not None])
        if hi > lo:
            marks.append((m.start(), m.end(), lo, hi))
    for m in POINT.finditer(clean):
        if not any(i <= m.start() < j for i, j, _, _ in marks):
            t = float(m[1])
            marks.append((m.start(), m.end(), t, t))
    return tuple((a, b) for _, _, a, b in sorted(marks))


def norm(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def scope(case):
    times = parse_times(case["instruction"])
    op = case.get("acoustics", {}).get("operation", "unspecified")
    if times:
        return op, times, "instruction"
    if op == "splice_delete":
        row = case.get("phrase_anchor")
        if (
            row
            and norm(row["quote"]) in norm(case["instruction"])
        ):
            return op, (tuple(row["cut"]),), "construction_record"
    return op, (), "none"


def deletion(case):
    if case.get("acoustics", {}).get("operation") == "splice_delete":
        _, ts, _ = scope(case)
        if len(ts) == 1 and ts[0][1] > ts[0][0]:
            return ts[0]
    return None


def frame_corr(x, y):
    x = x - x.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=1, keepdims=True)
    return (x * y).sum(1) / np.maximum(1e-15, np.sqrt((x * x).sum(1) * (y * y).sum(1)))


def inserted_boundary(s, y, g, span, pad):
    """For a net insertion, both possible indices always exist on the longer output."""
    lo, hi = span
    width = 640
    starts = np.arange(0, len(s) - width + 1, width)
    before = starts + width < (lo - pad) * SR
    after = starts > (hi + pad) * SR
    protected = before | after
    if protected.sum() < 4:
        return "insufficient_boundary_anchors"
    pos = starts[protected]
    offsets = np.arange(width)
    src = s[pos[:, None] + offsets]
    shift = after[protected]

    def aligned(wave, suffix):
        idx = pos + suffix * (len(wave) - len(s))
        return wave[idx[:, None] + offsets]

    ref_match = frame_corr(src, aligned(g, shift)) > 0.80
    if ref_match.sum() < 4:
        return "insufficient_boundary_anchors"
    right = frame_corr(src, aligned(y, shift))
    other = frame_corr(src, aligned(y, ~shift))
    wrong = np.zeros(len(starts), dtype=bool)
    wrong[protected] = ref_match & (right < 0.48) & (other > 0.90)
    if wrong.sum() >= 4 and np.convolve(wrong.astype(int), np.ones(5), "same").max() >= 3:
        return "wrong_edit_location"
    return "no_boundary_contradiction"


def misplaced_boundary(s, y, g, span, approx):
    # Test both alignments on protected source windows. A shifted edit changes which alignment fits.
    lo, hi = span
    pad = 0.65 if approx else 0.16
    dy, dg = len(y) - len(s), len(g) - len(s)
    if min(abs(dy), abs(dg)) <= 0.04 * SR or dy * dg <= 0:
        return "unaligned_timelines"
    if dy > 0:
        return inserted_boundary(s, y, g, span, pad)
    width = 640
    offsets = np.arange(width)
    # Project candidate windows back onto S. This also works when most of S was cut.
    idx = np.arange(0, len(y) - width + 1, width)
    before = idx + width < SR * (lo - pad)
    after = idx > SR * (hi + pad) + dy
    expected = idx - np.where(after, dy, 0)
    alternate = idx - np.where(after, 0, dy)
    goal = expected + np.where(after, dg, 0)
    valid = (
        (before ^ after)
        & (expected >= 0)
        & (expected + width <= len(s))
        & (alternate >= 0)
        & (alternate + width <= len(s))
        & (goal >= 0)
        & (goal + width <= len(g))
    )
    if valid.sum() < 4:
        return "insufficient_boundary_anchors"

    def frames(wave, starts):
        return wave[starts[valid, None] + offsets]

    ref = frames(s, expected)
    yc = frames(y, idx)
    reliable = frame_corr(ref, frames(g, goal)) > 0.80
    if reliable.sum() < 4:
        return "insufficient_boundary_anchors"
    wrong = np.zeros(len(idx), bool)
    wrong[valid] = reliable & (frame_corr(ref, yc) < 0.48) & (frame_corr(frames(s, alternate), yc) > 0.90)
    if wrong.sum() >= 4 and np.convolve(wrong.astype(int), np.ones(5), "same").max() >= 3:
        return "wrong_edit_location"
    return "no_boundary_contradiction"


def retained_events(case):
    if case.get("acoustics", {}).get("operation") != "event_positions":
        return False
    text = QUOTES.sub(" ", case["instruction"])
    return bool(
        re.search(r"\u4fdd\u7559\u5728|keep(?:ing)? (?:the )?(?:single instance|events?) at", text, re.I)
    )


def local_change(s, y, g, spans, approx, retain=False):
    # This comparison requires fixed timelines. Use G to establish where the requested change is audible.
    if max(abs(len(y) - len(s)), abs(len(g) - len(s))) > 0.04 * SR:
        return "unaligned_timelines"
    width = 320
    n = min(map(len, (s, y, g))) // width
    if n < 10:
        return "insufficient_audio"
    a, b, c = [z[: n * width].reshape(n, width).astype("float64") for z in (s, y, g)]
    floor = max(
        1e-18, float(np.max(np.mean(a * a, axis=1))) * 1e-4, float(np.max(np.mean(c * c, axis=1))) * 1e-4
    )
    power = np.maximum(np.mean(a * a, axis=1), floor)
    dy = np.mean((a - b) ** 2, axis=1) / power
    dg = np.mean((a - c) ** 2, axis=1) / power
    t = (np.arange(n) + 0.5) * width / SR
    near = np.zeros(n, bool)
    masks = []
    for lo, hi in spans:
        pad = (0.80 if approx else 0.45) if lo == hi else (0.60 if approx else 0.12)
        m = (t >= lo - pad) & (t <= hi + pad)
        masks.append(m)
        near |= (t >= lo - pad - 0.20) & (t <= hi + pad + 0.20)
    if retain:
        # A decrease in count names the surviving occurrences. The edit is elsewhere.
        removed = (~near) & (dg > 0.12)
        if removed.sum() < 3:
            return "insufficient_reference_change"
        removed_still_present = np.mean(dy[removed] < 0.02) >= 0.9
        usable = []
        for mask in masks:
            audible = mask & (np.mean(a * a, axis=1) > floor)
            protected = audible & (dg < 0.025)
            usable.append(protected.sum() >= 3)
            muted = protected & (np.mean(b * b, axis=1) < 0.25 * power) & (dy > 0.20)
            if removed_still_present and np.convolve(muted.astype(int), np.ones(3), "valid").max() == 3:
                return "wrong_edit_location"
        return "no_contradiction" if all(usable) else "insufficient_preserved_event_audio"
    # Demand a clear outside change in the candidate that is absent in the reference.
    outside = (~near) & (dy > 0.20) & (dg < 0.025)
    usable = False
    for m in masks:
        evidence = m & (dg > 0.12)
        if evidence.sum() < 3:
            continue
        usable = True
        if np.mean(dy[evidence] < 0.02) < 0.90:
            continue
        if outside.sum() >= 4:
            return "wrong_edit_location"
        # If the local change is masked by a loud source elsewhere, test whether the
        # reference residual itself reappears there. Require consecutive matching frames.
        width_frames = 6
        if n < width_frames:
            continue
        gold = c - a
        candidate = b - a
        window_energy = np.convolve(np.mean(gold * gold, axis=1) * m, np.ones(width_frames), "valid")
        wholly_inside = np.convolve(m.astype(int), np.ones(width_frames), "valid") == width_frames
        if not wholly_inside.any():
            continue
        start = int(np.argmax(np.where(wholly_inside, window_energy, -1)))
        template = gold[start : start + width_frames].ravel()
        template = template - template.mean()
        energy = np.dot(template, template)
        if energy < 1e-10:
            continue
        samples = candidate.ravel()
        dots = correlate(samples, template, mode="valid", method="fft")
        # Search sample offsets, including edits between the 20-ms frame boundaries.
        power_sum = np.r_[0.0, np.cumsum(samples * samples)]
        size = len(template)
        rolling_power = power_sum[size:] - power_sum[:-size]
        outside_ref = np.repeat((~near) & (dg < 0.025), width)
        blocked = np.r_[0, np.cumsum(~outside_ref)]
        eligible = blocked[size:] == blocked[:-size]
        matched = (dots > 0.4 * energy) & (dots * dots > 0.85**2 * energy * rolling_power)
        if np.any(eligible & matched):
            return "wrong_edit_location"
    return "no_contradiction" if usable else "insufficient_reference_change"


def extract_source_location(s, x):
    width = 3200
    if min(len(s), len(x)) < width * 2:
        return None
    offsets = np.unique(np.linspace(0, len(x) - width, 9).astype(int))
    offsets = sorted(offsets, key=lambda i: float(np.var(x[i : i + width])), reverse=True)
    anchors = []
    sig = s.astype("float64")
    sums = np.r_[0, np.cumsum(sig)]
    sq = np.r_[0, np.cumsum(sig * sig)]
    var = np.maximum(1e-16, sq[width:] - sq[:-width] - (sums[width:] - sums[:-width]) ** 2 / width)
    for rank, pos in enumerate(offsets):
        if rank >= 4 and len(anchors) >= 2 and np.ptp([v[0] for v in anchors]) >= 0.15:
            break
        z = x[pos : pos + width].astype("float64")
        z -= z.mean()
        energy = np.dot(z, z)
        if energy < 1e-10:
            continue
        corr = correlate(sig, z, mode="valid", method="fft") / np.sqrt(var * energy)
        # Discard effectively silent windows before ranking peaks. Prefix-sum cancellation
        # otherwise admits impossible NCC values in digital silence.
        corr[var < max(1e-12, energy * 1e-6)] = -1
        best = int(np.argmax(corr))
        value = corr[best]
        corr[max(0, best - 1600) : best + 1601] = 0
        if value > 0.88 and value - corr.max() > 0.12:
            anchors.append((pos / SR, (best + width / 2) / SR))
    if len(anchors) < 2 or np.ptp([v[0] for v in anchors]) < 0.15:
        return None
    return np.array(anchors)


def misplaced_added_sound(source, output, requested, tolerance):
    """Locate a single dominant added transient on an otherwise preserved timeline."""
    if len(source) != len(output):
        return None
    width = SR // 100
    count = len(source) // width
    if count < 2:
        return None
    length = count * width
    src = source[:length].reshape(count, width).astype("float64")
    out = output[:length].reshape(count, width).astype("float64")
    difference = np.mean((out - src) ** 2, axis=1)
    peak = int(np.argmax(difference))
    centers = (np.arange(count) + 0.5) * width / SR
    near = np.abs(centers - requested) <= tolerance
    cluster = np.abs(centers - centers[peak]) <= 0.20
    total = difference.sum()
    if total <= 0 or not near.any() or np.any(cluster & near):
        return None
    # The dominant change must also add audible energy, ruling out a local mute.
    src_power = np.mean(src[peak] ** 2)
    if difference[peak] < max(1e-6, src_power) or np.mean(out[peak] ** 2) < 2 * src_power:
        return None
    if difference[cluster].sum() < 0.95 * total or difference[near].sum() > 0.01 * total:
        return None
    return float(centers[peak])


def check_location(item):
    _, _, case, s, y, g, _ = item
    op, spans, origin = scope(case)
    if not spans:
        return None
    info = dict(operation=op, source=origin, seconds=spans)
    if op == "unspecified":
        return dict(info, status="semantic_only")
    approx = bool(
        re.search(
            r"\u5927\u7ea6|\u7ea6|around|roughly|about|approx", QUOTES.sub(" ", case["instruction"]), re.I
        )
    )
    lo, hi = spans[0]
    if op == "overlay" and len(spans) == 1 and lo == hi:
        tolerance = 0.80 if approx else 0.45
        peak = misplaced_added_sound(s, y, lo, tolerance)
        if peak is not None:
            return dict(info, status="wrong_edit_location", candidate_peak_seconds=peak)
        reference_peak = misplaced_added_sound(s, g, lo, tolerance)
        if reference_peak is not None:
            return dict(
                info, status="reference_outside_requested_span", reference_peak_seconds=reference_peak
            )
    if op == "extract":
        goal = extract_source_location(s, g)
        candidate = extract_source_location(s, y)
        pad = 0.65 if approx else 0.20
        if goal is None or candidate is None:
            status = "insufficient_unique_source_anchors"
        elif np.all((goal[:, 1] >= lo - pad) & (goal[:, 1] <= hi + pad)):
            # Only use the inferred crop start when distant unique anchors agree on a single offset.
            goff = goal[:, 1] - goal[:, 0] - 0.10
            yoff = candidate[:, 1] - candidate[:, 0] - 0.10
            outside = (candidate[:, 1] < lo - pad) | (candidate[:, 1] > hi + pad)
            coherent = max(np.ptp(goff), np.ptp(yoff)) < 0.08
            crop_match = abs(len(y) - len(g)) < 0.20 * SR and abs(np.median(goff) - lo) < pad
            wrong_start = abs(np.median(yoff) - lo) > pad + 0.20
            status = (
                "wrong_edit_location"
                if outside.all() or (coherent and crop_match and wrong_start and outside.any())
                else "no_contradiction"
            )
        else:
            status = "reference_outside_requested_span"
    elif op in ("splice_delete", "insert_speech", "replace_speech") and abs(len(g) - len(s)) > 0.04 * SR:
        status = misplaced_boundary(s, y, g, (lo, hi), approx)
    else:
        status = local_change(s, y, g, spans, approx, retain=retained_events(case))
    return dict(info, status=status)
