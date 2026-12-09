"""Veto contradictory acoustic evidence. No acoustic match can award a pass."""

from dataclasses import dataclass
import numpy as np
import re
from .waveform import explicit_nochange


@dataclass
class Audio:
    z: np.ndarray
    patches: np.ndarray
    centers: np.ndarray


def analyze(x):
    v = np.asarray(x, dtype=np.float64)
    n = 512
    hop = 256
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(v, (0, max(0, n - len(v)))), n)[::hop]
    z = np.fft.rfft(frames * np.hanning(n), axis=1)
    p = np.abs(z) ** 2
    edges = np.unique(np.round(np.geomspace(2, 256, 30)).astype(int))
    bands = np.add.reduceat(p[:, edges[0] :], edges[:-1] - edges[0], axis=1)
    nframes = len(bands) // 4
    patches = []
    centers = []
    if nframes >= 10:
        linear = bands[: 4 * nframes].reshape(nframes, 4, -1).mean(axis=1)
        peak = max(np.sum(linear, axis=1).max(), 1e-20)
        log = 10 * np.log10(np.maximum(linear, peak * 1e-7))
        for i in range(0, nframes - 9, 2):
            block = log[i : i + 10]
            if linear[i : i + 10].sum() / 10 < peak * 0.003:
                continue
            # Temporal spectral changes remove fixed gains and broad EQ coloration.
            dynamic = block - block.mean(axis=0)
            if np.sqrt(np.mean(dynamic**2)) < 1.5:
                continue
            vector = dynamic.ravel()
            patches.append(vector / max(np.linalg.norm(vector), 1e-12))
            centers.append(i)
    return Audio(z, np.asarray(patches, dtype=np.float32), np.asarray(centers))


def coherent(a, b):
    if a.z.shape != b.z.shape or len(a.z) < 8:
        return None
    p = np.sum(abs(a.z) ** 2, axis=0)
    q = np.sum(abs(b.z) ** 2, axis=0)
    cross = abs(np.sum(a.z.conj() * b.z, axis=0)) ** 2
    predicted = np.sum(cross / np.maximum(p, 1e-15))
    return float(np.clip(predicted / max(np.sum(q), 1e-15), 0, 1))


def preserved_anchors(source, goal, candidate):
    if min(len(v.patches) for v in (source, goal, candidate)) < 3:
        return None
    sg = source.patches @ goal.patches.T
    matches = sg.max(axis=1)
    # At least two nonoverlapping, clearly shared 640 ms passages.
    ix = np.flatnonzero(matches >= 0.88)
    if len(ix) < 2 or np.ptp(source.centers[ix]) < 10:
        return None
    goal_ix = np.unique(sg[ix].argmax(axis=1))
    if len(goal_ix) < 2 or np.ptp(goal.centers[goal_ix]) < 10:
        return None
    a = float(np.max(source.patches[ix] @ candidate.patches.T))
    b = float(np.max(goal.patches[goal_ix] @ candidate.patches.T))
    return max(a, b)


def pitch_measure(x):
    # Mean log spectrum on a quarter-semitone grid, whitened against the local spectral envelope.
    n = 4096
    v = np.pad(x, (0, max(0, n - len(x))))
    frames = np.lib.stride_tricks.sliding_window_view(v, n)[::1024]
    spec = np.mean(abs(np.fft.rfft(frames * np.hanning(n), axis=1)) ** 2, axis=0)
    freq = 70 * 2.0 ** (np.arange(300) / 48)
    log = np.log(
        np.maximum(np.interp(freq, np.fft.rfftfreq(n, 1 / 16000), spec), max(spec.max() * 1e-8, 1e-16))
    )
    return log - np.convolve(np.pad(log, (8, 8), mode="edge"), np.ones(17) / 17, mode="valid")


def estimate_pitch(s, y):
    a, b = map(pitch_measure, (s, y))
    scores = []
    for shift in range(-48, 49):
        first = a[48:-48]
        other = b[48 + shift : len(b) - 48 + shift]
        scores.append(float(np.dot(first, other) / max(np.linalg.norm(first) * np.linalg.norm(other), 1e-12)))
    best = int(np.argmax(scores))
    return (best - 48) / 4, scores[best], scores


def evaluate(item, record):
    u, k, c, s, y, g, paths = item
    if not record["pass"]:
        return None, {}
    fy, fs, fg = record["facts_YSG"]
    profile = c.get("acoustics", {})
    attribute = profile.get("attribute")
    info = {}
    if np.ptp(y) == 0 and (
        np.ptp(g) > 1e-7
        or not any(
            w in c["instruction"].lower()
            for w in (
                "silence the entire",
                "\u5168\u6bb5\u9759\u97f3",
                "\u5168\u7a0b\u9759\u97f3",
                "\u5b8c\u5168\u9759\u97f3",
                "\u53bb\u9664\u6240\u6709\u58f0\u97f3",
                "remove all audio",
            )
        )
    ):
        return "constant_without_full_silence_request", info
    if (
        len(s) == len(y)
        and np.any(s)
        and np.array_equal(-s, y)
        and not profile.get("spatial_balance")
        and not explicit_nochange(c)
    ):
        return "polarity_only", info
    if attribute == "tempo_ratio":
        m = re.search(r"(?<![\d.])(\d+\.\d+)\s*(?:x|\u500d|times)", c["instruction"], re.I)
        if m:
            ratio = float(m[1])
            target = np.log(ratio)
            # Allow natural tempo and boundary variations. Reject clearly wrong global durations.
            if abs(np.log(len(s) / len(y)) - target) > max(0.065, 0.45 * abs(target)):
                return "tempo_mismatch", dict(requested=ratio, measured=len(s) / len(y))
    if attribute == "pitch_ratio":
        m = re.search(r"(?<![\d.])(\d+\.\d+)\s*(?:x|\u500d|times)", c["instruction"], re.I)
        if m:
            expected = 12 * np.log2(float(m[1]))
            shift, confidence, values = estimate_pitch(s, y)
            index = int(np.clip(round(expected * 4) + 48, 0, 96))
            if confidence >= 0.55 and confidence - values[index] > 0.22 and abs(expected - shift) > 1.5:
                return "pitch_mismatch", dict(
                    requested_semitones=expected, estimated_semitones=shift, fit=confidence
                )
    if attribute in ("brighter", "warmer"):
        signed = (fy["high_low_energy_db"] - fs["high_low_energy_db"]) * (1 if attribute == "brighter" else -1)
        if signed < -1.5:
            return "opposite_timbre_change", dict(signed_db=signed)
    if len(s) == len(y) and not explicit_nochange(c) and np.any(s):

        def residual(x, z):
            x = np.asarray(x, dtype=np.float64)
            z = np.asarray(z, dtype=np.float64)
            sign = 1 if np.dot(x, z) >= 0 else -1
            err = (x - sign * z) ** 2
            return float(np.sum(err) / max(np.dot(x, x), 1e-16)), err

        rel, err = residual(s, y)
        src_energy = s.astype("float64") ** 2
        segments = len(s) // 320
        if segments:
            frame = src_energy[: segments * 320].reshape(-1, 320).sum(axis=1)
            active = frame > max(frame.max() * 0.01, 1e-12)
            local = (
                err[: segments * 320].reshape(-1, 320).sum(axis=1)[active] / frame[active]
                if active.any()
                else np.array([1.0])
            )
            native_ok = not profile.get("native_channels")
            ref_diff = residual(s, g)[0] if len(s) == len(g) else 1
            if (
                native_ok
                and rel < 0.015
                and np.quantile(local, 0.995) < 0.09
                and abs(fy["rms_dbfs"] - fs["rms_dbfs"]) < 0.35
                and ref_diff > max(0.06, 5 * rel)
            ):
                return "perceptually_unchanged_source", dict(source_residual=rel, reference_residual=ref_diff)
    a, b, z = map(analyze, (s, g, y))
    sg = coherent(a, b)
    sy = coherent(a, z)
    info.update(source_goal_coherence=sg, source_candidate_coherence=sy)
    if profile.get("content_edit"):
        if sg is not None and sy is not None and sy > 0.985 and sg < 0.8:
            return "source_explains_candidate_by_fixed_filter", info
    anchored = None if attribute in ("pitch_ratio", "tempo_ratio") else preserved_anchors(a, b, z)
    info["best_preserved_patch"] = anchored
    if anchored is not None and anchored < 0.42:
        return "protected_material_missing", info
    return None, info
