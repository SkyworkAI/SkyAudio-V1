import subprocess, re
import numpy as np


def pan_curve(path):
    # Stereo feature uses native channels; mono inputs upmix symmetrically.
    raw = subprocess.check_output(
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
    x = np.frombuffer(raw, "<f4").reshape(-1, 2)
    return [
        round(
            10 * np.log10((float(np.mean(b[:, 1] ** 2)) + 1e-12) / (float(np.mean(b[:, 0] ** 2)) + 1e-12)), 1
        )
        for b in np.array_split(x, 5)
    ]


def describe(x):
    v = np.asarray(x, dtype=np.float64)
    rms = 10 * np.log10(max(np.mean((v - v.mean()) ** 2), 1e-20))
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(v, (0, max(0, 512 - len(v)))), 512)[::256]
    p = (abs(np.fft.rfft(frames * np.hanning(512), axis=1)) ** 2).sum(axis=0)
    hi = 10 * np.log10((p[96:].sum() + 1e-16) / (p[:96].sum() + 1e-16))
    return dict(
        duration_seconds=round(len(v) / 16000, 2), rms_dbfs=round(rms, 1), high_low_energy_db=round(hi, 1)
    )


def explicit_nochange(c):
    if not c.get("acoustics", {}).get("neutral_scale"):
        return False
    cmd = c["instruction"]
    # Match scale factors attached to a unit or explicitly following a level/rate command.
    clean = re.sub(r"<\|audio:\d+\|>|speaker_\d+", " ", cmd, flags=re.I)
    values = re.findall(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(?:[x×\u500d]|times\b)", clean, re.I)
    if c.get("acoustics", {}).get("level_or_rate"):
        values += re.findall(
            r"(?:volume|speech rate|playback rate)\b[^.,;。；]{0,42}?\bto\s+(\d+(?:\.\d+)?)(?=\s+(?:while|and keep)|[.,;]?$)",
            clean,
            re.I,
        )
    if any(float(v) != 1 for v in values):
        return False
    # A single neutral gain must not mask another requested non-neutral edit.
    return bool(
        values or re.search(r"\u97f3\u9ad8\u57fa\u672c\u4e0d\u53d8|\u901f\u5ea6\u57fa\u672c\u4e0d\u53d8", cmd)
    )


def measure(c, s, y, g, paths):
    spatial = c.get("acoustics", {}).get("native_channels")
    facts = []
    for x, p in zip((y, s, g), paths):
        f = describe(x)
        if spatial and p is not None:
            f["right_minus_left_db"] = pan_curve(p)
        facts.append(f)
    return facts


def guard(c, s, y, g, facts):
    fy, fs, fg = facts
    if (not np.isfinite(y).all()) or not len(y):
        return "invalid"
    constant = np.ptp(y) == 0
    if (constant or fy["rms_dbfs"] < -70) and fg["rms_dbfs"] >= -50:
        return "candidate_silent_goal_audible"
    if constant and not (
        any(w in c["task_name"].lower() for w in ("remov", "delet", "extract", "isolat", "mute", "silen"))
        and fg["rms_dbfs"] < -70
    ):
        return "constant_unexpected"
    if len(s) == len(y) and not explicit_nochange(c):
        sv = s.astype("float64")
        yv = y.astype("float64")
        energy = np.dot(sv, sv)
        # In mono, polarity inversion alone is an inaudible no-op. Spatial edits need native-channel evidence.
        near = energy > 0 and min(np.dot(sv - yv, sv - yv), np.dot(sv + yv, sv + yv)) <= 0.0005 * energy
        spatial = c.get("acoustics", {}).get("native_channels")
        if near:
            # A short event can be loud in context yet small relative to the whole track.
            # Compare local residual energy, allowing an inaudible polarity flip for nonspatial tasks.
            if np.dot(sv, yv) < 0:
                yv = -yv
            delta = yv - sv
            if np.any(delta):
                width = 160
                pad = (-len(delta)) % width
                d = np.mean(np.pad(delta, (0, pad)).reshape(-1, width) ** 2, axis=1)
                p = np.mean(np.pad(sv, (0, pad)).reshape(-1, width) ** 2, axis=1)
                if np.any(d > np.maximum(1e-7, 0.12 * p)):
                    return None
            if spatial:
                # A mono downmix and five pan averages cannot establish stereo identity.
                return None
            return "unchanged_source"
    return None
