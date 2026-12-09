"""Signal-domain scores. The manifest contains the edited regions and resolved targets."""
import numpy as np
from scipy import signal
from .audio import decode, pad_pair, rms

RATE = 48000
EPS = 1e-12
FRAME = 4096
HOP = 480


def segment(samples, region):
    start, end = region
    return samples[round(start * RATE):None if end is None else round(end * RATE)]


def si_sdr(output, target, regions):
    if regions:
        output = np.concatenate([segment(output, r) for r in regions])
        target = np.concatenate([segment(target, r) for r in regions])
    if not len(target):
        raise ValueError("empty_reference_window")
    output, target = pad_pair(output.astype(float), target.astype(float))
    output -= output.mean()
    target -= target.mean()
    energy = np.dot(target, target)
    if energy < EPS:
        raise ValueError("silent_reference")
    if np.dot(output, output) <= EPS:
        return -120.0
    projection = target * (np.dot(output, target) / energy)
    residual = output - projection
    return 10 * np.log10(max(EPS, np.dot(projection, projection)) /
                         max(EPS, np.dot(residual, residual)))


def frames(samples):
    padded = np.pad(samples, (0, max(0, FRAME - len(samples))))
    return np.lib.stride_tricks.sliding_window_view(padded, FRAME)[::HOP]


def frame_rms(values):
    return np.sqrt(np.mean(values * values, axis=1))


def spectral_feature(metric, values, params):
    magnitude = np.abs(np.fft.rfft(values * np.hanning(FRAME), axis=1))
    freq = np.fft.rfftfreq(FRAME, 1 / RATE)
    power = magnitude ** 2
    distribution = power / np.maximum(EPS, power.sum(axis=1, keepdims=True))

    def fraction(low, high):
        return distribution[:, (freq >= low) & (freq < high)].sum(axis=1)

    def db(value):
        return 10 * np.log10(np.maximum(value, 1e-10))

    if metric == "spectral_centroid":
        return (magnitude * freq).sum(axis=1) / np.maximum(EPS, magnitude.sum(axis=1))
    if metric == "low_mid_energy":
        return db(fraction(150, 500))
    if metric == "mid_band_ratio":
        return db(fraction(300, 3000)) - db(fraction(20, 300) + fraction(3000, 20000))
    if metric == "passband_ratio":
        band = fraction(params.get("highpass_hz", 0), params.get("lowpass_hz", RATE / 2 + 1))
        return db(band) - db(1 - band)
    if metric == "band_energy_curve":
        centers = 1000 * 2.0 ** (np.arange(-13, 13) / 3)
        return np.stack([db(fraction(c * 2 ** (-1/6), c * 2 ** (1/6))) for c in centers], axis=1)
    if metric == "log_spectral_distance":
        return db(distribution)
    raise ValueError(f"Unknown spectral metric {metric}")


def window_error(metric, output, target, params):
    if not len(target):
        raise ValueError("empty_reference_window")
    output, target = map(frames, pad_pair(output, target))
    ref_rms = frame_rms(target)
    if metric == "RAE":
        return np.abs(frame_rms(output) - ref_rms).sum() / max(EPS, ref_rms.sum())
    # Reference-active frames define the common mask for both signals.
    active = ref_rms > max(EPS, ref_rms.max() * 0.01)
    if not active.any():
        raise ValueError("silent_reference_window")
    output, target = output[active], target[active]
    if metric == "crest_factor":
        def crest(values):
            peak = np.maximum(EPS, np.abs(values).max(axis=1))
            return 20 * np.log10(peak / np.maximum(EPS, frame_rms(values)))
        return np.mean(np.abs(crest(output) - crest(target)))
    delta = spectral_feature(metric, output, params) - spectral_feature(metric, target, params)
    if metric == "log_spectral_distance":
        return np.mean(np.sqrt(np.mean(delta ** 2, axis=1)))
    return np.mean(np.abs(delta))


def decay_time(samples):
    if len(samples) < RATE // 4:
        raise ValueError("no_tail")
    energy = np.cumsum(np.square(samples.astype(float))[::-1])[::-1]
    if energy[0] < EPS:
        raise ValueError("silent_tail")
    db = 10 * np.log10(np.maximum(EPS, energy / energy[0]))
    indices = np.flatnonzero((db <= -5) & (db >= -25))[::48]
    if len(indices) < 20 or db.min() > -25:
        raise ValueError("insufficient_decay")
    time = indices / RATE
    slope = np.polyfit(time, db[indices], 1)[0]
    if np.corrcoef(time, db[indices])[0, 1] > -0.9 or slope >= 0:
        raise ValueError("unstable_decay")
    return -60 / slope


def echo_delay(source, output, region):
    source, output = pad_pair(segment(source, region)[::6], segment(output, region)[::6])
    if len(source) < 800:
        raise ValueError("short_echo_window")
    residual = output - source * np.dot(output, source) / max(EPS, np.dot(source, source))
    corr = signal.correlate(residual, source, method="fft")[len(source)-1:]
    lag = 400 + int(np.argmax(np.abs(corr[400:min(6401, len(corr))])))
    norm = np.linalg.norm(source[:-lag]) * np.linalg.norm(residual[lag:])
    if abs(corr[lag]) / max(EPS, norm) < 0.08:
        raise ValueError("no_detectable_echo")
    return lag / 8000


def measure(row, metric, source, gt, candidate):
    params = row["params"]
    output = decode(candidate)
    if metric == "RAE" and "gain" in params:
        n = round(params["seconds"] * RATE)
        original = rms(decode(source)[:n])
        if original <= EPS:
            raise ValueError("silent_source")
        return abs(rms(output[:n]) / original - params["gain"]) / params["gain"]
    target = decode(gt)
    if metric == "RDE":
        return abs(len(output) - len(target)) / len(target)
    if metric == "SI-SDR":
        return si_sdr(output, target, params.get("regions"))
    if metric == "decay_time":
        return np.mean([abs(decay_time(segment(output, r)) - decay_time(segment(target, r)))
                        for r in params["tails"]])
    if metric == "echo_delay":
        return 1000 * np.mean([abs(echo_delay(decode(source), output, e["region"]) - e["delay"])
                               for e in params["echoes"]])
    if "pieces" in params:
        return np.mean([window_error(metric, segment(output, p["region"]),
                                     segment(target, p["region"]), p["parameters"])
                        for p in params["pieces"]])
    return window_error(metric, output, target, params)
