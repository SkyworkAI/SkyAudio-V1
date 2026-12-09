"""Speech F0, music key shift and beat-period estimators."""
from functools import lru_cache

import librosa
import numpy as np
from .audio import decode

RATE = 22050
HOP = 256


@lru_cache(maxsize=4)
def speech_pitch(path, seconds):
    samples = decode(path, RATE)[:round(seconds * RATE)]
    return librosa.pyin(samples, fmin=50, fmax=1000, sr=RATE, frame_length=2048,
                        hop_length=round(RATE * 0.010))[0]


def voice(metric, source, candidate, params):
    target = speech_pitch(source, params["seconds"]) * 2 ** (params["semitones"] / 12)
    output = speech_pitch(candidate, params["seconds"])
    # A shorter output misses the remaining voiced reference frames.
    aligned = np.full(len(target), np.nan)
    count = min(len(target), len(output))
    aligned[:count] = output[:count]
    voiced = np.isfinite(target)
    valid = voiced & np.isfinite(aligned)
    if not voiced.any():
        raise ValueError("no_reference_voiced_frames")
    if metric == "voiced_miss_rate":
        return 1 - valid.sum() / voiced.sum()
    if not valid.any():
        raise ValueError("no_joint_voiced_frames")
    return np.mean(np.abs(12 * np.log2(aligned[valid] / target[valid])))


@lru_cache(maxsize=4)
def salience(path):
    spectrum = np.abs(librosa.cqt(decode(path, RATE), sr=RATE, hop_length=HOP,
                                   fmin=55, n_bins=300, bins_per_octave=60, tuning=0))
    spectrum = np.log1p(spectrum)
    return spectrum / (np.linalg.norm(spectrum, axis=0) + 1e-9)


def music_pitch(source, candidate, params):
    reference, output = salience(source), salience(candidate)
    n = min(reference.shape[1], output.shape[1])
    reference, output = reference[:, :n], output[:, :n]
    shifts = np.arange(-75, 76)
    center = reference[75:225]
    similarities = []
    for shift in shifts:
        other = output[75+shift:225+shift]
        norm = np.linalg.norm(center, axis=0) * np.linalg.norm(other, axis=0)
        similarities.append(np.sum(center * other, axis=0) / (norm + 1e-9))
    valid = (reference.max(axis=0) > 0) & (output.max(axis=0) > 0)
    if not valid.any():
        raise ValueError("no_joint_harmonic_frames")
    # 60 bins per octave gives 0.2 semitones per bin.
    estimate = shifts[np.argmax(similarities, axis=0)[valid]] / 5
    return np.mean(np.abs(estimate - 12 * np.log2(params["pitch_ratio"])))


@lru_cache(maxsize=4)
def beat_period(path):
    _, beats = librosa.beat.beat_track(y=decode(path, RATE), sr=RATE, hop_length=HOP)
    if len(beats) < 3:
        raise ValueError("insufficient_beats")
    return np.median(np.diff(beats)) * HOP / RATE
