"""Decode to mono and resample with the benchmark's polyphase filter."""
from functools import lru_cache
from math import gcd
import subprocess
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


@lru_cache(maxsize=6)
def decode(path, rate=48000):
    try:
        data, original_rate = sf.read(path, always_2d=True, dtype="float32")
        samples = data.mean(axis=1)
        if original_rate != rate:
            factor = gcd(original_rate, rate)
            samples = resample_poly(samples, rate // factor, original_rate // factor)
    except (RuntimeError, OSError):
        command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path),
                   "-ac", "1", "-ar", str(rate), "-f", "f32le", "pipe:1"]
        samples = np.frombuffer(subprocess.check_output(command), dtype="<f4")
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError("invalid_waveform")
    return samples


def pad_pair(left, right):
    length = max(len(left), len(right))
    return np.pad(left, (0, length-len(left))), np.pad(right, (0, length-len(right)))


def rms(samples):
    return np.sqrt(np.mean(np.square(samples, dtype=np.float64)))
