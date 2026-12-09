import numpy as np


def levels(x):
    v = np.asarray(x, dtype=np.float64)
    if not v.size or not np.isfinite(v).all():
        raise ValueError("empty or nonfinite waveform")
    ac = v - v.mean()
    energy = float(np.dot(ac, ac))
    prefix = (len(ac) // 320) * 320
    frames = np.sum(ac[:prefix].reshape(-1, 320) ** 2, axis=1) / 320 if prefix else []
    if prefix < len(ac):
        frames = np.append(frames, np.mean(ac[prefix:] ** 2))
    db = lambda power: round(10 * float(np.log10(max(1e-20, power))), 3)
    return {
        "ac_rms": db(energy / len(v)),
        "loudest_20ms": db(max(frames)),
        "constant": bool(v.max() == v.min()),
        "seconds": len(v) / 16000,
    }
