import numpy as np
from .spectral import estimate_pitch


def features(it, fs):
    row_number, k, c, s, y, g, paths = it
    fy, ss, gg = fs

    def diff(f, src, x):
        out = {
            "source_to_output_duration": round(len(s) / len(x), 3),
            "level_delta_db": round(f["rms_dbfs"] - src["rms_dbfs"], 1),
            "high_low_delta_db": round(f["high_low_energy_db"] - src["high_low_energy_db"], 1),
        }
        if len(s) == len(x):
            n = len(s) // 160
            if n:
                v = (x[: 160 * n].astype("float64") - s[: 160 * n]).reshape(n, 160)
                eng = np.mean(v * v, axis=1)
                q = int(eng.argmax())
                if eng[q] > 1e-7:
                    out["largest_10ms_difference_seconds"] = round((q + 0.5) / 100, 3)
                    out["difference_to_source_energy_db"] = round(
                        float(
                            10
                            * np.log10(
                                eng[q]
                                / max(1e-15, np.mean(s[q * 160 : q * 160 + 160].astype("float64") ** 2))
                            )
                        ),
                        1,
                    )
        if c.get("acoustics", {}).get("attribute") == "pitch_ratio":
            shift, conf, _ = estimate_pitch(s, x)
            out.update(estimated_shift_semitones=round(shift, 2), similarity=round(conf, 3))
        return out

    return dict(candidate_vs_source=diff(fy, ss, y), target_vs_source=diff(gg, ss, g))
