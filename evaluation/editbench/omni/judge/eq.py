def respect_requested_eq(row):
    # A small waveform residual can still implement a clear requested EQ change.
    # Only the codec flag can be cleared here.
    if not row.get("codec_veto") or row["attribute"] not in ("brighter", "warmer"):
        return row
    fy, fs, fg = row["facts_YSG"]
    sign = 1 if row["attribute"] == "brighter" else -1
    key = "high_low_energy_db"
    if sign * (fy[key] - fs[key]) < 2.0 or sign * (fg[key] - fs[key]) < 2.0:
        return row
    return dict(
        row, accepted=True, codec_veto=None, correct_direction_eq_db=round(sign * (fy[key] - fs[key]), 2)
    )
