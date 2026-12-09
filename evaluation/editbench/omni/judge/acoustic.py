"""Route each recording through the same ordered acoustic checks used for listening."""

from .waveform import guard, measure
from .spectral import evaluate
from .material import material_veto
from .signal_null import finalize
from .quiet_evidence import finish
from .codec_guard import finish_codec
from .eq import respect_requested_eq
from .temporal_evidence import check_location
from .speech import retained_quote
from .measurements import features


def acoustic(item):
    row_number, model, c, s, y, g, paths = item
    facts = measure(c, s, y, g, paths)
    # These checks select evidence and attachment roles. Only the two model scores determine the vote.
    stage = guard(c, s, y, g, facts)
    status = {"pass": stage is None, "facts_YSG": facts, "attribute": c.get("acoustics", {}).get("attribute")}
    reason, measurements = evaluate(item, status)
    if stage is None and reason is None:
        reason, material = material_veto(item)
        measurements.update(material)
    status.update(accepted=stage is None and reason is None, measurements=measurements)
    status = finalize(item, status)
    status = finish(item, status)
    status = respect_requested_eq(finish_codec(item, status))
    location = check_location(item) if status["accepted"] else None
    issues = [
        flag
        for flag in (
            stage,
            reason,
            status.get("extra_veto"),
            status.get("low_level_veto"),
            status.get("codec_veto"),
        )
        if flag
    ]
    if location and location["status"] == "wrong_edit_location":
        issues.append("wrong_edit_location")
    if not issues and retained_quote(item):
        issues = ["required_speech_replacement_is_original"]
    evidence = features(item, facts)
    evidence["whole_recording_measurements"] = dict(zip(("edited", "original", "reference"), facts))
    if any("right_minus_left_db" in f for f in facts):
        evidence["channel_measurement_scope"] = (
            "Right minus left level in dB for five successive equal-duration blocks "
            "of each native-channel recording. Positive means louder on the right."
        )
    evidence["measurement_scope"] = (
        "Whole-recording unless an interval or block is specified. "
        "Missing measurements are unmeasured, not evidence of a match."
    )
    return issues, location, evidence
