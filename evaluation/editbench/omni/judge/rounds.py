"""Three independent Qwen requests per recording; observations are retained for audit."""

import json
import math
import subprocess
import numpy as np
from .prompts import LABELS, PROMPTS, SCORE_SCHEMA, render
from .acoustic import acoustic


def decode(path):
    data = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "pipe:1",
        ]
    )
    x = np.frombuffer(data, dtype="<f4")
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Empty or invalid decoded audio")
    return x


def observation_limit(audio):
    return min(4096, max(1024, 512 + math.ceil(len(audio) / 16000) * 24))


def finish(answer):
    result = json.loads(answer)
    if not isinstance(result, dict) or set(result) != set(SCORE_SCHEMA["required"]):
        raise ValueError("Expected the four English protocol fields")
    for key in ("instruction_following", "preservation"):
        if type(result[key]) is not int or not 0 <= result[key] <= 5:
            raise ValueError("Invalid " + key)
    for key in ("edit_evidence", "preservation_evidence"):
        if not isinstance(result[key], str) or not result[key].strip():
            raise ValueError("Missing " + key)
    return result


def rounds(c, model, path):
    """Yield (prompt, labeled audio, token budget, JSON schema) for each round."""
    source, target = c["source_audio"], c["target_audio"]
    s, y, g = map(decode, (source, path, target))
    item = (c["row_number"], model, c, s, y, g, (str(path), str(source), str(target)))
    edited = [(LABELS["edited"], y)]
    original = [(LABELS["original"], s)]
    values = {"raw_editing_instruction": c["instruction"], "task_criteria_en": c["task_rubric"]}
    obs = yield PROMPTS["edited"], edited, observation_limit(y), None
    baseline = yield render("original", values), original, observation_limit(s), None
    if not obs.strip() or not baseline.strip():
        raise ValueError("Empty listening observation for " + c["row_number"])
    issues, location, changes = acoustic(item)
    evidence = dict(
        flags=issues, location=location or "No reliable local measurement supplied.", measurements=changes
    )
    values.update(
        edited_audio_observation_en=obs,
        original_audio_observation_en=baseline,
        acoustic_evidence_en=json.dumps(evidence, ensure_ascii=False, allow_nan=False),
    )
    tracks = edited + original
    if not issues:
        tracks.append((LABELS["reference"], g))
    answer = yield render("joint", values), tracks, 1280, SCORE_SCHEMA
    result = finish(answer)
    reason = "Edit: " + result["edit_evidence"] + "\nPreservation: " + result["preservation_evidence"]
    return dict(
        **result,
        passed=int(min(result["instruction_following"], result["preservation"]) >= 4),
        stage="scored",
        reason=reason,
        score_evidence=reason,
        score_origin="omni",
        edited_observation=obs,
        original_observation=baseline,
        acoustic_evidence=values["acoustic_evidence_en"],
        final_audio_roles=json.dumps([label for label, _ in tracks], ensure_ascii=False),
    )
