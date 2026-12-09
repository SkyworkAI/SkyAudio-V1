"""Prepare inference requests from MMAE turns and audio references."""

import functools
import hashlib
import math
import re
import subprocess
import wave
from pathlib import Path
from typing import Any

from common import read_json, read_rows, sha256
from download import official_audio_path

_REF_PATTERN = re.compile(r"<\|ref_audio_(\d+)\|>")


_OUTPUT_SPAN_PATTERN = re.compile(r"<audio\s+output\[([0-9.]+)s:([0-9.]+)s\]>")


_EDITED_AUDIO_PATTERN = re.compile(
    r"\boutput\s+(?:the\s+)?(?:edited\s+)?audio\s*([1-9])\b",
    re.IGNORECASE,
)


_CONCATENATION_PATTERN = re.compile(
    r"\b(?:append|concatenat(?:e|ion)|splice|connect|join|transition|"
    r"followed\s+by|before\s+the\s+first|after\s+the\s+first|"
    r"before\s+the\s+second|after\s+the\s+second)\b",
    re.IGNORECASE,
)


def _duration_seconds(path: Path) -> float:
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as audio:
                rate = audio.getframerate()
                if rate <= 0:
                    raise ValueError(f"Invalid WAV sample rate: {path}")
                return audio.getnframes() / rate
        except wave.Error:
            pass  # ffprobe also supports extensible WAV headers.


    process = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        check=False,
        text=True,
    )
    if process.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {process.stderr.strip()}")
    duration = float(process.stdout.strip())
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Invalid duration for {path}: {duration}")
    return duration


def _user_turns(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = []
    for message_index, message in enumerate(messages):
        if message.get("role") != "user":
            continue
        texts: list[str] = []
        audio_urls: list[str] = []
        for content in message.get("content", []):
            if content.get("type") == "text":
                text = str(content.get("text") or "").strip()
                if text:
                    texts.append(text)
            elif content.get("type") == "audio":
                audio_urls.append(str(content.get("audio_url") or ""))
        if not texts and not audio_urls:
            continue
        turns.append(
            {
                "message_index": message_index,
                "text": "\n".join(texts),
                "audio_urls": audio_urls,
            }
        )
    return turns


def _rubric_output_end(item: dict[str, Any]) -> float:
    end = 0.0
    for rubric in item.get("rubrics") or []:
        for _, match_end in _OUTPUT_SPAN_PATTERN.findall(str(rubric.get("question") or "")):
            end = max(end, float(match_end))
    return end


def _target_duration(
    durations: list[float],
    paths: list[Path],
    instruction: str,
    complexity: str,
    rubric_output_end: float,
    duration_mode: str,
) -> tuple[float, str, str]:
    if duration_mode == "first":
        return durations[0], "source_first", "first source audio"
    if duration_mode == "max":
        return max(durations), "source_max", "longest source audio"
    if duration_mode == "sum":
        return sum(durations), "source_sum", "sum of source audio durations"
    if duration_mode == "rubric-max":
        if rubric_output_end <= 0:
            raise ValueError("rubric-max requires at least one timed output rubric")
        return rubric_output_end, "rubric_output_end", "maximum rubric output timestamp"
    if duration_mode != "auto":
        raise ValueError(f"Unsupported duration mode: {duration_mode}")

    edited_audio = _EDITED_AUDIO_PATTERN.search(instruction)
    if edited_audio is not None:
        index = int(edited_audio.group(1)) - 1
        if index >= len(durations):
            raise ValueError(
                f"Instruction names audio{index + 1}, but only {len(durations)} inputs exist"
            )
        return (
            durations[index],
            f"edited_audio_{index + 1}",
            f"instruction explicitly requests edited audio{index + 1}",
        )

    distinct_paths = {path.resolve() for path in paths}
    if complexity == "multi-audio" and len(distinct_paths) > 1:
        if _CONCATENATION_PATTERN.search(instruction):
            return (
                sum(durations),
                "source_sum",
                "concatenation/transition task uses the sum of input durations",
            )
        if rubric_output_end > durations[0] + 0.1:
            return (
                rubric_output_end,
                "rubric_output_end",
                "rubric timestamps require output longer than the first input",
            )

    return durations[0], "source_first", "first source audio"


def _output_name(sample_id: str, turn_index: int, turn_count: int) -> str:
    if turn_index == turn_count - 1:
        return sample_id
    return f"{sample_id}__turn{turn_index + 1}"


AUDIO_MARKER = re.compile(r"<\|audio:(\d+)\|>")
SOURCE_ROLES = {"edit_source", "current_turn_generated_output", "previous_generated_output"}


def load_captions(path, items):
    rows = {}
    selected = {str(item["id"]): _user_turns(item["messages"]) for item in items}
    for row in read_rows(path):
        sid = str(row["sample_id"])
        if sid not in selected:
            continue
        turn = int(row["turn_index"])
        key = sid, turn
        if key in rows or not 0 <= turn < len(selected[sid]):
            raise ValueError(f"Invalid or duplicate caption turn: {key}")
        if "original_caption" in row and row["original_caption"].strip() != selected[sid][turn]["text"]:
            raise ValueError(f"Original instruction mismatch: {key}")
        rows[key] = row
    expected = {(sid, turn) for sid, turns in selected.items() for turn in range(len(turns))}
    if rows.keys() != expected:
        raise ValueError(f"Missing captions for selected turns: {sorted(expected - rows.keys())[:5]}")
    return rows


def load_overrides(path):
    if path is None:
        return {}
    data = read_json(path)
    return data.get("policies", data)


@functools.lru_cache(maxsize=None)
def duration_seconds(path):
    return _duration_seconds(path)


def adapted_references(row, root, previous, allowed):
    paths, roles = [], []
    for index, ref in enumerate(row["references"]):
        role = ref.get("role") or ("edit_source" if index == 0 else "audio_ref")
        if previous is not None and index == 0:
            paths.append(previous)
            roles.append("edit_source")
            continue
        local = root / official_audio_path(ref.get("original_url") or ref["path"])
        if local not in allowed:
            raise ValueError(f"Caption references audio outside this sample: {row['sample_id']}")
        paths.append(local)
        roles.append("edit_source" if role in SOURCE_ROLES else "audio_ref")
    return paths, roles


def duration_order_for_first_turn(paths, turns, root):
    pending = list(paths)
    ordered = []
    for url in dict.fromkeys(turns[0]["audio_urls"]):
        path = root / official_audio_path(url)
        if path in pending:
            ordered.append(path)
            pending.remove(path)
    return ordered + pending


def prepare_stage(items, root, stage, previous_outputs, captions, overrides):
    rows = []
    for item in items:
        sid = str(item["id"])
        turns = _user_turns(item["messages"])
        if not turns or not turns[0]["audio_urls"]:
            raise ValueError(f"Missing first-turn audio for {sid}")
        if stage >= len(turns):
            continue
        text = turns[stage]["text"]
        previous = previous_outputs[sid] if stage else None
        adapted = captions[sid, stage]
        allowed = {root / official_audio_path(url) for turn in turns for url in turn["audio_urls"]}
        paths, roles = adapted_references(adapted, root, previous, allowed)
        caption = adapted["rendered_caption"].strip()
        caption = _REF_PATTERN.sub(lambda match: f"<|audio:{int(match[1]) + 1}|>", caption)
        markers = [int(value) for value in AUDIO_MARKER.findall(caption)]
        if not paths or sorted(markers) != list(range(1, len(paths) + 1)):
            raise ValueError(f"Audio markers do not match the references: {sid}, turn {stage + 1}")
        if roles.count("edit_source") > 1 or (stage and paths[0] != previous):
            raise ValueError(f"Invalid edit source: {sid}, turn {stage + 1}")
        duration_paths = paths if stage else duration_order_for_first_turn(paths, turns, root)
        duration, mode, _ = _target_duration(
            [duration_seconds(path) for path in duration_paths],
            duration_paths,
            text,
            item.get("complexity", ""),
            _rubric_output_end(item),
            "auto",
        )
        if not stage and sid in overrides:
            override = overrides[sid]
            if isinstance(override, dict):
                if "caption_sha256" in override and override["caption_sha256"] != hashlib.sha256(caption.encode()).hexdigest():
                    raise ValueError(f"Duration override does not match the caption: {sid}")
                if "source_sha256" in override and override["source_sha256"] != sha256(paths[roles.index("edit_source")]):
                    raise ValueError(f"Duration override does not match the source: {sid}")
                override = override["duration_seconds"]
            duration, mode = float(override), "explicit_override"
        if not 1 <= duration <= 60:
            raise ValueError(f"Requested duration is outside the supported 1–60 s range: {sid}, turn {stage + 1}, {duration}")
        rows.append({
            "sample_id": _output_name(sid, stage, len(turns)),
            "source_sample_id": sid,
            "caption": caption,
            "ref_audio_paths": [str(path) for path in paths],
            "ref_types": roles,
            "duration": duration,
            "duration_mode": mode,
        })
    return rows
