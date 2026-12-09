"""Shared manifest and candidate audio conventions for the two command-line tools."""
import json
import re
from pathlib import Path

FORMATS = {".wav", ".flac", ".opus", ".ogg", ".mp3", ".m4a"}


def read_samples(manifest, row_number_file=None):
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    known = {row["row_number"] for row in rows}
    if len(known) != len(rows):
        raise ValueError("Duplicate row number in manifest")
    if row_number_file:
        selected = set(row_number_file.read_text().split())
        if not selected or selected - known:
            raise ValueError(f"Empty subset or unknown row numbers: {selected - known}")
        rows = [row for row in rows if row["row_number"] in selected]
    return rows


def candidate_audio(directory, *, total_rows=None):
    if not directory.is_dir():
        raise ValueError(f"Candidate directory does not exist: {directory}")
    result = {}
    for path in directory.iterdir():
        if path.suffix.lower() in FORMATS and path.is_file():
            if not re.fullmatch(r"[1-9][0-9]*", path.stem):
                raise ValueError(f"Invalid prediction filename {path.name!r}. Use the manifest's output_file "
                                 "(full CSV row numbers start at 1, without leading zeros).")
            if total_rows is not None and int(path.stem) > total_rows:
                raise ValueError(f"Prediction {path.name!r} exceeds the full CSV's {total_rows} rows. "
                                 "Use the manifest's output_file.")
            if path.stem in result:
                raise ValueError(f"Ambiguous candidate row number: {path.stem}")
            result[path.stem] = path
    return result


def manifest_predictions(directory, rows):
    # Older manifests have no full CSV size. Their largest selected row is not a valid upper bound.
    total_rows = rows[0].get("benchmark_size") if rows else None
    return candidate_audio(directory, total_rows=total_rows)


def needs_transcript(row):
    return "source_text" in row["params"] or bool({"CER", "WER"}.intersection(row["metrics"]))
