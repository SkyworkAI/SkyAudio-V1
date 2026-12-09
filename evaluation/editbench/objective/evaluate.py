"""Evaluate candidate audio and GT on the frozen objective-metric sample set."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean
from subprocess import CalledProcessError

from inputs import manifest_predictions, needs_transcript, read_samples
from metrics import pitch, signal, text


@lru_cache(maxsize=8)
def audio_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def transcript(records, row_number, path):
    if row_number not in records:
        raise ValueError("missing_transcript")
    record = records[row_number]
    if "error" in record:
        raise ValueError(f"ASR: {record['error']}")
    if "sha256" in record and record["sha256"] != audio_hash(path):
        raise ValueError("transcript_audio_mismatch")
    return record


def measure(row, metric, root, candidate, reference_text, output_text):
    row_number = row["row_number"]
    source, gt = root / row["source"], root / row["gt"]
    if metric in {"CER", "WER"} or (metric == "RDE" and "source_text" in row["params"]):
        ref = transcript(reference_text, row_number, gt)
        hyp = transcript(output_text, row_number, candidate)
        if metric in {"CER", "WER"}:
            return text.text_error(metric, ref["text"], hyp["text"])
        expected = row["params"]["source_text"]
        seconds = text.speech_span(ref, expected)
        value = abs(text.speech_span(hyp, expected) - seconds) / seconds
    elif metric == "voiced_miss_rate" or (metric == "frame_pitch" and "semitones" in row["params"]):
        value = pitch.voice(metric, source, candidate, row["params"])
    elif metric == "frame_pitch":
        value = pitch.music_pitch(source, candidate, row["params"])
    elif metric == "beat_period":
        period = pitch.beat_period(gt)
        value = abs(pitch.beat_period(candidate) - period) / period
    else:
        value = signal.measure(row, metric, source, gt, candidate)
    if not math.isfinite(value):
        raise ValueError("nonfinite_score")
    return float(value), None, None


def average(records):
    if not records:
        return None
    if records[0]["metric"] in {"CER", "WER"}:
        return sum(r["edits"] for r in records) / sum(r["units"] for r in records)
    return mean(r["value"] for r in records)


def with_coverage(value, scored, eligible):
    display = "N/A" if value is None else f"{value:.6g}"
    return f"{display} ({scored}/{eligible})"


def tables(records, models, primary):
    groups = defaultdict(lambda: defaultdict(dict))
    for r in records:
        for scope in ("ALL", r["task"]):
            groups[scope, r["metric"]][r["model"]][r["row_number"]] = r
    summary, paired = [], []
    for (scope, metric), by_model in sorted(groups.items()):
        for model, by_row_number in by_model.items():
            valid = [r for r in by_row_number.values() if r["status"] == "ok"]
            eligible, scored = len(by_row_number), len(valid)
            value = average(valid)
            summary.append([scope, metric, model, eligible, scored, value, with_coverage(value, scored, eligible)])
        if primary is None:
            continue
        for other in models:
            if other == primary:
                continue
            left, right = by_model[primary], by_model[other]
            common = [u for u in left if left[u]["status"] == right[u]["status"] == "ok"]
            eligible, scored = len(left), len(common)
            primary_value = average([left[u] for u in common])
            other_value = average([right[u] for u in common])
            paired.append([scope, metric, primary, other, eligible, scored, primary_value, other_value,
                           with_coverage(primary_value, scored, eligible), with_coverage(other_value, scored, eligible)])
    return summary, paired


def write_csv(path, header, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True, help="Root of source and GT paths in the manifest")
    parser.add_argument("--candidates", required=True, type=Path,
                        help="Root containing one row-numbered audio directory per model")
    parser.add_argument("--models", required=True, nargs="+", help="Names of candidate directories")
    parser.add_argument("--transcripts", type=Path, help="Directory containing <model>.json from transcribe.py")
    parser.add_argument("--gt-transcripts", type=Path, help="Reference transcripts from transcribe.py --gt")
    parser.add_argument("--primary", help="Compute additional matched-row comparisons against this model")
    parser.add_argument("--rows", type=Path, help="Optional text file listing evaluation row numbers")
    parser.add_argument("--out", required=True, type=Path, help="New result directory")
    args = parser.parse_args()
    models = args.models
    if "GT" in models or len(set(models)) != len(models) or any(Path(k).name != k or k in {".",".."} for k in models):
        parser.error("Model names must be unique directory names; GT is reserved")
    if args.primary is not None and args.primary not in models:
        parser.error("--primary must occur in --models")
    if args.out.exists():
        parser.error("--out must be a new directory")
    rows = read_samples(args.manifest, args.rows)
    audio = {model: manifest_predictions(args.candidates / model, rows) for model in models}
    if any(needs_transcript(r) for r in rows) and not args.gt_transcripts:
        parser.error("Text and aligned-duration metrics require --gt-transcripts")
    texts = {"GT": json.loads(args.gt_transcripts.read_text()) if args.gt_transcripts else {}}
    for k in models:
        needed = any(needs_transcript(r) and r["row_number"] in audio[k] for r in rows)
        if needed and not args.transcripts:
            parser.error(f"Provide --transcripts for {k}; see transcribe.py")
        texts[k] = json.loads((args.transcripts / (k + ".json")).read_text()) if needed else {}
    if any(needs_transcript(row) for row in rows):
        # A missing ICU installation is an environment error, not a failed sample.
        text.icu_transliterator()
    records = []
    for index, row in enumerate(rows, 1):
        row_number = row["row_number"]
        target = args.audio_root / row["gt"]
        source = args.audio_root / row["source"]
        if not source.is_file() or not target.is_file():
            raise FileNotFoundError(f"Missing benchmark source or target for {row_number}")
        for metric in row["metrics"]:
            paths = {"GT": target, **{k: audio[k].get(row_number) for k in models}}
            for model, candidate in paths.items():
                value = edits = units = None
                status, reason = "missing_audio", ""
                if candidate is not None:
                    try:
                        value, edits, units = measure(row, metric, args.audio_root, candidate,
                                                       texts["GT"], texts[model])
                        status = "ok"
                    except (ValueError, RuntimeError, OSError, CalledProcessError) as error:
                        status, reason = "unscored", str(error)
                records.append(dict(row_number=row_number, task=row["task"], metric=metric, model=model,
                                    status=status, reason=reason, value=value, edits=edits, units=units))
        if index % 100 == 0:
            print(f"Scored {index}/{len(rows)} row numbers", flush=True)
    summary, paired = tables(records, models, args.primary)
    args.out.mkdir(parents=True)
    fields = ["row_number", "task", "metric", "model", "status", "reason", "value", "edits", "units"]
    write_csv(args.out / "scores.csv", fields, ([r[k] for k in fields] for r in records))
    write_csv(args.out / "summary.csv", ["task", "metric", "model", "eligible", "scored", "value", "value_with_coverage"], summary)
    if args.primary:
        write_csv(args.out / "paired.csv",
                  ["task", "metric", "primary", "other", "eligible", "paired", "primary_value", "other_value",
                   "primary_value_with_coverage", "other_value_with_coverage"], paired)
    print(f"{len(rows)} row numbers, {len(records)} detailed rows. Results in {args.out}")


if __name__ == "__main__":
    main()
