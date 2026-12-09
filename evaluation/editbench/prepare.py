"""Prepare model inputs and scoring manifests from the compact benchmark CSV."""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

from audio_store import extract, rows
from objective.inputs import candidate_audio

ANNOTATIONS = Path(__file__).resolve().parent / "metadata"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["inputs", "omni", "objective"])
    for arg in ("dataset", "cache", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--snapshot", choices=["full", "omni", "metrics"])
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--rows", type=Path, help="One CSV record number per line, starting at 1")
    args = parser.parse_args()
    if args.snapshot and args.mode != "inputs":
        parser.error("--snapshot applies only to inputs")
    if args.mode == "omni" and not args.candidates:
        parser.error("--candidates is required in omni mode")
    if args.mode == "inputs" and args.candidates:
        parser.error("--candidates is only used for scoring")
    if args.out.exists():
        parser.error("Choose a new output manifest")
    with (args.dataset / "metadata/benchmark.csv").open(encoding="utf-8", newline="") as f:
        requests = dict(enumerate(csv.DictReader(f), 1))
    quantitative = args.mode == "objective" or args.snapshot == "metrics"
    specs = {int(r["row_number"]): r for r in rows(ANNOTATIONS / "measurements.jsonl")} if quantitative else {}
    if quantitative:
        selected = sorted(specs)
    else:
        selected = list(requests)
    if args.rows:
        wanted = [int(n) for n in args.rows.read_text().split()]
        if not wanted or len(set(wanted)) != len(wanted) or set(wanted) - set(selected):
            parser.error("Empty, duplicate or unknown row number in selection")
        selected = wanted
    if args.candidates:
        try:
            outputs = candidate_audio(args.candidates, total_rows=len(requests))
        except ValueError as error:
            parser.error(str(error))
        matched = sum(str(n) in outputs for n in selected)
        print(f"Prediction files: expected {len(selected)}, matched {matched}, missing {len(selected) - matched}.",
              file=sys.stderr)
    if args.mode == "omni":
        tasks = json.loads((ANNOTATIONS / "listening_tasks.json").read_text())
        profiles = json.loads((ANNOTATIONS / "acoustic_profiles.json").read_text())
        anchors = json.loads((ANNOTATIONS / "phrase_anchors.json").read_text())
    cache = args.cache.resolve()
    records, requested = [], {}
    for n in selected:
        row = requests[n]
        task = row["task_id"]
        fields = [(col, tok, name) for col in ("src_audio_path", "ref_audios")
                  for tok, name in json.loads(row[col]).items()]
        requested[n] = fields
        if args.mode == "inputs":
            slots = [dict(role="source" if col == "src_audio_path" else "reference",
                          token=tok, path=str(cache / name)) for col, tok, name in fields]
            record = dict(output_file=f"{n}.wav", task_id=task, edit_caption=row["edit_caption"], inputs=slots)
            duration = float(row["target_duration"])
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError(f"Invalid target_duration at CSV row {n}")
            record["target_duration"] = duration
            records.append(record)
            continue
        source, = [name for col, _, name in fields if col == "src_audio_path"]
        target = row["tar_audio_path"]
        fields.append(("tar_audio_path", None, target))
        if quantitative:
            records.append(dict(**specs[n], task=task, source=source, gt=target, benchmark_size=len(requests)))
        else:
            rule = tasks[task]
            candidate = outputs.get(str(n))
            records.append(dict(row_number=str(n), model=args.candidates.resolve().name, task_id=task,
                                e_category=rule["family"], instruction=row["edit_caption"],
                                task_name=rule["name"], task_rubric=rule["rubric"],
                                source_audio=str(cache / source), target_audio=str(cache / target),
                                candidate_audio=str(candidate.resolve()) if candidate else None,
                                acoustics=profiles.get(task, {}),
                                phrase_anchor=anchors.get(str(n))))
    extract(args.dataset, cache, requested)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        for r in records:
            stream.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
