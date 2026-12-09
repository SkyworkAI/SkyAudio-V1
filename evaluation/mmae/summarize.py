"""Summarize MMAE score outputs in the structure of the paper's Table 2."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _aggregate(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if_scores = [
        float(sample["instruction_following"])
        for sample in samples
        if sample.get("instruction_following") is not None
    ]
    cr_scores = [
        float(sample["consistency"])
        for sample in samples
        if sample.get("consistency") is not None
    ]
    return {
        "samples": len(samples),
        "ifr": _mean(if_scores),
        "cr": _mean(cr_scores),
        "emr": _mean([float(sample["exact_match"]) for sample in samples]),
    }


def _pct(value: float | None) -> float | None:
    return None if value is None else round(value * 100, 2)


def _format_metrics(row: dict[str, Any]) -> str:
    values = [_pct(row[key]) for key in ("ifr", "cr", "emr")]
    return " | ".join("N/A" if value is None else f"{value:.2f}" for value in values)


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "| Group | Samples | IFR | CR | EMR |",
        "|---|---:|---:|---:|---:|",
    ]
    sections = [
        ("Overall", report["overall"]),
        ("Single", report["complexity"]["single"]),
        ("Multiple", report["complexity"]["multiple"]),
        ("Sound", report["single_modality"]["sound"]),
        ("Music", report["single_modality"]["music"]),
        ("Speech", report["single_modality"]["speech"]),
        (
            "Sound-Music",
            report["mixed_modality"]["sound-music"],
        ),
        (
            "Sound-Speech",
            report["mixed_modality"]["sound-speech"],
        ),
        (
            "Music-Speech",
            report["mixed_modality"]["music-speech"],
        ),
        (
            "Sound-Music-Speech",
            report["mixed_modality"]["sound-music-speech"],
        ),
    ]
    for label, row in sections:
        lines.append(f"| {label} | {row['samples']} | {_format_metrics(row)} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-dir", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    output_dir = args.output_dir or args.score_dir
    metadata = _read_json(args.metadata)
    per_sample = _read_json(args.score_dir / "per_sample.json")
    results = _read_jsonl(args.score_dir / "results.jsonl")

    expected_samples = {str(item["id"]) for item in metadata}
    actual_samples = {str(item["sample_id"]) for item in per_sample}
    expected_rubrics = sum(len(item.get("rubrics") or []) for item in metadata)
    if actual_samples != expected_samples:
        raise RuntimeError(
            f"Sample coverage mismatch: missing={len(expected_samples - actual_samples)} "
            f"unexpected={len(actual_samples - expected_samples)}"
        )
    if len(results) != expected_rubrics:
        raise RuntimeError(
            f"Rubric coverage mismatch: expected={expected_rubrics} actual={len(results)}"
        )

    missing_predictions = sum(not bool(row.get("has_prediction")) for row in per_sample)
    invalid_judgments = sum(bool(row.get("errors")) for row in results)
    incomplete_votes = sum(len(row.get("scores") or []) < 3 for row in results)
    judge_failed = sum(not bool(row.get("scores")) for row in results)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in per_sample:
        grouped[str(sample["complexity"])].append(sample)
        grouped[f"modality:{sample['modality']}"].append(sample)

    multiple = [
        sample for sample in per_sample if sample["complexity"] != "single"
    ]
    complexity = {
        "single": _aggregate(grouped["single"]),
        "multiple": _aggregate(multiple),
    }
    single_modality = {
        modality: _aggregate(grouped[f"modality:{modality}"])
        for modality in ("sound", "music", "speech")
    }
    mixed_modality = {
        modality: _aggregate(grouped[f"modality:{modality}"])
        for modality in (
            "sound-music",
            "sound-speech",
            "music-speech",
            "sound-music-speech",
        )
    }

    report = {
        "overall": _aggregate(per_sample),
        "complexity": complexity,
        "single_modality": single_modality,
        "mixed_modality": mixed_modality,
        "evaluation_health": {
            "samples": len(per_sample),
            "rubrics": len(results),
            "missing_predictions": missing_predictions,
            "invalid_judgments": invalid_judgments,
            "incomplete_votes": incomplete_votes,
            "judge_failed": judge_failed,
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "table2_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    markdown = _markdown(report)
    (output_dir / "table2_report.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(json.dumps(report["evaluation_health"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
