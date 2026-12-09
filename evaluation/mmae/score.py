"""Score each rubric with the official MMAE judge and resume completed votes."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

from tqdm import tqdm

from eval.core.client import QwenOmniClient
from eval.core.data import build_audio_map, load_dataset, select_items
from eval.core.report import (
    append_jsonl,
    build_per_sample,
    build_taxonomy_report,
    write_json,
    write_jsonl,
)
from eval.core.rubric import extract_referenced_sources, parse_rubrics, score_one_rubric


def _valid_votes(row: dict[str, Any]) -> bool:
    votes = row["scores"]
    recorded = [attempt for attempt in row["attempts_detail"] if attempt["score"] is not None]
    if len(votes) != 3 or votes != [attempt["score"] for attempt in recorded]:
        return False
    for attempt in recorded:
        letters = {choice.split(".", 1)[0] for choice in attempt["choices"]}
        chosen = attempt["model_choice"]
        if chosen not in letters or attempt["score"] != int(chosen == attempt["right_letter"]):
            return False
    return row["score"] == int(sum(votes) >= 2)


def _read_results(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    deduplicated: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        deduplicated[(str(row["sample_id"]), str(row["rubric_id"]))] = row
    return list(deduplicated.values())


async def _score_sample(
    client: QwenOmniClient,
    sample_index: int,
    item: dict[str, Any],
    completed: set[tuple[str, str]],
    retries: int,
    max_attempts: int,
    timeout: float,
) -> list[dict[str, Any]]:
    sample_id = item["id"]
    if not item["_has_prediction"]:
        raise RuntimeError(f"Missing prediction for sample {sample_id}")
    audio_map = build_audio_map(item)
    rows: list[dict[str, Any]] = []
    for rubric in parse_rubrics(item):
        if (sample_id, rubric.rubric_id) in completed:
            continue
        referenced = extract_referenced_sources(rubric)
        rubric_audio_paths = [audio_map[source] for source in referenced if source in audio_map]
        rubric_audio_labels = [
            f"<audio {source}>" for source in referenced if source in audio_map
        ]
        base = {
            "sample_index": sample_index,
            "sample_id": sample_id,
            "complexity": item["complexity"],
            "modality": item["modality"],
            "operations": item["operations"],
            "has_prediction": True,
            "audio_map": {
                label: path
                for label, path in zip(rubric_audio_labels, rubric_audio_paths)
            },
        }
        result = await score_one_rubric(
            client,
            sample_id,
            rubric_audio_paths,
            rubric_audio_labels,
            rubric,
            retries=retries,
            max_attempts=max_attempts,
            timeout=timeout,
        )
        base.update(result)
        rows.append(base)
    return rows


async def run(args: argparse.Namespace) -> None:
    metadata = Path(args.metadata)
    predictions = Path(args.predictions)
    audio_root = Path(args.audio_root) if args.audio_root else None
    items = load_dataset(metadata, predictions, audio_root=audio_root)
    selected = select_items(items)
    missing_predictions = [item["id"] for _, item in selected if not item["_has_prediction"]]
    if missing_predictions:
        raise RuntimeError(
            f"Predictions are incomplete: {len(missing_predictions)} missing, "
            f"examples={missing_predictions[:10]}"
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.jsonl"
    existing_rows = _read_results(results_path)
    completed = {
        (str(row["sample_id"]), str(row["rubric_id"])) for row in existing_rows if _valid_votes(row)
    }
    total_rubrics = sum(len(parse_rubrics(item)) for _, item in selected)
    remaining_rubrics = sum(
        sum(
            (item["id"], rubric.rubric_id) not in completed
            for rubric in parse_rubrics(item)
        )
        for _, item in selected
    )
    print(
        f"loaded {len(selected)} samples, {total_rubrics} rubrics; "
        f"resuming with {remaining_rubrics} remaining",
        flush=True,
    )
    temporary_path = results_path.with_suffix(".jsonl.tmp")
    write_jsonl(temporary_path, existing_rows)
    os.replace(temporary_path, results_path)

    base_urls = [value.strip() for value in args.base_urls.split(",") if value.strip()]
    client = QwenOmniClient(
        base_urls=base_urls, model=args.model, timeout=args.timeout
    )
    semaphore = asyncio.Semaphore(max(1, args.concurrency))
    progress = tqdm(total=remaining_rubrics, desc="Scoring", unit="rubric")

    async def bounded(index: int, item: dict[str, Any]) -> None:
        async with semaphore:
            sample_rows = await _score_sample(
                client,
                index,
                item,
                completed,
                retries=3,
                max_attempts=args.max_attempts,
                timeout=args.timeout,
            )
        for row in sample_rows:
            append_jsonl(results_path, row)
            progress.update(1)

    tasks = [
        asyncio.create_task(bounded(index, item))
        for index, item in selected
    ]
    await asyncio.gather(*tasks)
    progress.close()

    all_rows = _read_results(results_path)
    all_rows.sort(key=lambda row: (row["sample_index"], row["rubric_id"]))
    write_jsonl(temporary_path, all_rows)
    os.replace(temporary_path, results_path)

    expected = {(str(item["id"]), str(rubric.rubric_id)) for _, item in selected for rubric in parse_rubrics(item)}
    actual = {(str(row["sample_id"]), str(row["rubric_id"])) for row in all_rows}
    if actual != expected:
        raise RuntimeError("Sample or rubric coverage mismatch")
    invalid = [row for row in all_rows if not _valid_votes(row)]
    if invalid:
        raise RuntimeError(f"{len(invalid)} rubrics have fewer than three valid votes. Rerun to resume.")

    per_sample = build_per_sample(all_rows)
    write_json(output_dir / "per_sample.json", per_sample)
    taxonomy = build_taxonomy_report(per_sample)
    write_json(output_dir / "taxonomy.json", taxonomy)
    if len(all_rows) != total_rubrics:
        raise RuntimeError(
            f"Scoring incomplete: expected {total_rubrics} rubric rows, "
            f"found {len(all_rows)}"
        )
    overall = taxonomy["overall"]
    print(
        f"Done: {len(all_rows)} rubrics across {overall['samples']} samples; "
        f"IFR={overall['instruction_following']:.4f}, "
        f"CR={overall['consistency']:.4f}, "
        f"EMR={overall['exact_match']:.4f}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--audio_root", default=None)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--max_attempts", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base_urls", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
