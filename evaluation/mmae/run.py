"""Run MMAE audio editing and rubric evaluation."""

import argparse
import copy
import fcntl
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import quote

import httpx

from common import read_json, sha256, write_json
from download import DATASET_ID, download_audio, get_benchmark_repo, git_commit, official_audio_path, read_samples, required_audio, validate_audio
from infer import SkyAudioApi, run_stage
from prepare_requests import _user_turns, load_captions, load_overrides, prepare_stage

PACKAGE = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path, help="Directory for downloads and generated files")
    parser.add_argument("--benchmark-dir", type=Path, help="Existing MMAE repository")
    parser.add_argument("--benchmark-ref", default="65c06372aa3f4bfd5a6131be0078de10377200a0", help="Upstream repository commit")
    parser.add_argument("--audio-root", type=Path, help="Dataset directory containing wav/")
    parser.add_argument("--dataset-revision", help="Dataset revision")
    parser.add_argument("--limit", type=int, help="Use the first N samples")
    parser.add_argument("--stop-after", choices=("download", "inference", "score"), default="score")

    parser.add_argument("--outputs", type=Path, help="Score any editor's final recordings named by official MMAE ID")
    parser.add_argument("--skyaudio-base-url", default=os.getenv("SKYAUDIO_BASE_URL") or "https://api.mureka.cn",
                        choices=("https://api.mureka.ai", "https://api.mureka.cn"))
    parser.add_argument("--audio-base-url", help="Public mirror of --audio-root, with the same wav/ paths")
    parser.add_argument("--captions", type=Path, default=PACKAGE / "metadata" / "captions.jsonl", help="Adapted captions in JSONL format")
    parser.add_argument("--duration-overrides", type=Path, default=PACKAGE / "metadata" / "durations.json", help="Optional first-turn duration overrides")
    parser.add_argument("--poll-interval", default=5.0, type=float)
    parser.add_argument("--poll-timeout", default=5400.0, type=float, help="Maximum polling time per task in seconds")

    parser.add_argument("--judge-url", default=os.getenv("MMAE_JUDGE_URL") or "http://127.0.0.1:8000/v1", help="Comma-separated judge API base URLs including /v1")
    parser.add_argument("--judge-model", default=os.getenv("MMAE_JUDGE_MODEL") or "audio-judge")
    parser.add_argument("--judge-concurrency", default=32, type=int)
    parser.add_argument("--judge-max-attempts", default=10, type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.outputs and args.stop_after != "score":
        parser.error("--outputs scores existing audio; omit --stop-after")
    if args.outputs and not args.outputs.is_dir():
        parser.error(f"Output directory does not exist: {args.outputs}")
    if not args.outputs and args.stop_after != "download":
        if not os.getenv("SKYAUDIO_API_KEY"):
            parser.error("Set SKYAUDIO_API_KEY to generate audio, or pass --outputs to score existing recordings.")
        if args.audio_root and not args.audio_base_url:
            parser.error("For local input recordings, set --audio-base-url to their service-readable mirror.")
    if args.stop_after == "score" and not (args.judge_url and args.judge_model):
        parser.error("Set --judge-url and --judge-model")
    if min(args.poll_interval, args.poll_timeout, args.judge_concurrency) <= 0:
        parser.error("Polling intervals, timeouts and judge concurrency must be positive.")
    if args.judge_max_attempts < 3:
        parser.error("--judge-max-attempts must be at least three")
    return args


def record_contract(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"{path.name} has different inputs or settings. Use a fresh work directory.")
    else:
        write_json(path, value)


def prepare_data(args, work):
    benchmark = args.benchmark_dir.resolve() if args.benchmark_dir else get_benchmark_repo(work / "benchmark", args.benchmark_ref)
    source_meta = benchmark / "MMAE-meta.json"
    items = read_samples(benchmark, args.limit)
    raw_audio = args.audio_root.resolve() if args.audio_root else work / "dataset"
    files = required_audio(items)
    dataset_record = work / "dataset.json"
    if dataset_record.exists():
        previous = read_json(dataset_record)
        if args.dataset_revision and previous["dataset_revision"] != args.dataset_revision:
            raise ValueError("Dataset revision changed. Use a fresh work directory.")
        dataset_revision = previous["dataset_revision"]
    else:
        dataset_revision = args.dataset_revision
    if args.audio_root is None:
        if not dataset_record.exists() or any(not (raw_audio / name).is_file() for name in files):
            dataset_revision = download_audio(raw_audio, dataset_revision, files)
    validate_audio(raw_audio, files)
    record_contract(dataset_record, {
        "dataset_revision": dataset_revision,
        "benchmark_commit": git_commit(benchmark),
        "metadata_sha256": sha256(source_meta),
        "audio_origin": str(raw_audio),
        "samples": len(items),
    })
    print(f"Found {len(files)} audio files for {len(items)} samples", flush=True)
    return benchmark, raw_audio, items


def build_predictions(items, outputs):
    rows = copy.deepcopy(items)
    for row in rows:
        counts = Counter()
        for turn in row["messages"]:
            if turn["role"] != "user":
                continue
            for content in turn["content"]:
                if content["type"] == "audio":
                    path = official_audio_path(content["audio_url"])
                    content["audio_url"] = "./" * counts[path] + path
                    counts[path] += 1
        row["messages"].append({
            "role": "assistant",
            "content": [{"type": "audio", "audio_url": str(outputs[str(row["id"])])}],
        })
    return rows


def score(args, work, benchmark, audio_root, metadata, predictions):
    scores = work / "scores"
    scores.mkdir(exist_ok=True)
    record_contract(scores / "judge.json", {
        "judge_url": args.judge_url,
        "judge_model": args.judge_model,
        "metadata_sha256": sha256(metadata),
        "predictions_sha256": sha256(predictions),
        "evaluator": {path.name: sha256(path) for path in sorted((benchmark / "eval" / "core").glob("*.py"))},
    })
    env = {**os.environ, "PYTHONPATH": str(benchmark), "PYTHONDONTWRITEBYTECODE": "1"}
    subprocess.run([
        sys.executable, str(PACKAGE / "score.py"),
        "--metadata", str(metadata),
        "--audio_root", str(audio_root),
        "--predictions", str(predictions),
        "--output_dir", str(scores),
        "--base_urls", args.judge_url,
        "--model", args.judge_model,
        "--concurrency", str(args.judge_concurrency),
        "--max_attempts", str(args.judge_max_attempts),
    ], env=env, check=True)
    subprocess.run([
        sys.executable, str(PACKAGE / "summarize.py"),
        "--metadata", str(metadata), "--score-dir", str(scores),
    ], check=True)


def run(args, work):
    benchmark, audio_root, items = prepare_data(args, work)
    if args.stop_after == "download":
        print(f"Instructions and sample IDs: {benchmark / 'MMAE-meta.json'}")
        print(f"Input recordings: {audio_root / 'wav'}")
        return

    if args.outputs:
        wanted = {str(item["id"]) for item in items}
        files = {}
        for path in args.outputs.resolve().iterdir():
            if path.stem not in wanted or path.suffix.lower() not in {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus"}:
                continue
            if path.is_file():
                if path.stem in files:
                    raise ValueError(f"Duplicate final audio for {path.stem}")
                files[path.stem] = path
        missing = wanted - files.keys()
        if missing:
            raise ValueError(f"Missing final audio for {len(missing)} MMAE IDs, including {sorted(missing)[:3]}")
        metadata, predictions = work / "metadata.json", work / "predictions.json"
        record_contract(work / "output_hashes.json", {sid: sha256(path) for sid, path in files.items()})
        record_contract(metadata, items)
        record_contract(predictions, build_predictions(items, files))
        score(args, work, benchmark, audio_root, metadata, predictions)
        return

    captions = load_captions(args.captions, items)
    overrides = load_overrides(args.duration_overrides)
    turn_counts = {str(item["id"]): len(_user_turns(item["messages"])) for item in items}
    revision = read_json(work / "dataset.json")["dataset_revision"]
    audio_base = args.audio_base_url or f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{revision}"
    record_contract(work / "run.json", {
        "skyaudio_base_url": args.skyaudio_base_url,
        "audio_base_url": audio_base,
        "captions_sha256": sha256(args.captions),
        "duration_overrides_sha256": sha256(args.duration_overrides) if args.duration_overrides else None,
    })
    urls = {audio_root / name: audio_base.rstrip("/") + "/" + quote(name) for name in required_audio(items)}
    for (sid, turn), caption in captions.items():
        count = len(caption["references"])
        if not 1 <= count <= 4:
            raise ValueError(f"{sid}, turn {turn + 1}: expected one to four input recordings, got {count}")

    outputs, previous_outputs = {}, {}
    with httpx.Client(timeout=120) as client:
        api = SkyAudioApi(client, args.skyaudio_base_url, os.environ["SKYAUDIO_API_KEY"])
        for stage in range(max(turn_counts.values())):
            rows = prepare_stage(items, audio_root, stage, previous_outputs, captions, overrides)
            produced = run_stage(api, work, stage, rows, urls, args)
            previous_outputs = {row["source_sample_id"]: produced[row["sample_id"]] for row in rows}
            outputs.update(previous_outputs)
    if set(outputs) != set(turn_counts):
        raise RuntimeError("Missing final output for one or more samples")
    predictions, metadata = work / "predictions.json", work / "metadata.json"
    record_contract(metadata, items)
    record_contract(predictions, build_predictions(items, outputs))
    print(f"Generated audio for {len(items)} samples in {sum(turn_counts.values())} requests", flush=True)
    if args.stop_after == "score":
        score(args, work, benchmark, audio_root, metadata, predictions)


def main():
    args = parse_args()
    work = args.work_dir.resolve()
    if work == PACKAGE or PACKAGE in work.parents:
        raise SystemExit("Choose a work directory outside the evaluator directory")
    work.mkdir(parents=True, exist_ok=True)
    with (work / "pipeline.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another evaluation process is using this directory") from None
        run(args, work)


if __name__ == "__main__":
    main()
