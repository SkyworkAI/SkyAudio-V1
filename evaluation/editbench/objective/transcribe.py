"""Generate whole-clip Qwen transcripts, including timestamps for speech-rate items."""
import argparse
import hashlib
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path

from inputs import manifest_predictions, needs_transcript, read_samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, help="Root of GT paths; required with --gt")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--candidate", type=Path, help="Directory of row-numbered audio")
    group.add_argument("--gt", action="store_true", help="Re-transcribe benchmark targets")
    parser.add_argument("--asr", required=True, help="ASR model directory or Hub ID")
    parser.add_argument("--aligner", required=True, help="Forced aligner directory or Hub ID")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=Path)
    parser.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()
    if args.batch_size < 1 or args.out.exists():
        parser.error("Use a positive batch size and a new output path")
    if args.gt and args.audio_root is None:
        parser.error("--gt requires --audio-root")
    rows = read_samples(args.manifest, args.rows)
    audio = manifest_predictions(args.candidate, rows) if args.candidate else {}
    jobs = []
    for row in rows:
        if not needs_transcript(row):
            continue
        row_number = row["row_number"]
        path = args.audio_root / row["gt"] if args.gt else audio.get(row_number)
        if path is not None:
            jobs.append((row_number, path, "source_text" in row["params"]))
    transcripts = {}
    if jobs:
        import torch
        from qwen_asr import Qwen3ASRModel
        model = Qwen3ASRModel.from_pretrained(
            args.asr, dtype=torch.bfloat16, device_map="cuda:0",
            max_inference_batch_size=args.batch_size, max_new_tokens=384,
            forced_aligner=args.aligner,
            forced_aligner_kwargs={"device_map": "cuda:0", "dtype": torch.bfloat16},
        )
        def recognize(batch, timed):
            try:
                output = model.transcribe(audio=[str(path) for _, path, _ in batch],
                                          return_time_stamps=timed)
                if len(output) != len(batch):
                    raise RuntimeError("ASR returned the wrong batch size")
            except Exception as error:
                if len(batch) == 1:
                    transcripts[batch[0][0]] = {"error": str(error)}
                else:
                    for job in batch:
                        recognize([job], timed)
                return
            for (row_number, path, _), item in zip(batch, output):
                record = {"text": item.text, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                if timed:
                    times = item.time_stamps.items if item.time_stamps else []
                    record["times"] = [asdict(t) if is_dataclass(t) else vars(t) for t in times]
                transcripts[row_number] = record
        for timed in (True, False):
            group_jobs = [job for job in jobs if job[2] == timed]
            for start in range(0, len(group_jobs), args.batch_size):
                recognize(group_jobs[start:start + args.batch_size], timed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as handle:
        json.dump(transcripts, handle, ensure_ascii=False)
    failed = sum("error" in record for record in transcripts.values())
    print(f"{len(transcripts)} transcripts, {failed} failed: {args.out}")
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
