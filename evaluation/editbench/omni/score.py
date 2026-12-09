"""Evaluate a prepared manifest. One process owns one GPU and an optional shard."""

import argparse
import fcntl
import hashlib
import os
from pathlib import Path

from common import add_inputs, input_identity, digest, key, read_cases, read_rows, write_rows


def score_batch(cases, judge):
    from judge.rounds import rounds

    rows, flows, present = [], [], []
    for case in cases:
        row = dict(
            model=case["model"],
            row_number=case["row_number"],
            task=case["task_id"],
            E=case["e_category"],
            candidate_sha256=case.get("sha_candidate"),
        )
        rows.append(row)
        if case["candidate_audio"] is None:
            row.update(
                instruction_following=0,
                preservation=0,
                passed=0,
                score_origin="missing_output",
                reason="No prediction supplied",
            )
            continue
        for field, sha in (
            ("source_audio", "sha_original"),
            ("target_audio", "sha_gt"),
            ("candidate_audio", "sha_candidate"),
        ):
            expected = case.get(sha)
            if not expected and field != "candidate_audio":
                continue
            actual = digest(case[field])
            if field == "candidate_audio":
                row["candidate_sha256"] = actual
            if expected and actual != expected:
                raise ValueError(f"Audio hash mismatch: {key(case)}, {field}")
        present.append(row)
        flows.append(rounds(case, case["model"], Path(case["candidate_audio"])))
    if not flows:
        return rows
    steps = [next(flow) for flow in flows]
    for _ in range(2):
        answers = judge.generate(steps)
        steps = [flow.send(answer) for flow, answer in zip(flows, answers, strict=True)]
    for row, flow, answer in zip(present, flows, judge.generate(steps), strict=True):
        try:
            flow.send(answer)
        except StopIteration as finished:
            row.update(finished.value)
        else:
            raise RuntimeError("Unexpected fourth judge round")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_inputs(ap)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    a = ap.parse_args()
    if not 0 <= a.shard < a.shards or a.batch_size < 1:
        ap.error("Use 0 <= shard < shards and a positive batch size")
    cases = read_cases(a)
    a.out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parent
    files = [
        Path(__file__),
        root / "common.py",
        *sorted((root / "judge").glob("*.py")),
        *sorted((root / "judge").glob("*.json")),
    ]
    settings = dict(
        manifest=input_identity(a),
        weights=str(a.weights.resolve(strict=True)),
        batch_size=a.batch_size,
        code=hashlib.sha256("".join(map(digest, files)).encode()).hexdigest(),
    )
    # Workers must agree on input, checkpoint and implementation before sharing checkpoints.
    with (a.out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stamp = a.out / "settings.jsonl"
        if stamp.exists() and read_rows(stamp) != [settings]:
            raise ValueError("This output directory belongs to different inputs, weights or code")
        if not stamp.exists():
            write_rows(stamp, [settings])
    judge = None
    for batch, start in enumerate(range(0, len(cases), a.batch_size)):
        if batch % a.shards != a.shard:
            continue
        path = a.out / f"batch-{batch:06d}.jsonl"
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists():
                continue
            group = cases[start : start + a.batch_size]
            if judge is None and any(c["candidate_audio"] is not None for c in group):
                from judge.engine import Judge

                judge = Judge(str(a.weights.resolve()), a.batch_size)
            write_rows(path, score_batch(group, judge))
            print(f"{path.name}: {len(group)} records", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    main()
