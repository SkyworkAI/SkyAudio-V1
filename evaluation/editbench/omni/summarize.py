"""Refuse partial/duplicate results; compute micro-averages over requested model/row pairs."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from common import add_inputs, input_identity, key, read_cases, read_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_inputs(ap)
    for name in ("scores", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    a = ap.parse_args()
    expected = {key(v): v for v in read_cases(a)}
    if read_rows(a.scores / "settings.jsonl")[0]["manifest"] != input_identity(a):
        raise ValueError("Manifest differs from the scored manifest")
    rows = []
    for part in sorted(a.scores.glob("batch-*.jsonl")):
        for row in read_rows(part):
            case = expected.pop(key(row))
            scores = [row[k] for k in ("instruction_following", "preservation")]
            if not all(type(v) is int and 0 <= v <= 5 for v in scores) or row["passed"] != int(
                min(scores) >= 4
            ):
                raise ValueError(f"Invalid score: {key(row)}")
            missing = case["candidate_audio"] is None
            if (row["task"], row["E"]) != (case["task_id"], case["e_category"]):
                raise ValueError(f"Case mismatch: {key(row)}")
            if case.get("sha_candidate") and row["candidate_sha256"] != case["sha_candidate"]:
                raise ValueError(f"Case mismatch: {key(row)}")
            if row["score_origin"] != ("missing_output" if missing else "omni") or (
                missing and scores != [0, 0]
            ):
                raise ValueError(f"Invalid origin: {key(row)}")
            rows.append(row)
    if expected:
        raise ValueError(f"Still waiting for {len(expected)} requested pairs")
    a.out.mkdir(parents=True, exist_ok=True)

    def save(name, data):
        fields = list(dict.fromkeys(k for row in data for k in row))
        with (a.out / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(data)

    save("per_sample.csv", sorted(rows, key=key))
    for name, fields in (
        ("by_model", ["model"]),
        ("by_family", ["model", "E"]),
        ("by_task", ["model", "task", "E"]),
    ):
        groups = defaultdict(list)
        for row in rows:
            groups[tuple(row[f] for f in fields)].append(row)
        table = []
        for names, group in sorted(groups.items()):
            n = len(group)
            hits = sum(r["passed"] for r in group)
            table.append(
                dict(
                    zip(fields, names),
                    n=n,
                    scored=sum(r["score_origin"] == "omni" for r in group),
                    passed=hits,
                    pass_pct=f"{100 * hits / n:.2f}",
                    **{
                        k: f"{sum(r[k] for r in group) / n:.4f}"
                        for k in ("instruction_following", "preservation")
                    },
                )
            )
        save(name + ".csv", table)


if __name__ == "__main__":
    main()
