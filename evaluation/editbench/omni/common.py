"""Manifest I/O shared by data preparation, listening and aggregation."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(stream.name, path)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def key(row):
    return row["model"], row["row_number"]


def add_inputs(parser):
    parser.add_argument(
        "--cases", type=Path, required=True, help="Existing JSONL of requested model/row pairs"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--missing", type=Path, help="Optional separate JSONL of ungenerated requests")
    mode.add_argument(
        "--gt", action="store_true", help="Use each reference as candidate; one input row per row number"
    )


def input_identity(args):
    return dict(cases=digest(args.cases), missing=digest(args.missing) if args.missing else None, gt=args.gt)


def read_cases(args):
    """Resolve relative audio next to the manifest and preserve the requested denominator."""
    rows = []
    base = args.cases.resolve().parent
    for raw in read_rows(args.cases):
        r = raw.copy()
        if args.gt:
            r.update(model="gt", candidate_audio=r["target_audio"], sha_candidate=r.get("sha_gt"))
        for field in ("row_number", "model", "task_id", "e_category"):
            if not isinstance(r.get(field), str) or not r[field].strip():
                raise ValueError(f"Missing {field} in {args.cases}")
        if "candidate_audio" not in r:
            raise ValueError(f"{key(r)}: use candidate_audio=null for an ungenerated request")
        if r["candidate_audio"] is None:
            if r.get("sha_candidate"):
                raise ValueError(f"{key(r)}: a missing output cannot have a candidate checksum")
            r["sha_candidate"] = None
        else:
            for field in (
                "instruction",
                "task_name",
                "task_rubric",
                "source_audio",
                "target_audio",
                "candidate_audio",
            ):
                if not isinstance(r.get(field), str) or not r[field].strip():
                    raise ValueError(f"{key(r)}: missing {field}")
            for field in ("source_audio", "target_audio", "candidate_audio"):
                r[field] = str(base / r[field])
        rows.append(r)
    if args.missing:
        for raw in read_rows(args.missing):
            if raw.get("candidate_audio") or raw.get("candidate_sha256") or raw.get("sha_candidate"):
                raise ValueError("A missing-output record points to a candidate")
            r = dict(
                row_number=raw["row_number"],
                model=raw["model"],
                task_id=raw.get("task_id") or raw.get("task"),
                e_category=raw.get("e_category") or raw.get("E"),
                candidate_audio=None,
                sha_candidate=None,
            )
            if not all(
                isinstance(r[k], str) and r[k].strip() for k in ("model", "row_number", "task_id", "e_category")
            ):
                raise ValueError("Missing model, row_number, task or family in missing-output list")
            rows.append(r)
    if not rows or len({key(r) for r in rows}) != len(rows):
        raise ValueError("Expected a nonempty list of unique (model, row_number) pairs")
    return rows
