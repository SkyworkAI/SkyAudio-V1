"""Read the compact CSV and extract its recordings from the matching Parquet rows."""
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from pyarrow.parquet import ParquetFile


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def validate_asset(name, content):
    if Path(name).name != name or hashlib.sha256(content).hexdigest() != Path(name).stem:
        raise ValueError(f"Audio checksum mismatch: {name}")


def extract(dataset, cache, requested):
    cache.mkdir(parents=True, exist_ok=True)
    pending = {}
    seen = set()
    for number, fields in requested.items():
        for column, token, name in fields:
            if name in seen:
                continue
            seen.add(name)
            if Path(name).name != name:
                raise ValueError(f"Invalid audio filename: {name}")
            dest = cache / name
            if dest.exists():
                validate_asset(name, dest.read_bytes())
            else:
                pending.setdefault(number, []).append((column, token, name))
    if not pending:
        return
    # CSV record 1 is the first row of the first shard.
    start = 1
    for path in sorted((dataset / "full").glob("*.parquet")):
        shard = ParquetFile(path)
        for group in range(shard.num_row_groups):
            end = start + shard.metadata.row_group(group).num_rows
            group_rows = [n for n in range(start, end) if n in pending]
            if group_rows:
                columns = sorted({col for n in group_rows for col, _, _ in pending[n]})
                data = shard.read_row_group(group, columns=columns)
                for n in group_rows:
                    for col, token, name in pending.pop(n):
                        value = data[col][n - start].as_py()
                        audio = value[token] if token else value
                        if audio["path"] != name:
                            raise ValueError(f"CSV and Parquet differ at row {n}, {col}")
                        validate_asset(name, audio["bytes"])
                        with NamedTemporaryFile(dir=cache, delete=False) as tmp:
                            tmp.write(audio["bytes"])
                        Path(tmp.name).replace(cache / name)
            start = end
        if not pending:
            return
    raise ValueError(f"Missing audio for CSV rows {sorted(pending)}")
