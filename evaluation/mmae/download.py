"""Download the official MMAE metadata and audio."""

import re
import subprocess
from pathlib import Path

from common import read_json

BENCHMARK_URL = "https://github.com/ddlBoJack/MMAE.git"
DATASET_ID = "BoJack/MMAE"
AUDIO_PATH = re.compile(r"wav/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
SAMPLE_ID = re.compile(r"[A-Za-z0-9_-]+")


def read_samples(benchmark_dir, limit):
    path = benchmark_dir / "MMAE-meta.json"
    items = read_json(path)
    if not isinstance(items, list) or not items:
        raise ValueError("Expected a nonempty array in MMAE-meta.json")
    ids = [str(item["id"]) for item in items]
    if len(ids) != len(set(ids)) or not all(SAMPLE_ID.fullmatch(sid) for sid in ids):
        raise ValueError("Duplicate or invalid MMAE sample IDs")
    return items[:limit]


def official_audio_path(value):
    value = str(value)
    if "/wav/" in value:
        value = "wav/" + value.split("/wav/", 1)[1]
    if not AUDIO_PATH.fullmatch(value) or {"..", "."}.intersection(value.split("/")):
        raise ValueError(f"Invalid MMAE audio path: {value!r}")
    return value


def required_audio(items):
    return sorted({
        official_audio_path(content["audio_url"])
        for item in items
        for message in item["messages"] if message["role"] == "user"
        for content in message["content"] if content["type"] == "audio"
    })


def get_benchmark_repo(path, ref):
    if not (path / ".git").is_dir():
        path.mkdir(parents=True, exist_ok=True)
        if any(path.iterdir()):
            raise ValueError("Directory already contains files. Set --benchmark-dir or use a fresh work directory.")
        subprocess.run(["git", "init", str(path)], check=True)
    git = ["git", "-C", str(path)]
    found = subprocess.run(git + ["rev-parse", "--verify", "HEAD"], capture_output=True)
    if found.returncode:
        subprocess.run(git + ["fetch", "--depth=1", BENCHMARK_URL, ref or "HEAD"], check=True)
        subprocess.run(git + ["checkout", "--detach", "FETCH_HEAD"], check=True)
    elif ref and found.stdout.decode().strip() != ref:
        raise ValueError("Local benchmark revision differs. Use a fresh work directory.")
    return path


def git_commit(path: Path):
    if not (path / ".git").exists():
        return None
    result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    return result.stdout.strip() if result.returncode == 0 else None


def download_audio(path, revision, paths):
    from huggingface_hub import HfApi, snapshot_download

    commit = revision or HfApi().dataset_info(DATASET_ID, token=False).sha
    snapshot_download(
        repo_id=DATASET_ID,
        repo_type="dataset",
        revision=commit,
        allow_patterns=paths,
        local_dir=path,
        max_workers=4,
        token=False,
    )
    return commit


def validate_audio(path, files):
    missing = [
        name for name in files
        if not (path / name).is_file() or (path / name).stat().st_size == 0
    ]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} audio files, including {missing[:5]}")
