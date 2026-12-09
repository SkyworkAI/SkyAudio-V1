"""Generate MMAE edits through the SkyAudio asynchronous audio API."""

import hashlib
import math
import subprocess
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from common import canonical_json, read_json, sha256, write_json
from prepare_requests import AUDIO_MARKER, _duration_seconds


def make_request(row, urls):
    prompt = AUDIO_MARKER.sub(lambda match: f"audio {match[1]}", row["caption"]).strip()
    if not 0 < len(prompt) <= 10000:
        raise ValueError("SkyAudio requires 1 to 10,000 characters of text")
    content = [{"type": "text", "text": prompt}]
    for path, role in zip(row["ref_audio_paths"], row["ref_types"], strict=True):
        url = urls[Path(path)]
        if urlsplit(url).scheme not in {"http", "https"} or not urlsplit(url).hostname:
            raise ValueError("Expected a service-readable audio URL")
        content.append({
            "type": "audio_url",
            "role": {"edit_source": "base_audio", "audio_ref": "reference_audio"}[role],
            "audio_url": {"url": url},
        })
    seconds = max(1, math.floor(row["duration"] + 0.5))
    return {"content": content, "duration": seconds, "prompt_optimizer": False}


class SkyAudioApi:
    def __init__(self, client, endpoint, key):
        self.client = client
        self.endpoint = endpoint.rstrip("/")
        self.headers = {"Authorization": f"Bearer {key}"}

    def submit(self, payload):
        response = self.client.post(self.endpoint + "/v1/audio/t2a-generate", headers=self.headers, json=payload)
        response.raise_for_status()
        task_id = response.json()["id"]
        if type(task_id) is not int or task_id <= 0:
            raise ValueError("SkyAudio returned an invalid task ID")
        return task_id

    def wait(self, task_id, interval, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            response = self.client.get(f"{self.endpoint}/v1/audio/query/{task_id}", headers=self.headers)
            if response.status_code == 429 or response.status_code >= 500:
                time.sleep(interval)
                continue
            response.raise_for_status()
            result = response.json()
            if result["id"] != task_id:
                raise ValueError("SkyAudio returned a different task ID")
            if result["status"] == "succeeded":
                url = result["url"]
                if urlsplit(url).scheme != "https" or not urlsplit(url).hostname:
                    raise ValueError("Missing HTTPS audio URL in the completed task")
                return url
            if result["status"] not in {"running", "queued"}:
                raise RuntimeError(f"SkyAudio task {task_id}: {result['status']} "
                                   f"({result.get('failed_reason')}, trace {result.get('trace_id')})")
            time.sleep(interval)
        raise TimeoutError(f"Task {task_id} is still pending. Repeat the command to resume polling.")


def generate_one(api, folder, row, payload, args):
    sid = row["sample_id"]
    receipt = folder / f"{sid}.json"
    output = folder / f"{sid}.wav"
    digest = hashlib.sha256(canonical_json(payload)).hexdigest()
    record = read_json(receipt) if receipt.exists() else {}
    if record:
        if record["request_sha256"] != digest:
            raise ValueError(f"{sid}: request changed; use a fresh work directory")
        if not record.get("id"):
            raise RuntimeError(f"{sid}: submission was interrupted before its ID was recorded. "
                               f"Verify acceptance with SkyAudio before retrying ({receipt}).")
        if output.is_file() and record.get("sha256") == sha256(output):
            return output, record["url"]
    else:
        record = {"request_sha256": digest}
        write_json(receipt, record)
        try:
            record["id"] = api.submit(payload)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in {400, 401, 403, 404, 413, 422, 429}:
                write_json(receipt, {})
            raise
        write_json(receipt, record)
    if not record.get("url"):
        record["url"] = api.wait(record["id"], args.poll_interval, args.poll_timeout)
        write_json(receipt, record)

    # Download from the media host without forwarding the SkyAudio API key.
    response = api.client.get(record["url"], follow_redirects=True)
    response.raise_for_status()
    temporary = output.with_suffix(".partial.wav")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-y", "-i", "pipe:0",
                    "-map", "0:a:0", "-c:a", "pcm_s24le", str(temporary)],
                   input=response.content, check=True)
    if _duration_seconds(temporary) <= 0:
        raise ValueError(f"{sid}: downloaded audio is empty")
    temporary.replace(output)
    record["sha256"] = sha256(output)
    write_json(receipt, record)
    return output, record["url"]


def run_stage(api, work, stage, rows, urls, args):
    folder = work / f"round_{stage + 1}"
    folder.mkdir(exist_ok=True)
    requests = [make_request(row, urls) for row in rows]
    outputs = {}
    for i, (row, payload) in enumerate(zip(rows, requests), 1):
        output, url = generate_one(api, folder, row, payload, args)
        outputs[row["sample_id"]] = output
        urls[output] = url
        if i == 1 or i % 25 == 0 or i == len(rows):
            print(f"Round {stage + 1}: {i}/{len(rows)} recordings ready", flush=True)
    return outputs
