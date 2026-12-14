"""Repeatable local/public real HTTP test. Credentials come from env or a file.

Client-only dependencies: httpx, numpy, plyfile. No GPU or model checkout needed.
"""
import argparse
import gzip
import hashlib
import json
import mimetypes
import os
import struct
import time
from contextlib import ExitStack
from pathlib import Path

import httpx


def verify_downloads(folder: Path):
    import numpy as np
    from plyfile import PlyData

    metadata = json.loads((folder / "metadata.json").read_text())
    count = metadata["scene"]["gaussian_count"]
    for name, expected in metadata["scene"]["files"].items():
        path = folder / name
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        assert path.stat().st_size == expected["bytes"], f"Truncated {name}"
        assert digest.hexdigest() == expected["sha256"], f"Checksum mismatch: {name}"
    ply = PlyData.read(str(folder / "scene.ply"), mmap="r")["vertex"]
    assert len(ply) == count
    for field in ply.data.dtype.names:
        assert np.isfinite(ply[field]).all(), f"Invalid PLY field {field}"
    # Consume the entire gzip stream to verify its CRC, not just the extension.
    with gzip.open(folder / "scene.spz", "rb") as stream:
        header = stream.read(16)
        magic, version, points = struct.unpack("<III", header[:12])
        assert magic == 0x5053474E and version in (2, 3) and points == count, "Invalid SPZ header"
        payload_bytes = 0
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            payload_bytes += len(block)
        assert payload_bytes > 0
    try:
        import spz
    except ImportError:
        spz = None
    if spz is not None:
        cloud = spz.load_spz(str(folder / "scene.spz"), spz.UnpackOptions())
        assert len(cloud.positions) == count * 3
    return {"gaussian_count": count, "spz_version": version,
            "spz_full_reader": spz is not None, "checksums": "passed", "ply_reader": "passed"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--image", type=Path)
    inputs.add_argument("--images", type=Path, nargs="+", help="Direct Lyra multi-image reconstruction")
    inputs.add_argument("--job-id", help="Verify an existing completed job without generating again")
    parser.add_argument("--expected-model", choices=["flashworld", "lyra2_dmd"])
    parser.add_argument("--key-file", type=Path, help="File containing only the API key (otherwise FLASHWORLD_API_KEY)")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trajectory", choices=["landscape", "lateral", "forward", "orbit", "lookback"], default="landscape")
    parser.add_argument("--poll-seconds", type=float, default=3)
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--trust-env", action="store_true", help="Use existing HTTP(S)_PROXY settings")
    parser.add_argument("--max-health-seconds", type=float, help="Optional latency assertion while GPU work is active")
    args = parser.parse_args()
    key = args.key_file.read_text().strip() if args.key_file else os.environ.get("FLASHWORLD_API_KEY", "")
    if not key:
        parser.error("Set FLASHWORLD_API_KEY or use --key-file")
    args.output.mkdir(parents=True, exist_ok=True)
    base = args.base_url.rstrip("/")
    headers = {"X-API-Key": key}
    start = time.monotonic()
    with httpx.Client(timeout=120, trust_env=args.trust_env, follow_redirects=False) as client:
        health = client.get(base + "/api/health")
        health.raise_for_status()
        print("Health:", health.json(), flush=True)
        unauthorized = client.get(base + "/api/jobs/" + "a" * 32, headers={"X-API-Key": "wrong"})
        assert unauthorized.status_code == 401
        if args.images:
            assert client.post(base + "/api/generate/multiview", content=b"invalid multipart").status_code == 401
        job_id = args.job_id
        if not job_id:
            if args.image is None and args.images is None:
                parser.error("Pass --image, --images or --job-id")
            with ExitStack() as stack:
                paths = args.images or [args.image]
                files = [("images" if args.images else "image",
                          (path.name, stack.enter_context(path.open("rb")),
                           mimetypes.guess_type(path.name)[0] or "image/png")) for path in paths]
                response = client.post(base + ("/api/generate/multiview" if args.images else "/api/generate"),
                                       headers=headers, files=files,
                                       data={} if args.images else {"prompt": args.prompt, "seed": args.seed,
                                                                   "trajectory": args.trajectory})
            response.raise_for_status()
            assert response.status_code == 202
            job_id = response.json()["job_id"]
        print("Job:", job_id, flush=True)
        last_stage = None
        health_latencies = []
        while True:
            health_start = time.monotonic()
            live_health = client.get(base + "/api/health")
            live_health.raise_for_status()
            elapsed = time.monotonic() - health_start
            health_latencies.append(elapsed)
            if args.max_health_seconds is not None:
                assert elapsed < args.max_health_seconds, "Health endpoint blocked during model work"
            response = client.get(base + f"/api/jobs/{job_id}", headers=headers)
            response.raise_for_status()
            job = response.json()
            if args.expected_model is not None:
                assert job["model"] == args.expected_model, "Job used an unexpected model"
            current = (job["status"], job["stage"])
            if current != last_stage:
                print("State:", current, flush=True)
                last_stage = current
            if job["status"] == "failed":
                raise RuntimeError(job["error"])
            if job["status"] == "completed":
                break
            if time.monotonic() - start > args.timeout:
                raise TimeoutError("Client stopped polling; server job may still be running")
            time.sleep(args.poll_seconds)
        if job.get("expired"):
            raise RuntimeError("Job assets have expired")
        for path in job["assets"].values():
            # Never forward the API credential to an untrusted absolute URL.
            if not path.startswith(f"/api/assets/{job_id}/") or ".." in path:
                raise RuntimeError("Unexpected asset URL")
            destination = args.output / path.rsplit("/", 1)[1]
            with client.stream("GET", base + path, headers=headers) as response:
                response.raise_for_status()
                with destination.open("wb") as stream:
                    for block in response.iter_bytes(1024 * 1024):
                        stream.write(block)
            print("Downloaded", destination.name, destination.stat().st_size, flush=True)
        ranged = client.get(base + job["assets"]["spz"], headers={**headers, "Range": "bytes=0-4095"})
        with (args.output / "scene.spz").open("rb") as stream:
            assert ranged.status_code == 206 and ranged.content == stream.read(4096)
        if args.expected_model is not None:
            assert json.loads((args.output / "metadata.json").read_text())["model"] == args.expected_model
        if args.images:
            metadata = json.loads((args.output / "metadata.json").read_text())
            assert job["mode"] == metadata["mode"] == "multiview"
            assert metadata["parameters"]["dmd"] is False and metadata["dmd_executions"] == []
            assert metadata["parameters"]["input_views"] == len(args.images)
            assert [entry["source_upload_sha256"] for entry in metadata["source_uploads"]] == [
                hashlib.sha256(path.read_bytes()).hexdigest() for path in args.images]
        result = {"job_id": job_id, "model": job["model"], "validation": verify_downloads(args.output),
                  "mode": job.get("mode", "single_image"),
                  "range_download": "passed",
                  "max_health_seconds_during_polling": max(health_latencies),
                  "client_seconds": time.monotonic() - start}
        (args.output / "client_result.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
