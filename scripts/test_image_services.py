"""Real frontend-contract E2E. --realistic makes one billable provider request.

Uses the existing production API and GPU worker. No mock scene or provider is
selected. Existing branch images/job IDs are reused by --resume after failures.
"""
import argparse
import concurrent.futures
import io
import json
import mimetypes
import os
import time
from pathlib import Path

import httpx
from PIL import Image

from scripts.test_api import verify_downloads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--realistic", action="store_true", help="Enable one paid painting translation")
    parser.add_argument("--resume", action="store_true", help="Reuse saved image/job IDs; never repeat a saved translation")
    parser.add_argument("--trust-env", action="store_true")
    args = parser.parse_args()
    key = os.environ.get("FLASHWORLD_API_KEY", "")
    if not key:
        parser.error("Set FLASHWORLD_API_KEY in the trusted client environment")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    base = args.base_url.rstrip("/")
    source = args.image.read_bytes()
    mime = mimetypes.guess_type(args.image.name)[0] or "image/png"
    headers = {"X-API-Key": key}
    start = time.monotonic()

    def branch(name):
        folder = args.output / name
        folder.mkdir(exist_ok=True)
        journal = folder / "state.json"
        state = json.loads(journal.read_text()) if journal.exists() else {"branch": name}
        if state.get("status") == "completed":
            print(name, "reusing previously verified job", state["job_id"], flush=True)
            return state

        def save():
            journal.write_text(json.dumps(state, indent=2))

        with httpx.Client(timeout=600, trust_env=args.trust_env, follow_redirects=False) as client:
            image_path = folder / "branch-image"
            if image_path.exists():
                data = image_path.read_bytes()
                branch_mime = state["image_mime"]
            elif name == "realistic":
                if state.get("provider_request_started"):
                    raise RuntimeError("A provider request was already attempted without a saved image; check billing before another request")
                state["provider_request_started"] = True
                save()
                before = time.monotonic()
                response = client.post(base + "/api/realistic", headers=headers,
                                       files={"image": (args.image.name, source, mime)})
                response.raise_for_status()
                data, branch_mime = response.content, response.headers["content-type"]
                assert branch_mime == "image/png"
                with Image.open(io.BytesIO(data)) as result:
                    result.load()
                    state["image_size"] = list(result.size)
                image_path.write_bytes(data)
                state.update(image_mime=branch_mime, translation_seconds=time.monotonic() - before)
                save()
                print(name, "real provider image received", flush=True)
            else:
                data, branch_mime = source, mime
                image_path.write_bytes(data)
                state["image_mime"] = branch_mime
                save()
            processed = client.post(base + "/api/preprocess", headers=headers,
                                    files={"image": ("branch-image", data, branch_mime)})
            processed.raise_for_status()
            assert processed.content == data, "Preprocess must preserve every source byte"
            assert processed.headers["content-type"] == branch_mime
            state["passthrough_exact"] = True
            if not state.get("job_id"):
                accepted = client.post(base + "/api/generate", headers=headers,
                                       files={"image": ("processed", data, branch_mime)})
                accepted.raise_for_status()
                assert accepted.status_code == 202
                state["job_id"] = accepted.json()["job_id"]
                save()
            print(name, "job", state["job_id"], flush=True)
            health_latencies, last = [], None
            while True:
                before = time.monotonic()
                health = client.get(base + "/api/health")
                health.raise_for_status()
                health_latencies.append(time.monotonic() - before)
                response = client.get(base + "/api/jobs/" + state["job_id"], headers=headers)
                response.raise_for_status()
                job = response.json()
                if (job["status"], job["stage"]) != last:
                    last = (job["status"], job["stage"])
                    print(name, last, flush=True)
                if job["status"] == "failed":
                    raise RuntimeError(job["error"])
                if job["status"] == "completed":
                    break
                if time.monotonic() - start > 3600:
                    raise TimeoutError("Client stopped polling; server job may still run")
                time.sleep(2)
            assert not job["expired"]
            for asset in job["assets"].values():
                assert asset.startswith("/api/assets/" + state["job_id"] + "/") and ".." not in asset
                target = folder / asset.rsplit("/", 1)[-1]
                with client.stream("GET", base + asset, headers=headers) as response:
                    response.raise_for_status()
                    with target.open("wb") as destination:
                        for block in response.iter_bytes(1024 * 1024):
                            destination.write(block)
            state.update(verification=verify_downloads(folder),
                         max_health_seconds=max(health_latencies), total_seconds=time.monotonic() - start,
                         status="completed")
            save()
            return state

    names = ["original", "realistic"] if args.realistic else ["original"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(names)) as pool:
        results = list(pool.map(branch, names))
    (args.output / "report.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
