"""Download locked public Lyra checkpoints to the data disk, then verify bytes.

This is deployment preparation, not evidence of successful model inference.
Proxy configuration is inherited per process; no proxy or token is persisted.
"""
import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from scripts.lyra2_resources import limit_lyra2_cpu

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def check_storage(root: Path, reserve_bytes: int) -> None:
    if not root.is_dir() or not os.access(root, os.W_OK):
        raise RuntimeError(f"A writable dedicated data directory is required: {root}")
    mounted = json.loads(subprocess.check_output(
        ["findmnt", "--json", "--target", str(root), "--output", "TARGET,SOURCE,OPTIONS"],
        text=True))["filesystems"][0]
    system_source = subprocess.check_output(
        ["findmnt", "-n", "-o", "SOURCE", "-T", "/"], text=True).strip()
    if (mounted["target"] == "/" or mounted["source"] == system_source
            or "rw" not in mounted["options"].split(",")):
        raise RuntimeError("Refusing downloads onto a read-only or system filesystem")
    if shutil.disk_usage(root).free < reserve_bytes:
        raise RuntimeError(f"Insufficient data-disk space: need at least {reserve_bytes} bytes")


def verify_file(path: Path, expected: dict) -> dict:
    if path.is_symlink() or not path.is_file() or path.stat().st_size != expected["bytes"]:
        raise ValueError(f"Missing or truncated checkpoint: {path.name}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    checksum = digest.hexdigest()
    if checksum != expected["sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch: {path.name}")
    return {"bytes": expected["bytes"], "sha256": checksum}


def download_file(url: str, path: Path, expected: dict, chunk_bytes: int = 32 * 1024**2) -> None:
    """Bound each response so a proxy disconnect does not restart a multi-GB file."""
    import requests

    if path.is_file():
        verify_file(path, expected)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".incomplete")
    if partial.is_symlink() or path.is_symlink():
        raise ValueError("Refusing a checkpoint symlink outside the managed Hub cache")
    if partial.exists() and partial.stat().st_size > expected["bytes"]:
        raise ValueError("Partial download is larger than the locked checkpoint")
    aria = os.environ.get("LYRA2_ARIA2")
    if aria and expected["bytes"] >= 64 * 1024**2:
        connections = int(os.environ.get("LYRA2_ARIA2_CONNECTIONS", "4"))
        if not 1 <= connections <= 8:
            raise ValueError("Use 1 to 8 aria2 connections per file")
        tool_env = os.environ.copy()
        tool_env["LD_LIBRARY_PATH"] = str(Path(aria).resolve().parents[1] / "lib")
        command = [aria, "--no-conf=true", "--continue=true", "--file-allocation=none",
                   "--auto-file-renaming=false", "--allow-overwrite=true", "--enable-rpc=false",
                   f"--max-connection-per-server={connections}", f"--split={connections}",
                   "--min-split-size=16M", "--check-integrity=true",
                   f"--checksum=sha-256={expected['sha256']}", "--max-tries=10", "--retry-wait=2",
                   "--timeout=45", "--connect-timeout=20", "--summary-interval=0",
                   "--auto-save-interval=5",
                   "--console-log-level=warn", "--download-result=hide",
                   "--dir", str(path.parent), "--out", partial.name, url]
        for attempt in range(5):
            with path.with_name(path.name + ".download.log").open("a") as log:
                result = subprocess.run(command, env=tool_env, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode == 0:
                break
            # aria2 treats some proxy TLS handshake failures as fatal unknown
            # errors, even with --max-tries. Restart only that failed transfer,
            # retaining its segmented control file and mandatory final checksum.
            if result.returncode not in {1, 2, 5, 6, 7, 19, 22, 23} or attempt == 4:
                raise RuntimeError(f"aria2 download failed for {path.name}; inspect its private download log")
            print(f"Resuming interrupted transfer {path.name}, attempt {attempt + 2}/5", flush=True)
            time.sleep(min(2**attempt, 8))
        verify_file(partial, expected)
        partial.replace(path)
        return
    if partial.with_name(partial.name + ".aria2").exists():
        raise RuntimeError("Resume this segmented partial using the configured aria2 tool")
    with requests.Session() as session:
        while not partial.exists() or partial.stat().st_size < expected["bytes"]:
            start = partial.stat().st_size if partial.exists() else 0
            if expected["bytes"] == 0:
                partial.touch()
                break
            end = min(start + chunk_bytes, expected["bytes"]) - 1
            for attempt in range(5):
                try:
                    with session.get(url, headers={"Range": f"bytes={start}-{end}"},
                                     stream=True, timeout=(20, 45)) as response:
                        response.raise_for_status()
                        content_range = f"bytes {start}-{end}/{expected['bytes']}"
                        if (response.status_code != 206
                                or response.headers.get("Content-Range") != content_range):
                            # A small complete file may legitimately return 200.
                            if not (response.status_code == 200 and start == 0
                                    and end + 1 == expected["bytes"]):
                                raise ValueError("Server ignored or changed the requested byte range")
                        written = start
                        with partial.open("ab") as output:
                            for block in response.iter_content(256 * 1024):
                                if written + len(block) > end + 1:
                                    raise ValueError("Server exceeded the requested byte range")
                                output.write(block)
                                written += len(block)
                        if written != end + 1:
                            raise requests.ConnectionError("Incomplete range response")
                    break
                except (requests.ConnectionError, requests.Timeout,
                        requests.exceptions.ChunkedEncodingError):
                    resumed = partial.stat().st_size if partial.exists() else 0
                    if resumed > start:
                        break  # Preserve received bytes; the next request starts here.
                    if attempt == 4:
                        raise
                    time.sleep(min(2**attempt, 8))
    verify_file(partial, expected)
    partial.replace(path)


def download_repository(repo: dict, destination: Path, cache: Path, workers: int) -> None:
    hub_cache = repo.get("storage") == "hub_cache"
    blobs = destination.parent.parent / "blobs" if hub_cache else None

    def fetch(expected):
        relative = expected["path"]
        snapshot_file = destination / relative
        if hub_cache and snapshot_file.exists():
            existing = snapshot_file.resolve()
            if not existing.is_relative_to(cache.resolve()):
                raise ValueError("Unexpected Hub snapshot symlink target")
            verify_file(existing, expected)
            print("Reused verified cached file", repo["repo_id"], relative, flush=True)
            return
        final = blobs / expected["sha256"] if hub_cache else destination / relative
        partial = final.with_name(final.name + ".incomplete")
        if not final.exists() and not partial.exists() and not hub_cache:
            # Reuse data written by huggingface_hub before the range-based fallback.
            previous = destination / ".cache/huggingface/download" / Path(relative).parent
            candidates = list(previous.glob(f"*.{expected['sha256']}.incomplete"))
            if len(candidates) == 1:
                final.parent.mkdir(parents=True, exist_ok=True)
                candidates[0].replace(partial)
        url = expected.get("url") or (f"https://huggingface.co/{repo['repo_id']}/resolve/"
                                      f"{repo['revision']}/{relative}?download=true")
        download_file(url, final, expected)
        if hub_cache:
            link = destination / relative
            link.parent.mkdir(parents=True, exist_ok=True)
            if link.is_symlink():
                if link.resolve() != final.resolve():
                    raise ValueError("Conflicting Hub snapshot symlink")
            elif not link.exists():
                link.symlink_to(os.path.relpath(final, link.parent))
        print("Downloaded and verified", repo["repo_id"], relative, flush=True)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        # Start monolithic reconstruction/text weights early so they do not
        # become a long serial tail after the smaller distributed shards.
        pending = sorted(repo["files"], key=lambda item: (-item["bytes"], item["path"]))
        futures = {executor.submit(fetch, item): item for item in pending}
        try:
            for future in as_completed(futures):
                if future.exception() is not None:
                    print("Download task failed", repo["repo_id"], futures[future]["path"], flush=True)
                future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get(
        "FLASHWORLD_DATA_ROOT", "/data/3dsm/image_processing_final_project")))
    parser.add_argument("--plan", action="store_true", help="List locked bytes without writes/network")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--lock", type=Path, default=PROJECT_ROOT / "configs/lyra2-model-lock.json")
    args = parser.parse_args()
    root = args.data_root.expanduser().resolve()
    lock_path = args.lock.resolve()
    lock = json.loads(lock_path.read_text())
    total = sum(file["bytes"] for repo in lock["weights"] for file in repo["files"])
    print(json.dumps({"locked_bytes": total, "data_root": str(root),
                      "inference_validated": False}), flush=True)
    if args.plan:
        return
    limit_lyra2_cpu()
    check_storage(root, 0 if args.verify_only else total + 20 * 1024**3)
    models = root / "models/lyra2"
    models.mkdir(parents=True, exist_ok=True)
    manifest_name = ("manifest.json" if lock_path.name == "lyra2-model-lock.json"
                     else f"{lock_path.stem}-manifest.json")
    with (models / f"{lock_path.stem}.download.lock").open("a+") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = {"lock_sha256": hashlib.sha256(lock_path.read_bytes()).hexdigest(),
                    "inference_validated": False, "repositories": []}
        for repo in lock["weights"]:
            destination = models / repo["destination"]
            hub_cache = repo.get("storage") == "hub_cache"
            cache = root / "cache/lyra2/huggingface/hub"
            if repo.get("storage") == "torch_hub_cache":
                destination = root / "cache/lyra2/torch/hub"
            if hub_cache:
                destination = (cache / ("models--" + repo["repo_id"].replace("/", "--"))
                               / "snapshots" / repo["revision"])
            if not args.verify_only:
                download_repository(repo, destination, cache, args.workers)
            verified = {}
            for expected in repo["files"]:
                path = destination / expected["path"]
                if hub_cache:
                    path = path.resolve()
                    if not path.is_relative_to(cache.resolve()):
                        raise ValueError("Unexpected Hugging Face cache symlink target")
                verified[expected["path"]] = verify_file(path, expected)
                print("Verified", expected["path"], flush=True)
            if hub_cache:
                refs = destination.parent.parent / "refs"
                refs.mkdir(exist_ok=True)
                (refs / "main").write_text(repo["revision"])
            manifest["repositories"].append({"repo_id": repo["repo_id"],
                                             "revision": repo["revision"],
                                             "local_dir": str(destination), "files": verified})
        temporary = models / f"{manifest_name}.tmp"
        if hashlib.sha256(lock_path.read_bytes()).hexdigest() != manifest["lock_sha256"]:
            raise RuntimeError("Lock changed during download; run --verify-only against the current lock")
        temporary.write_text(json.dumps(manifest, indent=2) + "\n")
        temporary.replace(models / manifest_name)
    print("All locked downloads verified; CUDA/inference acceptance remains separate.", flush=True)


if __name__ == "__main__":
    main()
