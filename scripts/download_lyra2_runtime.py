"""Download an exact pip --report plan concurrently, without installing packages."""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from scripts.download_lyra2_models import check_storage
from scripts.lyra2_resources import limit_lyra2_cpu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    limit_lyra2_cpu()
    root = Path(os.environ.get("FLASHWORLD_DATA_ROOT", "/data/3dsm/image_processing_final_project")).resolve()
    check_storage(root, 15 * 1024**3)
    wheel_dir = root / "cache/lyra2/wheels"
    log_dir = root / "logs/lyra2-runtime-downloads"
    wheel_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    plan = json.loads(args.report.read_text())["install"]

    def download(item):
        package = item["metadata"]["name"]
        version = item["metadata"]["version"]
        info = item["download_info"]
        parts = urlsplit(info["url"])
        if parts.scheme != "https" or parts.hostname != "files.pythonhosted.org":
            raise ValueError("Only the reviewed public PyPI file plan is accepted")
        checksum = info["archive_info"]["hashes"]["sha256"]
        url = urlunsplit(parts._replace(fragment=f"sha256={checksum}"))
        filename = f"{package}-{version}.log"
        if Path(filename).name != filename:
            raise ValueError("Invalid package log name")
        with (log_dir / filename).open("w") as output:
            result = subprocess.run(
                [sys.executable, "-m", "pip", "download", "--no-deps", "--dest", str(wheel_dir),
                 "--timeout", "30", "--retries", "2", "--resume-retries", "20", url],
                stdout=output, stderr=subprocess.STDOUT)
        print("Downloaded" if result.returncode == 0 else "Failed", package, version, flush=True)
        return result.returncode == 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(download, plan))
    if not all(results):
        raise RuntimeError(f"{results.count(False)} package downloads failed; inspect private data-root logs")
    print("All planned files downloaded; package installation and model validation remain separate.")


if __name__ == "__main__":
    main()
