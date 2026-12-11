"""Repair the published Decord wheel's inconsistent tag, preserving all payloads.

The upstream filename advertises py3-none, but its WHEEL says cp36-cp36m.
Python 3.10 real video decoding was checked before adopting this packaging fix.
No upstream Python/C++ code, binary, or package version is changed.
"""
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from email import message_from_string
from pathlib import Path
from urllib.parse import unquote, urlsplit

from wheel.wheelfile import WheelFile

from scripts.download_lyra2_models import download_file


def main():
    root = Path(os.environ["FLASHWORLD_DATA_ROOT"])
    if Path(sys.prefix).resolve() != Path(os.environ["LYRA2_ENV"]).resolve():
        raise RuntimeError("Run only inside the isolated Lyra environment")
    project = Path(__file__).resolve().parents[1]
    lock = json.loads((project / "configs/lyra2-extensions-lock.json").read_text())["decord"]
    filename = unquote(Path(urlsplit(lock["url"]).path).name)
    original = root / "cache/lyra2/wheels" / filename
    download_file(lock["url"], original, lock)
    folder = root / "cache/lyra2/wheels-fixed"
    folder.mkdir(exist_ok=True)
    repaired = folder / "decord-0.6.0-0lyra1-py3-none-manylinux2010_x86_64.whl"
    # Upstream RECORD also contains a stale metadata hash, so rebuild RECORD
    # with WheelFile while retaining every original code/binary byte.
    with zipfile.ZipFile(original) as source, WheelFile(repaired, "w") as target:
        for item in source.infolist():
            if item.filename == "decord-0.6.0.dist-info/RECORD":
                continue
            content = source.read(item)
            if item.filename == "decord-0.6.0.dist-info/WHEEL":
                lines = [line for line in content.decode().splitlines()
                         if line and not line.startswith(("Tag:", "Build:"))]
                lines += ["Build: 0lyra1", "Tag: py3-none-manylinux2010_x86_64"]
                content = ("\n".join(lines) + "\n\n").encode()
            target.writestr(item, content)
    with zipfile.ZipFile(original) as source, zipfile.ZipFile(repaired) as target:
        for item in source.namelist():
            if ".dist-info/" not in item:
                if source.read(item) != target.read(item):
                    raise ValueError("Retagging changed an upstream code/binary payload")
        metadata = target.read("decord-0.6.0.dist-info/WHEEL").decode()
        if message_from_string(metadata).get("Tag") != "py3-none-manylinux2010_x86_64":
            raise ValueError("Repaired wheel has an unexpected tag")
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall",
                    str(repaired)], check=True)
    manifest = {"source_sha256": lock["sha256"],
                "repaired_sha256": hashlib.sha256(repaired.read_bytes()).hexdigest(),
                "payloads_unchanged": True, "build_tag": "0lyra1"}
    (folder / "decord-repair.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
