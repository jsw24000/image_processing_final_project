"""Deployment guards validate storage and checkpoints without importing models."""
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.download_lyra2_models import check_storage, download_file, verify_file
from scripts.run_lyra2 import require_lyra2_environment


@pytest.mark.parametrize("phase", ["runtime", "extensions"])
def test_setup_without_lyra_environment_cannot_install_into_another_python(tmp_path, phase):
    # A private source copy avoids reading any developer .env or running pip.
    scripts = tmp_path / "project/scripts"
    scripts.mkdir(parents=True)
    source = Path(__file__).resolve().parents[1] / "scripts"
    for name in ("setup_lyra2.sh", "lyra2_env.sh"):
        shutil.copyfile(source / name, scripts / name)
    missing = tmp_path / "missing-environment"
    result = subprocess.run(["bash", str(scripts / "setup_lyra2.sh"), phase],
                            env={**os.environ, "LYRA2_ENV": str(missing)},
                            text=True, capture_output=True)
    assert result.returncode != 0
    assert "Run base setup first" in result.stderr
    assert not missing.exists()


@pytest.mark.parametrize("wrong_interpreter,overlap", [(True, False), (False, True)])
def test_inference_refuses_original_or_wrong_environment(tmp_path, monkeypatch, wrong_interpreter, overlap):
    import sys

    expected = tmp_path / "lyra"
    monkeypatch.setenv("LYRA2_ENV", str(expected))
    monkeypatch.setenv("FLASHWORLD_ENV", str(expected if overlap else tmp_path / "flashworld"))
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "base" if wrong_interpreter else expected))
    with pytest.raises(RuntimeError, match="separate Lyra interpreter"):
        require_lyra2_environment()


def test_inference_accepts_separate_lyra_prefix(tmp_path, monkeypatch):
    import sys

    expected = tmp_path / "lyra"
    monkeypatch.setenv("LYRA2_ENV", str(expected))
    monkeypatch.setenv("FLASHWORLD_ENV", str(tmp_path / "flashworld"))
    monkeypatch.setattr(sys, "prefix", str(expected))
    require_lyra2_environment()


def test_checkpoint_checksum_and_truncation(tmp_path):
    path = tmp_path / "checkpoint"
    payload = b"checkpoint bytes"
    expected = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    path.write_bytes(payload)
    assert verify_file(path, expected) == expected
    path.write_bytes(b"x" * len(payload))
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_file(path, expected)
    path.write_bytes(payload[:-1])
    with pytest.raises(ValueError, match="truncated"):
        verify_file(path, expected)


def test_checkpoint_symlink_is_rejected(tmp_path):
    target = tmp_path / "target"
    target.write_bytes(b"x")
    link = tmp_path / "link"
    link.symlink_to(target)
    with pytest.raises(ValueError, match="truncated"):
        verify_file(link, {"bytes": 1, "sha256": hashlib.sha256(b"x").hexdigest()})


@pytest.mark.parametrize("target,source,options", [
    ("/", "/dev/system", "rw,relatime"),
    ("/data", "/dev/system", "rw,relatime"),
    ("/data", "/dev/data", "ro,relatime"),
])
def test_storage_rejects_system_and_readonly(tmp_path, monkeypatch, target, source, options):
    import scripts.download_lyra2_models as downloader

    def mounted(args, **kwargs):
        if "--json" in args:
            return json.dumps({"filesystems": [{"target": target, "source": source,
                                                "options": options}]})
        return "/dev/system\n"

    monkeypatch.setattr(downloader.subprocess, "check_output", mounted)
    with pytest.raises(RuntimeError, match="read-only or system"):
        check_storage(tmp_path, 0)


def test_storage_requires_free_space(tmp_path, monkeypatch):
    import scripts.download_lyra2_models as downloader

    monkeypatch.setattr(downloader.subprocess, "check_output", lambda args, **kwargs:
                        json.dumps({"filesystems": [{"target": "/data", "source": "/dev/data",
                                                     "options": "rw,relatime"}]})
                        if "--json" in args else "/dev/system\n")
    monkeypatch.setattr(downloader.shutil, "disk_usage", lambda path: SimpleNamespace(free=10))
    with pytest.raises(RuntimeError, match="Insufficient"):
        check_storage(tmp_path, 11)


def test_range_download_resumes_after_connection_break(tmp_path, monkeypatch):
    import requests

    payload = b"0123456789abcdef"
    ranges = []

    class Response:
        status_code = 206

        def __init__(self, start, end):
            self.start, self.end = start, end
            self.headers = {"Content-Range": f"bytes {start}-{end}/{len(payload)}"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def raise_for_status(self):
            pass

        def iter_content(self, size):
            if self.start == 0:
                yield payload[:2]
                raise requests.ConnectionError("test disconnection")
            yield payload[self.start:self.end + 1]

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get(self, url, *, headers, **kwargs):
            start, end = map(int, headers["Range"].removeprefix("bytes=").split("-"))
            ranges.append((start, end))
            return Response(start, end)

    monkeypatch.setattr(requests, "Session", Session)
    path = tmp_path / "download"
    expected = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    download_file("https://test.invalid/file", path, expected, chunk_bytes=4)
    assert ranges == [(0, 3), (2, 5), (6, 9), (10, 13), (14, 15)]
    assert path.read_bytes() == payload
    assert not path.with_name("download.incomplete").exists()


def test_range_download_rejects_ignored_range(tmp_path, monkeypatch):
    import requests

    class Response:
        status_code = 200
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def raise_for_status(self):
            pass

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get(self, *args, **kwargs):
            return Response()

    monkeypatch.setattr(requests, "Session", Session)
    with pytest.raises(ValueError, match="requested byte range"):
        download_file("https://test.invalid/file", tmp_path / "bad", {"bytes": 8}, chunk_bytes=4)
