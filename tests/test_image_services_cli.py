"""Resuming an ambiguous billed request must never send another request."""
import json

import pytest

from scripts.test_image_services import main
from tests.test_api import image_bytes


def test_resume_refuses_an_attempt_without_saved_provider_result(tmp_path, monkeypatch):
    image = tmp_path / "input.png"
    image.write_bytes(image_bytes())
    output = tmp_path / "output"
    for name, state in (("original", {"status": "completed", "job_id": "saved-original"}),
                        ("realistic", {"provider_request_started": True})):
        folder = output / name
        folder.mkdir(parents=True)
        (folder / "state.json").write_text(json.dumps(state))
    monkeypatch.setenv("FLASHWORLD_API_KEY", "test-key")
    monkeypatch.setattr("sys.argv", ["test_image_services", "--base-url", "https://unreachable.example",
                                    "--image", str(image), "--output", str(output), "--resume", "--realistic"])
    with pytest.raises(RuntimeError, match="already attempted"):
        main()
