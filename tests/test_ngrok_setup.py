"""Agent setup must not expose credentials or overwrite a private configuration."""
import stat
from types import SimpleNamespace

import pytest

from scripts.manage_ngrok import (
    agent_environment,
    config_text,
    configure,
    redact_config_values,
    write_private,
)


def test_private_config_permissions_and_existing_file_protection(tmp_path):
    path = tmp_path / "config/ngrok.yml"
    original = config_text("private-test-token")
    write_private(path, original)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    with pytest.raises(FileExistsError):
        write_private(path, config_text("replacement-test-token"))
    assert path.read_text() == original


def test_token_cannot_inject_yaml_settings():
    with pytest.raises(ValueError):
        config_text('test-token\n  web_addr: 0.0.0.0:4040')


def test_noninteractive_configuration_never_requests_a_secret(tmp_path, monkeypatch):
    monkeypatch.delenv("FLASHWORLD_NGROK_CONFIG", raising=False)
    monkeypatch.setattr("scripts.manage_ngrok.sys.stdin", SimpleNamespace(isatty=lambda: False))

    def forbidden_prompt(*args, **kwargs):
        raise AssertionError("A noninteractive process must never prompt for credentials")

    monkeypatch.setattr("scripts.manage_ngrok.getpass.getpass", forbidden_prompt)
    with pytest.raises(RuntimeError, match="interactive"):
        configure(tmp_path, False, False)
    assert not (tmp_path / "config/ngrok.yml").exists()


def test_agent_does_not_inherit_application_secrets_or_proxy_variables(monkeypatch):
    for key in ("FLASHWORLD_API_KEY", "IMAGE_API_KEY", "NGROK_AUTHTOKEN", "NGROK_API_KEY",
                "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.setenv(key, "must-not-reach-agent")
    environment = agent_environment()
    assert "must-not-reach-agent" not in environment.values()


def test_agent_rejected_token_output_is_redacted(tmp_path):
    config = tmp_path / "ngrok.yml"
    write_private(config, config_text("private-test-token", "http://user:password@proxy.example:8080"))
    output = "Your authtoken: private-test-token; proxy http://user:password@proxy.example:8080"
    safe = redact_config_values(output, config)
    assert "private-test-token" not in safe
    assert "password" not in safe
