"""Install, privately configure, and diagnose this project's user-local ngrok agent."""
import argparse
import getpass
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def data_root() -> Path:
    value = os.environ.get("FLASHWORLD_DATA_ROOT")
    if not value:
        raise RuntimeError("Source scripts/runtime_env.sh first")
    root = Path(value).expanduser().resolve()
    if not root.is_dir() or not os.access(root, os.W_OK):
        raise RuntimeError("Configured data root must exist and be writable")
    return root


def private_config_path(root: Path) -> Path:
    return Path(os.environ.get("FLASHWORLD_NGROK_CONFIG", root / "config/ngrok.yml")).expanduser().resolve()


def agent_environment() -> dict[str, str]:
    # Keep API/provider credentials out of the agent, and use only its explicit proxy config.
    allowed = {"PATH", "HOME", "LANG", "LC_ALL", "SSL_CERT_FILE", "SSL_CERT_DIR", "TMPDIR"}
    return {key: value for key, value in os.environ.items() if key in allowed}


def existing_proxy() -> str:
    for name in ("https_proxy", "HTTPS_PROXY", "http_proxy", "HTTP_PROXY"):
        value = os.environ.get(name, "")
        if value:
            parsed = urlparse(value)
            if (parsed.scheme not in {"http", "https", "socks5"} or not parsed.hostname
                    or parsed.query or parsed.fragment):
                raise ValueError("Existing proxy URL is invalid; system settings were not changed")
            return value
    raise ValueError("No existing HTTP(S) proxy configured")


def config_text(token: str | None = None, proxy: str | None = None) -> str:
    lines = [
        'version: "3"', "agent:", "  web_addr: false", "  console_ui: false",
        "  remote_management: false", "  update_check: false", "  inspect_db_size: -1",
        "  crl_url: https://crl.ngrok-agent.com/ngrok.crl", "  connect_timeout: 15s",
        "  heartbeat_tolerance: 60s",
    ]
    if token is not None:
        if not 8 <= len(token) <= 1024 or any(character.isspace() for character in token):
            raise ValueError("Authtoken must be a nonempty single-line value")
        lines.append("  authtoken: " + json.dumps(token))
    if proxy:
        lines.append("  proxy_url: " + json.dumps(proxy))
    return "\n".join(lines) + "\n"


def write_private(path: Path, text: str, *, replace: bool = False):
    if path.exists() and not replace:
        raise FileExistsError("Private ngrok config exists; use --replace only to replace it intentionally")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".ngrok-", delete=False) as f:
            temporary = Path(f.name)
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            # Fail rather than overwrite a configuration created concurrently.
            os.link(temporary, path)
            temporary.unlink()
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def redact_config_values(text: str, config: Path) -> str:
    for line in config.read_text().splitlines():
        name, separator, value = line.strip().partition(":")
        if separator and name in {"authtoken", "api_key", "proxy_url"}:
            value = value.strip()
            try:
                value = json.loads(value)
            except ValueError:
                value = value.strip("\"'")
            if isinstance(value, str) and value:
                text = text.replace(value, "[REDACTED]")
    return text


def run_agent(root: Path) -> int:
    binary, config = root / "bin/ngrok", private_config_path(root)
    if not config.is_file() or config.stat().st_mode & 0o077:
        raise RuntimeError("A private ngrok config (mode 600) is required")
    check = subprocess.run([str(binary), "config", "check", "--config", str(config)],
                           env=agent_environment(), capture_output=True, text=True, timeout=15)
    print(redact_config_values(check.stdout + check.stderr, config), end="", flush=True)
    if check.returncode:
        return check.returncode
    port = int(os.environ.get("FLASHWORLD_PORT", "8000"))
    if not 1 <= port <= 65535:
        raise ValueError("Invalid local API port")
    command = [str(binary), "http", f"http://127.0.0.1:{port}", "--config", str(config),
               "--inspect=false", "--log", "stdout", "--log-format", "json"]
    process = subprocess.Popen(command, env=agent_environment(), stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1)
    try:
        for line in process.stdout:
            print(redact_config_values(line, config), end="", flush=True)
        return process.wait()
    except KeyboardInterrupt:
        try:
            return process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            return 130
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def install(root: Path):
    if platform.machine() not in {"x86_64", "amd64"}:
        raise RuntimeError("The pinned ngrok artifact supports Linux x86-64 only")
    mount = subprocess.check_output(
        ["findmnt", "-T", str(root), "-n", "-o", "TARGET,OPTIONS"], text=True).strip().split()
    if not mount or mount[0] == "/" or "rw" not in mount[-1].split(","):
        raise RuntimeError("Data root must be on a writable data mount, not the system filesystem")
    if shutil.disk_usage(root).free < 512 * 1024**2:
        raise RuntimeError("Insufficient free space for the ngrok download")
    lock = json.loads((PROJECT_ROOT / "configs/ngrok-lock.json").read_text())
    binary = root / "bin/ngrok"
    if binary.exists():
        version = subprocess.check_output([str(binary), "version"], text=True).strip()
        if version != "ngrok version " + lock["version"]:
            raise RuntimeError("An existing different ngrok version will not be overwritten")
        print(version + " already installed")
        return
    downloads = root / "downloads"
    downloads.mkdir(exist_ok=True)
    archive = downloads / ("ngrok-" + lock["version"] + "-linux-amd64.tar.gz")
    temporary = archive.with_suffix(".download")
    try:
        digest = hashlib.sha256()
        total = 0
        with httpx.Client(timeout=60, follow_redirects=True) as client:
            with client.stream("GET", lock["archive_url"]) as response, temporary.open("wb") as f:
                response.raise_for_status()
                for block in response.iter_bytes():
                    total += len(block)
                    if total > 128 * 1024**2:
                        raise RuntimeError("ngrok archive exceeds download size limit")
                    digest.update(block)
                    f.write(block)
        if digest.hexdigest() != lock["archive_sha256"]:
            raise RuntimeError("ngrok archive SHA256 differs from the official pinned digest")
        temporary.replace(archive)
        binary.parent.mkdir(exist_ok=True)
        with tarfile.open(archive, "r:gz") as tar:
            member = tar.getmember("ngrok")
            if not member.isfile() or member.size > 256 * 1024**2:
                raise RuntimeError("Unexpected ngrok executable in archive")
            source = tar.extractfile(member)
            if source is None:
                raise RuntimeError("ngrok executable is missing")
            with binary.open("xb") as output:
                shutil.copyfileobj(source, output)
        binary.chmod(0o755)
        version = subprocess.check_output([str(binary), "version"], text=True).strip()
        if version != "ngrok version " + lock["version"]:
            binary.unlink()
            raise RuntimeError("ngrok executable version differs from pinned version")
        print(json.dumps({"version": lock["version"], "archive_sha256": digest.hexdigest(),
                          "archive_bytes": total, "binary": str(binary)}))
    finally:
        temporary.unlink(missing_ok=True)


def configure(root: Path, use_proxy: bool, replace: bool):
    path = private_config_path(root)
    if path.exists() and not replace:
        raise FileExistsError("Config already exists; it was not changed")
    if not sys.stdin.isatty():
        raise RuntimeError("Run configure in an interactive server terminal for hidden token input")
    proxy = existing_proxy() if use_proxy else None
    token = getpass.getpass("Paste ngrok authtoken (hidden, never sent to chat): ").strip()
    write_private(path, config_text(token, proxy), replace=replace)
    print("Saved private ngrok config with mode 600: " + str(path))
    print("Existing proxy selected for this ngrok process" if proxy else "Direct ngrok egress selected")


def diagnose(root: Path, use_proxy: bool):
    binary = root / "bin/ngrok"
    if not binary.is_file():
        raise RuntimeError("Run the install subcommand first")
    proxy = existing_proxy() if use_proxy else None
    folder = root / "logs"
    folder.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ngrok-diagnose-", dir=folder) as temporary:
        path = Path(temporary) / "ngrok.yml"
        write_private(path, config_text(proxy=proxy))
        command = [str(binary), "diagnose", "--config", str(path)]
        print("Testing ngrok through existing proxy" if proxy else "Testing direct ngrok egress", flush=True)
        try:
            result = subprocess.run(command, env=agent_environment(), capture_output=True, text=True, timeout=90)
            output, returncode = result.stdout + result.stderr, result.returncode
        except subprocess.TimeoutExpired as error:
            output = "ngrok diagnose exceeded the 90-second diagnostic limit\n"
            output += (error.stdout or b"").decode() if isinstance(error.stdout, bytes) else error.stdout or ""
            returncode = 124
        if proxy:
            output = output.replace(proxy, "[configured proxy]")
        report = folder / ("ngrok-diagnose-proxy.txt" if use_proxy else "ngrok-diagnose-direct.txt")
        write_private(report, output, replace=True)
        print(output, end="" if output.endswith("\n") else "\n")
        print("Private diagnostic report: " + str(report))
        return returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("install", "configure", "diagnose", "run"))
    parser.add_argument("--use-env-proxy", action="store_true",
                        help="Use the existing HTTP(S) proxy only for this agent")
    parser.add_argument("--replace", action="store_true", help="Replace an existing private agent config")
    args = parser.parse_args()
    root = data_root()
    if args.action == "install":
        install(root)
    elif args.action == "configure":
        configure(root, args.use_env_proxy, args.replace)
    elif args.action == "run":
        return run_agent(root)
    else:
        return diagnose(root, args.use_env_proxy)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
