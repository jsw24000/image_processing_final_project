"""User-local official release download with its GitHub release SHA256 digest."""
import hashlib
import json
import os
import urllib.request
from pathlib import Path

VERSION = "2026.12.0"
DIGEST = "55a73f40dfac9bee4a3bde83d8e8ff9364ba35816c4921adca949dc4fb9ba3ef"


def main():
    root = Path(os.environ["FLASHWORLD_DATA_ROOT"])
    destination = root / "bin/cloudflared"
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/cloudflare/cloudflared/releases/download/{VERSION}/cloudflared-linux-amd64"
    temporary = destination.with_suffix(".download")
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as output:
        for block in iter(lambda: response.read(1024 * 1024), b""):
            digest.update(block)
            output.write(block)
    if digest.hexdigest() != DIGEST:
        temporary.unlink()
        raise RuntimeError("Official cloudflared digest mismatch")
    temporary.chmod(0o755)
    temporary.replace(destination)
    print(json.dumps({"version": VERSION, "sha256": DIGEST}))


if __name__ == "__main__":
    main()
