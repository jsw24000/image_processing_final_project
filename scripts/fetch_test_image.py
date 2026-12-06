"""Fetch the attributed Wikimedia landscape used for reproducible validation."""
import hashlib
import os
import urllib.request
from pathlib import Path

URL = "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3f/Fronalpstock_big.jpg/1280px-Fronalpstock_big.jpg"


def main():
    root = Path(os.environ["FLASHWORLD_DATA_ROOT"])
    destination = root / "assets/fronalpstock.jpg"
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(URL, headers={"User-Agent": "PaintingWorldCourseProject/0.1 (local research)"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read(5 * 1024 * 1024)
    import io

    from PIL import Image
    Image.open(io.BytesIO(data)).verify()
    destination.write_bytes(data)
    print(destination, len(data), hashlib.sha256(data).hexdigest())
    print("Credit: Hannes Röst / Wikimedia Commons, CC BY-SA 3.0; see docs/THIRD_PARTY.md")


if __name__ == "__main__":
    main()
