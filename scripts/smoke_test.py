"""Real GPU generation, optionally with an unmodified official example JSON."""
import argparse
import base64
import json
from pathlib import Path

from backend.core.config import Settings
from backend.services.world_generation.base import GenerationRequest
from backend.services.world_generation.flashworld import FlashWorldAdapter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path)
    parser.add_argument("--official-json", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trajectory", choices=["landscape", "forward", "lateral", "orbit"], default="landscape")
    args = parser.parse_args()
    # The offline model test does not serve HTTP or require an API credential.
    settings = Settings(api_key="offline-model-test-does-not-serve-http")
    args.output.mkdir(parents=True, exist_ok=True)
    official = None
    if args.official_json:
        official = json.loads(args.official_json.read_text())
        data = official["image_prompt"].split(",")[-1]
        args.image = args.output / "official_input.png"
        args.image.write_bytes(base64.b64decode(data))
    if args.image is None:
        parser.error("Pass --image or --official-json")
    adapter = FlashWorldAdapter(settings)
    adapter.load()
    result = adapter.generate(GenerationRequest(args.image, args.output, args.seed, args.prompt, args.trajectory),
                              lambda stage: print(stage, flush=True), official_data=official)
    print(json.dumps(result, indent=2))
    adapter.unload()


if __name__ == "__main__":
    main()
