"""Compose labeled evidence from actual videos and independent Gaussian renders."""
import argparse
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

VIEWS = ("input", "left", "right", "forward", "backward", "combined")
EXTENDED_VIEWS = ("wide_left", "wide_right", "deep_forward", "side_left", "side_right",
                  "orbit_side", "orbit_rear", "lookback")


def sheet(rows, columns, output):
    width, height, margin = 416, 240, 30
    canvas = Image.new("RGB", (width * len(columns), (height + margin) * len(rows)), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans.ttf", 15)
    for row, (label, images) in enumerate(rows):
        for column, (title, pixels) in enumerate(zip(columns, images, strict=True)):
            x, y = column * width, row * (height + margin)
            draw.text((x + 5, y + 5), f"{label} | {title}", font=font, fill="black")
            image = pixels.copy()
            image.thumbnail((width, height), Image.Resampling.LANCZOS)
            canvas.paste(image, (x + (width - image.width) // 2, y + margin))
    canvas.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", nargs=2, action="append", default=[], metavar=("LABEL", "DIRECTORY"))
    parser.add_argument("--observation", nargs=2, action="append", default=[], metavar=("LABEL", "CASE"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--views", nargs="+", choices=VIEWS + EXTENDED_VIEWS, default=list(VIEWS))
    args = parser.parse_args()
    root = Path(os.environ.get("FLASHWORLD_DATA_ROOT", "/data/3dsm/image_processing_final_project"))
    output = args.output.resolve()
    if not output.is_relative_to((root / "assets/lyra2_validation").resolve()):
        parser.error("Save evidence under the project's data-root assets/lyra2_validation")
    output.mkdir(parents=True, exist_ok=False)
    rows, reports = [], {}
    for label, directory in args.render:
        directory = Path(directory)
        reports[label] = json.loads((directory / "rendering.json").read_text())
        images = []
        for name in args.views:
            with Image.open(directory / f"ply-{name}.png") as image:
                images.append(image.convert("RGB"))
        rows.append((label, images))
    if rows:
        sheet(rows, args.views, output / "gaussian-free-views.png")
        (output / "rendering-reports.json").write_text(json.dumps(reports, indent=2) + "\n")
    for index, (label, case) in enumerate(args.observation):
        import cv2

        case = Path(case)
        evaluation = json.loads((case / "evaluation.json").read_text())
        if not evaluation["pipeline_completed"]:
            raise ValueError("A complete real pipeline is required for the observation comparison")
        frames = evaluation["frames"]
        selected = (0, frames // 2, frames - 1)
        rows = []
        for title, path in (("DMD observation", case / "generated/first_frame.mp4"),
                            ("final PLY render", case / "reconstruction/gs_trajectory.mp4")):
            capture, images = cv2.VideoCapture(str(path)), []
            try:
                for frame in selected:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                    ok, pixels = capture.read()
                    if not ok:
                        raise ValueError(f"Could not decode actual frame {frame}")
                    images.append(Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)))
            finally:
                capture.release()
            rows.append((title, images))
        sheet(rows, [f"{label}, frame {frame}" for frame in selected],
              output / f"observation-vs-gs-{index}.png")
    print(output)


if __name__ == "__main__":
    main()
