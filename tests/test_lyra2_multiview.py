import hashlib
import json

import numpy as np
import pytest
from PIL import Image

from scripts.run_lyra2_multiview import prepare_images


def test_direct_views_preserve_inputs_and_do_not_invent_calibration(tmp_path):
    images = []
    for index, size in enumerate([(1024, 649), (1575, 999), (1575, 998)]):
        path = tmp_path / f"source-{index}.png"
        Image.new("RGB", size, color=(index * 80, 70, 100)).save(path)
        images.append(path)
    before = [hashlib.sha256(path.read_bytes()).hexdigest() for path in images]
    manifest = prepare_images(images, tmp_path / "prepared", [480, 704])
    assert manifest["input_views"] == 3
    assert manifest["camera_extrinsics"] is None and manifest["camera_intrinsics"] is None
    assert [entry["source_sha256"] for entry in manifest["images"]] == before
    assert [hashlib.sha256(path.read_bytes()).hexdigest() for path in images] == before
    for entry in manifest["images"]:
        with Image.open(tmp_path / "prepared" / entry["prepared_file"]) as pixels:
            assert pixels.size == (704, 480)
            assert np.asarray(pixels).shape == (480, 704, 3)
        assert entry["preprocessing"]["crop_xyxy"] == [0, 0, *entry["preprocessing"]["source_size"]]
    assert json.loads((tmp_path / "prepared/manifest.json").read_text()) == manifest
    with pytest.raises(FileExistsError):
        prepare_images(images, tmp_path / "prepared", [480, 704])


def test_direct_views_refuse_incomplete_or_duplicate_inputs(tmp_path):
    path = tmp_path / "source.png"
    Image.new("RGB", (100, 100)).save(path)
    for images in ([path], [path, path], [path, tmp_path / "missing.png"]):
        with pytest.raises(ValueError):
            prepare_images(images, tmp_path / "rejected", [480, 704])
        assert not (tmp_path / "rejected").exists()
