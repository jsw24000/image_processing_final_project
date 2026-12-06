"""Bounded OpenGL camera presets in the exact upstream JSON representation."""
import math

PRESETS = ("landscape", "lateral", "forward", "orbit")


def camera_preset(name: str, frames=24, height=480, width=704) -> dict:
    if name not in PRESETS:
        raise ValueError("Unknown trajectory preset")
    cameras = []
    for i in range(frames):
        t = i / (frames - 1)
        if name == "landscape":
            x, z, yaw = 0.45 * t, -0.8 * t, 0.08 * t
        elif name == "lateral":
            x, z, yaw = 0.8 * t, 0, 0
        elif name == "forward":
            x, z, yaw = 0, -1.0 * t, 0
        else:
            yaw = 0.2 * t
            x, z = 4 * math.sin(yaw), 4 * (math.cos(yaw) - 1)
        cameras.append({"quaternion": [math.cos(yaw / 2), 0, math.sin(yaw / 2), 0],
                        "position": [x, 0, z], "fx": width * 0.8, "fy": width * 0.8,
                        "cx": width / 2, "cy": height / 2})
    return {"resolution": [frames, height, width], "image_index": 0, "cameras": cameras}
