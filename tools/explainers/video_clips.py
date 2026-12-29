"""The three real clips of the video explainers, as the frames each model gets. Used by the exporters of the video models."""
from pathlib import Path

import cv2
import numpy as np
import torch

HOME = Path.home() / ".cache/explainer-clips/ready"
CLIPS = {
    "horse-1": {"title": "Horse and rider, bush jump", "credit": "Ottomar Anschütz, 1888, public domain",
                "url": "https://commons.wikimedia.org/wiki/File:Pferd_und_Reiter_Springen_uber_ein_Hindernis.webm"},
    "horse-2": {"title": "Horse and rider, in the air", "credit": "Ottomar Anschütz, 1888, public domain",
                "url": "https://commons.wikimedia.org/wiki/File:Pferd_und_Reiter_Springen_uber_ein_Hindernis.webm"},
    "surfing": {"title": "Body surfing, no person in view", "credit": "JaredMcKenzie, 2026, CC0",
                "url": "https://commons.wikimedia.org/wiki/File:Body_surfing_a_wave.webm"},
}


def frames(name: str, count: int, rate: float) -> tuple[torch.Tensor, float]:
    """`count` frames at `rate` per second from the middle of the clip, (T, C, H, W) bytes in RGB, and the start in seconds.
    The rule is the same for every clip: no moment was picked by hand."""
    cap = cv2.VideoCapture(str(HOME / f"{name}.mp4"))
    fps, all_ = cap.get(cv2.CAP_PROP_FPS), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        all_.append(f)
    step = fps / rate
    start = (len(all_) - 1 - (count - 1) * step) / 2
    assert start >= 0, f"{name} is too short for {count} frames at {rate} a second"
    pick = [round(start + i * step) for i in range(count)]
    a = np.stack([cv2.cvtColor(all_[i], cv2.COLOR_BGR2RGB) for i in pick])
    return torch.from_numpy(a.transpose(0, 3, 1, 2).copy()), start / fps
