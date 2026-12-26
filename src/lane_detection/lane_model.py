"""Lane borders and foul line predicted by a small network trained on synthetic lanes
(MobileNetV3-Small encoder, ImageNet weights from timm, Apache-2.0, light FPN decoder).

All coordinates returned are in pixels of the input frame.
"""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT = 448, 256  # network input
MODEL_PATH = Path(__file__).resolve().parent / "lane_model.onnx"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


@lru_cache(maxsize=1)
def load_model():
    """The exported network, None if it is not available."""
    if not MODEL_PATH.exists():
        return None
    return cv2.dnn.readNetFromONNX(str(MODEL_PATH))


def predict(model, frames):
    """Probability maps (N, 5, HEIGHT/2, WIDTH/2): lane, left, right, foul line, pin line.
    Each frame is also seen mirrored and the two predictions are averaged."""
    out = []
    for frame in frames:
        small = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        x = ((small[..., ::-1].astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
        model.setInput(np.ascontiguousarray(x))
        direct = model.forward()[0].copy()
        model.setInput(np.ascontiguousarray(x[..., ::-1]))
        mirrored = model.forward()[0][..., ::-1][[0, 2, 1, 3, 4]]
        logits = (direct + mirrored) / 2
        out.append(1 / (1 + np.exp(-logits)))
    return np.stack(out)


def fit_line(t, p, weight):
    """Robust fit p = a * t + b by iteratively reweighted least squares."""
    w = weight.copy()
    for _ in range(8):
        a, b = np.polyfit(t, p, 1, w=np.sqrt(w))
        residual = np.abs(p - (a * t + b))
        scale = max(np.median(residual) * 2, 0.6)
        w = weight / (1 + (residual / scale) ** 2)
    return a, b


def ridge(heat, threshold):
    """For every row the sub-pixel position of the maximum, where it is high enough."""
    peak = heat.argmax(1)
    value = heat[np.arange(len(heat)), peak]
    rows = np.flatnonzero(value > threshold)
    positions = []
    for r in rows:
        low, high = max(peak[r] - 2, 0), min(peak[r] + 3, heat.shape[1])
        w = heat[r, low:high] ** 2
        positions.append((w * np.arange(low, high)).sum() / w.sum())
    return rows.astype(float), np.array(positions), value[rows]


def lines_from_heat(heat, frame_size=(1920, 1080), threshold=0.25):
    """{'left', 'right', 'foul'}: ((x1, y1), (x2, y2)) or None, and 'score' of each."""
    oh, ow = heat.shape[1:]
    sx, sy = frame_size[0] / ow, frame_size[1] / oh
    lines = {"score": {}}
    for key, channel in (("left", 1), ("right", 2)):
        rows, xs, weight = ridge(heat[channel], threshold)
        if len(rows) < 10:
            lines[key] = None
            continue
        a, b = fit_line(rows + 0.5, xs + 0.5, weight)
        low, high = rows.min() + 0.5, rows.max() + 0.5
        lines[key] = tuple(((a * r + b) * sx, r * sy) for r in (low, high))
        lines["score"][key] = float(weight.mean())
    columns, ys, weight = ridge(heat[3].T, threshold)
    if len(columns) < 8:
        lines["foul"] = None
    else:
        a, b = fit_line(columns + 0.5, ys + 0.5, weight)
        low, high = columns.min() + 0.5, columns.max() + 0.5
        lines["foul"] = tuple((c * sx, (a * c + b) * sy) for c in (low, high))
        lines["score"]["foul"] = float(weight.mean())
    return lines


def x_on(line, y):
    (x1, y1), (x2, y2) = line
    return x1 + (x2 - x1) * (y - y1) / (y2 - y1 + 1e-9)


def y_on(line, x):
    (x1, y1), (x2, y2) = line
    return y1 + (y2 - y1) * (x - x1) / (x2 - x1 + 1e-9)
