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
# reading of the maps, in their pixels
THRESHOLD = 0.25  # lowest value of a line
MIN_ROWS = 10  # shortest line
SPREAD = 2.0  # largest distance of the points of a line from it
PAIRS = 4000  # pairs of points tried for each line
# lane width at the foul line / distance of the foul line from the horizon, that is lane
# width (1.07 m) / camera height: from a camera on a table to one held high
WIDTH_RATIO = (0.3, 2.5)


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


def ridge_points(heat):
    """All the ridges of a map: row, sub-pixel column and value of every local maximum along
    the rows. A row has several of them when several lanes are visible."""
    heat = np.pad(heat, ((0, 0), (1, 1)))  # a line can lie on the edge of the frame
    middle, before, after = heat[:, 1:-1], heat[:, :-2], heat[:, 2:]
    rows, columns = np.nonzero((middle > THRESHOLD) & (middle >= before) & (middle > after))
    value, before, after = (part[rows, columns] for part in (middle, before, after))
    shift = 0.5 * (after - before) / np.maximum(2 * value - before - after, 1e-6)
    return rows + 0.5, columns + 0.5 + shift, value


def find_ridges(heat, most=3):
    """The straight lines column = a * row + b of a map, strongest first, as (a, b, first
    row, last row): RANSAC over pairs of ridge points, one line at a time."""
    rows, columns, value = ridge_points(heat)
    lines, random = [], np.random.default_rng(0)
    while len(rows) >= MIN_ROWS and len(lines) < most:
        i, j = np.triu_indices(len(rows), 1)
        apart = np.abs(rows[i] - rows[j]) >= MIN_ROWS
        i, j = i[apart], j[apart]
        if len(i) == 0:
            break
        if len(i) > PAIRS:
            chosen = random.choice(len(i), PAIRS, replace=False)
            i, j = i[chosen], j[chosen]
        a = (columns[j] - columns[i]) / (rows[j] - rows[i])
        b = columns[i] - a * rows[i]
        distance = np.abs(a[:, None] * rows + b[:, None] - columns)
        best = ((distance < SPREAD) * value).sum(axis=1).argmax()
        on_line = distance[best] < SPREAD
        if on_line.sum() < MIN_ROWS:
            break
        a, b = fit_line(rows[on_line], columns[on_line], value[on_line])
        lines.append((a, b, rows[on_line].min(), rows[on_line].max()))
        others = np.abs(a * rows + b - columns) >= 2 * SPREAD
        rows, columns, value = rows[others], columns[others], value[others]
    return lines


def mean_along(heat, line, first, last):
    """Mean value of a map along a line, between two rows."""
    a, b = line[:2]
    rows = np.linspace(first, last, 60)
    columns = np.float32(a * rows + b - 0.5)[None]
    return float(cv2.remap(heat, columns, np.float32(rows - 0.5)[None], cv2.INTER_LINEAR).mean())


def find_across(heat):
    """The line row = a * column + b that crosses the lanes, None if there is none."""
    lines = find_ridges(heat.T, most=1)
    return lines[0][:2] if lines else None


def lanes_from_heat(heat, frame_size):
    """The lanes of the maps, most likely first: every left border is paired with every
    right one and only the pairs that can be a lane seen in perspective are kept. A lane is
    a dictionary: 'left', 'right' and 'foul' are pairs of points (x, y), the borders from
    their far end to the foul line; 'pins' is the height of the pin line, None if unseen."""
    foul = find_across(heat[3])
    pins = find_across(heat[4])
    if foul is None:
        return []
    height, width = heat.shape[1:]
    sx, sy = frame_size[0] / width, frame_size[1] / height
    foul_heat, middles = heat[3].max(axis=0), np.arange(width) + 0.5

    lanes = []
    lefts, rights = find_ridges(heat[1]), find_ridges(heat[2])
    for left in lefts:
        for right in rights:
            # where the borders cross the foul line: row = foul(column), column = a * row + b
            ends = [
                (foul[0] * b + foul[1]) / (1 - foul[0] * a) for a, b, *_ in (left, right)
            ]
            (x1, x2) = (line[0] * y + line[1] for line, y in zip((left, right), ends))
            row, lane_width = sum(ends) / 2, x2 - x1
            narrowing = right[0] - left[0]  # of the width, for every row going away
            if lane_width <= 0 or narrowing <= 0:
                continue
            depth = lane_width / narrowing  # rows from the foul line to the vanishing point
            if not WIDTH_RATIO[0] <= lane_width * sx / (depth * sy) <= WIDTH_RATIO[1]:
                continue
            top = max(min(left[2], right[2]), row - depth + 1)
            if row - top < MIN_ROWS:
                continue

            # the borders are seen along their whole length and the foul line goes from one
            # to the other, not beyond
            inside = (middles > x1) & (middles < x2)
            beside = np.abs(middles - (x1 + x2) / 2) < 0.8 * lane_width
            beside &= ~inside
            score = (
                mean_along(heat[1], left, top, row)
                * mean_along(heat[2], right, top, row)
                * foul_heat[inside].mean()
                * (1 - (foul_heat[beside].mean() if beside.any() else 0))
            )
            lane = {
                key: tuple(((line[0] * y + line[1]) * sx, y * sy) for y in (top, end))
                for key, line, end in (("left", left, ends[0]), ("right", right, ends[1]))
            }
            lane["foul"] = (lane["left"][1], lane["right"][1])
            lane["pins"] = None
            if pins is not None:
                # row of the pin line at the lane centre, that lies below the horizon
                centre = ((left[0] + right[0]) * top + left[1] + right[1]) / 2
                far = pins[0] * centre + pins[1]
                if row - depth < far < row:
                    lane["pins"] = far * sy
            lane["score"] = float(score)
            lanes.append(lane)
    return sorted(lanes, key=lambda lane: -lane["score"])


def find_lanes(image, shift=0):
    """The lanes of lanes_from_heat in an image. The network looks for the lane near the
    middle: shift moves the image to the right by some pixels to look at another one."""
    model = load_model()
    if model is None:
        return []
    height, width = image.shape[:2]
    if shift:
        move = np.float32([[1, 0, shift], [0, 1, 0]])
        image = cv2.warpAffine(image, move, (width, height), borderMode=cv2.BORDER_REFLECT_101)
    lanes = lanes_from_heat(predict(model, [image])[0], (width, height))
    for lane in lanes:
        for key in ("left", "right", "foul"):
            lane[key] = tuple((x - shift, y) for x, y in lane[key])
    return lanes


def x_on(line, y):
    (x1, y1), (x2, y2) = line
    return x1 + (x2 - x1) * (y - y1) / (y2 - y1 + 1e-9)


def y_on(line, x):
    (x1, y1), (x2, y2) = line
    return y1 + (y2 - y1) * (x - x1) / (x2 - x1 + 1e-9)
