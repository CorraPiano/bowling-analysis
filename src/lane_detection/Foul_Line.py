"""Foul line found on the people-free background of a video, then followed in every frame.

The frames are registered on the middle one and their median removes the bowler and the
ball. The small lane network (lane_model) gives the approximate line, then it is snapped
to the strongest step of brightness that runs across the whole lane. When the camera
moves, one homography per frame is not accurate enough on the floor (parallax), so the
line is snapped again in every frame.
"""

import cv2
import numpy as np

from lane_detection import lane_model
from lane_detection.Lateral_Lines_detection import frame_features, register_video
from utility.Parallel import map_frames

SAMPLES = 25  # frames used to build the background
# all in pixels of a 1080 pixel high frame
REACH = 30  # largest correction of the network line
SIGMA = 20  # preference for small corrections
MIN_STEP = 2.0  # weakest step (grey levels) worth snapping to
STILL = 3  # largest corner displacement of a camera that does not move
SMOOTHING = 5  # frames of the moving median of the snapped lines


class RegisteredLines(list):
    """One foul line per frame, already consistent with the camera motion."""


def background_and_homographies(cap):
    """Median of registered frames and the homography of every frame to its reference."""
    step = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // SAMPLES, 1)

    def read(i, frame):
        return frame_features(frame), frame if i % step == 0 else None, frame.shape[:2]

    frames = map_frames(cap, read)
    if not frames:
        return None, []
    height, width = frames[0][2]
    homographies = register_video([f[0] for f in frames], (width, height))
    stack = np.stack(
        [
            cv2.warpPerspective(sample, h, (width, height), borderMode=cv2.BORDER_REPLICATE)
            for (_, sample, _), h in zip(frames, homographies)
            if sample is not None
        ]
    )
    # by bands to limit memory
    background = np.concatenate(
        [np.median(stack[:, y : y + 120], axis=0) for y in range(0, height, 120)]
    ).astype(np.uint8)
    return background, homographies


def lane_ends(found):
    """The foul line of the network, cut at the lane borders: two points (x, y)."""
    (x1, y1), (x2, y2) = found["foul"]
    centre_y = (y1 + y2) / 2
    ends = [
        x if found.get(side) is None else lane_model.x_on(found[side], centre_y)
        for side, x in (("left", x1), ("right", x2))
    ]
    return np.array([(x, lane_model.y_on(found["foul"], x)) for x in ends])


def snap_to_step(image, line):
    """Move a line, given by its two ends on the lane borders, to the closest strong step
    of brightness; unchanged if there is none."""
    scale = image.shape[0] / 1080
    reach, margin = int(REACH * scale), int(6 * scale) + 2
    (x1, y1), (x2, y2) = line
    if x2 - x1 < 20:
        return line
    slope, centre_x, centre_y = (y2 - y1) / (x2 - x1), (x1 + x2) / 2, (y1 + y2) / 2
    inset = 0.04 * (x2 - x1)
    columns = np.linspace(x1 + inset, x2 - inset, 300).astype(np.float32)

    # only the rows that can be reached are converted
    top = int(max(min(y1, y2) - reach - margin - 20, 0))
    bottom = int(min(max(y1, y2) + reach + margin + 20, image.shape[0]))
    if bottom - top < 10:
        return line
    gray = cv2.cvtColor(image[top:bottom], cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)
    offsets = np.arange(-reach - margin, reach + margin + 1, dtype=np.float32)
    inner = slice(margin, -margin)
    prior = np.exp(-0.5 * (offsets[inner] / (SIGMA * scale)) ** 2)

    best = (0.0, 0.0, 0.0, 0.0)  # score, step, offset, slope correction
    for tilt in np.linspace(-0.02, 0.02, 9):
        rows = centre_y - top + (slope + tilt) * (columns - centre_x)
        map_x = np.repeat(columns[None], len(offsets), axis=0)
        map_y = (rows[None] + offsets[:, None]).astype(np.float32)
        band = cv2.remap(gray, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # signed median: only a step with the same sign across the lane counts
        step = np.abs(np.median(np.roll(band, -2, 0) - np.roll(band, 2, 0), axis=1))[inner]
        score = step * prior
        i = int(score.argmax())
        if score[i] > best[0]:
            best = (score[i], step[i], offsets[inner][i], tilt)

    _, step, offset, tilt = best
    if step < MIN_STEP:
        return line
    return line + [(0, offset + tilt * (x1 - centre_x)), (0, offset + tilt * (x2 - centre_x))]


def follow_line(cap, line, homographies, size):
    """The line of the reference frame in every frame, as [x1, y1, x2, y2]."""
    height, width = size
    mapped = [cv2.perspectiveTransform(line[None], np.linalg.inv(h))[0] for h in homographies]
    corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    shifts = [np.abs(cv2.perspectiveTransform(corners[None], h)[0] - corners).max() for h in homographies]
    if np.percentile(shifts, 90) > STILL:
        snapped = map_frames(
            cap, lambda i, frame: snap_to_step(frame, mapped[i]), max_frames=len(mapped)
        )
        # the camera moves smoothly while single homographies can be off: the median is
        # taken on the snapped positions, not on the corrections
        half = SMOOTHING // 2
        mapped[: len(snapped)] = [
            np.median(snapped[max(i - half, 0) : i + half + 1], axis=0) for i in range(len(snapped))
        ]
    return RegisteredLines(points.ravel().tolist() for points in mapped)


def find_foul_lines(cap, detect):
    """RegisteredLines [x1, y1, x2, y2] for every frame. Without the network, or if it
    does not see a foul line, the median of the lines of the per frame detector `detect`
    in the reference frame is followed instead. None if that finds nothing either."""
    background, homographies = background_and_homographies(cap)
    if background is None:
        return None
    height, width = background.shape[:2]
    model = lane_model.load_model()
    found = None
    if model is not None:
        maps = lane_model.predict(model, [background])[0]
        found = lane_model.lines_from_heat(maps, (width, height))

    if found is not None and found["foul"] is not None:
        line = snap_to_step(background, lane_ends(found))
    else:
        lines = map_frames(cap, lambda _, frame: detect(frame), max_frames=len(homographies))
        points = [
            cv2.perspectiveTransform(np.float64(d).reshape(1, 2, 2), h)[0]
            for d, h in zip(lines, homographies)
            if d is not None
        ]
        if not points:
            return None
        # height of every detection (horizontal segments) at the two sides of the frame
        ends = [
            p[0, 1] + (p[1, 1] - p[0, 1]) * (np.array([0, width]) - p[0, 0]) / (p[1, 0] - p[0, 0])
            for p in points
            if p[0, 0] != p[1, 0]
        ]
        if not ends:
            return None
        left, right = np.median(ends, axis=0)
        line = np.array([(0, left), (width, right)], float)

    return follow_line(cap, line, homographies, (height, width))
