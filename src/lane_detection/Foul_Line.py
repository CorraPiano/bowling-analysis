"""Foul line found on the people-free background of a video.

The background is the median of the frames registered on the reference one (Camera_Motion).
The small lane network (lane_model) gives the approximate line, then it is snapped to the
strongest step of brightness that runs across the whole lane. When the network sees no lane
the line comes from the classic detector instead.
"""

import cv2
import numpy as np

from lane_detection.Bottom_Line_Detection import bottom_detection
from utility.Parallel import map_frames

# all in pixels of a 1080 pixel high frame
REACH = 30  # largest correction of the network line
SIGMA = 20  # preference for small corrections
MIN_STEP = 2.0  # weakest step (grey levels) worth snapping to
DEFAULT_HEIGHT = 0.95  # height of the line in the frame when nothing is found


def snap_to_step(image, line):
    """Move a line, given by its two ends on the lane borders, to the closest strong step
    of brightness; unchanged if there is none."""
    scale = image.shape[0] / 1080
    reach, margin = int(REACH * scale), int(6 * scale) + 2
    line = np.array(line, float)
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


def median_of_detections(cap, motion):
    """Median, in the reference frame, of the lines found in the single frames by the
    classic detector; None if it finds nothing."""
    lines = map_frames(cap, lambda _, frame: bottom_detection(frame), len(motion.to_reference))
    width = motion.size[0]
    ends = []
    for line, matrix in zip(lines, motion.to_reference):
        if line is None:
            continue
        (x1, y1), (x2, y2) = cv2.perspectiveTransform(
            np.float64(line).reshape(1, 2, 2), matrix
        )[0]
        if x1 != x2:
            # height of the line at the two sides of the frame
            ends.append(y1 + (y2 - y1) * (np.array([0, width]) - x1) / (x2 - x1))
    if not ends:
        return None
    left, right = np.median(ends, axis=0)
    return np.array([(0, left), (width, right)], float)


def find_foul_line(cap, motion):
    """The foul line in the reference frame without the network, as two points (x, y)."""
    line = median_of_detections(cap, motion)
    if line is None:
        print("Foul line not found: a default one is used")
        width, height = motion.size
        y = DEFAULT_HEIGHT * height
        line = np.array([(0, y), (width, y)], float)
    return line
