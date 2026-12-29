"""The lane of a video: one fixed lane that follows the camera.

The lane does not move, only the camera does. So its four corners are found once, in the
reference frame, and the camera motion alone carries them to every other frame: the lane
cannot jump between frames, and the position of the ball on it does not either.

The lanes come from the network (lane_model), that proposes only pairs of borders that can
be a lane in perspective. Several lanes can be visible: the one of the throw is the one
whose pins fall.
"""

import cv2
import numpy as np
import pandas as pd

from lane_detection import lane_model
from lane_detection.Camera_Motion import (
    estimate_camera_motion,
    registered_views,
    transform,
)
from lane_detection.Foul_Line import find_foul_line, snap_to_step
from lane_detection.Lateral_Lines_detection import find_lane
from lane_detection.Upper_Line_Detection import PIN_TO_LANE_WIDTH, find_pin_height

CORNERS = ("bottom_left", "bottom_right", "up_left", "up_right")
DEFAULT_PIN_HEIGHT = 0.25  # height of the pin base in the frame when no pins are seen
PITCH = 1.5  # distance between two lanes, gutters included, over the lane width
MORE_CHANGE = 4  # the pins of another lane must change this much more than the ones found


def intersection(line_1, line_2):
    """Crossing point of two lines, each given by two points."""
    (a, b), (c, d) = (np.c_[np.float64(line), [1, 1]] for line in (line_1, line_2))
    x, y, w = np.cross(np.cross(a, b), np.cross(c, d))
    return x / w, y / w


def classic_lane(cap, background, motion):
    """The lane found without the network, near the centre of the frames."""
    width, height = motion.size
    foul = find_foul_line(cap, motion)
    middle = [(width / 2, height / 2)]
    centre_x = np.median([transform(middle, m)[0, 0] for m in motion.to_reference])
    left, right = find_lane(background, lane_model.y_on(foul, centre_x), centre_x)
    return {"left": left, "right": right, "foul": foul}


def change_in(start, end, lane, bottom, top):
    """Mean difference between two views inside a lane, between two heights."""
    x1, x2 = (lane_model.x_on(lane[side], bottom) for side in ("left", "right"))
    rows = slice(max(int(top), 0), max(int(bottom), 0))
    columns = slice(max(int(x1), 0), max(int(x2), 0))
    a, b = (np.float32(view[rows, columns]) for view in (start, end))
    return float(np.abs(a - b).mean()) if a.size else 0.0


def pin_change(start, end, lane):
    """How much the pins of a lane change during the video, and the floor before them."""
    pin_y = lane["pin_y"]
    width = lane_model.x_on(lane["right"], pin_y) - lane_model.x_on(lane["left"], pin_y)
    pins = change_in(start, end, lane, pin_y, pin_y - PIN_TO_LANE_WIDTH * width)
    foul = np.mean([y for _, y in lane["foul"]])
    floor = change_in(start, end, lane, pin_y + 0.5 * (foul - pin_y), pin_y + 0.2 * (foul - pin_y))
    return pins, floor


def find_thrown_lane(views, template_path):
    """The lane of the throw among the ones of the network, None if it sees none."""
    background, start, end = views
    lanes = lane_model.find_lanes(background)
    if not lanes:
        return None
    x1, x2 = (x for x, _ in lanes[0]["foul"])
    centre, width = (x1 + x2) / 2, x2 - x1
    for shift in (PITCH * width, -PITCH * width):  # look at the lanes beside the first
        lanes += lane_model.find_lanes(background, shift)[:1]

    best, best_change = None, None
    for lane in lanes:
        x1, x2 = (x for x, _ in lane["foul"])
        if best is not None and abs((x1 + x2) / 2 - centre) < width / 2:
            continue  # another view of the first lane
        lane["pin_y"] = find_pin_height((start, background), template_path, lane)
        pins, floor = (0.0, 0.0) if lane["pin_y"] is None else pin_change(start, end, lane)
        if best is None:
            best, best_change = lane, pins
        # someone standing there changes the floor even more
        elif pins > MORE_CHANGE * max(best_change, 1.0) and floor < pins:
            print("The pins fall in another lane, that is taken")
            best, best_change = lane, pins
    return best


def detect_lane(video_path, template_path):
    """DataFrame with the four corners of the lane in every frame."""
    motion = estimate_camera_motion(video_path)
    width, height = motion.size
    cap = cv2.VideoCapture(str(video_path))
    views = registered_views(cap, motion)

    lane = find_thrown_lane(views, template_path)
    if lane is None:
        print("No lane seen by the network: classic search")
        lane = classic_lane(cap, views[0], motion)
        lane["pin_y"] = find_pin_height(views[1::-1], template_path, lane)
    else:
        lane["foul"] = snap_to_step(views[0], lane["foul"])
    cap.release()
    if lane["pin_y"] is None:
        print("Pins not found: a default height is used")
        lane["pin_y"] = DEFAULT_PIN_HEIGHT * height
    pin_line = [(0, lane["pin_y"]), (width, lane["pin_y"])]

    corners = [
        intersection(across, lane[side])
        for across in (lane["foul"], pin_line)
        for side in ("left", "right")
    ]
    rows = [transform(corners, matrix).ravel() for matrix in motion.from_reference]
    points = pd.DataFrame(rows, columns=[f"{c}_{axis}" for c in CORNERS for axis in "xy"])
    points.insert(0, "Frame", np.arange(len(points)))
    return points.round(2)
