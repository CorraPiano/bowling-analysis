"""
What the ball stage knows about a throw before looking for the ball: the video, the motion
of the camera, the lane (which is still, once the motion of the camera is removed) and how
the scene looks just before and just after each moment.
"""

import os
from functools import lru_cache

import cv2
import numpy as np
import pandas as pd

from lane_detection.Camera_Motion import estimate_camera_motion

LANE_WIDTH = 1.0668  # m
LANE_LENGTH = 18.288  # m, from the foul line to the head pin
BALL_RADIUS = 0.10795  # m
CORNERS = ["bottom_left", "bottom_right", "up_right", "up_left"]

VIEW_WIDTH = 700  # px, width of the reduced view of the lane used for the background
SAMPLE_PERIOD = 0.2  # s, between the views that are kept
BACKGROUND_VIEWS = 5  # consecutive views that make a background
BACKGROUND_DISTANCE = 0.4  # s, by then the ball has moved by many times its size


def move_points(matrix, points):
    """Apply a homography to an array of points (..., 2)."""
    points = np.asarray(points, dtype=float)
    moved = points @ matrix[:, :2].T + matrix[:, 2]
    return moved[..., :2] / moved[..., 2:]


class Scene:
    """Geometry of the lane in every frame. Lane coordinates are in metres: x from the left
    border, z from the foul line towards the pins."""

    def __init__(self, video_path, lane_csv):
        self.video_path = str(video_path)
        capture = cv2.VideoCapture(self.video_path)
        if not capture.isOpened():
            raise IOError("Error opening video file!")
        self.fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        self.size = int(capture.get(3)), int(capture.get(4))
        capture.release()

        lane = pd.read_csv(lane_csv)
        corners = np.stack(
            [lane[[f"{c}_x", f"{c}_y"]].to_numpy(float) for c in CORNERS], axis=1
        )
        motion = estimate_camera_motion(self.video_path)
        self.length = min(len(corners), len(motion.to_reference))
        self.to_reference = motion.to_reference[: self.length]
        self.from_reference = motion.from_reference[: self.length]
        # the lane does not move: the median removes the jitter of its detection
        self.lane = np.nanmedian(
            [move_points(m, c) for m, c in zip(self.to_reference, corners)], axis=0
        )
        self.backgrounds = None
        # the ball is looked for 25-30 times per second, whatever the video
        self.step = max(1, int(round(self.fps / 30)))
        if not self.valid():
            return
        metres = [[0, 0], [LANE_WIDTH, 0], [LANE_WIDTH, LANE_LENGTH], [0, LANE_LENGTH]]
        self.to_metres = cv2.getPerspectiveTransform(
            self.lane.astype(np.float32), np.float32(metres)
        )
        self.to_pixels = np.linalg.inv(self.to_metres)
        self.corners = np.array([move_points(m, self.lane) for m in self.from_reference])
        self._make_view()

    # ------------------------------------------------------------------ geometry

    def valid(self):
        """False when the corners cannot be those of a lane seen from its foul line."""
        left, right, top_right, top_left = self.lane
        near, far = right[0] - left[0], top_right[0] - top_left[0]
        height = min(left[1], right[1]) - max(top_left[1], top_right[1])
        return bool(self.length and far > 4 and near > 1.3 * far and height > far / 2)

    def radius_at(self, frame, y_contact):
        """Expected radius in pixels of a ball that touches the lane at the row(s) y."""
        bl, br, tr, tl = self.corners[frame]
        y = np.asarray(y_contact, dtype=float)
        left = bl[0] + (y - bl[1]) / (tl[1] - bl[1]) * (tl[0] - bl[0])
        right = br[0] + (y - br[1]) / (tr[1] - br[1]) * (tr[0] - br[0])
        return np.maximum(right - left, 1.0) * BALL_RADIUS / LANE_WIDTH

    def lane_position(self, frame, circles):
        """Position (x, z) in metres where circles (x, y, r) touch the lane."""
        circles = np.asarray(circles, dtype=float).reshape(-1, 3)
        contact = circles[:, :2] + np.c_[np.zeros(len(circles)), circles[:, 2]]
        return move_points(self.to_metres @ self.to_reference[frame], contact)

    def circle_at(self, frame, x, z, ratio=1.0):
        """Circle (x, y, r) of a ball that lies on the lane at (x, z) metres."""
        matrix = self.from_reference[frame] @ self.to_pixels
        contact = move_points(matrix, [[x, z]])[0]
        radius = float(self.radius_at(frame, contact[1])) * ratio
        return np.array([contact[0], contact[1] - radius, radius])

    def origin(self, frame):
        """A point of the scene, to measure positions that do not depend on the camera."""
        return self.corners[frame, 2:].mean(axis=0)

    # ------------------------------------------------------------------ background

    def _make_view(self):
        """Reduced and registered view of the lane, wide enough for the balls above it."""
        near = self.radius_at_reference()
        low = self.lane.min(axis=0) - [near, near]
        high = self.lane.max(axis=0) + [near, near]
        self.view_scale = min(1.0, VIEW_WIDTH / (high[0] - low[0]))
        self.view_size = tuple(
            int(v) for v in np.clip((high - low) * self.view_scale, 8, 1200)
        )
        self.to_view = np.diag([self.view_scale, self.view_scale, 1.0]) @ np.array(
            [[1, 0, -low[0]], [0, 1, -low[1]], [0, 0, 1.0]]
        )

    def radius_at_reference(self):
        return (self.lane[1, 0] - self.lane[0, 0]) * BALL_RADIUS / LANE_WIDTH

    def view(self, frame, image):
        """Lab view of a frame and the pixels of the view that the camera sees."""
        scale = self.view_scale
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        shrink = np.diag([small.shape[1] / image.shape[1], small.shape[0] / image.shape[0], 1])
        matrix = self.to_view @ self.to_reference[frame] @ np.linalg.inv(shrink)
        reduced = cv2.warpPerspective(small, matrix, self.view_size)
        whole = np.full(small.shape[:2], 255, np.uint8)
        seen = cv2.warpPerspective(whole, matrix, self.view_size)
        lab = cv2.cvtColor(cv2.GaussianBlur(reduced, (3, 3), 0), cv2.COLOR_BGR2LAB)
        return lab, seen > 250

    def read_frames(self, first=0, last=None):
        """Frames of the video, one at a time, with their index."""
        last = self.length - 1 if last is None else min(last, self.length - 1)
        capture = cv2.VideoCapture(self.video_path)
        for frame in range(last + 1):
            if frame < first:
                if not capture.grab():
                    break
                continue
            ret, image = capture.read()
            if not ret:
                break
            yield frame, image
        capture.release()

    def build_backgrounds(self):
        """
        Median of the views of each stretch of the video. A frame is compared with a stretch
        before it and one after it: who stands still is in both, and what a bowler uncovers
        is in one of them.
        """
        step = max(1, int(round(SAMPLE_PERIOD * self.fps)))
        views, masks, times = [], [], []
        for frame, image in self.read_frames():
            if frame % step == 0:
                lab, seen = self.view(frame, image)
                views.append(lab), masks.append(seen), times.append(frame / self.fps)
        self.times = np.array(times)
        size = self.window = min(BACKGROUND_VIEWS, len(views))
        self.backgrounds = []
        for start in range(len(views) - size + 1):
            stack = np.stack(views[start : start + size])
            seen = np.stack(masks[start : start + size])
            self.backgrounds.append(masked_median(stack, seen))
        return self

    def background_pair(self, frame):
        """(median, known pixels) before and after a frame; None beyond the video."""
        t = frame / self.fps
        before = np.searchsorted(self.times, t - BACKGROUND_DISTANCE, side="right")
        after = np.searchsorted(self.times, t + BACKGROUND_DISTANCE)
        first, last = before - self.window, after
        pair = [
            self.backgrounds[first] if first >= 0 else None,
            self.backgrounds[last] if last < len(self.backgrounds) else None,
        ]
        if pair == [None, None] or (pair[0] is None and pair[1] is None):
            pair[0 if t > self.times[-1] / 2 else 1] = self.backgrounds[
                0 if t > self.times[-1] / 2 else -1
            ]
        return pair


def masked_median(stack, seen):
    """Median over the first axis of the values that are seen, and where there is one."""
    count = seen.sum(axis=0)
    if seen.all():
        ordered = np.partition(stack, len(stack) // 2, axis=0)
        return ordered[len(stack) // 2], count > 0
    ordered = np.sort(np.where(seen[..., None], stack, 255), axis=0)
    index = (count // 2)[None, ..., None]  # what is not seen is sorted last
    return np.take_along_axis(ordered, index, axis=0)[0], count > 0


@lru_cache(maxsize=1)
def _load(video_path, lane_csv, _stamps):
    return Scene(video_path, lane_csv)


def load_scene(video_path, lane_csv):
    """The scene of a video; the last one is kept, because two steps of main.py need it."""
    stamps = tuple(os.stat(p).st_mtime for p in (video_path, lane_csv))
    return _load(str(video_path), str(lane_csv), stamps)
