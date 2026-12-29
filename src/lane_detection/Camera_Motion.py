"""Motion of the camera, estimated once per video and shared by all the stages.

Every frame gets the homography that maps its pixels to the ones of the reference frame,
the middle one. Two steps, both on corners followed with optical flow at half size:
  1. chain: a similarity (shift, rotation, zoom) between consecutive frames. It survives
     fast motion, but its small errors add up. A homography is worse here: its two extra
     parameters are not measurable between close frames and make the chain drift.
  2. correction: every frame, already aligned by the chain, is registered directly on the
     reference one with a homography. This removes the drift and the change of perspective.
RANSAC leaves out what does not move with the scene: people, ball, static overlays.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from utility.Parallel import map_frames

HALF = np.diag([0.5, 0.5, 1.0])  # full size pixels -> half size ones
GRID = (4, 6)  # rows and columns of cells, so that the corners cover the whole frame
CORNERS_PER_CELL = 30
ROUND_TRIP = 0.7  # pixels, largest error of a corner followed forwards and backwards
INLIER = 1.0  # pixels, largest error of a corner that agrees with the motion
MIN_INLIERS = 30  # below this the direct registration is not trusted
MAX_CORRECTION = 0.05  # of the frame width: the chain cannot be more wrong than this
SAMPLES = 25  # frames used to build the background


@dataclass(frozen=True)
class CameraMotion:
    to_reference: np.ndarray  # (frames, 3, 3), pixels of a frame -> reference frame
    from_reference: np.ndarray  # the inverse matrices
    reference: int  # index of the reference frame
    size: tuple  # width and height of the frames


def transform(points, matrix):
    """Apply a homography to a list of points (x, y)."""
    points = np.float64(points).reshape(1, -1, 2)
    return cv2.perspectiveTransform(points, matrix)[0]


def find_corners(gray):
    """Corners to follow, spread over the frame."""
    height, width = gray.shape
    found = [np.empty((0, 1, 2), np.float32)]
    for rows in np.array_split(np.arange(height), GRID[0]):
        for columns in np.array_split(np.arange(width), GRID[1]):
            cell = gray[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
            corners = cv2.goodFeaturesToTrack(cell, CORNERS_PER_CELL, 0.01, 8)
            if corners is not None:
                found.append(corners + np.float32([columns[0], rows[0]]))
    return np.concatenate(found)


def follow(image, other, points, levels):
    """Positions in the other image of the points that can be followed there and back."""
    if len(points) == 0:
        return points, points
    options = dict(winSize=(21, 21), maxLevel=levels)
    moved, there, _ = cv2.calcOpticalFlowPyrLK(image, other, points, None, **options)
    back, here, _ = cv2.calcOpticalFlowPyrLK(other, image, moved, None, **options)
    error = np.linalg.norm((points - back).reshape(-1, 2), axis=1)
    good = (there.ravel() == 1) & (here.ravel() == 1) & (error < ROUND_TRIP)
    return points[good], moved[good]


def motion_between(previous, current):
    """Similarity from a frame to the previous one, None if it cannot be measured."""
    before, after = follow(previous, current, find_corners(previous), levels=3)
    if len(before) < 12:
        return None
    matrix, _ = cv2.estimateAffinePartial2D(
        after, before, method=cv2.RANSAC, ransacReprojThreshold=INLIER
    )
    return None if matrix is None else np.vstack([matrix, [0, 0, 1]])


def correction_on(reference, corners, gray, matrix):
    """Homography that completes the alignment of a frame, given its approximate matrix to
    the reference frame; None if it cannot be trusted."""
    height, width = gray.shape
    aligned = cv2.warpPerspective(gray, matrix, (width, height))
    target, source = follow(reference, aligned, corners, levels=2)
    if len(target) < MIN_INLIERS:
        return None
    correction, inliers = cv2.findHomography(source, target, cv2.USAC_MAGSAC, INLIER)
    if correction is None or inliers.sum() < MIN_INLIERS:
        return None
    # judged on the part of the frame where there is something to compare
    found = target[inliers.ravel() == 1].reshape(-1, 2)
    box = np.array([found.min(axis=0), found.max(axis=0)])
    if np.any(box[1] - box[0] < 0.3 * np.array([width, height])):
        return None
    ends = [(x, y) for x in box[:, 0] for y in box[:, 1]]
    if np.abs(transform(ends, correction) - ends).max() > MAX_CORRECTION * width:
        return None
    return correction / correction[2, 2]


def register(grays):
    """Matrices (half size pixels) from every frame to the middle one."""
    n, middle = len(grays), len(grays) // 2
    with ThreadPoolExecutor() as pool:
        steps = list(pool.map(motion_between, grays[:-1], grays[1:]))

        # a step that cannot be measured repeats the last one: the camera keeps moving
        chain, last = [np.eye(3)], np.eye(3)
        for step in steps:
            last = last if step is None else step
            chain.append(chain[-1] @ last)
        chain = np.linalg.inv(chain[middle]) @ np.array(chain)

        corners = find_corners(grays[middle])
        corrections = list(
            pool.map(
                lambda gray, matrix: correction_on(grays[middle], corners, gray, matrix),
                grays,
                chain,
            )
        )
    corrections[middle] = np.eye(3)
    known = [i for i, c in enumerate(corrections) if c is not None]
    values = np.array([corrections[i].ravel() for i in known])
    filled = [np.interp(np.arange(n), known, values[:, k]) for k in range(9)]
    return np.stack(filled, axis=1).reshape(-1, 3, 3) @ chain


@lru_cache(maxsize=2)
def _estimate(path, _modified, _size):
    def half_gray(_, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        size = frame.shape[1], frame.shape[0]
        return cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), size

    cap = cv2.VideoCapture(path)
    frames = map_frames(cap, half_gray)
    cap.release()
    if not frames:
        raise ValueError(f"No frames in {path}")
    to_reference = np.linalg.inv(HALF) @ register([gray for gray, _ in frames]) @ HALF
    to_reference /= to_reference[:, 2:, 2:]
    return CameraMotion(
        to_reference, np.linalg.inv(to_reference), len(frames) // 2, frames[0][1]
    )


def estimate_camera_motion(video_path):
    """CameraMotion of a video; measured once per process, then remembered."""
    path = Path(video_path).resolve()
    info = path.stat()
    return _estimate(str(path), info.st_mtime_ns, info.st_size)


def median_image(images):
    """Median of some images, by bands to limit memory."""
    return np.concatenate(
        [
            np.median([image[y : y + 120] for image in images], axis=0)
            for y in range(0, len(images[0]), 120)
        ]
    ).astype(np.uint8)


def registered_views(cap, motion):
    """The scene in the reference frame, without what moves: median of frames of the whole
    video, of its first third (the pins stand) and of its end (the pins are hit)."""
    width, height = motion.size
    n = len(motion.to_reference)
    step = max(n // SAMPLES, 1)

    def align(i, frame):
        if i % step:
            return None
        return cv2.warpPerspective(
            frame, motion.to_reference[i], (width, height), borderMode=cv2.BORDER_REPLICATE
        )

    stack = [f for f in map_frames(cap, align, max_frames=n) if f is not None]
    third = max(len(stack) // 3, 1)
    return median_image(stack), median_image(stack[:third]), median_image(stack[-3:])
