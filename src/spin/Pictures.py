"""
Reading of the ball images: one sequential pass over the video, keeping in memory only the
small image of the ball of each frame.

Some videos repeat pictures to reach a higher frame rate (24 -> 30, 30 -> 60). A repeated
picture shows a ball that does not turn, so repeats must be found before measuring the spin.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

from spin.Registration import DISC_SIZE, extract_disc
from spin.Texture import SURFACE_RADIUS

# ==============================================================================
#                            CONFIGURATION PARAMETERS
# ==============================================================================

BLOCK_SIZE = 16  # pixels, side of the blocks on which two frames are compared
MAX_REPEAT_CHANGE = 10  # grey levels, a repeated picture changes less in all the blocks...
MAX_REPEAT_RATIO = 0.35  # ...and much less than the pictures around it
NEIGHBOURS = 6  # frames on each side that tell how much a new picture changes
NEW_PICTURE_PERCENTILE = 80  # of those changes: right also if half of the frames are repeated
MIN_REPEAT_SHARE = 0.1  # with fewer repeats the video was not made from a slower one
MAX_CLOCK_ERROR = 2.0  # frames, spread of the errors of an even clock


@dataclass
class BallPictures:
    """Images of the ball at regular intervals of time."""

    discs: np.ndarray  # (n, DISC_SIZE, DISC_SIZE, 3), see extract_disc
    detected: np.ndarray  # (n,) bool, the ball was found: its position is not interpolated
    usable: np.ndarray  # (n,) bool, False where there is no new image of the whole ball
    position: np.ndarray  # (n,) video frame of each image, not always an integer
    rate: float  # images per second
    video_fps: float  # frames per second of the file, repeats included


# ==============================================================================
#                              AUXILIARY FUNCTIONS
# ==============================================================================


def picture_change(first: np.ndarray, second: np.ndarray) -> float:
    """Largest mean difference between the blocks of two grey frames."""
    rows, cols = first.shape[0] // BLOCK_SIZE, first.shape[1] // BLOCK_SIZE
    difference = cv2.absdiff(first, second)[: rows * BLOCK_SIZE, : cols * BLOCK_SIZE]
    return float(cv2.resize(difference, (cols, rows), interpolation=cv2.INTER_AREA).max())


def find_repeats(changes: np.ndarray) -> np.ndarray:
    """
    Repeated frames, given the change of each frame from the previous one.
    If only a small ball moves in the scene, new pictures change little too: this is why a
    repeat must also change much less than the frames around it.
    """
    padded = np.pad(changes, NEIGHBOURS, mode="reflect")
    around = np.lib.stride_tricks.sliding_window_view(padded, 2 * NEIGHBOURS + 1)
    usual = np.percentile(around, NEW_PICTURE_PERCENTILE, axis=1)
    repeated = (changes <= MAX_REPEAT_CHANGE) & (changes < MAX_REPEAT_RATIO * usual)
    repeated[0] = False
    return repeated


def even_clock(repeated: np.ndarray):
    """
    When a video was made from one with a lower frame rate, its pictures were taken at
    regular intervals, although each is shown for a variable number of frames.
    Returns:
        tuple: step and offset (frames) of the times at which the pictures were taken; None
            if the repeats are only occasional or not regular.
    """
    if repeated.mean() < MIN_REPEAT_SHARE:
        return None
    shown = np.nonzero(~repeated)[0]
    if len(shown) < 2:
        return None
    order = np.arange(len(shown))
    step, offset = np.polyfit(order, shown, 1)
    if np.ptp(shown - (step * order + offset)) > MAX_CLOCK_ERROR:
        return None
    return step, offset


def is_inside(image: np.ndarray, x: float, y: float, radius: float) -> bool:
    """Whether the part of the ball that is used to measure the spin is all in the image."""
    height, width = image.shape[:2]
    reach = SURFACE_RADIUS * radius
    return reach <= x <= width - 1 - reach and reach <= y <= height - 1 - reach


# ==============================================================================
#                                    READING
# ==============================================================================


def scan_video(video_path, ball: pd.DataFrame, found: pd.DataFrame):
    """
    Decode the video once.
    Returns:
        tuple: fps, number of frames, change of each frame from the previous one, images of
            the ball by frame. The last two only cover the frames of the throw. Where the
            ball was detected there are two images: at the final position (ball) and at the
            one measured on that very frame (found).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError("Error: Could not open video.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    first, last = (ball.index[0], ball.index[-1]) if len(ball) else (0, -1)

    changes, discs, previous, frame = [], {}, None, 0
    while cap.grab():
        if first <= frame <= last:
            image = cap.retrieve()[1]
            grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            changes.append(0.0 if previous is None else picture_change(previous, grey))
            previous = grey
            if frame in ball.index and is_inside(image, *ball.loc[frame]):
                x, y, radius = ball.loc[frame]
                discs[frame] = [extract_disc(image, x, y, radius)]
                if frame in found.index:
                    discs[frame].append(extract_disc(image, *found.loc[frame], radius))
        frame += 1
    cap.release()
    return fps, frame, np.array(changes), discs


def read_pictures(video_path, ball: pd.DataFrame, found: pd.DataFrame | None):
    """
    Args:
        ball: x, y, radius of the ball, indexed by frame.
        found: the same, only for the frames in which the ball was detected; None if it was
            detected in all of them.
    Returns:
        tuple: number of frames of the video, BallPictures (None if there are no images).
    """
    found = (ball if found is None else found)[["x", "y"]]
    fps, frame_count, changes, discs = scan_video(video_path, ball, found)
    if not discs:
        return frame_count, None

    first, frames = ball.index[0], np.arange(len(changes))
    repeated = find_repeats(changes)
    clock = even_clock(repeated)
    if clock is None:
        # one image for each frame; the occasional repeats are not new images
        groups = np.split(frames, frames[1:])
        step, position = 1.0, frames
    else:
        # one image for each group of equal frames
        groups = np.split(frames, frames[1:][~repeated[1:]])
        step, offset = clock
        position = np.arange(len(groups)) * step + offset

    images = np.zeros((len(groups), DISC_SIZE, DISC_SIZE, 3), np.float32)
    detected, usable = np.zeros(len(groups), bool), np.zeros(len(groups), bool)
    for i, group in enumerate(groups):
        available = [discs[first + frame] for frame in group if first + frame in discs]
        measured = [pair for pair in available if len(pair) == 2]
        detected[i] = len(measured) > 0
        usable[i] = len(available) > 0 and (clock is not None or not repeated[i])
        if clock is not None and measured:
            # the final position moves on while a picture is repeated: the ball is where it
            # was detected
            images[i] = measured[0][1]
        elif available:
            images[i] = available[0][0]
    return frame_count, BallPictures(images, detected, usable, first + position, fps / step, fps)
