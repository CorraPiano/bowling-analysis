import numpy as np
import pandas as pd

from spin.Pictures import BallPictures, read_pictures
from spin.Refinement import interpolate
from spin.Registration import estimate_spin, image_weights

CIRCLE = ["x", "y", "radius"]
AXES = ["x_axis", "y_axis", "z_axis"]
FLAGS = ["speed_reliable", "axis_reliable"]
COLUMNS = ["frame", *CIRCLE, *AXES, "angle", "quality", *FLAGS]

MAX_HIDDEN_TIME = 0.3  # seconds from the closest visible ball, beyond it nothing is reliable


def to_axis_angle(rotations: np.ndarray):
    """Split rotation vectors into unit axes and angles (radians per frame)."""
    angles = np.linalg.norm(rotations, axis=1)
    axes = rotations / np.maximum(angles, 1e-9)[:, None]
    return axes, angles


def read_circles(csv_path) -> pd.DataFrame:
    """Position and radius of the ball, indexed by frame, without the frames that lack them."""
    circles = pd.read_csv(csv_path).drop_duplicates("frame").set_index("frame").sort_index()
    circles = circles[CIRCLE].dropna().astype(float)
    return circles[circles["radius"] > 0]


def near_visible_ball(frames: np.ndarray, pictures: BallPictures) -> np.ndarray:
    """Whether each frame is close enough in time to an image in which the ball is visible."""
    visible = pictures.position[image_weights(pictures.detected, pictures.usable) > 0]
    distance = np.abs(frames[:, None] - visible[None]).min(axis=1)
    return distance <= MAX_HIDDEN_TIME * pictures.video_fps


def process_spin(input_video_path, input_csv_path, output_csv_path, raw_csv_path=None):
    """
    Measure the rotation of the ball between each frame and the next one.
    Args:
        input_csv_path: circle of the ball in each frame, interpolated where it is hidden.
        raw_csv_path: only the circles really detected; None if all of them were.

    The output has one row per video frame, empty where there is no estimate. The estimate is
    written also when it is not reliable: speed_reliable and axis_reliable (0 or 1) say whether
    it can be trusted. They are the same for the whole throw, but always 0 where the ball has
    been hidden for long.
    """
    ball = read_circles(input_csv_path)
    found = None if raw_csv_path is None else read_circles(raw_csv_path)
    frame_count, pictures = read_pictures(input_video_path, ball, found)

    output = pd.DataFrame({"frame": range(frame_count)}).reindex(columns=COLUMNS)
    output[FLAGS] = 0
    frames = ball.index[ball.index < frame_count]
    output.loc[frames, CIRCLE] = ball.loc[frames].to_numpy()

    spin = None
    if pictures is not None:
        spin = estimate_spin(pictures.discs, pictures.rate, pictures.detected, pictures.usable)
    if spin is None:
        print("The ball is not visible in enough frames to estimate the spin.")
    else:
        # from rad/s at each image to rad per video frame, also for the repeated frames
        velocity = interpolate(frames.to_numpy(), pictures.position, spin.velocity)
        axes, angles = to_axis_angle(velocity / pictures.video_fps)
        output.loc[frames, AXES] = axes
        output.loc[frames, "angle"] = angles
        output.loc[frames, "quality"] = spin.quality
        seen = near_visible_ball(frames.to_numpy(), pictures)
        output.loc[frames[seen], FLAGS] = int(spin.speed_reliable), int(spin.axis_reliable)

    output.to_csv(output_csv_path, index=False)
    print(f"Saved rotation data to {output_csv_path}")
