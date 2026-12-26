import cv2
import numpy as np
import pandas as pd

from ball_detection.Refinement import robust_smooth
from spin.Detection import to_axis_angle

SMOOTHING_WINDOW = 0.5  # seconds
MIN_QUALITY = 0.6  # median correlation below which the spin should not be trusted

AXES = ["x_axis", "y_axis", "z_axis"]


def smooth_rotations(rotations: np.ndarray, quality: np.ndarray, fps: float):
    """
    Temporal smoothing of the rotation vectors. Axis and angle are smoothed together, so
    there are no sign ambiguities, and no assumption is made on how they should evolve.
    """
    return robust_smooth(
        rotations,
        SMOOTHING_WINDOW * fps,
        degree=1,
        confidence=np.clip(quality, 0, 1) ** 2,
    )


def spin_post_processing(input_video_path, input_csv_path, output_csv_path):
    cap = cv2.VideoCapture(input_video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    df = pd.read_csv(input_csv_path)
    valid = df["angle"].notna()
    if valid.any():
        rotations = df.loc[valid, AXES].to_numpy() * df.loc[valid, ["angle"]].to_numpy()
        smoothed = smooth_rotations(rotations, df.loc[valid, "quality"].to_numpy(), fps)
        axes, angles = to_axis_angle(smoothed)
        df.loc[valid, AXES] = axes
        df.loc[valid, "angle"] = angles

    # the quality is kept, so who reads the results knows how much to trust each frame
    df.to_csv(output_csv_path, index=False)
    quality = df["quality"].median()
    if not quality >= MIN_QUALITY:
        print(
            f"WARNING: the texture of the ball is not clear enough (quality {quality:.2f}, "
            f"at least {MIN_QUALITY} expected): the estimated spin is not reliable"
        )
    print(f"Saved rotation data to {output_csv_path}")
