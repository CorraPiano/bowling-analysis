import cv2
import numpy as np
import pandas as pd

from spin.Registration import estimate_rotations, extract_disc

COLUMNS = ["frame", "x", "y", "radius", "x_axis", "y_axis", "z_axis", "angle", "quality"]


def to_axis_angle(rotations: np.ndarray):
    """Split rotation vectors into unit axes and angles (radians per frame)."""
    angles = np.linalg.norm(rotations, axis=1)
    axes = rotations / np.maximum(angles, 1e-9)[:, None]
    return axes, angles


def process_spin(input_video_path, input_csv_path, output_csv_path):
    """
    Measure the rotation of the ball between each frame and the next one.
    The output has one row per video frame, empty where there is no measurement.
    """
    ball = pd.read_csv(input_csv_path).set_index("frame")[["x", "y", "radius"]]
    ball = ball.dropna()

    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        raise IOError("Error: Could not open video.")
    fps = cap.get(cv2.CAP_PROP_FPS)

    # the ball images are collected in a single sequential pass
    discs, frames, frame_count = [], [], 0
    while cap.grab():
        if frame_count in ball.index:
            _, image = cap.retrieve()
            discs.append(extract_disc(image, *ball.loc[frame_count]))
            frames.append(frame_count)
        frame_count += 1
    cap.release()

    output = pd.DataFrame({"frame": range(frame_count)}).reindex(columns=COLUMNS)
    if len(frames) >= 10:
        rotations, quality = estimate_rotations(np.array(discs), fps)
        axes, angles = to_axis_angle(rotations)
        output.loc[frames, ["x", "y", "radius"]] = ball.loc[frames].to_numpy()
        output.loc[frames[:-1], ["x_axis", "y_axis", "z_axis"]] = axes
        output.loc[frames[:-1], "angle"] = angles
        output.loc[frames[:-1], "quality"] = quality
    else:
        print("Too few ball positions to estimate the spin.")

    output.to_csv(output_csv_path, index=False)
    print(f"Saved rotation data to {output_csv_path}")
