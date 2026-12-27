import cv2
import numpy as np
import pandas as pd

AXES = ["x_axis", "y_axis", "z_axis"]
FLAGS = ["speed_reliable", "axis_reliable"]

# What was really measured, from the least to the most
NOTHING, ONLY_SPEED, SPEED_AND_AXIS = 0, 1, 2


def read_rotations(input_csv_path) -> pd.DataFrame:
    """
    Read the rotation data. The files made before the reliability flags were introduced
    say nothing about the reliability: all their values are treated as not reliable.
    """
    return pd.read_csv(input_csv_path).reindex(
        columns=["frame", "x", "y", "radius", *AXES, "angle", "quality", *FLAGS]
    )


def measured_state(df: pd.DataFrame) -> np.ndarray:
    """NOTHING, ONLY_SPEED or SPEED_AND_AXIS for each row."""
    flags = df[FLAGS].apply(pd.to_numeric, errors="coerce").fillna(0) > 0
    speed = flags["speed_reliable"] & df["angle"].notna()
    axis = speed & flags["axis_reliable"] & df[AXES].notna().all(axis=1)
    return speed.to_numpy(int) + axis.to_numpy(int)


def keep_measured(df: pd.DataFrame) -> pd.DataFrame:
    """Empty the values that are not reliable, so that nobody reads them as measurements."""
    df, state = df.copy(), measured_state(df)
    df.loc[state < ONLY_SPEED, "angle"] = np.nan
    df.loc[state < SPEED_AND_AXIS, AXES] = np.nan
    df["speed_reliable"] = (state >= ONLY_SPEED).astype(int)
    df["axis_reliable"] = (state == SPEED_AND_AXIS).astype(int)
    return df


def describe_spin(df: pd.DataFrame, fps: float):
    """
    Returns:
        tuple: best state of the throw and a sentence that says what was measured.
    """
    state = measured_state(df)
    best = int(state.max(initial=NOTHING))
    if best == NOTHING:
        return best, (
            "Spin not measured: neither the speed nor the axis of the rotation is reliable in "
            "this video. The pattern of the ball is probably not visible enough."
        )
    speed = df.loc[state > NOTHING, "angle"] * fps
    text = (
        f"rotation speed {speed.median():.0f} rad/s "
        f"(from {speed.iloc[0]:.0f} at the start to {speed.iloc[-1]:.0f} at the end)"
    )
    if best == ONLY_SPEED:
        return best, f"Only the speed was measured: {text}. The rotation axis is not reliable."
    return best, f"Spin measured: {text}. The axis has a typical error of 10-15 degrees."


def spin_post_processing(input_video_path, input_csv_path, output_csv_path):
    """
    Keep only what was really measured and say it. The estimate is already smooth, so it is
    not filtered again; the discarded values can still be read in the input file.
    Returns:
        tuple: see describe_spin.
    """
    cap = cv2.VideoCapture(input_video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    df = keep_measured(read_rotations(input_csv_path))
    df.to_csv(output_csv_path, index=False)
    state, message = describe_spin(df, fps)
    print(message if state == SPEED_AND_AXIS else f"WARNING: {message}")
    print(f"Saved rotation data to {output_csv_path}")
    return state, message
