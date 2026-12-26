import cv2
import numpy as np
import pandas as pd

from ball_detection.Refinement import robust_smooth

# ==============================================================================
#                                   CONSTANTS
# ==============================================================================

LANE_LENGTH = 1829  # cm
FOUL_LINE_MARGIN = 50  # cm, no ball lands before this distance from the foul line
BACK_LINE_MARGIN = 10  # cm, close to the pins
FRAMES_AT_BACK_LINE = 5  # consecutive frames close to the pins that end the throw
SMOOTHING_WINDOW = 0.5  # seconds

# ==============================================================================
#                              AUXILIARY FUNCTIONS
# ==============================================================================


def select_throw(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep the positions from the landing of the ball to the pins: what follows (rebounds,
    reflections, pins) does not belong to the trajectory.
    """
    df = df.dropna(subset=["x", "y"])
    df = df[df["y"] <= LANE_LENGTH - FOUL_LINE_MARGIN]

    over = df["y"] <= 0
    close = df["y"] < BACK_LINE_MARGIN
    settled = close.rolling(FRAMES_AT_BACK_LINE).sum() >= FRAMES_AT_BACK_LINE
    finished = (over | settled).cummax()
    return df[~finished]


# ==============================================================================
#                             PROCESSING FUNCTIONS
# ==============================================================================


def process_data_transformed(input_video: str, input_csv: str, output_csv: str):
    """
    Process the input CSV file and save the cleaned data to the output CSV file: one row
    for each frame of the throw, with missing positions interpolated.
    """
    cap = cv2.VideoCapture(str(input_video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    df = select_throw(pd.read_csv(input_csv)).set_index("frame")[["x", "y"]]
    if not df.empty:
        df = df.reindex(np.arange(df.index.min(), df.index.max() + 1)).interpolate()
        df[["x", "y"]] = robust_smooth(df.to_numpy(), SMOOTHING_WINDOW * fps)
    df.rename_axis("frame").reset_index().to_csv(output_csv, index=False)

    print("Cleaned data saved to: ", output_csv)
