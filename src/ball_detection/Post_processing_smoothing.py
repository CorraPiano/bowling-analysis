import cv2
import pandas as pd


# ==============================================================================
#                              AUXILIARY FUNCTIONS
# ==============================================================================


def process_video(input_video, output_video, df_adjusted):
    """
    Process the video to draw circles on the detected positions.
    """
    cap = cv2.VideoCapture(input_video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

    frame_number = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_number in df_adjusted.index:
            row = df_adjusted.loc[frame_number]
            x, y, radius = (int(round(row[c])) for c in ("x", "y", "radius"))

            cv2.circle(frame, (x, y), radius, color=(0, 255, 0), thickness=2)
            cv2.circle(frame, (x, y), 5, color=(0, 0, 255), thickness=-1)

        out.write(frame)
        frame_number += 1

    cap.release()
    out.release()

    print(f"Output video saved at: {output_video}")


# ==============================================================================
#                              FINAL POSITIONS
# ==============================================================================


def process_coordinates_final(
    input_video, input_csv, transformed_csv, output_csv, output_video
):
    """
    Save the ball circle for the frames in which it is on the lane, i.e. those kept by the
    post-processing of the trajectory, and draw it on the video.
    """
    frames = pd.read_csv(transformed_csv)[["frame"]]
    circles = pd.read_csv(input_csv)[["frame", "x", "y", "radius"]]

    df_output = frames.merge(circles, on="frame", how="left")
    df_output = df_output.interpolate(limit_direction="both")
    df_output.to_csv(output_csv, index=False)

    print(f"Adjusted positions saved to: {output_csv}")

    process_video(input_video, output_video, df_output.set_index("frame"))
