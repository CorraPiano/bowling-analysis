import cv2
import numpy as np

""" Publish the lane: csv with the 4 corners per frame and video with the lines"""


def publish_csv_lane_points(output_path, output_df):
    # Save the DataFrame to a CSV file
    output_df.to_csv(output_path, index=False)
    print(f"CSV file with the lane points saved to {output_path}")

    return


""" draw one line on the frame"""


def draw_line_on_frame(frame, line):
    # Create a copy of the original frame to draw the first line
    modified_frame = np.copy(frame)

    # Extract the first line's rho and theta
    if line is not None:
        x1, y1, x2, y2 = line
        # Extend the line to the image boundaries
        # [x1_ext, y1_ext, x2_ext, y2_ext] = get_extended_line(line, frame.shape[1], frame.shape[0])

        # Draw the first line on the frame
        cv2.line(modified_frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

    # return the modified frame
    return modified_frame


""" draw the lines on the frame"""


def draw_lines_on_frame(frame, lines):
    for i in range(len(lines)):
        frame = draw_line_on_frame(frame, lines[i])
    return frame


""" Generate the video with the lines"""


def generate_video_lines(cap, output_path, points_df):
    # start the video from the begnning
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # Use 'mp4v' codec for MP4 format
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (frame_width, frame_height))

    # Loop through each frame in the video
    frame_index = 0
    while frame_index < len(points_df):
        ret, video_frame = cap.read()
        if not ret:
            break

        # draw the lines on the frame
        lines = [
            [
                points_df.iloc[frame_index]["bottom_left_x"],
                points_df.iloc[frame_index]["bottom_left_y"],
                points_df.iloc[frame_index]["bottom_right_x"],
                points_df.iloc[frame_index]["bottom_right_y"],
            ],
            [
                points_df.iloc[frame_index]["up_left_x"],
                points_df.iloc[frame_index]["up_left_y"],
                points_df.iloc[frame_index]["up_right_x"],
                points_df.iloc[frame_index]["up_right_y"],
            ],
            [
                points_df.iloc[frame_index]["bottom_left_x"],
                points_df.iloc[frame_index]["bottom_left_y"],
                points_df.iloc[frame_index]["up_left_x"],
                points_df.iloc[frame_index]["up_left_y"],
            ],
            [
                points_df.iloc[frame_index]["bottom_right_x"],
                points_df.iloc[frame_index]["bottom_right_y"],
                points_df.iloc[frame_index]["up_right_x"],
                points_df.iloc[frame_index]["up_right_y"],
            ],
        ]
        modified_frame = draw_lines_on_frame(video_frame, lines)

        # Write the modified frame to the output video
        out.write(modified_frame)

        # Increment the frame index
        frame_index += 1

    # Release the video capture and writer objects
    out.release()
    cap.release()

    print(f"Video with three lines saved to {output_path}")
