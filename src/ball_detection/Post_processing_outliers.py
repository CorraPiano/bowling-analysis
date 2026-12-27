from ball_detection.Refinement import refine_ball_positions


def process_data(input_video: str, input_points: str, input_csv: str, output_csv: str):
    """
    Turn the detections into a clean ball track, refined on the video. If the ball was not
    found the output has no positions: a missing track is better than a false one.
    """
    if not refine_ball_positions(input_video, input_points, input_csv, output_csv):
        print("Ball not found: the output has no positions.")
