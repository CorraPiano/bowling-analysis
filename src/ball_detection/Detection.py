"""
Detection of the ball: candidates in every frame, then the one sequence of the whole video
that moves like a ball rolling to the pins.
"""

import cv2
import numpy as np
import pandas as pd

from ball_detection.Candidates import (
    adjust,
    background_of,
    best_circles,
    propose,
    propose_changes,
    score_circles,
)
from ball_detection.Path import find_path
from ball_detection.Scene import load_scene
from utility.Parallel import map_frames

# a throw is accepted only if the ball is followed for a good part of the lane
MIN_TRAVEL = 4.0  # m
MIN_FRAMES = 8
MIN_MEAN_SCORE = 1.5  # mean log-odds of the circles of the path
GAP = 0.1  # s without the ball: after it, what is found must be clear...
MIN_END_SCORE = 24.0  # ...at least like four perfect views (sum of the log-odds)
MIN_PATH_SCORE = 150.0  # log-likelihood of the whole path: about one second of clear views


def collect_candidates(scene):
    """List of (frame, circles, log-odds): the best candidates of every frame."""

    def candidates_of(frame, image):
        if frame >= scene.length or frame % scene.step:
            return None
        circles = propose(scene, frame, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        background = background_of(scene, frame, image)
        changed = propose_changes(scene, frame, background)
        circles = np.vstack([circles, adjust(image, changed)])
        scores = score_circles(scene, frame, image, background, circles)
        kept = best_circles(circles, scores)
        return frame, circles[kept], scores[kept]

    capture = cv2.VideoCapture(scene.video_path)
    results = map_frames(capture, candidates_of, scene.length)
    capture.release()
    return [r for r in results if r is not None]


def drop_weak_end(path, scores, fps):
    """
    When the ball disappears and what is found later is not clearly a ball, the path ends
    where the ball disappeared.
    """
    frames = [frame for frame, _ in path]
    for k in range(len(path) - 1, 0, -1):
        if frames[k] - frames[k - 1] > GAP * fps and sum(scores[k:]) < MIN_END_SCORE:
            path, scores = path[:k], scores[:k]
    return path


def choose_ball(scene, candidates):
    """
    Returns:
        dict: {frame: (x, y, r)} of the ball, empty if nothing moves like a ball.
    """
    path, score = find_path(scene, candidates)
    if len(path) < MIN_FRAMES or score < MIN_PATH_SCORE:
        return {}
    by_frame = {frame: (circles, scores) for frame, circles, scores in candidates}
    path = drop_weak_end(path, [by_frame[frame][1][i] for frame, i in path], scene.fps)
    ball = {frame: by_frame[frame][0][i] for frame, i in path}
    quality = np.mean([by_frame[frame][1][i] for frame, i in path])
    ends = [scene.lane_position(f, ball[f])[0, 1] for f in (min(ball), max(ball))]
    if ends[1] - ends[0] < MIN_TRAVEL or quality < MIN_MEAN_SCORE:
        return {}
    return ball


def find_ball(scene):
    """{frame: (x, y, r)} of the ball of a video, empty if it is not found."""
    if not scene.valid():
        print("The lane is not reliable: the ball cannot be looked for.")
        return {}
    if scene.backgrounds is None:
        scene.build_backgrounds()
    return choose_ball(scene, collect_candidates(scene))


def draw_ball(input_video, output_video, ball):
    """Save the video with the detected circles."""
    capture = cv2.VideoCapture(str(input_video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    size = int(capture.get(3)), int(capture.get(4))
    writer = cv2.VideoWriter(output_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    frame = 0
    while True:
        ret, image = capture.read()
        if not ret:
            break
        if frame in ball:
            x, y, r = (int(round(v)) for v in ball[frame])
            cv2.circle(image, (x, y), r, (0, 255, 0), 2)
            cv2.circle(image, (x, y), 2, (0, 0, 255), 3)
        writer.write(image)
        frame += 1
    capture.release()
    writer.release()
    return frame


def process_video_with_roi(
    input_video: str, input_points: str, output_video: str, output_csv: str
):
    """
    Detect the ball and save one row for each frame, empty where it is not detected.
    Args:
        input_video (str): Path to the input video.
        input_points (str): Path to the CSV file with lane points.
        output_video (str): Path to save the output video.
        output_csv (str): Path to save the circle positions CSV.
    """
    scene = load_scene(input_video, input_points)
    ball = find_ball(scene)
    if not ball:
        print("Ball not found: nothing moves along the lane like a ball.")
    count = draw_ball(input_video, output_video, ball)
    rows = [[f, *ball.get(f, (None, None, None))] for f in range(count)]
    pd.DataFrame(rows, columns=["frame", "x", "y", "radius"]).to_csv(output_csv, index=False)
    print(f"Circle data saved to {output_csv} \nVideo saved to {output_video}")
