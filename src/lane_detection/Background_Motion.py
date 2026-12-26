from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from utility.Parallel import map_frames


def detect_features(_, frame):
    """ORB keypoints (as coordinates) and descriptors of a frame."""
    orb = cv2.ORB_create(nfeatures=1000)  # more features helps
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    return np.float32([k.pt for k in keypoints]).reshape(-1, 1, 2), descriptors


def motion_between(previous, current):
    """Magnitude of the background translation between two frames, None if unknown."""
    prev_points, prev_desc = previous
    points, desc = current
    if prev_desc is None or desc is None:
        return None

    # Match ORB descriptors
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(prev_desc, desc)
    if len(matches) < 10:
        return None

    # Use RANSAC to filter out moving objects
    H, _ = cv2.findHomography(
        prev_points[[m.queryIdx for m in matches]],
        points[[m.trainIdx for m in matches]],
        cv2.RANSAC,
        5.0,
    )
    # Extract translation components from homography
    return None if H is None else float(np.hypot(H[0, 2], H[1, 2]))


def estimate_background_motion(cap: cv2.VideoCapture) -> float:
    features = map_frames(cap, detect_features)
    with ThreadPoolExecutor() as pool:
        motions = list(pool.map(motion_between, features[:-1], features[1:]))
    motions = [m for m in motions if m is not None]

    avg_motion = float(np.mean(motions)) if motions else 0.0
    print("Average motion:", avg_motion)
    return avg_motion
