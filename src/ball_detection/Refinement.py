"""
Sub-pixel measure of the ball along the path chosen by the detection.

The path says where the ball is, within a fraction of its size. Here every frame is measured
again by looking for the circle whose whole contour lies on an edge, using two priors:

- geometry: ball and lane widths are both regulated, so the radius (in pixels) is known up
  to a constant, given the width of the lane where the ball touches it;
- time: the ball moves smoothly with respect to the lane.
"""

import cv2
import numpy as np
import pandas as pd
from scipy.stats import theilslopes

from ball_detection.Candidates import background_of, score_circles
from ball_detection.Circles import fit_circle
from ball_detection.Scene import BALL_RADIUS, LANE_LENGTH, load_scene, move_points

MIN_SCORE = 0.30  # below this contour support the ball is not visible
FLIGHT_TIME = 0.6  # s, longest time from the hand to the lane
FLIGHT_SCORE = 0.40  # contour support needed to follow the ball back to the hand
EXTENSION_TIME = 0.6  # s, how long the ball is looked for after the end of the path
FLIGHT_MISSES = 2
FIRST_METRES = 1.5, 7.0  # m, where the speed after the release is measured
RELEASE_MARGIN = 0.1  # s
LANDED = 1.0, 3.0  # m, the ball lands between these distances from the foul line
RATIO_ERROR = 0.05  # typical error of a measured radius
RATIO_SPREAD = 0.15  # error of the width of the lane, which gives the expected radius...
RATIO_CHANGE = 0.15  # ...and how much it can change from the foul line to the pins
OUTLIER = 0.5  # radii, a measure this far from the smooth trajectory is wrong
PIN_CONTACT = 0.17  # m, ball radius plus pin radius
PIN_AREA = 4.0  # m, before the end of the lane, where a sudden turn is a bounce on a pin

# ==============================================================================
#                              AUXILIARY FUNCTIONS
# ==============================================================================


def robust_smooth(
    values: np.ndarray, window: float, degree: int = 2, confidence=None, tolerance=0.0
) -> np.ndarray:
    """
    Local polynomial regression (LOESS) with bisquare reweighting, so isolated wrong
    measurements do not bend the curve and the ends of the track do not lag.
    An optional confidence (0-1) weighs the single measurements; errors well below the
    tolerance (a number, or one for each value) are never treated as wrong measurements.
    """
    values = np.asarray(values, dtype=float)
    flat = values.reshape(len(values), -1)
    t = np.arange(len(flat), dtype=float)
    half = max(window / 2, degree + 1.5)
    confidence = np.ones(len(flat)) if confidence is None else np.asarray(confidence)
    trust = confidence.astype(float)
    result = flat.copy()
    for _ in range(4):
        for i in range(len(flat)):
            # near the ends the window is shifted, to keep its number of samples
            reach = half + max(half - i, i - (len(flat) - 1 - half), 0)
            distance = np.abs(t - i) / reach
            near = distance < 1
            weight = (1 - distance[near] ** 3) ** 3 * trust[near] + 1e-9
            basis = np.vander(t[near] - i, degree + 1, increasing=True)
            root = np.sqrt(weight)[:, None]
            coefficients = np.linalg.lstsq(basis * root, flat[near] * root, rcond=None)
            result[i] = coefficients[0][0]
        residual = np.linalg.norm(flat - result, axis=1)
        scale = np.maximum(6 * max(np.median(residual), 1e-3), tolerance)
        trust = confidence * np.clip(1 - (residual / scale) ** 2, 0, 1) ** 2
    return result.reshape(values.shape)


def lab_patch(image, circle, search):
    """Lab patch around a circle and its corner; None outside the image."""
    x, y, r = circle
    margin = int(1.3 * r + search + 6)
    x0, y0 = max(int(x) - margin, 0), max(int(y) - margin, 0)
    patch = image[y0 : max(int(y) + margin, 0), x0 : max(int(x) + margin, 0)]
    if patch.shape[0] < 8 or patch.shape[1] < 8:
        return None
    lab = cv2.cvtColor(patch.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    return cv2.GaussianBlur(lab, (0, 0), max(0.7, r / 60)), np.array([x0, y0])


def measure(image, circle, search):
    """Best circle near a guess: (circle, contour support, patch)."""
    found = lab_patch(image, circle, search)
    if found is None:
        return None, 0.0, None
    lab, corner = found
    best, support = fit_circle(lab, circle - [*corner, 0], search, circle[2])
    return best + [*corner, 0], support, found


def fill(scene, circles, frames):
    """
    One circle for each frame: where there is none, the ball is assumed to roll on the lane
    at constant speed between the positions that are known.
    Args:
        circles: {frame: (x, y, r)}.
    """
    known = np.array(sorted(circles))
    table = np.array([circles[f] for f in known])
    lane = np.array([scene.lane_position(f, c)[0] for f, c in zip(known, table)])
    expected = [scene.radius_at(f, c[1] + c[2]) for f, c in zip(known, table)]
    ratio = table[:, 2] / np.array(expected)
    ends = np.array([known[0], known[-1]])
    x, z, q = (np.interp(frames, known, v) for v in (lane[:, 0], lane[:, 1], ratio))
    # beyond the ends: the speed of the nearest 0.3 s
    count = max(3, int(0.3 * scene.fps))
    for side, part in ((frames < ends[0], slice(0, count)), (frames > ends[1], slice(-count, None))):
        if side.any() and len(known) > 2:
            for values, column in ((x, 0), (z, 1)):
                line = np.polyfit(known[part], lane[part, column], 1)
                values[side] = np.polyval(line, frames[side])
    return np.array(
        [
            circles[f] if f in circles else scene.circle_at(f, *p)
            for f, p in zip(frames, zip(x, z, q))
        ]
    )


# ==============================================================================
#                                  REFINEMENT
# ==============================================================================


def release_frame(scene, path):
    """
    First frame in which the ball can be out of the hand: when it left the foul line, at the
    speed of its first metres on the lane. Before it the image position says nothing about
    the distance of the ball.
    """
    frames = np.array(sorted(path))
    depth = np.array([scene.lane_position(f, path[f])[0, 1] for f in frames])
    first = (depth > FIRST_METRES[0]) & (depth < FIRST_METRES[1])
    if first.sum() < 5:  # the ball was seen too late
        return 0
    line = theilslopes(depth[first], frames[first])
    if line.slope <= 0:
        return 0
    return max(int(-line.intercept / line.slope - RELEASE_MARGIN * scene.fps), 0)


def radius_ratio(scene, frames, circles, trust, window):
    """
    Radius of the ball over the one expected from the lane. The size of the ball does not
    change, and a small error of the lane makes this ratio change steadily along it: a line
    is fitted, where the large and well measured circles count more than the ones near the
    pins, whose contour is confused with the pins. Only before the ball lands, when its
    distance is unknown, the ratio follows the measures.
    """
    ratio = circles[:, 2] / scene_radius(scene, frames, circles)
    depth = np.array([scene.lane_position(f, c)[0, 1] for f, c in zip(frames, circles)])
    weight = trust * circles[:, 2] ** 2 * (depth > LANDED[0])
    weight = weight / max(weight.max(), 1e-9)
    # y = level + slope * t, from the middle to the end of the lane; few measures are not
    # enough to believe in a slope
    t = depth / LANE_LENGTH - 0.5
    basis = np.stack([np.ones_like(t), t], axis=1)
    prior = np.diag((RATIO_ERROR / np.array([RATIO_SPREAD, RATIO_CHANGE])) ** 2)
    level = np.median(ratio[weight > 0]) if weight.any() else 1.0
    line = np.full(len(ratio), level)
    for _ in range(5):
        error = np.abs(ratio - line) / RATIO_ERROR
        kept = weight * np.clip(1 - (error / 4) ** 2, 0, 1) ** 2
        normal = (basis * kept[:, None]).T @ basis + prior
        line = 1 + basis @ np.linalg.solve(normal, (basis * kept[:, None]).T @ (ratio - 1))
    measured = robust_smooth(ratio[:, None], window, 1, trust)[:, 0]
    landed = np.clip((depth - LANDED[0]) / (LANDED[1] - LANDED[0]), 0, 1)
    return landed * line + (1 - landed) * measured


def follow_back(scene, images, circles):
    """
    Follow the ball back from the first position on the lane to the hand. In the air its
    distance from the camera is unknown, so only the image is used.
    Args:
        images: {frame: image} of the frames before the path.
    """
    found, misses = {}, 0
    recent = [
        (f, *move_points(scene.to_reference[f], [circles[f][:2]])[0], np.log(circles[f][2]))
        for f in sorted(circles)[:5]
    ]
    for frame in sorted(images, reverse=True):
        line = np.array(recent[:5])
        x, y, r = (np.polyval(np.polyfit(line[:, 0], line[:, k], 1), frame) for k in (1, 2, 3))
        r = float(np.exp(r))
        guess = np.array([*move_points(scene.from_reference[frame], [[x, y]])[0], r])
        circle, support, _ = measure(images[frame], guess, 0.5 * r)
        if support < FLIGHT_SCORE:
            misses += 1
            if misses == FLIGHT_MISSES:
                break
            continue
        misses = 0
        found[frame] = circle
        centre = move_points(scene.to_reference[frame], [circle[:2]])[0]
        recent.insert(0, (frame, *centre, np.log(circle[2])))
    return found


def follow(scene, path, start=0):
    """
    Measure the ball in every frame, from the start (the release) to the pins.
    Returns:
        tuple: {frame: circle} of the frames where it is visible, and the patches of image
        around it.
    """
    fps = scene.fps
    first, last = min(path), max(path)
    frames = np.arange(first, min(last + int(EXTENSION_TIME * fps), scene.length - 1) + 1)
    guesses = dict(zip(frames, smooth_path(scene, path, frames)))
    circles, patches, before = {}, {}, {}
    begin = max(first - int(FLIGHT_TIME * fps), start, 0)
    for frame, image in scene.read_frames(begin, frames[-1]):
        if frame < first:
            before[frame] = image
            continue
        guess = guesses[frame]
        if scene.lane_position(frame, guess)[0, 1] > LANE_LENGTH + 0.3:
            break
        circle, support, patch = measure(image, guess, max(0.3 * guess[2], 3.0))
        if patch is None:
            continue
        patches[frame] = patch
        if support >= MIN_SCORE:
            background = background_of(scene, frame, image)
            score = score_circles(scene, frame, image, background, circle[None])
            if score[0] > 0:
                circles[frame] = circle
    if len(circles) >= 5:
        for frame, circle in follow_back(scene, before, circles).items():
            circles[frame] = circle
            patches[frame] = lab_patch(before[frame], circle, max(0.3 * circle[2], 3.0))
    return circles, patches


def smooth_path(scene, path, frames):
    """Circles of a ball that rolls smoothly along the path."""
    full = fill(scene, path, frames)
    lane = np.array([scene.lane_position(f, c)[0] for f, c in zip(frames, full)])
    trust = np.array([1.0 if f in path else 0.1 for f in frames])
    window = max(0.4 * scene.fps, 7)
    lane = robust_smooth(lane, window, 1, trust)
    ratio = radius_ratio(scene, frames, full, trust, 3 * window)
    return np.array([scene.circle_at(f, *p, q) for f, p, q in zip(frames, lane, ratio)])


def refine_track(scene, circles, patches):
    """
    Every frame is measured again knowing the whole trajectory, then the residual jitter is
    removed. Frames in which the ball is hidden are interpolated.
    """
    frames = np.arange(min(circles), max(circles) + 1)
    window = max(int(round(0.25 * scene.fps)), 7)
    origins = np.array([scene.origin(f) for f in frames])
    trust = np.array([1.0 if f in circles else 0.1 for f in frames])


    def smooth(full, width):
        """Smooth positions, with respect to the scene."""
        tolerance = OUTLIER * full[:, 2]
        return robust_smooth(full[:, :2] - origins, width, tolerance=tolerance) + origins

    for _ in range(2):
        full = fill(scene, circles, frames)
        position = smooth(full, window)
        ratio = radius_ratio(scene, frames, full, trust, 3 * window)
        radius = ratio * scene_radius(scene, frames, full)
        measured = {}
        for i, frame in enumerate(frames):
            if frame not in circles:
                continue
            lab, corner = patches[frame]
            guess = np.array([*(position[i] - corner), radius[i]])
            search = max(0.12 * radius[i], 2.0)
            circle, _ = fit_circle(lab, guess, search, radius[i], 0.10)
            measured[frame] = circle + [*corner, 0]
        circles = measured

    full = fill(scene, circles, frames)
    position = smooth(full, window / 2)
    return pd.DataFrame(
        dict(frame=frames, x=position[:, 0], y=position[:, 1], radius=radius)
    )


def scene_radius(scene, frames, circles):
    """Radius expected for each circle from the width of the lane where it touches it."""
    return np.array([scene.radius_at(f, c[1] + c[2]) for f, c in zip(frames, circles)])


def deflection(across, depth, fps):
    """
    Index of the frame in which the ball bounces on the pins, None if it does not. A rolling
    ball cannot leave its line by more than its radius in 0.2 s: near the end of the lane
    only a pin can do it. The height of the pin line alone is not enough to tell, because
    there one pixel is a good part of a metre.
    """
    before, after = max(int(0.3 * fps), 4), max(int(0.2 * fps), 3)
    for i in range(before, len(across) - 1):
        if depth[i] < LANE_LENGTH - PIN_AREA:
            continue
        line = np.polyfit(np.arange(-before, 1), across[i - before : i + 1], 1)
        ahead = np.arange(1, min(after, len(across) - 1 - i) + 1)
        gap = np.abs(across[i + ahead] - np.polyval(line, ahead))
        if gap[-1] > BALL_RADIUS:
            return i + int(np.argmax(gap > BALL_RADIUS / 4))
    return None


def end_at_pins(scene, track):
    """Drop what follows the moment in which the ball touches the first pin."""
    circles = track[["x", "y", "radius"]].to_numpy()
    lane = np.array([scene.lane_position(f, c)[0] for f, c in zip(track.frame, circles)])
    beyond = np.flatnonzero(lane[:, 1] > LANE_LENGTH - PIN_CONTACT)
    if len(beyond):
        track, lane = track.iloc[: beyond[0]], lane[: beyond[0]]
    bounce = deflection(lane[:, 0], lane[:, 1], scene.fps)
    return track if bounce is None else track.iloc[: bounce + 1]


# ==============================================================================
#                              PROCESSING FUNCTION
# ==============================================================================


def refine_ball_positions(
    input_video: str, input_points: str, input_csv: str, output_csv: str
) -> bool:
    """
    Refine the detections and save one sub-pixel circle for each frame.
    Returns:
        bool: False, with a file without positions, if there is no ball in the detections.
    """
    raw = pd.read_csv(input_csv)
    found = raw.dropna(subset=["x", "y", "radius"])
    track = pd.DataFrame(columns=["frame", "x", "y", "radius"], dtype=float)
    if len(found):
        scene = load_scene(input_video, input_points)
        if scene.backgrounds is None:
            scene.build_backgrounds()
        path = {int(f): np.array(c) for f, *c in found[["frame", "x", "y", "radius"]].to_numpy()}
        start = release_frame(scene, path)
        path = {f: circle for f, circle in path.items() if f >= start}
        circles, patches = follow(scene, path, start)
        if len(circles) >= 8:
            track = end_at_pins(scene, refine_track(scene, circles, patches))
    output = raw[["frame"]].merge(track, on="frame", how="left")
    output[["frame", "x", "y", "radius"]].to_csv(output_csv, index=False)
    print(f"Refined ball positions saved to: {output_csv}")
    return len(track) > 0
