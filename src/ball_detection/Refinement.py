"""
Sub-pixel refinement of the ball track.

The Hough transform gives a good first guess, but it is quantised and, when pins,
reflections or the coloured pattern of the ball create stronger edges than the
silhouette, it jumps by several pixels. Here every frame is re-measured by looking for
the circle whose *whole* contour lies on an edge, using two priors that Hough ignores:

- geometry: ball and lane widths are both regulated, so the radius (in pixels) is known
  up to a constant, given the width of the lane where the ball touches it;
- time: the ball moves smoothly with respect to the lane.
"""

import cv2
import numpy as np
import pandas as pd

# ==============================================================================
#                            CONFIGURATION PARAMETERS
# ==============================================================================

BALL_LANE_RATIO = 0.2159 / 1.0668  # ball diameter / lane width
N_RAYS = 72  # contour samples of a candidate circle
CONTRAST_SATURATION = 25.0  # colour step (Lab units) that counts as a full edge
RADIUS_TOLERANCE = 0.06  # sigma of the radius prior, relative to the radius
POSITION_TOLERANCE = 0.15  # sigma of the position prior, relative to the radius
MIN_RADIUS = 3  # pixels
MIN_SCORE = 0.30  # below this contour support the frame is a miss
MAX_MISSES = 8  # consecutive misses that end the track

_ANGLES = np.linspace(0, 2 * np.pi, N_RAYS, endpoint=False)
_COS, _SIN = np.cos(_ANGLES), np.sin(_ANGLES)

# ==============================================================================
#                              AUXILIARY FUNCTIONS
# ==============================================================================


class LaneGeometry:
    """Lane quantities needed by the tracker, for each frame."""

    def __init__(self, lane_df: pd.DataFrame):
        corners = ["bottom_left", "bottom_right", "up_right", "up_left"]
        self.corners = np.stack(
            [lane_df[[f"{c}_x", f"{c}_y"]].to_numpy(float) for c in corners], axis=1
        )

    def __len__(self):
        return len(self.corners)

    def origin(self, frame: int) -> np.ndarray:
        """Centre of the pin side of the lane: a reference that follows the camera."""
        return self.corners[frame, 2:].mean(axis=0)

    def radius_at(self, frame: int, y_contact: float) -> float:
        """Expected ball radius when the ball touches the lane at image row y."""
        bl, br, tr, tl = self.corners[frame]

        def x_on(p, q):
            t = (y_contact - q[1]) / (p[1] - q[1])
            return q[0] + t * (p[0] - q[0])

        return max(x_on(br, tr) - x_on(bl, tl), 1.0) * BALL_LANE_RATIO / 2


def contour_scores(lab: np.ndarray, circles: np.ndarray) -> np.ndarray:
    """
    Contour support of each candidate circle (x, y, r), between 0 and 1.
    For every ray the colour just inside and just outside the contour are compared;
    the step is saturated so that a few very strong edges cannot win over a complete one.
    """
    x, y, r = circles[:, 0:1], circles[:, 1:2], circles[:, 2:3]
    step = np.maximum(1.0, 0.05 * r)
    samples = []
    for radius in (r - step, r + step):
        samples.append(
            cv2.remap(
                lab,
                (x + radius * _COS).astype(np.float32),
                (y + radius * _SIN).astype(np.float32),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
        )
    contrast = np.linalg.norm(samples[0] - samples[1], axis=2)
    return np.minimum(contrast / CONTRAST_SATURATION, 1.0).mean(axis=1)


def candidate_grid(center, half_width, step, r_offsets) -> np.ndarray:
    """Candidates (x, y, r) on a regular grid around a circle."""
    offsets = np.arange(-half_width, half_width + step / 2, step)
    dx, dy, dr = np.meshgrid(offsets, offsets, r_offsets, indexing="ij")
    grid = np.stack([dx.ravel(), dy.ravel(), dr.ravel()], axis=1)
    return grid + np.asarray(center, dtype=float)


def fit_circle(lab, predicted, search, r_prior, stiffness=0.05):
    """
    Coarse-to-fine maximisation of contour support + priors around a prediction.
    Args:
        search: half width in pixels of the explored region.
        stiffness: contour support traded for a one-sigma departure from the priors.
    """
    predicted = np.asarray(predicted, dtype=float)
    r = predicted[2]

    def evaluate(circles):
        support = contour_scores(lab, circles)
        distance2 = ((circles[:, :2] - predicted[:2]) ** 2).sum(axis=1)
        penalty = stiffness * distance2 / max(POSITION_TOLERANCE * r, 2.0) ** 2
        penalty += stiffness * ((circles[:, 2] / r_prior - 1) / RADIUS_TOLERANCE) ** 2
        return support, support - penalty

    best = predicted
    coarse = max(1.0, r / 25)
    for step, width in ((coarse, search), (coarse / 3, coarse), (coarse / 9, coarse / 3)):
        r_offsets = np.arange(-2, 3) * step
        circles = candidate_grid(best, width, step, r_offsets)
        circles = circles[circles[:, 2] > MIN_RADIUS]
        support, value = evaluate(circles)
        k = int(np.argmax(value))
        best = circles[k]
    return best, float(support[k])


# ==============================================================================
#                                   TRACKING
# ==============================================================================


def find_seed(raw_df: pd.DataFrame, geometry: LaneGeometry, length: int = 5):
    """
    First run of (almost) consecutive detections that move smoothly and whose radius is
    compatible with a ball lying on the lane.
    """
    run = []
    for frame, x, y, r in raw_df[["frame", "x", "y", "radius"]].to_numpy(float):
        valid = not np.isnan(x) and frame < len(geometry)
        if valid:
            expected = geometry.radius_at(int(frame), y + r)
            valid = 0.7 < r / expected < 1.35
        if valid and run:
            previous = run[-1]
            jump = np.hypot(x - previous[1], y - previous[2])
            gap = frame - previous[0]
            if gap > 2 or jump > 1.2 * r * gap:
                run = []
        if valid:
            run.append((int(frame), x, y, r))
        if len(run) == length:
            return run
    return None


def search_ball(read_frame, geometry: LaneGeometry):
    """
    Slower alternative to the raw detections, for low quality videos in which the ball
    has weak edges: a permissive Hough transform proposes many circles, and those with a
    complete contour and the size of a ball lying on the lane are kept.
    Returns:
        pd.DataFrame: best circle of each frame (frame, x, y, radius).
    """
    found = []
    for frame in range(len(geometry)):
        image = read_frame()
        if image is None:
            break
        corners = geometry.corners[frame]
        x0, y0 = np.maximum(corners.min(axis=0).astype(int), 0)
        x1, y1 = np.maximum(corners.max(axis=0).astype(int), 0)
        # the farthest part of the lane has the reflections of the pins
        y0 += int(0.2 * (y1 - y0))
        area = image[y0:y1, x0:x1]
        smallest = geometry.radius_at(frame, y0)
        largest = geometry.radius_at(frame, y1)
        if min(area.shape[:2]) < 2 * largest or smallest < 3:
            continue
        circles = cv2.HoughCircles(
            cv2.medianBlur(cv2.cvtColor(area, cv2.COLOR_BGR2GRAY), 5),
            cv2.HOUGH_GRADIENT,
            dp=1.5,
            minDist=largest / 2,
            param1=60,
            param2=15,
            minRadius=int(0.8 * smallest),
            maxRadius=int(1.2 * largest),
        )
        if circles is None:
            continue
        circles = circles.reshape(-1, circles.shape[-1])[:30, :3].astype(float)
        contacts = circles[:, 1] + circles[:, 2] + y0
        expected = np.array([geometry.radius_at(frame, y) for y in contacts])
        ratio = circles[:, 2] / expected
        circles = circles[(ratio > 0.75) & (ratio < 1.3)]
        if len(circles) == 0:
            continue
        lab = cv2.cvtColor(area.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
        scores = contour_scores(cv2.GaussianBlur(lab, (0, 0), 1), circles)
        best = int(scores.argmax())
        if scores[best] > 2 * MIN_SCORE:
            found.append((frame, *(circles[best] + [x0, y0, 0])))
    return pd.DataFrame(found, columns=["frame", "x", "y", "radius"])


def track_ball(read_frame, raw_df: pd.DataFrame, geometry: LaneGeometry):
    """
    Follow the ball from the first reliable Hough detections.
    Args:
        read_frame: function returning the next BGR frame, or None.
        raw_df: Hough detections (frame, x, y, radius).
        geometry: lane geometry.
    Returns:
        tuple: the track as a DataFrame (frame, x, y, radius, score) and, for each
        tracked frame, the Lab patch around the ball with its offset in the image.
    """
    columns = ["frame", "x", "y", "radius", "score"]
    seed = find_seed(raw_df, geometry)
    if seed is None:
        return pd.DataFrame(columns=columns), {}

    start = seed[0][0]
    track, patches, history = [], {}, []
    seeds = {s[0]: s[1:] for s in seed}
    ratio, misses, frame_idx = 1.0, 0, -1
    while True:
        image = read_frame()
        frame_idx += 1
        if image is None or frame_idx >= len(geometry) or misses > MAX_MISSES:
            break
        if frame_idx < start:
            continue

        # positions are predicted relative to the lane, so the camera can move
        origin = geometry.origin(frame_idx)
        if frame_idx in seeds:
            x, y, r = seeds[frame_idx]
        elif len(history) < 2:
            continue
        else:
            recent = np.array(history[-6:])
            order = min(len(recent) - 1, 1)
            fit = np.polyfit(recent[:, 0], recent[:, 1:3], order)
            x, y = fit[0] * frame_idx + fit[1] + origin
            r = recent[-1, 3]
        expected = geometry.radius_at(frame_idx, y + r)
        r_prior = ratio * expected if len(history) >= 5 else r

        if r_prior < 2 * MIN_RADIUS:
            break

        search = max(0.3 * r, 3.0) * (1 + 0.3 * misses)
        margin = int(1.3 * r + search + 6)
        x0, y0 = max(int(x) - margin, 0), max(int(y) - margin, 0)
        patch = image[y0 : int(y) + margin, x0 : int(x) + margin]
        if patch.shape[0] < 8 or patch.shape[1] < 8:
            break
        lab = cv2.cvtColor(patch.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
        lab = cv2.GaussianBlur(lab, (0, 0), max(0.7, r / 60))
        circle, score = fit_circle(lab, (x - x0, y - y0, r_prior), search, r_prior)
        circle = circle + [x0, y0, 0]

        if score < MIN_SCORE:
            misses += 1
            continue
        misses = 0
        track.append((frame_idx, *circle, score))
        patches[frame_idx] = (lab, np.array([x0, y0]))
        history.append((frame_idx, *(circle[:2] - origin), circle[2]))
        # the ratio absorbs small errors of the lane corners
        observed = circle[2] / geometry.radius_at(frame_idx, circle[1] + circle[2])
        ratio = observed if len(history) == 1 else 0.9 * ratio + 0.1 * observed
    return pd.DataFrame(track, columns=columns), patches


def robust_smooth(
    values: np.ndarray, window: float, degree: int = 2, confidence=None
) -> np.ndarray:
    """
    Local polynomial regression (LOESS) with bisquare reweighting, so isolated wrong
    measurements do not bend the curve and the ends of the track do not lag.
    An optional confidence (0-1) weighs the single measurements.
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
        scale = 6 * max(np.median(residual), 1e-3)
        trust = confidence * np.clip(1 - (residual / scale) ** 2, 0, 1) ** 2
    return result.reshape(values.shape)


def refine_track(track, patches, geometry: LaneGeometry, fps: float) -> pd.DataFrame:
    """
    Second pass: every frame is measured again knowing the whole trajectory, then the
    residual jitter is removed. Missing frames inside the track are interpolated.
    """
    if len(track) < 10:
        return track
    window = max(int(round(0.25 * fps)), 7)
    track = track.set_index("frame")
    frames = track.index.to_numpy()
    full = np.arange(frames[0], frames[-1] + 1)

    for stiffness in (0.10, 0.10):
        track = track.reindex(full).interpolate(limit_direction="both")
        origins = np.array([geometry.origin(f) for f in full])
        lane_radius = np.array(
            [
                geometry.radius_at(f, y + r)
                for f, y, r in zip(full, track["y"], track["radius"])
            ]
        )
        position = robust_smooth(track[["x", "y"]].to_numpy() - origins, window)
        position += origins
        ratio = robust_smooth(
            (track["radius"].to_numpy() / lane_radius)[:, None], 3 * window, 1
        )[:, 0]
        radius = ratio * lane_radius

        measured = {}
        for i, f in enumerate(full):
            if f not in patches:
                continue
            lab, offset = patches[f]
            predicted = (*(position[i] - offset), radius[i])
            search = max(0.12 * radius[i], 2.0)
            circle, score = fit_circle(lab, predicted, search, radius[i], stiffness)
            measured[f] = (*(circle[:2] + offset), circle[2], score)
        track = pd.DataFrame.from_dict(
            measured, orient="index", columns=["x", "y", "radius", "score"]
        )

    track = track.reindex(full).interpolate(limit_direction="both")
    position = robust_smooth(track[["x", "y"]].to_numpy() - origins, window / 2)
    track[["x", "y"]] = position + origins
    track["radius"] = radius
    return track.rename_axis("frame").reset_index()


# ==============================================================================
#                              PROCESSING FUNCTION
# ==============================================================================


def refine_ball_positions(
    input_video: str, input_points: str, input_csv: str, output_csv: str
) -> bool:
    """
    Refine the Hough detections and save one sub-pixel circle for each frame.
    Returns:
        bool: False, without writing anything, if the ball could not be tracked.
    """
    geometry = LaneGeometry(pd.read_csv(input_points))
    raw_df = pd.read_csv(input_csv)
    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise IOError("Error opening video file!")
    fps = cap.get(cv2.CAP_PROP_FPS)

    def read_frame():
        ret, frame = cap.read()
        return frame if ret else None

    track, patches = track_ball(read_frame, raw_df, geometry)
    if len(track) < 10:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        candidates = search_ball(read_frame, geometry)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        track, patches = track_ball(read_frame, candidates, geometry)
    cap.release()
    if len(track) < 10:
        return False

    track = refine_track(track, patches, geometry, fps)
    output = raw_df[["frame"]].merge(track, on="frame", how="left")
    output[["frame", "x", "y", "radius"]].to_csv(output_csv, index=False)
    print(f"Refined ball positions saved to: {output_csv}")
    return True
