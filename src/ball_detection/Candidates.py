"""
Circles that may be the ball, frame by frame, and how much each one looks like a ball.

A permissive Hough transform proposes many circles with the size of a ball lying on the
lane; the evidence of each one comes from what separates the ball from the rest:
- contour: the whole contour of the circle is an edge;
- inside / ring: the ball covers something that is not there before nor after it passes,
  while around it nothing changes (legs and arms change their surroundings too);
- size: the radius is the one of a ball lying in that point of the lane.
"""

import cv2
import numpy as np

from ball_detection.Circles import candidate_grid, contour_scores
from ball_detection.Scene import BALL_RADIUS, LANE_LENGTH, LANE_WIDTH, move_points

BANDS = 5  # the lane is searched in bands, each one with its own size of the ball
WORKING_RADIUS = 12, 16  # px, small balls are enlarged and large ones reduced to these
SIZE_RANGE = 0.70, 1.40  # radius over the expected one
SIDE_MARGIN = 0.35  # m, a ball in the gutter is still followed
HOUGH_EDGE, HOUGH_VOTES = 60, 12  # permissive: the choice is made later
CIRCLES_PER_BAND = 25
CHANGE_SATURATION = 25.0  # colour step (Lab) from the background that counts as a change
KEPT_PER_FRAME = 10
BLOB_RADIUS = 6  # px, size of the ball when the changes are searched
MIN_BLOB = 0.25  # change inside minus change around
BLOBS_PER_BAND = 3

# logistic regression on the annotated videos: ball against the other circles
WEIGHTS = dict(contour=12.9, inside=11.3, ring=-9.9, size=-2.8, bias=-10.5)
SCORE_RANGE = -8.0, 6.0  # no single frame decides alone

_ANGLES = np.linspace(0, 2 * np.pi, 24, endpoint=False)
_INSIDE = np.array(
    [(q * np.cos(a), q * np.sin(a)) for q in (0.25, 0.55, 0.8) for a in _ANGLES[::2]]
)
# the ring leaves out what is below the ball, where its reflection moves with it
_RING = np.array(
    [(q * np.cos(a), q * np.sin(a)) for q in (1.25, 1.45) for a in _ANGLES if np.sin(a) < 0.3]
)

# shifts and changes of radius tried on a circle found from the changes, in radii
_AROUND = candidate_grid((0, 0, 0), 0.3, 0.1, (-0.1, 0, 0.1))

_NEAR = np.ones((2 * BLOB_RADIUS + 1,) * 2, np.uint8)


def border_at(corners, y):
    """Left and right border of the lane, in pixels, at a row of the frame."""
    (left, y0), (right, y1), (far_right, y2), (far_left, y3) = corners
    return (
        np.interp(y, [y3, y0], [far_left, left]),
        np.interp(y, [y2, y1], [far_right, right]),
    )


def propose(scene, frame, gray):
    """Circles (x, y, r), in pixels of the frame, that could lie on the lane."""
    corners = scene.corners[frame]
    top, bottom = corners[2:, 1].mean(), corners[:2, 1].mean()
    rows = top + (bottom - top) * (np.geomspace(1, 4, BANDS + 1) - 1) / 3
    height, width = gray.shape
    found = []
    for upper, lower in zip(rows[:-1], rows[1:]):
        small, large = scene.radius_at(frame, [upper, lower])
        y0, y1 = int(max(upper - 2.6 * small, 0)), int(min(lower + 4, height))
        sides = np.array([border_at(corners, y) for y in (upper, lower)])
        x0 = int(max(sides[:, 0].min() - 2.5 * large, 0))
        x1 = int(min(sides[:, 1].max() + 2.5 * large, width))
        if y1 - y0 < 8 or x1 - x0 < 8:
            continue
        scale = np.clip(1.0, WORKING_RADIUS[0] / small, None)
        if small > WORKING_RADIUS[1]:
            scale = WORKING_RADIUS[1] / small
        area = gray[y0:y1, x0:x1]
        if scale != 1:
            how = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
            area = cv2.resize(area, None, fx=scale, fy=scale, interpolation=how)
        if min(area.shape) < 12:
            continue
        circles = cv2.HoughCircles(
            cv2.medianBlur(area, 5),
            cv2.HOUGH_GRADIENT,
            dp=1.5,
            minDist=max(0.6 * small * scale, 6),
            param1=HOUGH_EDGE,
            param2=HOUGH_VOTES,
            minRadius=max(int(0.75 * small * scale), 4),
            maxRadius=int(1.3 * large * scale) + 1,
        )
        if circles is not None:
            circles = circles.reshape(-1, circles.shape[-1])[:CIRCLES_PER_BAND, :3]
            found.append(circles.astype(float) / scale + [x0, y0, 0])
    if not found:
        return np.zeros((0, 3))
    return on_lane(scene, frame, np.vstack(found))


def change_map(background):
    """Change (0-1) of every pixel of the view from what is there before and after."""
    (lab, seen), pair = background
    result = None
    for item in pair:
        if item is None:
            continue
        median, known = item
        step = lab.astype(np.float32) - median
        step[..., 0] /= 2.55  # L of 8-bit images goes from 0 to 255
        change = np.minimum(np.sqrt((step**2).sum(axis=2)) / CHANGE_SATURATION, 1)
        change[~(known & seen)] = 0
        result = change if result is None else np.minimum(result, change)
    return result


def _ball_kernel():
    """Mean of a disc minus mean of the ring around it, for a ball of BLOB_RADIUS."""
    reach = int(np.ceil(1.5 * BLOB_RADIUS))
    y, x = np.mgrid[-reach : reach + 1, -reach : reach + 1] / BLOB_RADIUS
    distance = np.hypot(x, y)
    disc = distance < 0.9
    ring = (distance > 1.2) & (distance < 1.5) & (y < 0.4)
    return np.float32(disc / disc.sum() - ring / ring.sum())


def propose_changes(scene, frame, background):
    """
    Circles where the image changes in a spot as large as a ball. They complete those of
    the Hough transform when the contour is weak, blurred or partly hidden.
    """
    change = change_map(background)
    found = []
    to_frame = scene.from_reference[frame] @ np.linalg.inv(scene.to_view)
    corners = move_points(scene.to_view, scene.lane)
    top, bottom = corners[2:, 1].mean(), corners[:2, 1].mean()
    widths = corners[2, 0] - corners[3, 0], corners[1, 0] - corners[0, 0]
    rows = top + (bottom - top) * (np.geomspace(1, 4, BANDS + 1) - 1) / 3
    for upper, lower in zip(rows[:-1], rows[1:]):
        middle = (upper + lower) / 2
        width = widths[0] + (widths[1] - widths[0]) * (middle - top) / (bottom - top)
        radius = width * BALL_RADIUS / LANE_WIDTH
        if radius < 1:
            continue
        # the contact point is in the band: the centre is one radius above it
        y0 = int(max(upper - 3 * radius, 0))
        y1 = int(min(lower + 2 * radius, change.shape[0]))
        scale = BLOB_RADIUS / radius
        area = cv2.resize(change[y0:y1], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        response = cv2.filter2D(area, -1, _KERNEL, borderType=cv2.BORDER_REPLICATE)
        peaks = (response >= cv2.dilate(response, _NEAR)) & (response > MIN_BLOB)
        y, x = np.nonzero(peaks)
        best = np.argsort(-response[y, x])[:BLOBS_PER_BAND]
        centres = np.c_[(x[best] + 0.5) / scale, (y[best] + 0.5) / scale + y0]
        centres = move_points(to_frame, centres)
        for cx, cy in centres:
            radius = float(scene.radius_at(frame, cy))
            for _ in range(3):  # the radius depends on the contact point, below the centre
                radius = float(scene.radius_at(frame, cy + radius))
            found.append((cx, cy, radius))
    if not found:
        return np.zeros((0, 3))
    return on_lane(scene, frame, np.array(found))


def adjust(image, circles):
    """Move each circle on the most complete contour among a few positions around it."""
    result = []
    for x, y, radius in circles:
        around = (x, y, radius) + radius * _AROUND
        lab, corner = lab_crop(image, around[:, :3])
        support = contour_scores(lab, around - [*corner, 0])
        result.append(around[np.argmax(support)])
    return np.array(result).reshape(-1, 3)


def on_lane(scene, frame, circles):
    """Keep the circles with the size of a ball that lies on the lane."""
    ratio = circles[:, 2] / scene.radius_at(frame, circles[:, 1] + circles[:, 2])
    x, z = scene.lane_position(frame, circles).T
    keep = (ratio > SIZE_RANGE[0]) & (ratio < SIZE_RANGE[1])
    keep &= (x > -SIDE_MARGIN) & (x < LANE_WIDTH + SIDE_MARGIN)
    keep &= (z > -0.5) & (z < LANE_LENGTH + 0.5)
    return circles[keep]


def _changes(scene, frame, background, points):
    """Change (0-1) from the background at points of the frame, (n, m, 2) in pixels."""
    (lab, seen), pair = background
    matrix = scene.to_view @ scene.to_reference[frame]
    moved = move_points(matrix, points).astype(np.float32)
    maps = moved[..., 0], moved[..., 1]

    def sample(image):
        return cv2.remap(image, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def known(mask):
        return sample(mask.astype(np.float32)) > 0.99

    value, result = sample(lab).astype(np.float32), None
    for item in pair:
        if item is None:
            continue
        median, mask = item
        step = value - sample(median)
        step[..., 0] /= 2.55  # L of 8-bit images goes from 0 to 255
        change = np.minimum(np.linalg.norm(step, axis=2) / CHANGE_SATURATION, 1)
        change = np.where(known(mask) & known(seen), change, np.nan)
        result = change if result is None else np.fmin(result, change)
    return result


def evidence(scene, frame, image, background, circles):
    """
    Features of the circles: array (n, 4) with contour, inside, ring and size.
    """
    if len(circles) == 0:
        return np.zeros((0, 4))
    centre, radius = circles[:, None, :2], circles[:, None, 2:]
    inside = _changes(scene, frame, background, centre + radius * _INSIDE)
    ring = _changes(scene, frame, background, centre + radius * _RING)
    mean = lambda v: np.nan_to_num(np.nansum(v, 1) / np.maximum((~np.isnan(v)).sum(1), 1))
    lab, offset = lab_crop(image, circles)
    contour = contour_scores(lab, circles - [*offset, 0])
    size = np.log(circles[:, 2] / scene.radius_at(frame, circles[:, 1] + circles[:, 2]))
    return np.stack([contour, mean(inside), mean(ring), size**2], axis=1)


def lab_crop(image, circles, blur=1.0):
    """Lab image of the area around some circles, and its corner."""
    margin = 1.6 * circles[:, 2:].max() + 4
    low = np.maximum((circles[:, :2].min(0) - margin).astype(int), 0)
    high = (circles[:, :2].max(0) + margin).astype(int)
    area = image[low[1] : max(high[1], low[1] + 2), low[0] : max(high[0], low[0] + 2)]
    lab = cv2.cvtColor(area.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    return cv2.GaussianBlur(lab, (0, 0), blur), low


_KERNEL = _ball_kernel()


def background_of(scene, frame, image):
    """The registered view of a frame and the empty lane before and after it."""
    return scene.view(frame, image), scene.background_pair(frame)


def score_circles(scene, frame, image, background, circles):
    """Log-odds that each circle (x, y, r) is the ball."""
    features = evidence(scene, frame, image, background, circles)
    w = WEIGHTS
    scores = features @ [w["contour"], w["inside"], w["ring"], w["size"]] + w["bias"]
    return np.clip(scores, *SCORE_RANGE)


def best_circles(circles, scores, count=KEPT_PER_FRAME):
    """Best circles that do not repeat each other."""
    kept = []
    for i in np.argsort(-scores):
        x, y, r = circles[i]
        if all(np.hypot(x - circles[k][0], y - circles[k][1]) > 0.4 * r for k in kept):
            kept.append(i)
        if len(kept) == count:
            break
    return np.array(kept, dtype=int)
