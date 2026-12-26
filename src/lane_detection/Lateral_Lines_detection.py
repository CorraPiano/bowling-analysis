"""Detection of the two lateral borders of the lane.

The camera can pan and the bowler can hide a border, so the lines are not searched frame
by frame. The frames are registered to a reference one, their median gives a background
without bowler and ball, and the borders are found there once and mapped back to every
frame. In the background:
  1. all the lane and gutter lines converge to a vanishing point;
  2. the floor is resampled so that the lines through that point become columns;
  3. the borders are the pair of columns around the frame centre that encloses a uniform
     surface (the wood), differs from what is just outside (the gutters) and has a width
     compatible with the lane.
A small network (lane_model) then checks the pair and replaces a border that it sees
elsewhere while agreeing on the other one, typically a border hidden by the bowler.
"""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from lane_detection import lane_model
from utility.Parallel import map_frames

SAMPLES = 21  # frames used to build the background
ROWS = 240  # rows of the rectified floor
# rows of the floor, as fractions of the distance from the vanishing point to the foul line
FLOOR = (0.45, 0.98)
# lane width at the foul line / distance of the foul line from the vanishing point row,
# that is lane width / camera height
WIDTH_RATIO = (0.4, 1.4)
RIM = 0.06  # widest rim of the gutter, in the same units
# network check: largest disagreement (pixels at 1920 width) between two borders that agree,
# lowest confidence of a network border, search window around it (columns of the floor)
AGREE = 45
CONFIDENCE = 0.4
SNAP = 30


""" Keypoints (full resolution coordinates) and descriptors of a frame"""


def frame_features(frame):
    small = cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = cv2.ORB_create(nfeatures=1000).detectAndCompute(gray, None)
    return np.float32([k.pt for k in keypoints]).reshape(-1, 2) * 2, descriptors


""" Homography from a frame to the reference one, None if it cannot be trusted"""


def register(features, reference, frame_size):
    points, descriptors = features
    ref_points, ref_descriptors = reference
    if descriptors is None or ref_descriptors is None:
        return None

    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(
        descriptors, ref_descriptors
    )
    if len(matches) < 20:
        return None
    homography, inliers = cv2.findHomography(
        points[[m.queryIdx for m in matches]],
        ref_points[[m.trainIdx for m in matches]],
        cv2.RANSAC,
        4.0,
    )
    if homography is None or inliers.sum() < 20:
        return None

    # the camera only pans or zooms a little: reject implausible transformations
    width, height = frame_size
    corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    moved = cv2.perspectiveTransform(corners[None], homography)[0]
    if np.abs(moved - corners).max() > 0.5 * width:
        return None
    return homography


""" Apply a homography to a list of points"""


def transform(points, homography):
    points = np.float64(points).reshape(1, -1, 2)
    return cv2.perspectiveTransform(points, homography)[0]


""" Long segments of the image that can be lane or gutter borders"""


def find_segments(gray, foul_y):
    detected = cv2.createLineSegmentDetector().detect(gray)[0]
    if detected is None:
        return np.empty((0, 4))
    segments = detected.reshape(-1, 4).astype(float)
    dx, dy = segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1]
    middle_y = (segments[:, 1] + segments[:, 3]) / 2
    keep = (
        (np.hypot(dx, dy) > 0.02 * gray.shape[1])
        & (np.abs(dy) > 0.45 * np.abs(dx))  # steeper than about 25 degrees
        & (middle_y > 0.25 * gray.shape[0])
        & (middle_y < foul_y)
    )
    return segments[keep]


""" Vanishing point of the lane lines, with RANSAC over pairs of segments"""


def find_vanishing_point(segments, foul_y, frame_width, tolerance=1.2):
    default = np.array([frame_width / 2, 0.1 * foul_y])
    if len(segments) < 2:
        return default

    start, end = segments[:, :2], segments[:, 2:]
    direction = end - start
    length = np.linalg.norm(direction, axis=1)
    direction = direction / length[:, None]
    middle = (start + end) / 2
    lines = np.cross(np.c_[start, np.ones(len(start))], np.c_[end, np.ones(len(end))])

    def support(point):
        towards = point - middle
        towards /= np.linalg.norm(towards, axis=1)[:, None] + 1e-9
        sine = np.abs(
            direction[:, 0] * towards[:, 1] - direction[:, 1] * towards[:, 0]
        )
        return sine < np.sin(np.radians(tolerance))

    def plausible(point):
        return (
            -3 * frame_width < point[1] < 0.5 * foul_y
            and -frame_width < point[0] < 2 * frame_width
        )

    longest = np.argsort(length)[::-1][:80]
    best, best_score = default, 0.0
    for n, i in enumerate(longest):
        for j in longest[n + 1 :]:
            crossing = np.cross(lines[i], lines[j])
            if abs(crossing[2]) < 1e-9:
                continue
            point = crossing[:2] / crossing[2]
            if not plausible(point):
                continue
            score = length[support(point)].sum()
            if score > best_score:
                best, best_score = point, score

    # least squares refinement on the supporting segments
    for _ in range(3):
        inliers = support(best)
        if inliers.sum() < 2:
            break
        chosen = lines[inliers] / np.linalg.norm(lines[inliers, :2], axis=1)[:, None]
        weight = np.sqrt(length[inliers])[:, None]
        point = np.linalg.lstsq(
            chosen[:, :2] * weight, -chosen[:, 2] * weight[:, 0], rcond=None
        )[0]
        if not plausible(point):
            break
        best = point
    return best


""" Resample the floor so that every line through the vanishing point is a column.
    The column is the x of the line at the foul line"""


def rectify_floor(image, vanishing_point, foul_y, columns):
    vx, vy = vanishing_point
    scale = np.linspace(*FLOOR, ROWS)[:, None]
    map_x = (vx + (columns[None, :] - vx) * scale).astype(np.float32)
    map_y = np.repeat((vy + scale * (foul_y - vy)).astype(np.float32), len(columns), 1)
    floor = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR)
    inside = (
        (map_x >= 0)
        & (map_x <= image.shape[1] - 1)
        & (map_y >= 0)
        & (map_y <= image.shape[0] - 1)
    )
    return floor, inside, scale[:, 0]


""" Score every pair of edge columns and return the best one as lane borders"""


def find_borders(floor, inside, centre, depth):
    lab = cv2.cvtColor(floor, cv2.COLOR_BGR2LAB).astype(np.float32)
    n_columns = lab.shape[1]
    visible = inside.mean(axis=0) > 0.3

    # typical colour of each column and strength of the edge that runs along it
    colour = np.median(lab, axis=0)
    gradient = cv2.Sobel(cv2.GaussianBlur(lab, (5, 5), 1), cv2.CV_32F, 1, 0)
    edge = np.linalg.norm(np.median(gradient, axis=0), axis=1)
    edge[~visible] = 0

    reach = 3
    peaks = [
        u
        for u in range(reach, n_columns - reach)
        if edge[u] == edge[u - reach : u + reach + 1].max() and edge[u] > 0
    ]
    if not peaks:
        return None
    strong = np.percentile(edge[peaks], 90)
    peaks = [u for u in peaks if edge[u] > 0.12 * strong]

    def band(start, stop):
        start, stop = max(int(start), 0), min(int(stop), n_columns)
        chosen = colour[start:stop][visible[start:stop]]
        return chosen if len(chosen) >= 3 else None

    def contrast(u, outwards, wood):
        """How much the strip just outside the border differs from the wood."""
        a, b = sorted((u + outwards * 0.02 * depth, u + outwards * 0.18 * depth))
        outside = band(a, b)
        if outside is None:
            return None
        return np.median(np.linalg.norm(outside - wood, axis=1))

    best, best_score = None, 0.0
    for left in [u for u in peaks if u < centre]:
        for right in [u for u in peaks if u > centre]:
            width = right - left
            if not WIDTH_RATIO[0] * depth <= width <= WIDTH_RATIO[1] * depth:
                continue
            interior = band(left + 0.04 * width, right - 0.04 * width)
            if interior is None:
                continue
            wood = np.median(interior, axis=0)
            spread = np.linalg.norm(interior - wood, axis=1)
            outer_left = contrast(left, -1, wood)
            outer_right = contrast(right, 1, wood)
            if outer_left is None or outer_right is None:
                continue

            # fraction of the interior that does not look like the gutters
            limit = max(0.6 * min(outer_left, outer_right), 8.0)
            uniformity = np.mean(spread < limit)

            borders = 1.0
            for u, outer in ((left, outer_left), (right, outer_right)):
                borders *= min(edge[u] / strong, 1.0) + 0.1
                borders *= min(outer / 30.0, 1.0) + 0.1
            off_centre = ((left + right) / 2 - centre) / depth
            score = borders**0.5 * uniformity**6 * np.exp(-(off_centre**2))
            if score > best_score:
                best, best_score = (left, right), score
                best_wood = wood, (outer_left, outer_right)
    if best is None:
        return None

    # the rim of the gutter has two edges and the outer one is often the stronger: move
    # inwards as long as the strip in between does not look like wood
    wood, outers = best_wood
    borders = []
    for u, outwards, outer in zip(best, (-1, 1), outers):
        border = u
        for peak in peaks:
            if not 4 < outwards * (u - peak) <= RIM * depth:
                continue
            strip = band(*sorted((u - outwards * 2, peak + outwards * 2)))
            if strip is None:
                continue
            distance = np.linalg.norm(strip - wood, axis=1)
            if np.percentile(distance, 25) > max(0.4 * outer, 10.0):
                if outwards * (border - peak) > 0:
                    border = peak
        borders.append(border)
    return tuple(borders)


""" Fit a border to the edge found in horizontal bands of the rectified floor, so that it
    does not depend on the accuracy of the vanishing point"""


def refine_border(floor, inside, scale, column, bands=12, window=10):
    gray = cv2.cvtColor(floor, cv2.COLOR_BGR2LAB).astype(np.float32)
    gradient = cv2.Sobel(cv2.GaussianBlur(gray, (3, 3), 0), cv2.CV_32F, 1, 0)
    low, high = max(column - window, 0), min(column + window + 1, floor.shape[1])
    # keep the polarity of the whole border
    reference = np.median(gradient[:, column], axis=0)

    rows, positions = [], []
    for part in np.array_split(np.arange(floor.shape[0]), bands):
        if inside[part, column].mean() < 0.9:
            continue
        response = np.median(gradient[part, low:high], axis=0) @ reference
        peak = int(np.argmax(response))
        if response[peak] <= 0.2 * reference @ reference:
            continue
        rows.append(scale[part].mean())
        positions.append(low + peak)
    if len(rows) < 4:
        return float(column), 0.0

    # robust line position = intercept + slope * row
    rows, positions = np.array(rows), np.array(positions, float)
    i, j = np.triu_indices(len(rows), 1)
    slope = np.median((positions[j] - positions[i]) / (rows[j] - rows[i]))
    intercept = np.median(positions - slope * rows)
    if abs(intercept + slope - column) > window:
        return float(column), 0.0
    return intercept, slope


""" Find the two borders in the background image, as pairs of points"""


def find_lane(background, foul_y, centre_x):
    height, width = background.shape[:2]
    gray = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
    vanishing_point = find_vanishing_point(
        find_segments(gray, foul_y), foul_y, width
    )
    vx, vy = vanishing_point
    depth = foul_y - vy

    columns = np.arange(-int(0.3 * width), int(1.3 * width), dtype=float)
    floor, inside, scale = rectify_floor(background, vanishing_point, foul_y, columns)
    centre = centre_x - columns[0]
    pair = find_borders(floor, inside, centre, depth)

    if pair is None:
        # nothing reliable: a lane of typical size in the middle of the frame
        borders = [(centre - 0.4 * depth, 0.0), (centre + 0.4 * depth, 0.0)]
    else:
        borders = [refine_border(floor, inside, scale, u) for u in pair]

    lines = []
    for intercept, slope in borders:
        points = []
        for s in (0.5, 1.0):
            u = columns[0] + intercept + slope * s
            points.append((vx + (u - vx) * s, vy + s * depth))
        lines.append(points)
    return lines


""" x of the line through two points at the height y"""


def x_at_height(line, y):
    (x1, y1), (x2, y2) = line
    return x1 + (x2 - x1) * (y - y1) / (y2 - y1 + 1e-9)


""" The two borders seen by the network. The background is shifted so that the lane found
    by the classic search is in the middle, where the network expects the lane to measure"""


def network_borders(model, background, lane, foul_y):
    height, width = background.shape[:2]
    centre = sum(x_at_height(line, foul_y) for line in lane) / 2
    shift = float(np.clip(width / 2 - centre, -0.25 * width, 0.25 * width))
    moved = cv2.warpAffine(
        background,
        np.float32([[1, 0, shift], [0, 1, 0]]),
        (width, height),
        borderMode=cv2.BORDER_REFLECT_101,
    )
    heat = lane_model.predict(model, [moved])[0]
    found = lane_model.lines_from_heat(heat, (width, height))
    return [
        (None, 0.0)
        if found[side] is None
        else (np.array(found[side]) - [shift, 0], found["score"][side])
        for side in ("left", "right")
    ]


""" Move a border of the network onto the closest strong edge of the floor"""


def snap_to_edge(background, line, foul_y):
    height, width = background.shape[:2]
    gray = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
    vx, vy = find_vanishing_point(find_segments(gray, foul_y), foul_y, width)
    depth = foul_y - vy
    columns = np.arange(-int(0.3 * width), int(1.3 * width), dtype=float)
    floor, inside, scale = rectify_floor(background, (vx, vy), foul_y, columns)

    s = 0.85  # compare in the lower part of the floor, where the border is sharpest
    column = vx + (x_at_height(line, vy + s * depth) - vx) / s - columns[0]
    column = int(round(column))
    low, high = max(column - SNAP, 3), min(column + SNAP + 1, len(columns) - 3)
    if high - low < 5:
        return line

    lab = cv2.cvtColor(floor, cv2.COLOR_BGR2LAB).astype(np.float32)
    gradient = cv2.Sobel(cv2.GaussianBlur(lab, (5, 5), 1), cv2.CV_32F, 1, 0)
    edge = np.linalg.norm(np.median(gradient, axis=0), axis=1)[low:high]
    edge = edge * np.exp(-(((np.arange(low, high) - column) / SNAP) ** 2))

    intercept, slope = refine_border(floor, inside, scale, low + int(np.argmax(edge)))
    return [
        (vx + (columns[0] + intercept + slope * t - vx) * t, vy + t * depth)
        for t in (0.5, 1.0)
    ]


""" Cross-check the borders with the network. It only replaces a border when it agrees
    with the classic search on the other one, so that both are looking at the same lane"""


def check_with_network(background, lane, foul_y):
    model = lane_model.load_model()
    if model is None:
        return lane

    network = network_borders(model, background, lane, foul_y)
    if any(line is None for line, _ in network):
        return lane
    limit = AGREE * background.shape[1] / 1920
    heights = (lane[0][0][1], foul_y)
    agree = [
        max(abs(x_at_height(line, y) - x_at_height(classic, y)) for y in heights)
        <= limit
        for (line, _), classic in zip(network, lane)
    ]

    checked = list(lane)
    for i, (line, score) in enumerate(network):
        if not agree[i] and agree[1 - i] and score > CONFIDENCE:
            checked[i] = snap_to_edge(background, line, foul_y)
            print(("Left", "Right")[i], "border taken from the network")
    return checked


""" Homography of every frame to the middle one; frames that cannot be registered are
    interpolated from their neighbours"""


def register_video(features, frame_size):
    reference = features[len(features) // 2]
    with ThreadPoolExecutor() as pool:
        found = list(
            pool.map(lambda f: register(f, reference, frame_size), features)
        )
    index = [i for i, h in enumerate(found) if h is not None]
    if not index:
        return [np.eye(3)] * len(features)

    values = np.array([found[i].ravel() / found[i][2, 2] for i in index])
    frames = np.arange(len(features))
    columns = [np.interp(frames, index, values[:, c]) for c in range(9)]
    return list(np.stack(columns, axis=1).reshape(-1, 3, 3))


""" Background of the video (median of the registered frames), the frames it is made of,
    the homography of every frame and the foul line and frame centre in its coordinates"""


def build_background(cap, bottom_lines):
    n_frames = len(bottom_lines)
    step = max(n_frames // SAMPLES, 1)  # the background frames span the whole video

    def read(i, frame):
        sample = frame if i % step == 0 else None
        return frame_features(frame), sample, (frame.shape[1], frame.shape[0])

    frames = map_frames(cap, read, max_frames=n_frames)
    if not frames:
        return None
    width, height = frames[0][2]
    homographies = register_video([f[0] for f in frames], (width, height))

    samples = [
        cv2.warpPerspective(
            sample, homography, (width, height), borderMode=cv2.BORDER_REPLICATE
        )
        for (_, sample, _), homography in zip(frames, homographies)
        if sample is not None
    ]
    background = np.median(np.stack(samples), axis=0).astype(np.uint8)

    # foul line and frame centre in the coordinates of the reference frame
    foul_points = []
    for (x1, y1, x2, y2), homography in zip(bottom_lines, homographies):
        if x1 != x2:
            y = y1 + (y2 - y1) * (width / 2 - x1) / (x2 - x1)
            if 0.3 * height < y <= 1.05 * height:
                foul_points.append(transform((width / 2, y), homography)[0])
    if foul_points:
        centre_x, foul_y = np.median(foul_points, axis=0)
    else:
        centre_x, foul_y = width / 2, 0.88 * height

    return background, samples, homographies, centre_x, foul_y


""" Get the lateral lines from the video"""


def get_lateral_lines(cap, bottom_lines):
    built = build_background(cap, bottom_lines)
    if built is None:
        return [], []
    background, samples, homographies, centre_x, foul_y = built
    width, height = background.shape[1], background.shape[0]

    lane = find_lane(background, foul_y, centre_x)
    lane = check_with_network(background, lane, foul_y)

    # map the borders back to every frame
    inverses = [np.linalg.inv(h) for h in homographies]
    left_lines, right_lines = (
        [transform(points, inverse).ravel().tolist() for inverse in inverses]
        for points in lane
    )
    return left_lines, right_lines
