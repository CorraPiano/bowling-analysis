import cv2
import numpy as np

from utility.Parallel import map_frames

"""
The upper line is the pin base, found by looking for the row of standing pins: several
pins, all with the size expected at that distance, resting on the same horizontal line.
"""

# Geometry of the lane and of the pin template
PIN_TO_LANE_WIDTH = 381 / 1066  # pin height over lane width
TEMPLATE_PIN_ROWS = 142 / 152  # rows of the template covered by the pin
TEMPLATE_BASE_ROW = 143 / 152  # row of the template where the pin rests
FAR_TO_NEAR = (0.12, 0.65)  # possible lane width at the pins over the one at the foul line

PIN_HEIGHT = 40  # height in pixels of the resized pins, when the lateral lines are usable
FREE_PIN_HEIGHT = 24  # the same, for the search over the whole frame
FREE_LANE_WIDTHS = (0.07, 0.25)  # lane width at the pins over the frame width

MIN_PEAK = 0.45  # minimum correlation of a single pin
MIN_ROW_SCORE = 1.2  # minimum score of a row of pins (about three clear pins)
GOOD_ROW_SCORE = 2.5  # below this score, also search outside the lines


""" Compute the determinant """


def det(a, b):
    return a[0] * b[1] - a[1] * b[0]


""" Get the intersection point of two lines"""


def get_intersection(line_1, line_2):
    xdiff = (line_1[0] - line_1[2], line_2[0] - line_2[2])
    ydiff = (line_1[1] - line_1[3], line_2[1] - line_2[3])

    div = det(xdiff, ydiff)
    if div == 0:
        return None

    d = (
        det((line_1[0], line_1[1]), (line_1[2], line_1[3])),
        det((line_2[0], line_2[1]), (line_2[2], line_2[3])),
    )
    x = int(det(d, xdiff) / div)
    y = int(det(d, ydiff) / div)
    return x, y


"""Check that a line exists, is finite and is not parallel to the given axis."""


def is_valid_line(line, vertical=True):
    try:
        x1, y1, x2, y2 = (float(v) for v in line)
    except (TypeError, ValueError):
        return False
    if not np.isfinite([x1, y1, x2, y2]).all():
        return False
    # a lateral line must cross the rows, the bottom line must cross the columns
    return y1 != y2 if vertical else x1 != x2


"""Describe the lane given by the three lines, None if they do not make sense."""


def get_lane_geometry(bottom_line, left_line, right_line):
    if not (
        is_valid_line(bottom_line, vertical=False)
        and is_valid_line(left_line)
        and is_valid_line(right_line)
    ):
        return None

    def x_at(line, y):
        x1, y1, x2, y2 = (float(v) for v in line)
        return x1 + (x2 - x1) * (y - y1) / (y2 - y1)

    x1, y1, x2, y2 = (float(v) for v in bottom_line)
    centre = (x_at(left_line, y1) + x_at(right_line, y1)) / 2
    foul = y1 + (y2 - y1) * (centre - x1) / (x2 - x1)

    width_near = x_at(right_line, foul) - x_at(left_line, foul)
    width_far = x_at(right_line, foul - 100) - x_at(left_line, foul - 100)
    if width_near <= 0 or width_far >= width_near:
        return None  # the lines do not converge going away from the camera

    # row where the two lateral lines meet
    apex = foul - 100 * width_near / (width_near - width_far)

    return {
        "left": lambda y: x_at(left_line, y),
        "right": lambda y: x_at(right_line, y),
        "foul": foul,
        "apex": apex,
        "width": width_near,
    }


"""Find the bases of the pins of one size inside a region of the frame."""


def match_pins(gray, template, region, pin_height, resized_height):
    height, width = gray.shape
    x0, y0, x1, y1 = region
    x0, x1 = max(int(x0), 0), min(int(x1), width)
    y0, y1 = max(int(y0), 0), min(int(y1), height)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return np.empty((0, 3))

    # resize the region instead of the template, so that pins have always the same size
    scale = resized_height / (pin_height * 1.0)
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    roi = cv2.resize(
        gray[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=interpolation
    )
    if roi.shape[0] < template.shape[0] or roi.shape[1] < template.shape[1]:
        return np.empty((0, 3))

    result = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
    neighbourhood = np.ones(
        (int(resized_height * 0.3), int(resized_height * 0.25)), np.uint8
    )
    rows, cols = np.nonzero(
        (result >= cv2.dilate(result, neighbourhood)) & (result > MIN_PEAK)
    )

    x = x0 + (cols + template.shape[1] / 2) / scale
    y = y0 + (rows + TEMPLATE_BASE_ROW * template.shape[0]) / scale
    return np.column_stack([x, y, result[rows, cols]])


"""
Pick the row with the strongest group of aligned pins.
pins is an array of (x, base y, correlation, pin height).
"""


def best_pin_row(pins):
    best_score, best_row = 0.0, None
    pins = pins[np.argsort(-pins[:, 2])]
    for x, y, _, pin_height in pins:
        # pins on the same base line and no farther than a lane width
        near = pins[
            (np.abs(pins[:, 1] - y) < 0.12 * pin_height)
            & (np.abs(pins[:, 0] - x) < pin_height / PIN_TO_LANE_WIDTH)
        ]
        selected = []
        for pin in near:
            if all(abs(pin[0] - other[0]) > 0.25 * pin_height for other in selected):
                selected.append(pin)
                if len(selected) == 10:
                    break
        selected = np.array(selected)
        score = float(np.sum(selected[:, 2] - 0.4))
        if score > best_score:
            best_score, best_row = score, selected
    return best_score, best_row


"""Search the pins where the lateral and bottom lines say they can be."""


def search_in_lane(gray, template, geometry):
    found = []
    step = 1.12
    ratio = FAR_TO_NEAR[0]
    depth = geometry["foul"] - geometry["apex"]
    while ratio < FAR_TO_NEAR[1]:
        # band of rows where the lane is about as wide as lane_width
        lane_width = geometry["width"] * ratio * step**0.5
        top = geometry["apex"] + depth * ratio
        bottom = geometry["apex"] + depth * ratio * step
        ratio *= step
        pin_height = PIN_TO_LANE_WIDTH * lane_width
        if pin_height < 8 or bottom <= 0 or top >= gray.shape[0]:
            continue

        middle = (top + bottom) / 2
        margin = 0.25 * lane_width  # tolerate inaccurate lateral lines
        region = (
            geometry["left"](middle) - margin,
            top - 1.15 * pin_height,
            geometry["right"](middle) + margin,
            bottom + 0.2 * pin_height,
        )
        pins = match_pins(gray, template, region, pin_height, PIN_HEIGHT)
        pins = pins[(pins[:, 1] >= top) & (pins[:, 1] < bottom)]
        found.append(np.column_stack([pins, np.full(len(pins), pin_height)]))

    if not found:
        return 0.0, None
    return best_pin_row(np.vstack(found))


"""Search the pins over the whole frame, when the lines are missing or wrong."""


def search_in_frame(gray, template, foul):
    height, width = gray.shape
    best = 0.0, None
    lane_width = FREE_LANE_WIDTHS[0] * width
    while lane_width <= FREE_LANE_WIDTHS[1] * width:
        pin_height = PIN_TO_LANE_WIDTH * lane_width
        pins = match_pins(
            gray, template, (0, 0, width, foul), pin_height, FREE_PIN_HEIGHT
        )
        score, row = best_pin_row(
            np.column_stack([pins, np.full(len(pins), pin_height)])
        )
        if score > best[0]:
            best = score, row
        lane_width *= 1.15
    return best


""" Compute the upper line in a single frame"""


def compute_upper_line(frame, templates, bottom_line, left_line, right_line):
    """
    Return the pin base as a horizontal line [x1, y, x2, y], where x1 and x2 are the
    lane edges estimated from the pins. y is NaN if no row of pins is visible.
    """
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    geometry = get_lane_geometry(bottom_line, left_line, right_line)
    score, row = 0.0, None
    if geometry is not None:
        score, row = search_in_lane(gray, templates[0], geometry)

    if score < GOOD_ROW_SCORE:
        foul = height
        if is_valid_line(bottom_line, vertical=False):
            middle = (float(bottom_line[1]) + float(bottom_line[3])) / 2
            if 0.3 * height < middle < height:
                foul = middle
        free_score, free_row = search_in_frame(gray, templates[1], foul)
        # leave the lane only for a clearly better row
        if free_score > max(1.3 * score, MIN_ROW_SCORE):
            score, row = free_score, free_row

    if score < MIN_ROW_SCORE:
        return [0, np.nan, width, np.nan]

    y = int(round(float(np.median(row[:, 1]))))
    # the outer pins are 914 mm apart, the lane is 1066 mm wide
    centre = (row[:, 0].min() + row[:, 0].max()) / 2
    half = (row[:, 0].max() - row[:, 0].min()) / 2 * 1066 / 914
    half = max(half, row[0, 3])
    return [int(centre - half), y, int(centre + half), y]


""" Compute the upper lines from the bottom and lateral lines"""


def get_upper_lines(cap, template_path, bottom_lines, left_lines, right_lines):
    # get template
    template = cv2.imread(template_path, 0)  # 0 for the grayscale image
    templates = []
    for pin_height in (PIN_HEIGHT, FREE_PIN_HEIGHT):
        factor = pin_height / (TEMPLATE_PIN_ROWS * template.shape[0])
        templates.append(
            cv2.resize(
                template, (0, 0), fx=factor, fy=factor, interpolation=cv2.INTER_AREA
            )
        )

    return map_frames(
        cap,
        lambda i, frame: compute_upper_line(
            frame=frame,
            templates=templates,
            bottom_line=bottom_lines[i],
            left_line=left_lines[i] if i < len(left_lines) else None,
            right_line=right_lines[i] if i < len(right_lines) else None,
        ),
        max_frames=len(bottom_lines),
    )
