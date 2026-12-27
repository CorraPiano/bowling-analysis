import cv2
import numpy as np

from lane_detection.lane_model import x_on

"""
The upper line is the pin base, found by looking for the row of standing pins: several
pins, all with the size expected at that distance, resting on the same horizontal line.
"""

# Geometry of the lane and of the pin template
PIN_TO_LANE_WIDTH = 381 / 1066  # pin height over lane width
TEMPLATE_PIN_ROWS = 142 / 152  # rows of the template covered by the pin
TEMPLATE_BASE_ROW = 143 / 152  # row of the template where the pin rests
FAR_TO_NEAR = (0.12, 0.65)  # possible lane width at the pins over the one at the foul line

PIN_HEIGHT = 40  # height in pixels of the resized pins

MIN_PEAK = 0.45  # minimum correlation of a single pin
MIN_ROW_SCORE = 1.2  # minimum score of a row of pins (about three clear pins)
GOOD_ROW_SCORE = 2.0  # score of a row that is clearly visible (about five clear pins)


"""Describe a lane, None if its borders do not converge going away from the camera."""


def get_lane_geometry(lane):
    (_, y1), (_, y2) = lane["foul"]
    foul = (y1 + y2) / 2
    left, right = (lambda y, side=side: x_on(lane[side], y) for side in ("left", "right"))
    width_near = right(foul) - left(foul)
    width_far = right(foul - 100) - left(foul - 100)
    if width_near <= 0 or width_far >= width_near:
        return None

    # row where the two lateral lines meet
    apex = foul - 100 * width_near / (width_near - width_far)
    return {"left": left, "right": right, "foul": foul, "apex": apex, "width": width_near}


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


""" Height of the pin base at the lane centre"""


def find_pin_height(views, template_path, lane):
    """
    The pins are searched between the borders of the lane, with the size they must have at
    every distance, in some views of the scene. If they are not clearly visible the pin line
    seen by the network is used, and if there is none the weak row of pins, if any.
    """
    template = cv2.imread(template_path, 0)  # 0 for the grayscale image
    factor = PIN_HEIGHT / (TEMPLATE_PIN_ROWS * template.shape[0])
    template = cv2.resize(
        template, (0, 0), fx=factor, fy=factor, interpolation=cv2.INTER_AREA
    )
    geometry = get_lane_geometry(lane)
    if geometry is None:
        return None

    score, row = max(
        (
            search_in_lane(cv2.cvtColor(view, cv2.COLOR_BGR2GRAY), template, geometry)
            for view in views
        ),
        key=lambda found: found[0],
    )
    if score < GOOD_ROW_SCORE and lane.get("pins") is not None:
        return lane["pins"]
    if score < MIN_ROW_SCORE:
        return None
    return float(np.median(row[:, 1]))
