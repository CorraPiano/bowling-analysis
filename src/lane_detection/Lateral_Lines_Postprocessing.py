import numpy as np
from scipy.ndimage import median_filter

""" Postprocessing of one of the 2 lateral lines: the raw lines already come from a single
    detection mapped to every frame, only the jitter of the registration is left"""


def postprocessing_lateral_line(lines, avg_movement):
    if len(lines) == 0:
        return []
    points = np.array(lines, dtype=float)

    if avg_movement > 1:
        points = median_filter(points, size=(5, 1), mode="nearest")
    else:
        # still camera: one line for the whole video
        points = np.tile(np.median(points, axis=0), (len(points), 1))

    return points.tolist()


""" Postprocessing of the lateral lines, done separately"""


def postprocessing_lateral_lines(left_lines, right_lines, avg_movement, frame_width):
    return (
        postprocessing_lateral_line(left_lines, avg_movement),
        postprocessing_lateral_line(right_lines, avg_movement),
    )
