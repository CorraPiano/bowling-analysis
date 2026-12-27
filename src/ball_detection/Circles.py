"""
Measure of circles: how much of a contour lies on an edge, and the best circle near a guess.
"""

import cv2
import numpy as np

N_RAYS = 72  # contour samples of a candidate circle
CONTRAST_SATURATION = 25.0  # colour step (Lab units) that counts as a full edge
RADIUS_TOLERANCE = 0.06  # sigma of the radius prior, relative to the radius
POSITION_TOLERANCE = 0.15  # sigma of the position prior, relative to the radius
MIN_RADIUS = 3  # pixels

_ANGLES = np.linspace(0, 2 * np.pi, N_RAYS, endpoint=False)
_COS, _SIN = np.cos(_ANGLES), np.sin(_ANGLES)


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
