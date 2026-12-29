"""
Refinement of the angular velocity found by voting, without the limits of its grid.

The velocity is a piecewise linear function of time. Its knots are moved, one coordinate at a
time, to improve the correlation between all the pairs of images. Here the rotation between two
images is the composition of all the small rotations between them.
"""

import cv2
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial.transform import Rotation

from spin.Texture import TEXTURE_SIZE
from spin.Voting import OVERLAP_PRIOR, POINTS, SURFACE, time_lags

# ==============================================================================
#                            CONFIGURATION PARAMETERS
# ==============================================================================

KNOT_SPACING = 0.3  # seconds
KNOT_STEPS = (3.0, 1.5, 0.7)  # rad/s, moves tried on the knots, from coarse to fine
ROUNDS = 3  # maximum number of passes over the knots with each step
MIN_GAIN = 1e-4  # smallest improvement of the correlation that justifies a move
BEND_COST = 0.002  # correlation lost when the velocity bends by BEND_UNIT at a knot
BEND_UNIT = 8.0  # rad/s
MIN_DEPTH = 0.5  # ball radii, stricter than in the voting: the edges are less precise
POINT_STRIDE = 2  # one point of the ball out of POINT_STRIDE is compared


def interpolate(times: np.ndarray, knots: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Linear interpolation of vectors."""
    return np.stack([np.interp(times, knots, column) for column in values.T], axis=1)


class PairCorrelation:
    """Correlation between the textures of all the pairs of images, given the velocity."""

    def __init__(self, textures: np.ndarray, weights: np.ndarray, rate: float):
        self.rate = rate
        images = np.arange(len(textures))
        lags = [lag for lag in time_lags(rate) if lag < len(textures)]
        self.pairs = np.concatenate(
            [np.stack([images[:-lag], images[lag:]], axis=1) for lag in lags]
        )
        self.weights = weights[self.pairs[:, 0]] * weights[self.pairs[:, 1]]
        self.points = POINTS[::POINT_STRIDE]
        self.values = textures[:, SURFACE][:, ::POINT_STRIDE]
        self.energy = (self.values**2).sum(axis=-1)
        # all the images in a column, to read the points of many pairs with a single call
        self.column = np.ascontiguousarray(textures.reshape(-1, TEXTURE_SIZE, 3))

    def sums(self, velocity: np.ndarray, selected=slice(None)):
        """
        Weighted sums over the selected pairs, on the points visible in both images.
        Returns:
            tuple: products of the textures, energy of the first and of the second image.
        """
        steps = Rotation.from_rotvec(velocity[:-1] / self.rate).as_matrix()
        orientation = np.empty((len(velocity), 3, 3))
        orientation[0] = np.eye(3)
        for i, step in enumerate(steps):
            orientation[i + 1] = step @ orientation[i]

        first, second = self.pairs[selected].T
        rotation = orientation[second] @ orientation[first].transpose(0, 2, 1)
        moved = self.points @ rotation.astype(np.float32).transpose(0, 2, 1)
        middle = (TEXTURE_SIZE - 1) / 2
        top = (second[:, None] * TEXTURE_SIZE).astype(np.float32)
        x, y = moved[..., 0] * middle + middle, moved[..., 1] * middle + middle + top
        after = cv2.remap(self.column, x, y, cv2.INTER_LINEAR)

        weight = (moved[..., 2] > MIN_DEPTH) * self.weights[selected][:, None]
        products = (self.values[first] * after).sum(axis=-1)
        return (
            (products * weight).sum(),
            (self.energy[first] * weight).sum(),
            ((after**2).sum(axis=-1) * weight).sum(),
        )

    def score(self, velocity: np.ndarray, selected: np.ndarray) -> float:
        """Correlation, reduced when the images have little surface in common."""
        products, before, after = self.sums(velocity, selected)
        first_energy = self.energy[self.pairs[selected, 0]].sum(axis=1)
        full = (self.weights[selected] * first_energy).sum()
        return products / (np.sqrt(before * after) + OVERLAP_PRIOR * full + 1e-9)

    def correlation(self, velocity: np.ndarray) -> float:
        """Plain correlation over the whole throw: 1 = the textures match perfectly."""
        products, before, after = self.sums(velocity)
        return float(products / (np.sqrt(before * after) + 1e-9))


def refine_velocity(pairs: PairCorrelation, centers: np.ndarray, velocity: np.ndarray, n: int):
    """
    Args:
        centers, velocity: image at the centre of each window and velocity found there (rad/s).
        n: number of images.
    Returns:
        np.ndarray: velocity at each image (n, 3).
    """
    count = max(3, round(n / pairs.rate / KNOT_SPACING) + 1)
    knots, times = np.linspace(0, n - 1, count), np.arange(n)
    values = interpolate(knots, centers, uniform_filter1d(velocity, 3, axis=0, mode="mirror"))

    # moving a knot only changes the pairs that overlap the two intervals next to it
    first, second = pairs.pairs.T
    touched = []
    for knot in range(count):
        start, end = knots[max(knot - 1, 0)], knots[min(knot + 1, count - 1)]
        touched.append(np.nonzero((second > start) & (first < end) & (pairs.weights > 0))[0])

    def score(candidate, knot):
        bend = np.diff(candidate, 2, axis=0) / BEND_UNIT
        correlation = pairs.score(interpolate(times, knots, candidate), touched[knot])
        return correlation - BEND_COST * (bend**2).sum()

    def improve(values, knot, step):
        """Move a knot by a step along each coordinate, if it is worth it."""
        best, moved = score(values, knot), False
        for coordinate in range(3):
            for move in (step, -step):
                candidate = values.copy()
                candidate[knot, coordinate] += move
                result = score(candidate, knot)
                if result > best + MIN_GAIN:
                    values, best, moved = candidate, result, True
                    break
        return values, moved

    for step in KNOT_STEPS:
        for _ in range(ROUNDS):
            any_moved = False
            for knot in range(count):
                if len(touched[knot]):
                    values, moved = improve(values, knot, step)
                    any_moved |= moved
            if not any_moved:
                break
    return interpolate(times, knots, values)
