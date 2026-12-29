"""
Search of the angular velocity over the whole throw, by voting.

The rotation between two images is often ambiguous: the ball can turn by 170 degrees in a
frame, its texture is weak and different rotations match equally well. So nothing is decided
on single pairs. The throw is divided into windows and, in each one, every angular velocity of
a grid is scored on all the pairs of images up to MAX_LAG apart: only the true one agrees with
all of them. Then the best sequence of velocities that changes gradually is chosen.

To do it fast, the products between the textures of the pairs with the same time lag are first
averaged (covariance between each point of the ball and each point after the lag), so the cost
of testing a velocity does not depend on the number of pairs.

The pairs are kept in separate groups (GROUPS), to check later whether independent parts of the
data give the same answer.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from spin.Texture import SURFACE_RADIUS, TEXTURE_SIZE

# ==============================================================================
#                            CONFIGURATION PARAMETERS
# ==============================================================================

MIN_SPEED, MAX_SPEED = 12.0, 90.0  # rad/s, range of the search
SPEED_STEP = 4.5  # rad/s, distance between the velocities of the grid
MAX_LAG = 0.27  # seconds between the images of a pair
WINDOW_SPACING = 0.1  # seconds
WINDOW_WIDTH = 0.14  # seconds, standard deviation of the Gaussian weight of a window
MIN_WINDOW_WEIGHT = 4.0  # images, with less the window does not vote and follows the others
MIN_PAIR_WEIGHT = 0.02  # pairs further from the centre of the window are ignored
MIN_DEPTH = 0.3  # ball radii, points closer than this to the silhouette are not visible
OVERLAP_PRIOR = 0.25  # reduces the score when the two images have little surface in common
ACCELERATION = 45.0  # rad/s^2, typical change of the angular velocity
PAIR_GROUP_TIME = 1 / 30  # seconds, alternate stretches of pairs go to different halves
POINT_STRIDE = 2  # one point of the ball out of POINT_STRIDE is compared
BATCH = 4000  # velocities processed together

# (half of the pairs, parity of the lag): the order of the first axis of Votes.matches
GROUPS = ((0, 0), (0, 1), (1, 0), (1, 1))

# ==============================================================================
#                                BALL GEOMETRY
# ==============================================================================

_axis = np.linspace(-1, 1, TEXTURE_SIZE)
_x, _y = np.meshgrid(_axis, _axis)
SURFACE = np.hypot(_x, _y) < SURFACE_RADIUS  # pixels of the texture that are used
# position of each of those pixels on the unit sphere
POINTS = np.stack(
    [_x[SURFACE], _y[SURFACE], np.sqrt(1 - _x[SURFACE] ** 2 - _y[SURFACE] ** 2)], axis=1
).astype(np.float32)
HIDDEN = len(POINTS)  # index given to the points that are not visible
_index = np.full(SURFACE.shape, HIDDEN)
_index[SURFACE] = np.arange(len(POINTS))
SAMPLED = np.arange(0, len(POINTS), POINT_STRIDE)


def moved_points(rotations: np.ndarray) -> np.ndarray:
    """Index of the point where each sampled point goes under each rotation, or HIDDEN."""
    angle = np.linalg.norm(rotations, axis=1, keepdims=True).astype(np.float32)
    ax, ay, az = (rotations / np.maximum(angle, 1e-6)).astype(np.float32).T[..., None]
    cos, sin = np.cos(angle), np.sin(angle)
    x, y, z = POINTS[SAMPLED].T
    # Rodrigues' formula
    along = (ax * x + ay * y + az * z) * (1 - cos)
    new_x = x * cos + sin * (ay * z - az * y) + ax * along
    new_y = y * cos + sin * (az * x - ax * z) + ay * along
    new_z = z * cos + sin * (ax * y - ay * x) + az * along
    middle = (TEXTURE_SIZE - 1) / 2
    col = np.rint(new_x * middle + middle).astype(int)
    row = np.rint(new_y * middle + middle).astype(int)
    return np.where(new_z < MIN_DEPTH, HIDDEN, _index[row, col])


def velocity_grid() -> np.ndarray:
    """Angular velocities to test (rad/s). The ball rolls away from the camera: x >= 0."""
    reach = MAX_SPEED // SPEED_STEP
    steps = np.arange(-reach, reach + 1) * SPEED_STEP
    grid = np.stack(np.meshgrid(steps[steps >= 0], steps, steps, indexing="ij"), axis=-1)
    grid = grid.reshape(-1, 3)
    speed = np.linalg.norm(grid, axis=1)
    return grid[(speed >= MIN_SPEED) & (speed <= MAX_SPEED)].astype(np.float32)


def time_lags(rate: float) -> list:
    """Distances between the images of the pairs; not all of them at high frame rates."""
    lags = range(1, 16) if rate < 40 else [1, 2, 3, *range(4, 29, 2)]
    return [lag for lag in lags if lag <= int(MAX_LAG * rate)]


# ==============================================================================
#                                    VOTES
# ==============================================================================


@dataclass
class Votes:
    """Evidence for each velocity of the grid in each window."""

    centers: np.ndarray  # (windows,) image at the centre of each window
    spacing: float  # seconds between windows
    visible: np.ndarray  # (windows,) bool, enough images show the ball
    grid: np.ndarray  # (velocities, 3), rad/s
    matches: np.ndarray  # (GROUPS, windows, velocities), sum of the products of the textures
    energies: np.ndarray  # (2, windows, velocities), by parity of the lag: what divides them


def pair_covariance(values, weights, center, rate, lag, half) -> np.ndarray:
    """Mean product between each sampled point and all the points a lag later (one window)."""
    result = np.zeros((len(SAMPLED), HIDDEN + 1), np.float32)  # the last column stays 0
    first = np.arange(len(values) - lag)
    distance = (first + lag / 2 - center) / (WINDOW_WIDTH * rate)
    weight = np.exp(-(distance**2) / 2) * weights[first] * weights[first + lag]
    stretch = max(1, round(PAIR_GROUP_TIME * rate))
    chosen = (weight > MIN_PAIR_WEIGHT) & ((first // stretch) % 2 == half)
    first, weight = first[chosen], weight[chosen].astype(np.float32)
    if len(first):
        before = values[first][..., SAMPLED] * weight[:, None, None]
        after = values[first + lag]
        result[:, :HIDDEN] = before.reshape(-1, len(SAMPLED)).T @ after.reshape(-1, HIDDEN)
        result /= weight.sum()
    return result


def collect_votes(textures: np.ndarray, weights: np.ndarray, rate: float) -> Votes:
    """
    Args:
        textures: see extract_textures.
        weights: confidence (0-1) in each image.
        rate: images per second.
    """
    n = len(textures)
    count = max(3, round(n / rate / WINDOW_SPACING))
    edges = np.linspace(0, n - 1, count + 1)
    centers = (edges[1:] + edges[:-1]) / 2
    distances = (np.arange(n) - centers[:, None]) / (WINDOW_WIDTH * rate)
    window_weights = np.exp(-(distances**2) / 2) * weights
    total = window_weights.sum(axis=1)

    values = textures[:, SURFACE].transpose(0, 2, 1)  # (images, colours, points)
    energy = np.zeros((count, HIDDEN + 1), np.float32)
    energy[:, :HIDDEN] = window_weights @ (values**2).sum(axis=1)
    energy /= np.maximum(total, 1e-6)[:, None]
    full_energy = energy[:, SAMPLED].sum(axis=1)

    grid = velocity_grid()
    matches = np.zeros((len(GROUPS), count, len(grid)), np.float32)
    energies = np.zeros((2, count, len(grid)), np.float32)
    row_start = np.arange(len(SAMPLED)) * (HIDDEN + 1)
    for number, lag in enumerate(time_lags(rate)):
        parity = number % 2
        energies[parity] += OVERLAP_PRIOR * full_energy[:, None]
        covariances = [
            [pair_covariance(values, weights, c, rate, lag, half).ravel() for c in centers]
            for half in (0, 1)
        ]
        for start in range(0, len(grid), BATCH):
            batch = slice(start, start + BATCH)
            target = moved_points(grid[batch] * (lag / rate))
            energy_before = energy[:, SAMPLED] @ (target != HIDDEN).astype(np.float32).T
            for window in range(count):
                energy_after = np.take(energy[window], target).sum(axis=1)
                energies[parity, window, batch] += np.sqrt(energy_before[window] * energy_after)
                for half in (0, 1):
                    products = np.take(covariances[half][window], target + row_start)
                    matches[GROUPS.index((half, parity)), window, batch] += products.sum(axis=1)

    spacing = (centers[1] - centers[0]) / rate
    return Votes(centers, spacing, total >= MIN_WINDOW_WEIGHT, grid, matches, energies)


def standard_scores(votes: Votes, groups=GROUPS) -> np.ndarray:
    """
    Score of each velocity in each window using only some groups of pairs, in robust standard
    deviations from the median of all the velocities (almost all of them are wrong).
    """
    matches = sum(votes.matches[GROUPS.index(group)] for group in groups)
    energies = sum(votes.energies[parity] for parity in {parity for _, parity in groups})
    scores = matches / np.maximum(energies, 1e-9)
    scores -= np.median(scores, axis=1, keepdims=True)
    spread = 1.4826 * np.median(np.abs(scores), axis=1, keepdims=True)
    scores /= np.maximum(spread, 1e-6)
    scores[~votes.visible] = 0
    return scores


# ==============================================================================
#                                  BEST PATH
# ==============================================================================


class PathFinder:
    """Sequence of velocities with the highest total score that changes gradually (Viterbi)."""

    def __init__(self, grid: np.ndarray, spacing: float):
        # between two windows the velocity moves at most by two steps of the grid (at most 33
        # velocities, itself included)
        distances, self.neighbours = cKDTree(grid).query(
            grid, k=33, distance_upper_bound=2.01 * SPEED_STEP
        )
        missing = self.neighbours == len(grid)
        self.neighbours[missing] = 0
        self.cost = ((distances / (ACCELERATION * spacing)) ** 2 / 2).astype(np.float32)
        self.cost[missing] = np.inf

    def best(self, scores: np.ndarray):
        """
        Args:
            scores: (windows, velocities).
        Returns:
            tuple: index of the velocity in each window, total score.
        """
        total, history = scores[0], []
        for current in scores[1:]:
            candidates = total[self.neighbours] - self.cost
            choice = candidates.argmax(axis=1)[:, None]
            history.append(np.take_along_axis(self.neighbours, choice, axis=1)[:, 0])
            total = np.take_along_axis(candidates, choice, axis=1)[:, 0] + current
        path = [int(total.argmax())]
        for previous in reversed(history):
            path.append(int(previous[path[-1]]))
        return np.array(path[::-1]), float(total.max())
