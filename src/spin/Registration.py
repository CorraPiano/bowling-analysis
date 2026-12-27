"""
Spin estimation: from the images of the ball during a throw to its angular velocity.

1. shading and reflections are removed (Texture);
2. all the pairs of images vote for the angular velocity along the throw (Voting);
3. the velocity is refined (Refinement);
4. the search is repeated on independent parts of the data: if they do not agree, the ball
   does not have enough visible texture and the result is declared not reliable.

Axes, as in the rest of the project: x to the right, y down, z towards the camera.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from spin.Refinement import PairCorrelation, interpolate, refine_velocity
from spin.Texture import extract_textures
from spin.Voting import (
    MAX_SPEED,
    MIN_SPEED,
    SPEED_STEP,
    PathFinder,
    collect_votes,
    standard_scores,
    time_lags,
)

# ==============================================================================
#                            CONFIGURATION PARAMETERS
# ==============================================================================

DISC_SIZE = 61  # side in pixels of the normalised ball image
MIN_IMAGES = 10  # images of the ball needed to estimate the spin
MAX_IMAGES = 1500  # with more the ball was followed for over 20 s: it is not a throw
BETWEEN_DETECTIONS = 0.7  # confidence in an image between two in which the ball was detected

# The speed is reliable if the votes are clear and independent data give the same value...
MIN_EVIDENCE = 4.5  # mean score of the path, in standard deviations
MAX_SPEED_DISAGREEMENT = 0.10  # fraction of the speed
MAX_BORDER_SHARE = 0.25  # part of the throw in which the speed is at the limits of the search
# ...and so is the axis if they also agree on its direction (degrees)
MAX_AXIS_DISAGREEMENT_HALVES = 10.0
MAX_AXIS_DISAGREEMENT_LAGS = 15.0

# Independent parts of the data, as groups of pairs (see Voting.GROUPS)
HALVES = ((0, 0), (0, 1)), ((1, 0), (1, 1))  # different pairs of images
LAG_SETS = ((0, 0), (1, 0)), ((0, 1), (1, 1))  # different time lags


@dataclass
class SpinEstimate:
    """Result of estimate_spin."""

    velocity: np.ndarray  # (n, 3) angular velocity at each image, rad/s
    quality: float  # correlation of the textures under the estimated rotation
    speed_reliable: bool
    axis_reliable: bool
    checks: dict  # the numbers on which the two flags depend


# ==============================================================================
#                              AUXILIARY FUNCTIONS
# ==============================================================================


def extract_disc(image: np.ndarray, x: float, y: float, radius: float) -> np.ndarray:
    """Ball image (Lab) resampled to a fixed size, whatever its distance."""
    half = int(1.4 * radius) + 8
    x0, y0 = max(int(x) - half, 0), max(int(y) - half, 0)
    patch = image[y0 : max(int(y) + half, 0), x0 : max(int(x) + half, 0)]
    if patch.size == 0:
        return np.zeros((DISC_SIZE, DISC_SIZE, 3), np.float32)
    patch = cv2.GaussianBlur(patch, (0, 0), max(0.4, radius / DISC_SIZE))
    axis = np.linspace(-1, 1, DISC_SIZE, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(axis, axis)
    disc = cv2.remap(
        patch,
        np.float32(x - x0 + radius * grid_x),
        np.float32(y - y0 + radius * grid_y),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return cv2.cvtColor(disc.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)


def image_weights(detected: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """
    Confidence in each image. Where the ball was not detected its position is interpolated:
    usually it was hidden, but at high frame rates it is only looked for in one frame out of
    two, so an image between two detections is accepted.
    """
    before, after = np.r_[False, detected[:-1]], np.r_[detected[1:], False]
    weights = np.where(detected, 1.0, BETWEEN_DETECTIONS * (before & after))
    return weights * usable


def disagreement(velocity: np.ndarray, reference: np.ndarray):
    """Relative difference of the speeds and angle in degrees between the axes, by window."""
    speed, expected = np.linalg.norm(velocity, axis=1), np.linalg.norm(reference, axis=1)
    cosine = (velocity * reference).sum(axis=1) / np.maximum(speed * expected, 1e-9)
    difference = np.abs(speed - expected) / np.maximum(expected, 1e-9)
    return difference, np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def border_share(velocity: np.ndarray) -> float:
    """
    Part of the throw in which the speed is at the limits of the search, or beyond them after
    the refinement: there the true one may be anywhere outside.
    """
    speed, margin = np.linalg.norm(velocity, axis=1), SPEED_STEP / 2
    return float(np.mean((speed < MIN_SPEED + margin) | (speed > MAX_SPEED - margin)))


# ==============================================================================
#                                 ESTIMATION
# ==============================================================================


def estimate_from_textures(textures: np.ndarray, weights: np.ndarray, rate: float) -> SpinEstimate:
    """
    Args:
        textures: see extract_textures.
        weights: confidence (0-1) in each image.
        rate: images per second.
    """
    votes = collect_votes(textures, weights, rate)
    finder = PathFinder(votes.grid, votes.spacing)
    path, total = finder.best(standard_scores(votes))
    pairs = PairCorrelation(textures, weights, rate)
    velocity = refine_velocity(pairs, votes.centers, votes.grid[path], len(textures))
    quality = pairs.correlation(velocity)

    seen = votes.visible
    if not seen.any():
        return SpinEstimate(velocity, quality, False, False, {})
    reference = interpolate(votes.centers, np.arange(len(textures)), velocity)[seen]
    checks = {"evidence": total / seen.sum(), "border_share": border_share(reference)}
    for name, parts in (("halves", HALVES), ("lags", LAG_SETS)):
        paths = [finder.best(standard_scores(votes, groups))[0] for groups in parts]
        errors = [disagreement(votes.grid[path][seen], reference) for path in paths]
        checks[f"speed_{name}"], checks[f"axis_{name}"] = np.median(np.hstack(errors), axis=1)

    speed_reliable = (
        checks["evidence"] > MIN_EVIDENCE
        and checks["speed_halves"] < MAX_SPEED_DISAGREEMENT
        and checks["speed_lags"] < MAX_SPEED_DISAGREEMENT
        and checks["border_share"] <= MAX_BORDER_SHARE
    )
    axis_reliable = (
        speed_reliable
        and checks["axis_halves"] < MAX_AXIS_DISAGREEMENT_HALVES
        and checks["axis_lags"] < MAX_AXIS_DISAGREEMENT_LAGS
    )
    return SpinEstimate(velocity, quality, bool(speed_reliable), bool(axis_reliable), checks)


def estimate_spin(
    discs: np.ndarray,
    rate: float,
    detected: np.ndarray | None = None,
    usable: np.ndarray | None = None,
) -> SpinEstimate | None:
    """
    Angular velocity of the ball during a throw.
    Args:
        discs: images of the ball (see extract_disc), equally spaced in time.
        rate: images per second.
        detected: where the ball was really found (default: everywhere).
        usable: where there is an image of the ball (default: everywhere).
    Returns:
        SpinEstimate: None if there are not enough images.
    """
    detected = np.ones(len(discs), bool) if detected is None else detected
    usable = np.ones(len(discs), bool) if usable is None else usable
    weights = image_weights(detected, usable)
    enough = MIN_IMAGES <= np.count_nonzero(weights) and len(discs) <= MAX_IMAGES
    if not enough or not time_lags(rate):  # no lags: too few images per second
        return None
    return estimate_from_textures(extract_textures(discs, weights > 0, rate), weights, rate)
