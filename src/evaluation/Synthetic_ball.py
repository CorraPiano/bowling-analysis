"""Synthetic rolling balls whose rotation is known exactly, to measure the spin error."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from spin.Registration import extract_disc

SUPERSAMPLING = 4
LIGHT = np.array([0.2, -0.7, 0.68])
HIGHLIGHT = np.array([0.25, -0.54, 0.80])


def render(center, r, orientation, sweep, seeds, colors, rng):
    """One frame: random patches, motion blur, fixed light and reflection, noise, JPEG."""
    size = 2 * (int(1.5 * r) + 10)
    grid = (np.arange(size * SUPERSAMPLING) + 0.5) / SUPERSAMPLING - 0.5
    x, y = np.meshgrid((grid - center[0]) / r, (grid - center[1]) / r)
    inside = x**2 + y**2 < 1
    x, y = x[inside], y[inside]
    points = np.stack([x, y, np.sqrt(1 - x**2 - y**2)], axis=1)

    texture = np.zeros((len(points), 3))
    for t in (-0.25, 0, 0.25):  # shutter open for half of the frame
        body = (Rotation.from_rotvec(sweep * t) * orientation).inv().apply(points)
        texture += colors[(body @ seeds.T).argmax(axis=1)] / 3
    texture *= 0.45 + 0.55 * np.clip(points @ LIGHT, 0, 1)[:, None]
    texture[points @ HIGHLIGHT > 0.985] = 250

    image = np.full((*inside.shape, 3), (120.0, 160.0, 190.0))
    image[inside] = texture
    image = image.reshape(size, SUPERSAMPLING, size, SUPERSAMPLING, 3).mean(axis=(1, 3))
    image = cv2.GaussianBlur(image, (0, 0), 0.9) + rng.normal(0, 6, image.shape)
    image = np.clip(image, 0, 255).astype(np.uint8)
    _, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 60])
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def synthetic_throw(axis, velocity, radius, fps, seconds=2.0, seed=0):
    """
    Args:
        axis: rotation axis.
        velocity, radius: (start, end) in rad/s and pixels.
    Returns:
        tuple: ball images as given to the spin estimation, true rotation vectors.
    """
    rng = np.random.default_rng(seed)
    n = int(fps * seconds)
    axis = np.array(axis, dtype=float) / np.linalg.norm(axis)
    seeds = rng.normal(size=(14, 3))
    seeds /= np.linalg.norm(seeds, axis=1)[:, None]
    colors = rng.uniform(20, 230, (14, 3))
    rotations = axis * np.linspace(*velocity, n)[:, None] / fps

    discs, orientation = [], Rotation.identity()
    for rotation, r in zip(rotations, np.linspace(*radius, n)):
        center = int(1.5 * r) + 10 + rng.uniform(-0.5, 0.5, 2)
        image = render(center, r, orientation, rotation, seeds, colors, rng)
        error = rng.normal(0, 0.02 * r, 2)  # the detected circle is not perfect
        discs.append(extract_disc(image, *(center + error), r))
        orientation = Rotation.from_rotvec(rotation) * orientation
    return np.array(discs), rotations[:-1]
