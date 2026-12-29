"""
Texture of the ball: what remains of its images without shading and reflections, which stay
still while the surface turns.
"""

import cv2
import numpy as np
from scipy.ndimage import uniform_filter1d

# ==============================================================================
#                            CONFIGURATION PARAMETERS
# ==============================================================================

TEXTURE_SIZE = 21  # pixels, side of the texture images
SURFACE_RADIUS = 0.86  # ball radii, part of the disc used: further out there is background
LIGHTING_WINDOW = 0.2  # seconds, moving average that contains what does not turn
LIGHTNESS_WEIGHT = 0.3  # of the L channel: reflections change it more than the colours
BLUR = 1.2  # pixels of the ball image, applied before it is reduced
NOISE = 2.5  # Lab units, variations below this level are not texture
EDGE_NOISE = 0.04  # ball radii, error of the circle: noise where reflections have sharp edges
MAX_CONTRAST = 2.5  # limit of the normalised texture, so that no single spot dominates
FIT_RADIUS = 0.93  # ball radii, part of the disc used to correct the errors of the circle
FIT_ROUNDS = 3  # of the robust regression


def moving_average(values: np.ndarray, usable: np.ndarray, window: int) -> np.ndarray:
    """Average along time of the usable images only."""
    weight = usable.astype(np.float32).reshape(-1, *[1] * (values.ndim - 1))
    total = uniform_filter1d(values * weight, window, axis=0, mode="reflect")
    return total / np.maximum(uniform_filter1d(weight, window, axis=0, mode="reflect"), 1e-3)


def remove_circle_errors(texture, static, slope_x, slope_y, x, y) -> np.ndarray:
    """
    Subtract from the texture of an image what comes from a small error in the position or
    size of the circle, or from a change of exposure: to first order they add a combination
    of the slopes and of the lightness of the static layer. The regression is robust (L1),
    because the real texture must not be explained by them.
    """
    lightness = np.array([1, 0, 0], np.float32)
    effects = np.stack(
        [
            slope_x,
            slope_y,
            slope_x * x[..., None] + slope_y * y[..., None],
            static * lightness,
            np.broadcast_to(lightness, texture.shape),
        ],
        axis=-1,
    )
    inside = np.hypot(x, y) < FIT_RADIUS
    known, target = effects[inside].reshape(-1, 5), texture[inside].reshape(-1)
    weight = np.ones(len(target), np.float32)
    for _ in range(FIT_ROUNDS):
        weighted = (known * weight[:, None]).T
        amounts = np.linalg.solve(weighted @ known + 1e-2 * np.eye(5), weighted @ target)
        error = np.abs(target - known @ amounts)
        weight = 1 / np.maximum(error, 1.5 * np.median(error) + 1e-3)
    return texture - effects @ amounts.astype(np.float32)


def extract_textures(discs: np.ndarray, usable: np.ndarray, rate: float) -> np.ndarray:
    """
    Args:
        discs: images of the ball in Lab colours, equally spaced in time.
        usable: which images show the ball; the others get a null texture.
        rate: images per second.
    Returns:
        np.ndarray: textures (n, TEXTURE_SIZE, TEXTURE_SIZE, 3), divided by the local contrast
            plus the noise, so that every part of the ball has a similar weight.
    """
    weights = np.array([LIGHTNESS_WEIGHT, 1, 1], np.float32)
    size = (TEXTURE_SIZE, TEXTURE_SIZE)
    blurred = [cv2.GaussianBlur(disc * weights, (0, 0), BLUR) for disc in discs]
    colours = np.array([cv2.resize(b, size, interpolation=cv2.INTER_AREA) for b in blurred])
    window = max(round(LIGHTING_WINDOW * rate), 5) | 1
    mask = usable[:, None, None, None]

    static = moving_average(colours, usable, window)
    textures = (colours - static) * mask
    axis = np.linspace(-1, 1, TEXTURE_SIZE, dtype=np.float32)
    x, y = np.meshgrid(axis, axis)
    slope_y, slope_x = np.gradient(static, axis[1] - axis[0], axis=(1, 2))
    for i in np.nonzero(usable)[0]:
        textures[i] = remove_circle_errors(textures[i], static[i], slope_x[i], slope_y[i], x, y)
    textures = (textures - moving_average(textures, usable, window)) * mask

    steepness = (slope_x**2 + slope_y**2).sum(axis=-1) / 2
    energy = moving_average((textures**2).sum(axis=-1), usable, window)
    textures /= np.sqrt(energy + NOISE**2 + EDGE_NOISE**2 * steepness)[..., None]
    contrast = np.sqrt((textures**2).sum(axis=-1, keepdims=True))
    return textures * np.minimum(1, MAX_CONTRAST / np.maximum(contrast, 1e-6))
