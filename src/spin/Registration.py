"""
Spin estimation by registration of the whole ball texture.

Between two frames a ball that rolls at 8 m/s can turn by more than 60 degrees: far too
much for local optical flow, whose windows cannot follow such displacements and end up
locking onto reflections that do not move with the surface. Here the visible hemisphere
is mapped to a sphere and the rotation is the one that best overlaps the *entire*
texture of consecutive frames. Ambiguities of a single pair are solved over the whole
throw with dynamic programming, since the angular velocity can only change gradually.

Axes, as in the rest of the project: x to the right, y down, z towards the camera.
"""

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

# ==============================================================================
#                            CONFIGURATION PARAMETERS
# ==============================================================================

DISC_SIZE = 41  # side in pixels of the normalised ball image
GRID_SPACING = 0.2  # distance in radians between tested rotations
MAX_ANGULAR_VELOCITY = 100.0  # rad/s, above any real throw (pure rolling at 10.8 m/s)
MAX_ANGLE = 2.8  # radians, hemispheres do not overlap beyond pi
MIN_DEPTH = 0.4  # texture closer than this to the silhouette is too foreshortened
MAX_RADIUS = 0.88  # outer ring that may contain background
LIGHTING_WINDOW = 0.35  # seconds used to estimate what does not rotate
NOISE = 3.0  # Lab units, colour variations below this level are not texture
CHANGE_PENALTY = 1.0  # score lost when the rotation changes by one grid step per frame

# ==============================================================================
#                              AUXILIARY FUNCTIONS
# ==============================================================================


def extract_disc(image: np.ndarray, x: float, y: float, r: float) -> np.ndarray:
    """Ball image (Lab) resampled to a fixed size, whatever its distance."""
    half = int(1.3 * r) + 8
    x0, y0 = max(int(x) - half, 0), max(int(y) - half, 0)
    patch = image[y0 : int(y) + half, x0 : int(x) + half].astype(np.float32) / 255
    if patch.size == 0:
        return np.zeros((DISC_SIZE, DISC_SIZE, 3), np.float32)
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2Lab)
    lab = cv2.GaussianBlur(lab, (0, 0), max(0.5, r / DISC_SIZE))
    u = np.linspace(-1, 1, DISC_SIZE, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(u, u)
    return cv2.remap(
        lab,
        np.float32(x - x0 + r * grid_x),
        np.float32(y - y0 + r * grid_y),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def remove_lighting(discs: np.ndarray, fps: float) -> np.ndarray:
    """
    Subtract from each pixel its temporal mean. Shading and reflections stay still while
    the ball turns, so only the texture survives.
    """
    window = max(int(round(LIGHTING_WINDOW * fps)), 5) | 1
    flat = discs.reshape(len(discs), -1)
    # box filter along time; one row per frame
    mean = cv2.blur(flat, (1, window), borderType=cv2.BORDER_REFLECT)
    return (flat - mean).reshape(discs.shape)


def rotation_grid(max_angle: float) -> np.ndarray:
    """Rotation vectors on a regular grid inside a sphere of radius max_angle."""
    steps = np.arange(0, max_angle + GRID_SPACING, GRID_SPACING)
    axis = np.concatenate([-steps[:0:-1], steps])
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    return grid[np.linalg.norm(grid, axis=1) <= max_angle]


class TextureMatcher:
    """Normalised correlation between ball textures under a hypothesised rotation."""

    def __init__(self, textures: np.ndarray, stride: int = 1):
        self.textures = textures
        u = np.linspace(-1, 1, DISC_SIZE)
        x, y = np.meshgrid(u, u)
        inside = np.hypot(x, y) < MAX_RADIUS
        depth = np.sqrt(np.clip(1 - x**2 - y**2, 0, None))
        inside &= depth > MIN_DEPTH
        keep = np.zeros_like(inside)
        keep[::stride, ::stride] = True
        self.rows, self.cols = np.nonzero(inside & keep)
        selected = (self.rows, self.cols)
        self.points = np.stack([x[selected], y[selected], depth[selected]], axis=1)

    def project(self, rotations: np.ndarray):
        """Where every texture point goes (pixels), and whether it is still visible."""
        matrices = Rotation.from_rotvec(rotations).as_matrix()
        moved = self.points @ matrices.transpose(0, 2, 1)
        pixels = ((moved[..., :2] + 1) * (DISC_SIZE - 1) / 2).astype(np.float32)
        return pixels, (moved[..., 2] > MIN_DEPTH).astype(np.float32)

    def score(self, first, second, pixels, visible, overlap_weight=True) -> np.ndarray:
        """
        Correlation for each rotation. With overlap_weight it is reduced when the overlap
        between the two visible surfaces is small, as a few points can match by chance;
        this favours small rotations, so it must not be used for the final measurement.
        """
        a = self.textures[first][self.rows, self.cols]
        b = cv2.remap(
            self.textures[second], pixels[..., 0], pixels[..., 1], cv2.INTER_LINEAR
        )
        # means are removed on the visible part: a uniform change of colour says nothing
        # about the rotation, although it would correlate perfectly
        count = visible.sum(axis=1) + 1e-6
        mean_a = (visible @ a) / count[:, None]
        mean_b = np.einsum("kpc,kp->kc", b, visible) / count[:, None]
        cross = np.einsum("kpc,pc,kp->k", b, a, visible, optimize=True) / count
        energy_a = (visible @ (a**2).sum(axis=1)) / count
        energy_b = ((b**2).sum(axis=2) * visible).sum(axis=1) / count
        cross -= (mean_a * mean_b).sum(axis=1)
        energy_a -= (mean_a**2).sum(axis=1)
        energy_b -= (mean_b**2).sum(axis=1)
        correlation = cross / (np.sqrt(np.maximum(energy_a * energy_b, 0)) + NOISE**2)
        if overlap_weight:
            correlation = correlation * np.sqrt(visible.mean(axis=1))
        return correlation


# ==============================================================================
#                                 ESTIMATION
# ==============================================================================


def best_sequence(scores: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """
    Viterbi: sequence of rotations with the highest total score, where changing rotation
    between frames has a cost that grows quadratically up to a constant.
    """
    reach = 3 * GRID_SPACING
    distances, neighbours = cKDTree(grid).query(
        grid, k=125, distance_upper_bound=reach + 1e-6
    )
    missing = neighbours == len(grid)
    neighbours[missing] = 0
    cost = CHANGE_PENALTY * (distances / GRID_SPACING) ** 2
    cost[missing] = np.inf
    jump_cost = CHANGE_PENALTY * 9

    total, history = scores[0].copy(), []
    for current in scores[1:]:
        candidates = total[neighbours] - cost
        local = candidates.argmax(axis=1)
        value = np.take_along_axis(candidates, local[:, None], axis=1)[:, 0]
        previous = np.take_along_axis(neighbours, local[:, None], axis=1)[:, 0]
        anywhere = int(total.argmax())
        jump = total[anywhere] - jump_cost > value
        previous[jump] = anywhere
        history.append(previous)
        total = np.maximum(value, total[anywhere] - jump_cost) + current

    path = [int(total.argmax())]
    for previous in reversed(history):
        path.append(int(previous[path[-1]]))
    return np.array(path[::-1])


def polish(matcher: TextureMatcher, rotations: np.ndarray):
    """Local search around each rotation, from the grid spacing down to ~1 degree."""
    offsets = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3), -1).reshape(-1, 3)
    refined, scores = rotations.copy(), np.zeros(len(rotations))
    for i in range(len(rotations)):
        step = GRID_SPACING / 2
        while step > 0.012:
            candidates = refined[i] + step * offsets
            values = matcher.score(
                i, i + 1, *matcher.project(candidates), overlap_weight=False
            )
            k = int(values.argmax())
            refined[i], scores[i] = candidates[k], values[k]
            step /= 2
    return refined, scores


def estimate_rotations(discs: np.ndarray, fps: float):
    """
    Rotation between each pair of consecutive ball images.
    Returns:
        tuple: rotation vectors (n - 1, 3) and correlation (0-1) reached by each pair.
    """
    textures = remove_lighting(discs, fps)
    grid = rotation_grid(min(MAX_ANGULAR_VELOCITY / fps, MAX_ANGLE))
    coarse = TextureMatcher(textures, stride=2)
    pixels, visible = coarse.project(grid)
    pairs = range(len(discs) - 1)
    scores = np.array([coarse.score(i, i + 1, pixels, visible) for i in pairs])
    path = best_sequence(scores.astype(np.float32), grid.astype(np.float32))
    measured, quality = polish(TextureMatcher(textures), grid[path])
    return measured, quality
