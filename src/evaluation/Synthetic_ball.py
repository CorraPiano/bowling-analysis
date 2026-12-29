"""
Synthetic throws whose rotation is known exactly, written on disk like the real ones: a
compressed video and the circles of the ball stage.

They contain what makes real videos difficult. The ceiling lights are reflected by the ball
and, since the ball travels under them, the highlights move on it without following its
rotation; the picture is blurred by the motion and by the lens, noisy and compressed; the
circles are not perfect; the video may repeat pictures and the bowler may hide the ball.
Not modelled: exposure changes, rolling shutter, moving camera, balls out of balance.

Axes, as in the rest of the project: x to the right, y down, z towards the camera.
"""

from dataclasses import dataclass
from pathlib import Path
import subprocess

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

BALL_RADIUS = 0.108  # m
FOCAL = 1500.0  # pixels
PITCH = 8.0  # degrees, the camera looks down on the ball
START_DISTANCE = 4.0  # m, between the first position and the origin of the ceiling lights
CEILING = 2.6  # m above the ball
SUN = np.array([0.15, -0.9, 0.4]) / np.linalg.norm([0.15, -0.9, 0.4])  # diffuse light
BOWLER_SPEED = 300.0  # pixels per second
LANE_COLOR = np.array([150.0, 185.0, 215.0])

SUPERSAMPLING = 2
SUBSTEPS = 96  # orientations computed for each frame
VOXELS = 128  # side of the table that holds the texture
CIRCLE_JITTER, CIRCLE_BIAS = 0.02, 0.02  # error of the detected circles, in radii


@dataclass(frozen=True)
class Scene:
    """Look of a throw. Colours are BGR."""

    texture: str = "patches"  # patches, clouds, logo or uniform
    contrast: float = 130  # colour range of the texture
    color: tuple = (60, 60, 100)
    radius: tuple = (60, 18)  # pixels, at the start and at the end
    fps: int = 30
    crf: int = 28  # H.264 compression: 23 is good, 28-33 is common on the web
    lights: str = "bars"  # bars or spots on the ceiling
    gloss: float = 0.7  # strength of the reflections
    shutter: float = 0.35  # part of the frame time in which the shutter is open
    blur: float = 0.9  # pixels
    noise: float = 2.5
    speed: float = 7.0  # m/s
    seconds: float = 2.0
    repeat: int = 0  # every n-th frame is a copy of the previous one
    hidden: tuple = (0.0, 0.0)  # part of the throw in which something covers the ball


# ==============================================================================
#                                    BALL
# ==============================================================================


def unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def texture_colors(points: np.ndarray, scene: Scene, rng) -> np.ndarray:
    """Colour of the given points of the unit sphere."""
    base = np.array(scene.color, float)
    if scene.texture == "uniform":
        return np.tile(base, (len(points), 1))
    if scene.texture == "patches":  # few large areas with curved borders
        waves = np.sin(points @ rng.normal(0, 3, (3, 4)) + rng.uniform(0, 6, 4))
        warped = points + waves @ rng.normal(0, 0.12, (4, 3))
        colors = base + rng.uniform(-0.5, 0.5, (9, 3)) * scene.contrast
        closest = (warped @ unit(rng.normal(size=(9, 3))).T).argmax(axis=1)
        return np.clip(colors, 0, 255)[closest]
    if scene.texture == "clouds":  # smooth pearl effect
        waves = np.sin(points @ rng.normal(0, 2.6, (3, 14)) + rng.uniform(0, 6.3, 14))
        mix = rng.normal(size=(14, 3))
        mix /= np.linalg.norm(mix, axis=0)
        return np.clip(base + 0.5 * scene.contrast * waves @ mix, 0, 255)
    if scene.texture == "logo":  # uniform ball with a bright stripe and three holes
        grip, side, up = Rotation.random(random_state=rng.integers(1 << 30)).as_matrix()
        holes = unit(np.array([grip, grip + 0.28 * side, grip + 0.28 * side + 0.16 * up]))
        logo = unit(1.2 * up - grip)
        across = unit(np.cross(logo, side))
        colors = np.tile(base, (len(points), 1))
        stripe = (points @ logo > 0.85) & (np.abs(points @ across) < 0.09)
        colors[stripe] = np.clip(base + scene.contrast, 0, 255)
        colors[(points @ holes.T).max(axis=1) > np.cos(0.11)] = base * 0.25
        return colors
    raise ValueError(f"Unknown texture: {scene.texture}")


def tabulate_texture(scene: Scene, rng):
    """Function that gives the colour of points of the sphere, read from a table."""
    side = 2.04  # a little more than the diameter
    axis = (np.arange(VOXELS) + 0.5) / VOXELS * side - side / 2
    points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    norms = np.linalg.norm(points, axis=1)
    shell = np.abs(norms - 1) < 0.04
    table = np.zeros((VOXELS**3, 3), np.float32)
    table[shell] = texture_colors(points[shell] / norms[shell, None], scene, rng)

    def look_up(points):
        i, j, k = ((points + side / 2) * (VOXELS / side)).astype(np.int32).T
        return table[(i * VOXELS + j) * VOXELS + k]

    return look_up


def reflected_light(directions: np.ndarray, depth: float, lights: str) -> np.ndarray:
    """
    Light that arrives from the given directions on a ball at the given depth: lamps on the
    ceiling, bright pins in front of the ball, lane under it.
    """
    up = directions[:, 1] < -0.05
    reach = CEILING / np.maximum(-directions[:, 1], 0.05)
    x, z = directions[:, 0] * reach, depth - directions[:, 2] * reach
    if lights == "bars":
        lamps = (np.abs(x - 0.3) < 2.2) & (np.abs(z % 3.0 - 1.5) < 0.13)
    else:
        lamps = (np.abs(x % 1.6 - 0.8) < 0.11) & (np.abs(z % 2.4 - 1.2) < 0.13)
    light = 230.0 * (up & lamps)
    light += 18.0 * ((np.abs(directions[:, 1]) < 0.12) & (directions[:, 2] < 0))
    light += 28.0 * (directions[:, 1] > 0.1)
    return light


def draw_ball(image, circle, orientations, texture, depth, camera, scene):
    """Draw the ball on the image, with the texture averaged over the given orientations."""
    cx, cy, r = circle
    half = int(np.ceil(r + 5))
    x0, y0, side = int(cx) - half, int(cy) - half, 2 * half + 1
    grid = (np.arange(side * SUPERSAMPLING) + 0.5) / SUPERSAMPLING - 0.5
    x, y = np.meshgrid((grid + x0 - cx) / r, (grid + y0 - cy) / r)
    inside = x**2 + y**2 < 1

    # visible points of the sphere (perspective camera), in units of the ball radius
    distance = FOCAL / r
    slope = 1 / np.sqrt(distance**2 - 1)
    rays = np.stack([x[inside] * slope, y[inside] * slope, -np.ones(inside.sum())], axis=1)
    a = (rays**2).sum(axis=1)
    root = np.sqrt(np.maximum(distance**2 - a * (distance**2 - 1), 0))
    points = rays * ((distance - root) / a)[:, None] + (0, 0, distance)

    colors = np.mean([texture(points @ (camera * o).as_matrix()) for o in orientations], axis=0)
    normals = camera.inv().apply(points)  # in the axes of the lane
    towards_camera = camera.inv().apply(-unit(rays))
    facing = np.clip((normals * towards_camera).sum(axis=1), 0, 1)
    colors *= (
        0.40 + 0.60 * np.clip(normals @ SUN, 0, 1) + 0.12 * np.clip(normals[:, 1], 0, 1)
    )[:, None]

    # mirror reflection, blurred by the movement of the ball while the shutter is open
    mirrored = 2 * facing[:, None] * normals - towards_camera
    travel = scene.speed / scene.fps * scene.shutter * np.array([-0.5, -0.17, 0.17, 0.5])
    light = np.mean([reflected_light(mirrored, depth + t, scene.lights) for t in travel], axis=0)
    fresnel = 0.06 + 0.94 * (1 - facing) ** 5
    colors += scene.gloss * (light * (0.30 + 3 * fresnel))[:, None]

    def shrink(values):
        full = np.zeros((*inside.shape, values.shape[1]))
        full[inside] = values
        blocks = full.reshape(side, SUPERSAMPLING, side, SUPERSAMPLING, -1)
        return blocks.mean(axis=(1, 3))

    area = image[y0 : y0 + side, x0 : x0 + side]
    area[:] = area * (1 - shrink(np.ones((len(colors), 1)))) + shrink(colors)


# ==============================================================================
#                                    THROW
# ==============================================================================


def orientations_of(omega: np.ndarray, rng) -> Rotation:
    """Orientations of the ball given its angular velocity (radians per step)."""
    result = [Rotation.random(random_state=rng.integers(1 << 30))]
    for step in Rotation.from_rotvec(omega):
        result.append(step * result[-1])
    return Rotation.concatenate(result)


def picture_times(count: int, repeat: int) -> np.ndarray:
    """
    Time (in frames) of the picture shown by each frame. With repeated pictures the source
    had a lower frame rate: its pictures are evenly spaced over the same duration.
    """
    new = np.ones(count, bool)
    if repeat:
        new[repeat - 1 :: repeat] = False
    return (np.cumsum(new) - 1) * count / new.sum()


def draw_background(height: int, width: int, rng) -> np.ndarray:
    """Boards of the lane."""
    y, x = np.mgrid[0:height, 0:width]
    boards = 1 + 0.06 * np.sign(np.sin((x - width / 2) / (4 + 0.05 * y)))
    grain = cv2.GaussianBlur(rng.normal(0, 60, (height, width)), (0, 0), 3)
    return LANE_COLOR * boards[..., None] + grain[..., None]


def draw_shadow(image: np.ndarray, circle):
    cx, cy, r = circle
    y, x = np.mgrid[0 : image.shape[0], 0 : image.shape[1]]
    distance = ((x - cx) / (0.8 * r)) ** 2 + ((y - cy - 0.95 * r) / (0.2 * r)) ** 2
    image *= (1 - 0.7 * np.exp(-distance))[..., None]


def draw_bowler(image: np.ndarray, clothes: np.ndarray, time: float):
    """
    Something that always moves at the side of the lane, as the bowler does in real videos:
    without it a far ball would change so little of the picture that it looks repeated.
    """
    shift = int(BOWLER_SPEED * time)
    image[:, : clothes.shape[1]] = np.roll(clothes, shift, axis=0)[: len(image), :, None]


def detected_circles(truth: np.ndarray, rng) -> np.ndarray:
    """The circles as a detector gives them: small random errors plus a slow drift."""
    count = len(truth)
    knots = np.linspace(0, count - 1, 6)
    drift = [np.interp(np.arange(count), knots, rng.normal(0, CIRCLE_BIAS, 6)) for _ in "xyr"]
    jitter = rng.normal(0, CIRCLE_JITTER, (count, 3)) * (1, 1, 0.6)
    return truth + truth[:, 2:] * (np.transpose(drift) + jitter)


def render_throw(scene: Scene, start, end, seed: int):
    """
    Args:
        start, end: angular velocity (rad/s) at the start and at the end, in the axes of the
            lane. A ball that rolls without skidding has (speed / BALL_RADIUS, 0, 0).
    Returns:
        tuple: images, detected circles, frames in which the ball is hidden and true angular
            velocity (rad/s) of each frame in the axes of the camera.
    """
    rng = np.random.default_rng(seed)
    count = round(scene.fps * scene.seconds)
    times = picture_times(count, scene.repeat)
    camera = Rotation.from_euler("x", PITCH, degrees=True)

    steps = np.linspace(0, 1, count * SUBSTEPS)[:, None]
    omega = np.array(start) * (1 - steps) + np.array(end) * steps
    orientations = orientations_of(omega / (scene.fps * SUBSTEPS), rng)
    truth = camera.apply(omega[np.arange(count) * SUBSTEPS])
    texture = tabulate_texture(scene, rng)

    # position in the image: constant speed, seen in perspective
    big, small = scene.radius
    progress = times / times[-1]
    r = 1 / (1 / big + (1 / small - 1 / big) * progress)
    width, height = int(4.4 * big) // 16 * 16 + 16, int(6 * big) // 16 * 16 + 16
    x = width / 2 + 0.5 * big * np.sin(2.2 * progress) + rng.uniform(-0.5, 0.5)
    y = height - 1.6 * big - (height - 3.4 * big) * (1 - r / big) / (1 - small / big)
    circles = np.stack([x, y, r], axis=1)
    position = np.arange(count) / count
    hidden = (position >= scene.hidden[0]) & (position < scene.hidden[1])

    clothes = cv2.GaussianBlur(rng.normal(0, 1, (2 * height, int(0.8 * big))), (0, 0), 5)
    clothes = 110 + 45 * clothes / clothes.std()
    background, images = draw_background(height, width, rng), []
    for i in range(count):
        if i and times[i] == times[i - 1]:
            images.append(images[-1])
            hidden[i] = hidden[i - 1]
            continue
        # enough moments of the exposure to have a continuous blur
        swept = np.linalg.norm(truth[i]) / scene.fps * scene.shutter * r[i]
        samples = int(np.clip(swept / 1.5, 1, 9)) | 1
        moments = (np.arange(samples) - samples // 2) / samples * scene.shutter
        indices = np.round((times[i] + moments) * SUBSTEPS).astype(int)
        blurred = orientations[np.clip(indices, 0, count * SUBSTEPS)]

        image = background.copy()
        draw_shadow(image, circles[i])
        draw_bowler(image, clothes, times[i] / scene.fps)
        depth = START_DISTANCE + (FOCAL / r[i] - FOCAL / big) * BALL_RADIUS
        draw_ball(image, circles[i], blurred, texture, depth, camera, scene)
        if hidden[i]:  # a leg of the bowler
            left, right = (int(x[i] + side * 1.4 * r[i]) for side in (-1, 1))
            image[:, max(left, 0) : right] = (35, 28, 30)
        image = cv2.GaussianBlur(image, (0, 0), scene.blur)
        image += rng.normal(0, scene.noise, image.shape)
        images.append(np.clip(image, 0, 255).astype(np.uint8))
    return images, detected_circles(circles, rng), hidden, truth


def write_video(path: Path, images: list, fps: float, crf: int):
    height, width = images[0].shape[:2]
    command = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24"]
    command += ["-s", f"{width}x{height}", "-r", str(fps), "-i", "-"]
    command += ["-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(command, input=b"".join(i.tobytes() for i in images), check=True)


def write_throw(folder: Path, scene: Scene, start, end, seed: int) -> np.ndarray:
    """
    Write video.mp4, ball.csv (a circle for every frame) and ball_raw.csv (empty where the
    ball is hidden or not searched), the inputs of the spin stage.
    Returns:
        np.ndarray: true angular velocity (rad/s) of each frame, see render_throw.
    """
    images, circles, hidden, truth = render_throw(scene, start, end, seed)
    write_video(folder / "video.mp4", images, scene.fps, scene.crf)
    ball = pd.DataFrame(circles, columns=["x", "y", "radius"])
    ball.insert(0, "frame", range(len(ball)))
    ball.to_csv(folder / "ball.csv", index=False)
    # the ball stage searches about 30 frames per second
    searched = np.arange(len(ball)) % max(1, round(scene.fps / 30)) == 0
    ball.loc[hidden | ~searched, ["x", "y", "radius"]] = np.nan
    ball.to_csv(folder / "ball_raw.csv", index=False)
    return truth
