from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

from spin.Post_processing import (
    AXES,
    NOTHING,
    SPEED_AND_AXIS,
    measured_state,
    read_rotations,
)

# ==============================================================================
#                                   CONSTANTS
# ==============================================================================

SIZE = 900  # side of the raw video
CENTER = (470, 445)  # centre of the sphere
RADIUS = 167
CROP = (slice(0, 700), slice(80, 820))  # rows and columns kept in the final video

BACKGROUND = (133, 219, 255)  # light brown (BGR)
RED = (0, 0, 255)
ARROW_SCALE = 0.02  # length of the arrow, in radii per rad/s
GREY = (150, 150, 150)  # ball whose rotation cannot be shown

# ==============================================================================
#                                   RENDERING
# ==============================================================================


class SphereRenderer:
    """
    Draws a ball with four black and white wedges, red equator and red poles, seen from
    the camera. Axes: x to the right, y down, z towards the camera.
    """

    def __init__(self, supersampling: int = 2):
        self.scale = supersampling
        n = 2 * (RADIUS + 2) * supersampling
        u = ((np.arange(n) + 0.5) / supersampling - RADIUS - 2) / RADIUS
        x, y = np.meshgrid(u, u)
        self.inside = x**2 + y**2 < 1
        x, y = x[self.inside], y[self.inside]
        z = np.sqrt(1 - x**2 - y**2)
        self.points = np.stack([x, y, z], axis=1).astype(np.float32)
        self.shade = (0.65 + 0.35 * z)[:, None].astype(np.float32)
        self.alpha = cv2.resize(
            self.inside.astype(np.float32), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA
        )[..., None]

    def draw(self, image: np.ndarray, pole: np.ndarray, turned: float):
        """Draw the ball with the given visible pole, after a rotation in radians."""
        # smallest rotation that brings the z axis on the pole
        pole = pole.astype(np.float32)
        px, py, pz = pole
        k = 1 / (1 + pz) if pz > -0.999999 else 0.0
        first = np.array([1 - k * px * px, -k * px * py, -px], np.float32)
        second = np.array([-k * px * py, 1 - k * py * py, -py], np.float32)

        latitude = self.points @ pole
        longitude = np.arctan2(self.points @ second, self.points @ first) + turned
        white = np.floor(longitude / (np.pi / 2)).astype(int) % 2 == 1
        colors = np.repeat(np.float32(255 * white)[:, None], 3, axis=1)
        colors[(np.abs(latitude) < 0.063) | (np.abs(latitude) > 0.998)] = RED

        ball = np.zeros((*self.inside.shape, 3), np.float32)
        ball[self.inside] = colors * self.shade
        ball = cv2.resize(ball, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        x0, y0 = CENTER[0] - RADIUS - 2, CENTER[1] - RADIUS - 2
        area = image[y0 : y0 + ball.shape[0], x0 : x0 + ball.shape[1]]
        area[:] = np.clip(ball + area * (1 - self.alpha), 0, 255)


def draw_text(image: np.ndarray, text: str, bottom: int, scale: float, thickness: int):
    """Horizontally centred text. Returns its box (left, top, right, bottom)."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), _ = cv2.getTextSize(text, font, scale, thickness)
    x = CENTER[0] - w // 2
    cv2.putText(image, text, (x, bottom), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)
    return x, bottom - h, x + w, bottom


def draw_label(image: np.ndarray, text: str):
    """Angular velocity, in a box above the ball."""
    left, top, right, bottom = draw_text(image, text, 128, 2.0, 4)
    cv2.rectangle(image, (left - 22, top - 22), (right + 22, bottom + 26), (0, 0, 0), 4)


def draw_unknown_ball(image: np.ndarray, note: str):
    """Still ball without pattern and arrow: nothing in it can be read as a rotation axis."""
    cv2.circle(image, CENTER, RADIUS, GREY, -1, cv2.LINE_AA)
    cv2.circle(image, CENTER, RADIUS, (0, 0, 0), 3, cv2.LINE_AA)
    draw_text(image, "?", CENTER[1] + 66, 6.0, 14)
    draw_text(image, note, CENTER[1] + RADIUS + 62, 1.7, 4)


def draw_arrow(image: np.ndarray, pole: np.ndarray, angular_velocity: float):
    """Segment that leaves the pole, as long as the angular velocity."""
    start = np.array(CENTER) + 1.07 * RADIUS * pole[:2]
    end = start + ARROW_SCALE * angular_velocity * RADIUS * pole[:2]
    start, end = (tuple(int(v) for v in np.round(p)) for p in (start, end))
    cv2.line(image, start, end, RED, 9, cv2.LINE_AA)
    cv2.circle(image, end, 9, RED, -1, cv2.LINE_AA)


def sphere_frames(df: pd.DataFrame, fps: float):
    """
    Yield an image for each row, that shows only what was measured: the rotating ball with its
    axis, the speed alone, or nothing.
    """
    background = np.full((SIZE, SIZE, 3), BACKGROUND, np.uint8)
    state = measured_state(df)
    axes, angles = df[AXES].to_numpy(float), df["angle"].to_numpy(float)
    turned = np.cumsum(np.where(state == SPEED_AND_AXIS, angles, 0.0))
    renderer = SphereRenderer()

    def render(i):
        image = background.copy()
        if state[i] == NOTHING:
            draw_unknown_ball(image, "spin not measured")
            draw_label(image, "N/D rad/s")
            return image
        velocity = angles[i] * fps
        if state[i] == SPEED_AND_AXIS:
            # the ball turns around the axis, whose opposite end is the one usually visible
            pole = -axes[i] / max(np.linalg.norm(axes[i]), 1e-9)
            if pole[2] < 0:  # the pole is behind the ball
                draw_arrow(image, pole, velocity)
            renderer.draw(image, pole, turned[i])
            if pole[2] >= 0:
                draw_arrow(image, pole, velocity)
        else:
            draw_unknown_ball(image, "axis not measured")
        draw_label(image, f"{velocity:.1f} rad/s")
        return image

    batch = 32  # images kept in memory
    with ThreadPoolExecutor() as pool:
        for start in range(0, len(df), batch):
            yield from pool.map(render, range(start, min(start + batch, len(df))))


# ==============================================================================
#                              OVERVIEW FUNCTION
# ==============================================================================


def spin_video_creation(video_path, sphere_path, output_path, input_data_path):
    """Create the video of the rotating sphere, full size and cropped."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    df = read_rotations(input_data_path)
    rows, columns = CROP
    cropped_size = (columns.stop - columns.start, rows.stop - rows.start)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    raw = cv2.VideoWriter(sphere_path, fourcc, fps, (SIZE, SIZE))
    cropped = cv2.VideoWriter(output_path, fourcc, fps, cropped_size)
    for image in sphere_frames(df, fps):
        raw.write(image)
        cropped.write(image[CROP])
    raw.release()
    cropped.release()
    print(f"Video saved to {output_path}")
