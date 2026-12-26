from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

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
AXES = ["x_axis", "y_axis", "z_axis"]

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


def draw_label(image: np.ndarray, text: str):
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 2.0, 4
    (w, h), _ = cv2.getTextSize(text, font, scale, thickness)
    x, y = CENTER[0] - w // 2, 128
    cv2.putText(image, text, (x, y), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)
    cv2.rectangle(image, (x - 22, y - h - 22), (x + w + 22, y + 26), (0, 0, 0), 4)


def draw_arrow(image: np.ndarray, pole: np.ndarray, angular_velocity: float):
    """Segment that leaves the pole, as long as the angular velocity."""
    start = np.array(CENTER) + 1.07 * RADIUS * pole[:2]
    end = start + ARROW_SCALE * angular_velocity * RADIUS * pole[:2]
    start, end = (tuple(int(v) for v in np.round(p)) for p in (start, end))
    cv2.line(image, start, end, RED, 9, cv2.LINE_AA)
    cv2.circle(image, end, 9, RED, -1, cv2.LINE_AA)


def sphere_frames(df: pd.DataFrame, fps: float):
    """
    Yield an image for each row. Where the spin is unknown the ball is still, with the
    axis of the closest known row.
    """
    background = np.full((SIZE, SIZE, 3), BACKGROUND, np.uint8)
    known = df["angle"].notna() & df[AXES].notna().all(axis=1)
    if not known.any():
        draw_label(background, "N/D rad/s")
        for _ in range(len(df)):
            yield background
        return

    renderer = SphereRenderer()
    filled = df[[*AXES, "angle"]].ffill().bfill().to_numpy(float)
    turned = np.cumsum(np.where(known, filled[:, 3], 0.0))

    def render(i):
        *axis, angle = filled[i]
        # the ball turns around the axis, whose opposite end is the one usually visible
        pole = -np.array(axis) / max(np.linalg.norm(axis), 1e-9)
        image = background.copy()
        if pole[2] < 0:  # the pole is behind the ball
            draw_arrow(image, pole, angle * fps)
        renderer.draw(image, pole, turned[i])
        if pole[2] >= 0:
            draw_arrow(image, pole, angle * fps)
        draw_label(image, f"{angle * fps:.1f} rad/s" if known.iloc[i] else "N/D rad/s")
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

    df = pd.read_csv(input_data_path)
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
