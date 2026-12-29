"""
Quality of the results, to compare versions of the algorithm. From the project root:

    python src/evaluation/Evaluate.py

- recordings: distance between the detected circles and the manual annotations, and what the
  spin stage says it measured. There is no reference for the spin of these videos, so this
  part does not tell whether the spin is right;
- synthetic throws: error of the spin on rendered videos with known rotation. What matters
  most is that a value declared reliable is right, and that nothing is declared reliable
  when there is nothing to measure. It takes a few minutes and needs only FFmpeg.
"""

import contextlib
import io
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.Synthetic_ball import BALL_RADIUS, Scene, write_throw  # noqa: E402
from spin.Detection import process_spin  # noqa: E402
from spin.Post_processing import (  # noqa: E402
    AXES,
    NOTHING,
    SPEED_AND_AXIS,
    describe_spin,
    measured_state,
    read_rotations,
)

ROOT = Path(__file__).resolve().parents[2]
MAX_SPEED_ERROR = 10  # percent, above it a speed declared reliable is wrong
MAX_AXIS_ERROR = 20  # degrees, above it an axis declared reliable is wrong
THROWS = 2  # random rotations tried for each kind of ball

MEASURABLE = {
    "clear, 60 fps": Scene(color=(60, 60, 110), radius=(70, 30), fps=60, crf=24, lights="spots"),
    "clear, 30 fps": Scene(shutter=0.5),
    "25 fps": Scene(fps=25),
    "strong reflections": Scene(contrast=80, color=(80, 40, 40), gloss=1.5),
    "small in the image": Scene(color=(130, 80, 90), radius=(34, 11), crf=33, blur=1.2),
    "dark": Scene(contrast=45, color=(35, 22, 30), radius=(53, 20), fps=60, crf=26),
    "logo and holes only": Scene(
        texture="logo", contrast=90, color=(120, 30, 55), radius=(47, 14), lights="spots"
    ),
    "faint pattern": Scene(
        texture="clouds", contrast=20, color=(50, 25, 30), radius=(42, 13), crf=31, blur=1.2
    ),
    "24 fps saved at 30": Scene(color=(60, 25, 90), contrast=90, repeat=5),
    "30 fps saved at 60": Scene(fps=60, crf=25, repeat=2),
    "hidden for a while": Scene(hidden=(0.1, 0.35)),
}
UNIFORM = {
    "uniform, dark": Scene(texture="uniform", color=(45, 22, 28), radius=(40, 13), crf=30),
    "uniform, glossy": Scene(texture="uniform", color=(40, 30, 90), gloss=1.5),
    "uniform, 60 fps": Scene(
        texture="uniform", color=(150, 90, 60), fps=60, crf=24, lights="spots", gloss=1.2
    ),
}


# ==============================================================================
#                                  RECORDINGS
# ==============================================================================


def ball_error(positions: pd.DataFrame, annotations: pd.DataFrame) -> pd.Series:
    joined = annotations.set_index("frame").join(
        positions.set_index("frame"), rsuffix="_found"
    )
    return np.hypot(joined.x - joined.x_found, joined.y - joined.y_found)


def evaluate_recordings():
    annotations = pd.read_csv(ROOT / "data" / "ground_truth" / "ball_annotations.csv")
    for number, group in annotations.groupby("recording"):
        folder = ROOT / "output_data" / f"recording_{number}"
        data = folder / "other_data"
        positions = data / f"Adjusted_positions_{number}.csv"
        rotations = data / f"Rotation_data_processed_{number}.csv"
        if not positions.exists() or not rotations.exists():
            print(f"Recording {number} | no results: run main.py on it first")
            continue
        error = ball_error(pd.read_csv(positions), group)
        fps = cv2.VideoCapture(str(folder / f"Recording_{number}.mp4")).get(cv2.CAP_PROP_FPS)
        print(
            f"Recording {number} | ball error: mean {error.mean():.2f} px, "
            f"max {error.max():.2f} px, missing {error.isna().sum()}/{len(error)} | "
            f"{describe_spin(read_rotations(rotations), fps)[1]}"
        )


# ==============================================================================
#                               SYNTHETIC THROWS
# ==============================================================================


def random_rotation(seed: int):
    """Angular velocities at the start and at the end of a hook, that tends to pure rolling."""
    rng = np.random.default_rng(500 + seed)
    rolling = np.array([rng.uniform(6, 9) / BALL_RADIUS, 0, 0])
    hand = 1 if seed % 2 else -1
    start = np.array([rng.uniform(15, 38), rng.uniform(-3, 12), hand * rng.uniform(5, 40)])
    return start, start + (rolling - start) * rng.uniform(0.3, 0.9)


def measure_throw(scene: Scene, start, end, seed: int):
    """
    Run the spin stage on a synthetic throw.
    Returns:
        tuple: median errors of the speed (percent) and of the axis (degrees) on the frames
            in which they are declared reliable, None if there are none.
    """
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        truth = write_throw(folder, scene, start, end, seed)
        video, ball, raw, output = (
            str(folder / f) for f in ("video.mp4", "ball.csv", "ball_raw.csv", "rotation.csv")
        )
        with contextlib.redirect_stdout(io.StringIO()):
            process_spin(video, ball, output, raw_csv_path=raw)
        found = read_rotations(output)

    state = measured_state(found)
    truth = truth[found["frame"]]
    speed = np.linalg.norm(truth, axis=1)
    speed_error = 100 * np.abs(found["angle"].to_numpy(float) * scene.fps / speed - 1)
    cosine = (found[AXES].to_numpy(float) * truth).sum(axis=1) / speed
    axis_error = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    with_speed, with_axis = state > NOTHING, state == SPEED_AND_AXIS
    return (
        float(np.median(speed_error[with_speed])) if with_speed.any() else None,
        float(np.median(axis_error[with_axis])) if with_axis.any() else None,
    )


def evaluate_group(scenes: dict) -> list:
    """Measure and print the throws of each scene. Returns the errors of all the throws."""
    results = []
    for number, (name, scene) in enumerate(scenes.items()):
        for throw in range(THROWS):
            seed = 10 * number + throw
            speed, axis = measure_throw(scene, *random_rotation(seed), seed)
            results.append((speed, axis))
            speed_text = "not measured" if speed is None else f"error {speed:4.1f} %"
            axis_text = "not measured" if axis is None else f"error {axis:4.1f} deg"
            print(f"{name:20s}| speed: {speed_text:13s}| axis: {axis_text}", flush=True)
    return results


def evaluate_synthetic():
    print("\nSynthetic throws with a pattern on the ball")
    results = evaluate_group(MEASURABLE)
    limits = (("speed", MAX_SPEED_ERROR, "%"), ("axis", MAX_AXIS_ERROR, "deg"))
    totals = []
    for column, (what, limit, unit) in enumerate(limits):
        errors = [r[column] for r in results if r[column] is not None]
        wrong = sum(e > limit for e in errors)
        totals.append(
            f"{what} declared reliable in {len(errors)} throws of {len(results)}, "
            f"wrong (error above {limit} {unit}) in {wrong}"
        )
    print("\nSynthetic uniform balls: there is nothing to measure")
    accepted = [r for r in evaluate_group(UNIFORM) if r != (None, None)]
    print("\nSummary", *totals, sep="\n- ")
    print(f"- uniform balls declared reliable: {len(accepted)} (must be 0)")


if __name__ == "__main__":
    evaluate_recordings()
    evaluate_synthetic()
