"""
Quality of the results, to compare versions of the algorithm. From the project root:

    python src/evaluation/Evaluate.py

- ball: distance between the detected circles and the manual annotations;
- spin: the estimated rotation must predict the texture of the ball 1, 2 and 3 frames
  later (correlation, 1 = perfect). Only pairs at distance 1 are used by the estimation;
- synthetic spin: error on rendered balls with known rotation.
"""

from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.Synthetic_ball import synthetic_throw  # noqa: E402
from spin.Post_processing import AXES, smooth_rotations  # noqa: E402
from spin.Registration import (  # noqa: E402
    TextureMatcher,
    estimate_rotations,
    extract_disc,
    remove_lighting,
)

ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = {
    # axis, rad/s (start, end), radius in pixels (start, end), fps
    "hook, right-handed": ((0.7, 0.1, -0.7), (45, 60), (85, 30), 60),
    "hook, left-handed": ((0.7, -0.1, 0.7), (45, 60), (85, 30), 60),
    "straight ball": ((1, 0, 0), (20, 35), (60, 20), 60),
    "slow ball": ((0.9, 0.1, -0.4), (8, 14), (60, 20), 60),
    "30 fps": ((0.7, 0.1, -0.7), (40, 55), (55, 20), 30),
    "25 fps": ((0.6, 0, -0.8), (40, 50), (55, 20), 25),
    "low resolution": ((0.7, 0.1, -0.7), (45, 60), (30, 10), 60),
}


def ball_error(positions: pd.DataFrame, annotations: pd.DataFrame) -> pd.Series:
    joined = annotations.set_index("frame").join(
        positions.set_index("frame"), rsuffix="_found"
    )
    return np.hypot(joined.x - joined.x_found, joined.y - joined.y_found)


def spin_prediction(video: Path, positions: pd.DataFrame, rotations: pd.DataFrame):
    """Mean correlation between the predicted and the real ball after 1, 2, 3 frames."""
    positions = positions.set_index("frame")
    cap = cv2.VideoCapture(str(video))
    fps, discs, frame = cap.get(cv2.CAP_PROP_FPS), {}, 0
    while cap.grab():
        if frame in positions.index:
            circle = positions.loc[frame, ["x", "y", "radius"]]
            discs[frame] = extract_disc(cap.retrieve()[1], *circle)
        frame += 1
    index = {f: i for i, f in enumerate(discs)}
    matcher = TextureMatcher(remove_lighting(np.array(list(discs.values())), fps))

    rotations = rotations.dropna(subset=[*AXES, "angle"]).set_index("frame")
    vectors = rotations[AXES].mul(rotations["angle"], axis=0)
    result = []
    for distance in (1, 2, 3):
        scores = []
        for f in vectors.index:
            steps = range(f, f + distance)
            if f + distance not in index or not all(s in vectors.index for s in steps):
                continue
            total = Rotation.identity()
            for s in steps:
                total = Rotation.from_rotvec(vectors.loc[s].to_numpy(float)) * total
            projection = matcher.project(total.as_rotvec()[None])
            pair = index[f], index[f + distance]
            scores.append(matcher.score(*pair, *projection, overlap_weight=False)[0])
        result.append(np.mean(scores))
    return result, rotations["angle"].median() * fps


def main():
    annotations = pd.read_csv(ROOT / "data" / "ground_truth" / "ball_annotations.csv")
    for number, group in annotations.groupby("recording"):
        folder = ROOT / "output_data" / f"recording_{number}"
        data = folder / "other_data"
        positions = pd.read_csv(data / f"Adjusted_positions_{number}.csv")
        error = ball_error(positions, group)
        prediction, velocity = spin_prediction(
            folder / f"Recording_{number}.mp4",
            positions,
            pd.read_csv(data / f"Rotation_data_processed_{number}.csv"),
        )
        print(
            f"Recording {number} | ball error: mean {error.mean():.2f} px, "
            f"max {error.max():.2f} px, missing {error.isna().sum()}/{len(error)} | "
            f"spin prediction: {' '.join(f'{p:.2f}' for p in prediction)} | "
            f"median {velocity:.0f} rad/s"
        )

    for name, (axis, velocity, radius, fps) in SCENARIOS.items():
        discs, truth = synthetic_throw(axis, velocity, radius, fps)
        found = smooth_rotations(*estimate_rotations(discs, fps), fps)
        norms = np.linalg.norm(found, axis=1), np.linalg.norm(truth, axis=1)
        cosine = (found * truth).sum(axis=1) / (norms[0] * norms[1])
        print(
            f"Synthetic {name:19s}| velocity error "
            f"{np.abs(norms[0] - norms[1]).mean() * fps:.2f} rad/s | axis error "
            f"{np.degrees(np.arccos(np.clip(cosine, -1, 1))).mean():.1f} deg"
        )


if __name__ == "__main__":
    main()
