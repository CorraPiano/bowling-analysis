"""
Choice of the ball among the candidates of the whole video.

A ball that rolls goes away from the foul line at a speed that hardly changes, whatever the
camera does. Every sequence of candidates is followed by a Kalman filter in lane coordinates
(metres) and the most likely sequence of the whole video wins. There is no first detection
to trust, and a ball that is hidden for a while is simply found again where it should be.
"""

import numpy as np

# speeds of a bowling ball, in m/s
SPEED, SPEED_SPREAD = 7.0, 2.0
SPEED_LIMITS = 2.5, 14.0
SIDE_SPEED_SPREAD = 0.8
SPEED_DRIFT = 1.0  # m/s gained or lost (one sigma) in one second, in both directions

MAX_GAP = 1.5  # s, longest time without seeing the ball
MISS_COST = 1.5  # log-likelihood lost by an examined frame in which the ball is not found...
HIDDEN_COST = 4.0, 3.0  # ...but not more than this (fixed, per second): it can be hidden
START_COST = 3.0
CLUTTER = 0.5  # false candidates for each square metre of lane
HYPOTHESES = 3  # sequences kept for each candidate
PIXEL_ERROR = 1.0, 0.05  # px, error of a circle: fixed part and part relative to the radius
MIN_ERROR = 0.02  # m


def candidate_errors(scene, frame, circles):
    """Error (one sigma, metres) of the lane position of circles, across and along."""
    error = PIXEL_ERROR[0] + PIXEL_ERROR[1] * circles[:, 2]
    x, z = scene.lane_position(frame, circles).T
    shift = np.array([0, 1.0, 0])
    lower, upper = (
        scene.lane_position(frame, circles + shift)[:, 1],
        scene.lane_position(frame, circles - shift)[:, 1],
    )
    across = error * 0.108 / np.maximum(circles[:, 2], 1)
    along = error * np.abs(upper - lower) / 2
    return x, z, np.hypot(across, MIN_ERROR), np.hypot(along, MIN_ERROR)


def _predict(state, cov, dt):
    """Constant speed model of (position, speed): new states, and covariances (a, b, c)."""
    position, speed = state
    a, b, c = cov
    drift = SPEED_DRIFT**2
    return (position + speed * dt, speed), (
        a + 2 * dt * b + dt**2 * c + drift * dt**3 / 3,
        b + dt * c + drift * dt**2 / 2,
        c + drift * dt,
    )


def _update(state, cov, measure, error):
    """Kalman update; returns also the log-likelihood of the measure."""
    a, b, c = cov
    total = a + error**2
    gap = measure - state[0]
    likelihood = -0.5 * (gap**2 / total + np.log(2 * np.pi * total))
    gain, gain_speed = a / total, b / total
    return (
        (state[0] + gain * gap, state[1] + gain_speed * gap),
        (a - gain * a, b - gain * b, c - gain_speed * b),
        likelihood,
    )


def find_path(scene, candidates):
    """
    Args:
        candidates: list of (frame, circles (n, 3), log-odds (n,)), in order of frame.
    Returns:
        tuple: indices (frame, candidate) of the most likely path, and its score.
    """
    fps = scene.fps
    area_term = -np.log(CLUTTER)
    # one row for each kept sequence: score, x state (2) and cov (3), z state (2) and cov (3)
    origin, parents = [], []
    flat = np.zeros((0, 11))
    row_frame = np.zeros(0, dtype=int)
    longest = int(MAX_GAP * fps)

    for frame, circles, scores in candidates:
        new_rows, new_origin, new_parents = [], [], []
        if len(circles):
            xs, zs, ex, ez = candidate_errors(scene, frame, circles)
            usable = np.searchsorted(row_frame, frame - longest)
            past, past_frame = flat[usable:], row_frame[usable:]
            missed = (frame - past_frame) / scene.step - 1
            dt = (frame - past_frame) / fps
            penalty = np.minimum(
                MISS_COST * missed, HIDDEN_COST[0] + HIDDEN_COST[1] * dt
            )
            if len(past):
                px, pcx = _predict(past[:, 1:3].T, past[:, 3:6].T, dt)
                pz, pcz = _predict(past[:, 6:8].T, past[:, 8:11].T, dt)
            for i in range(len(circles)):
                start = scores[i] - START_COST
                if start > -START_COST - 4:
                    new_rows.append(
                        [start, xs[i], 0, ex[i] ** 2, 0, SIDE_SPEED_SPREAD**2]
                        + [zs[i], SPEED, ez[i] ** 2, 0, SPEED_SPREAD**2]
                    )
                    new_origin.append((frame, i)), new_parents.append(-1)
                if not len(past):
                    continue
                sx, cx, lx = _update(px, pcx, xs[i], ex[i])
                sz, cz, lz = _update(pz, pcz, zs[i], ez[i])
                total = past[:, 0] + scores[i] + lx + lz + area_term - penalty
                total[(sz[1] < SPEED_LIMITS[0]) | (sz[1] > SPEED_LIMITS[1])] = -np.inf
                for k in np.argsort(-total)[:HYPOTHESES]:
                    if total[k] <= start:
                        break
                    new_rows.append(
                        [total[k], sx[0][k], sx[1][k], cx[0][k], cx[1][k], cx[2][k]]
                        + [sz[0][k], sz[1][k], cz[0][k], cz[1][k], cz[2][k]]
                    )
                    new_origin.append((frame, i)), new_parents.append(usable + k)
        if new_rows:
            flat = np.vstack([flat, new_rows])
            row_frame = np.r_[row_frame, np.full(len(new_rows), frame)]
            origin += new_origin
            parents += new_parents

    if not len(flat):
        return [], -np.inf
    k = int(flat[:, 0].argmax())
    score, path = float(flat[k, 0]), []
    while k >= 0:
        path.append(origin[k])
        k = parents[k]
    return path[::-1], score
