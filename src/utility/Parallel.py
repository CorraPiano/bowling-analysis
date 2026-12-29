from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os

import cv2


def map_frames(cap: cv2.VideoCapture, function, max_frames=None) -> list:
    """
    Apply function(frame_index, frame) to the frames of a video, from the first one, and
    return the results in order. Frames are processed by several threads (OpenCV releases
    the GIL) and only a few of them are kept in memory.
    """
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    workers = min(os.cpu_count() or 1, 8)
    results, pending = [], deque()
    with ThreadPoolExecutor(workers) as pool:
        index = 0
        while max_frames is None or index < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            pending.append(pool.submit(function, index, frame))
            index += 1
            if len(pending) >= 2 * workers:
                results.append(pending.popleft().result())
        results.extend(future.result() for future in pending)
    return results
