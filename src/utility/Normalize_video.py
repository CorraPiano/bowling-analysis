from pathlib import Path
import subprocess

import cv2

REFERENCE_HEIGHT = 1080  # the sizes in pixels used by the pipeline refer to it


def normalize_video(input_path: str, output_path: str) -> str:
    """
    Resize the video to the reference height, so the analysis does not depend on the
    resolution of the camera.
    Returns:
        str: path of the video to analyse, the original one if already at that height.
    """
    cap = cv2.VideoCapture(str(input_path))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if height in (0, REFERENCE_HEIGHT):
        return str(input_path)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    command = ["ffmpeg", "-y", "-v", "error", "-i", str(input_path), "-an"]
    command += ["-vf", f"scale=-2:{REFERENCE_HEIGHT}:flags=bicubic"]
    command += ["-c:v", "libx264", "-preset", "fast", "-crf", "12", str(output_path)]
    subprocess.run(command, check=True)
    return str(output_path)
