import subprocess


def get_video_height(video_path):
    # Use ffprobe to get video dimensions
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=height",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        video_path,
    ]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    height = int(result.stdout.decode().strip())
    return height


def create_final_video(
    input_video_path, input_video_lane, input_video_sphere, output_path
):
    """
    Compose the final video in a single encoding:
    recording (left) with the sphere on its top-right corner, lane (right).
    """
    height = get_video_height(input_video_path)
    sphere_width = 300  # Set the desired width for the sphere video
    filters = ";".join(
        [
            # 5-pixel black borders separate the three videos
            f"[1:v]scale=-2:{height},pad=iw+5:ih:5:0:black[lane]",
            f"[2:v]scale={sphere_width}:-2,pad=iw+5:ih+5:5:0:black[sphere]",
            "[0:v][sphere]overlay=W-w:0[left]",
            "[left][lane]hstack=inputs=2,pad=ceil(iw/2)*2:ih,format=yuv420p[out]",
        ]
    )
    command = ["ffmpeg", "-y", "-v", "error"]
    for path in (input_video_path, input_video_lane, input_video_sphere):
        command += ["-i", str(path)]
    command += ["-filter_complex", filters, "-map", "[out]"]
    command += ["-c:v", "libx264", "-preset", "fast", "-crf", "18", str(output_path)]
    subprocess.run(command, check=True)
