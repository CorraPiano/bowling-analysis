# Trajectory and Spin Detection in Bowling Throws

<div align="center">
   <img src="https://img.shields.io/badge/Language-Python-brightgreen" alt="Language" />
   <img src="https://img.shields.io/badge/Platform-VSCode-blue" alt="Platform" />
   <img src="https://img.shields.io/badge/Powered_by-OpenCV-red" alt="By" />
   <img src="https://img.shields.io/badge/License-MIT-yellow" alt="License" />
</div>

## Project Overview

This project focuses on detecting the **trajectory** and **spin** of a bowling ball using computer vision techniques. Leveraging Python, OpenCV, and 3D reconstruction, the system processes video recordings to extract detailed motion information for performance analysis or further research.

## Video results

Example outputs from the analysis pipeline:

https://github.com/user-attachments/assets/90463700-498f-4987-9d5a-1572e3613d1d

https://github.com/user-attachments/assets/69ed840a-b4c7-4e7b-ab15-2530a4a06a34

## Techniques Used

- Lines and ball detection using OpenCV
- Small neural network (MobileNetV3-Small, trained on synthetic lanes, run on CPU through OpenCV) to find the borders of the lane and the foul line
- Frame extraction and video preprocessing
- Lane and background segmentation
- 3D trajectory reconstruction
- Camera motion estimated once for the whole video, so that the lane stays fixed on the scene
- Ball tracking on the whole video: candidates from shape and motion in every frame, then the
  one path that moves like a ball rolling to the pins, measured again along the contour
- Spin estimation from the whole pattern of the ball on a sphere, using many pairs of pictures
  together, with a separate check of the reliability of the speed and of the axis
- Visualization and result compilation

## How the spin is measured

Between two frames the ball can turn by more than 90 degrees, so two consecutive pictures share
only a small part of its surface. A single pair of pictures is not enough to tell the rotation.

1. The ball is cut from every frame and scaled to the same size. Pictures that are repeated in the
   video are found and skipped, and frames in which the ball was not really detected are not used.
2. What does not turn with the ball (light, shadows, reflections) is reduced by removing the mean of
   the nearby frames.
3. The program tries a grid of possible rotations (speed and axis). Each one is compared with all
   the pairs of pictures up to about a quarter of a second apart, and the evidence is added up.
4. The best sequence of rotations that changes smoothly along the throw is chosen and refined.
5. The estimate is repeated on separate parts of the data. If the results do not agree, or if the
   evidence is weak, the value is declared not reliable.

The speed and the axis are judged separately, because the speed can often be measured when the axis
cannot. There are three possible results:

| Result | Video of the ball | `Rotation_data_processed` file |
| --- | --- | --- |
| speed and axis measured | rotating ball with its axis | all the values |
| only the speed measured | speed, grey ball with "axis not measured" | the axis is empty |
| nothing measured | "N/D rad/s", grey ball with "spin not measured" | speed and axis are empty |

The columns `speed_reliable` and `axis_reliable` (1 or 0) say the same thing. The `Rotation_data` file
also keeps the values that are not reliable. They are useful only to study the program: do not use
them as measurements. The axis is given as x to the right, y down, z towards the camera; the angle is
in radians per frame of the video.

## Repository structure

```bash
├── data/                          # Raw and processed data
│   ├── auxiliary_data/            # Shared resources (e.g., circle_positions/)
│   ├── ground_truth/              # Manual annotations of the ball, used for the evaluation
│   ├── recording_1/               # Data for recording 1
│   ├── recording_2/               # Data for recording 2
│   ├── recording_3/               # Data for recording 3
│   └── recording_4/               # Data for recording 4

├── documents/                     # Notes and reference materials
│   ├── papers/                    # Research papers
│   ├── IACV_presentation.pdf      # Ppt Presentation
│   ├── Links.txt                  # Useful links
│   ├── Notes.txt                  # Project notes
│   └── Report_IACV_Bowling.pdf    # Project report

├── notebook/                      # Jupyter notebooks for analysis
│   ├── ball_detection/            # Ball detection notebooks
│   ├── lane_detection/            # Lane detection notebooks
│   ├── reconstruction/            # 3D reconstruction notebooks
│   ├── spin/                      # Spin analysis notebooks
│   ├── trajectory/                # Trajectory analysis notebooks
│   ├── various_tests/             # Miscellaneous tests
│   └── video_creation/            # Video creation notebooks

├── output_data/                   # Output videos and results
│   ├── recording_1/               # Outputs for recording 1
│   ├── recording_2/               # Outputs for recording 2
│   ├── recording_3/               # Outputs for recording 3
│   ├── recording_4/               # Outputs for recording 4
│   └── templates/                 # Output templates

├── src/                           # Source code
│   ├── app.py                     # Web app entry point
│   ├── main.py                    # Main script to run the project
│   ├── ball_detection/            # Ball detection logic
│   ├── evaluation/                # Quality measures, to compare versions of the algorithm
│   ├── lane_detection/            # Lane detection logic
│   ├── reconstruction/            # 3D reconstruction logic
│   ├── spin/                      # Spin analysis logic
│   ├── trajectory/                # Trajectory analysis logic
│   └── utility/                   # Utility functions

├── README.md                      # Project overview and instructions
└── requirements.txt               # Python dependencies
```

## Documentation
- 📘 [Project Report](./documents/Report_IACV.pdf)
- 📊 [Presentation](./documents/Presentation_IACV.pdf)

## Hot to run
1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/bowling-trajectory-spin.git
   cd bowling-trajectory-spin
   ```
   Replace `your-username` with your GitHub username.

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
    ```
    Install FFmpeg from the link https://ffmpeg.org/download.html
3. Navigate to the `src` directory:
   ```bash
   cd src
   ```
4. Run the main script:
   ```bash
   python main.py
   ```
   Alternatively, you can launch the web app (requires [Streamlit](https://streamlit.io/)):
   ```bash
   streamlit run app.py
   ```
   This will open an interactive web interface in your browser, allowing you to execute the full bowling analysis pipeline without using the command line.
5. Follow the prompts to select the recording and adjust parameters as needed.
6. Use Jupyter notebooks in the `notebook/` directory for analysis and visualization.

## Evaluation

After running the pipeline on the four recordings, from the root of the project:

```bash
python src/evaluation/Evaluate.py
```

For the four recordings it prints the distance of the ball from the manual annotations and what the
spin stage says it measured. There is no reference for the spin in these files, so this part does not
prove that the spin is right.

It then creates synthetic throws with known rotation and runs the spin stage on them. They have moving
reflections, motion blur, noise, video compression, repeated pictures, errors in the position of the
ball and, in one case, a ball that is hidden for a while. It prints the error of the speed and of the
axis when they are declared reliable, and how many times a reliable value was wrong. Balls of a single
colour are also tested: there is nothing to measure on them, so they must be rejected. This part needs
only FFmpeg and takes a few minutes. Synthetic throws are simpler than real ones: a good result here is
necessary, but it does not prove the same accuracy on real videos.

Results:

- Synthetic throws: speed declared reliable in 20 of 22, never wrong by more than 10 %; axis
  declared reliable in 17 of 22, wrong by more than 20 degrees in 1 (20.4). None of the 6 uniform
  balls was declared reliable.
- Real throws not used to develop the method (7 throws). The reference spin was obtained by following
  marks on the ball frame by frame, in two separate readings made by AI agents, not by people. Speed
  right in 4 and not measured in 3; axis right in 3 and not measured in 4. No reliable value was
  wrong. In 9 more throws the spin could not be read by eye: the program gave
  a speed in 1 of them and an axis in none.

## Known limits

- The camera must be behind the bowler, with the lane visible from the foul line to the pins.
  Check the lane drawn on the output video before trusting the results.
- If nothing moves on the lane like a ball the program says so and gives no trajectory. When
  the ball is hidden by the bowler up to the pins the trajectory stops where it disappears.
- Near the pins the trajectory can end one or two metres early.
- The spin needs a ball with a visible pattern. With a ball of a single colour, or with a pattern that
  is dark, small or blurred, the program says that the spin was not measured. This is normal.
- Even when it is declared reliable, the axis has a typical error of 10-15 degrees.
- A reliable value can still be wrong. On the throws used to develop the method the axis was off by
  12-18 degrees in 3 of 11, with the right speed; a second reading of the marks agreed with the program
  in the 2 that were read again.
- Only speeds between 12 and 90 rad/s, and balls that roll away from the camera, can be measured.
  Slower balls are normally rejected. Much faster ones (above 95 rad/s, very rare) can be given half
  of their speed.
- The estimate is smooth along the throw: sudden changes of rotation are not visible.

## Contacts

For questions, feedback, or collaboration, feel free to reach out:

- **Davide Corradina**  
  Mail: [davi.corra@libero.it](mailto:davi.corra@libero.it)  
  GitHub: [CorraPiano](https://github.com/CorraPiano)

- **Michele Fassini**  
  Mail: [michele.fassini@icloud.com](mailto:michele.fassini@icloud.com)  
  GitHub: [MicheleFassini](https://github.com/MicheleFassini)

## Mentions

The videos to test the program were taken from YouTube.
