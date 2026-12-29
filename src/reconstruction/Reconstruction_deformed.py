import pandas as pd
import cv2

# ==============================================================================
#                              AUXILIARY FUNCTIONS
# ==============================================================================


def transform_coordinates(
    input_csv: str, output_csv: str, scale_x: float, scale_y: float
):
    """
    Transforms the coordinates from the input CSV file and saves them to the output CSV file.
    """
    df = pd.read_csv(input_csv)
    transformed_points = []

    for _, row in df.iterrows():
        x_old, y_old = row["x"], row["y"]
        x_new = int(round(x_old * scale_x))
        y_new = int(round(y_old * scale_y)) + 65
        transformed_points.append([int(row["frame"]), x_new, y_new])

    transformed_df = pd.DataFrame(transformed_points, columns=["frame", "x", "y"])
    transformed_df.to_csv(output_csv, index=False)

    print(f"Transformed coordinates have been saved to: {output_csv}")


# ==============================================================================
#                           RECONSTRUCTION FUNCTIONS
# ==============================================================================


def process_reconstruction_deformed(
    input_csv: str, output_csv: str, template_path: str
):
    """
    Process the reconstruction by rescaling the (already smooth) coordinates.
    """
    template = cv2.imread(template_path)
    h, w = template.shape[:2]

    old_width, old_height = 106, 1829
    new_width, new_height = w, h - 65

    scale_x = new_width / old_width
    scale_y = new_height / old_height

    transform_coordinates(input_csv, output_csv, scale_x, scale_y)
