import cv2
import numpy as np
import os

def filter_axes(image_path, output_path):
    """
    Reads an image, detects the X and Y axes, and removes them.
    Outputs a binary image where the background and axes are black (0),
    and the plotted lines are white (255).
    """
    # Load the image in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Failed to load {image_path}")
        return

    # Threshold the image to isolate the lines
    # THRESH_BINARY_INV makes dark lines and axes white (255) and white background black (0)
    _, binary = cv2.threshold(img, 200, 255, cv2.THRESH_BINARY_INV)

    # Calculate the sum of pixel values along each row and column
    row_sums = np.sum(binary, axis=1)
    col_sums = np.sum(binary, axis=0)

    # The row with the maximum sum of white pixels is highly likely to be the X-axis
    x_axis_row = np.argmax(row_sums)
    
    # The column with the maximum sum of white pixels is highly likely to be the Y-axis
    y_axis_col = np.argmax(col_sums)

    # We use the binary image as our base. The background is already black (0).
    # Both the plotted lines and axes are currently white (255).
    img_filtered = binary.copy()

    # Erase the X and Y axes by setting their pixels to 0 (blackout)
    img_filtered[x_axis_row, :] = 0
    img_filtered[:, y_axis_col] = 0

    # Save the filtered binary image to the output folder
    cv2.imwrite(output_path, img_filtered)
    print(f"Successfully filtered and saved: {os.path.basename(output_path)}")

def process_images(input_folder, output_folder):
    # Create the output folder if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Created output directory: {output_folder}")

    # Supported JPEG extensions
    jpeg_extensions = ('.jpg', '.jpeg')
    processed_count = 0

    # Iterate over all files in the input folder
    for filename in os.listdir(input_folder):
        if filename.lower().endswith(jpeg_extensions):
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, filename)

            try:
                filter_axes(input_path, output_path)
                processed_count += 1
            except Exception as e:
                print(f"Error processing {filename}: {e}")

    if processed_count == 0:
        print(f"\nNo JPEG images found in '{input_folder}'.")
    else:
        print(f"\nProcess completed. Total images processed: {processed_count}")

if __name__ == "__main__":
    INPUT_DIR = "Input Image"
    OUTPUT_DIR = "Output Image"
    
    print("Starting the axis filtering process...")
    
    if os.path.exists(INPUT_DIR):
        process_images(INPUT_DIR, OUTPUT_DIR)
    else:
        print(f"Error: The input directory '{INPUT_DIR}' does not exist.")
