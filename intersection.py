import cv2
import numpy as np
import os

def find_intersections(image_path):
    """
    Applies a 3x3 filter to count the neighboring white pixels for every white pixel.
    - 1 neighbor: endpoint
    - 2 neighbors: line continuation
    - >= 3 neighbors: intersection point
    """
    # Load the binary image (where background is black and lines are white)
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Failed to load {image_path}")
        return 0, []

    # Normalize image to 0 and 1 (from 0 and 255)
    binary = (img > 127).astype(np.uint8)

    # Create the 3x3 filter (kernel)
    # The center is 0, the surrounding 8 pixels are 1.
    # When applied to the binary image, this will count the number of white neighbors!
    kernel = np.array([[1, 1, 1],
                       [1, 0, 1],
                       [1, 1, 1]], dtype=np.uint8)

    # Apply the convolution to count neighbors
    # borderType=cv2.BORDER_CONSTANT ensures edge pixels don't wrap around
    neighbor_count = cv2.filter2D(binary, -1, kernel, borderType=cv2.BORDER_CONSTANT)

    # Find the pixels that are BOTH part of a line (binary == 1) AND have 3 or more neighbors
    # Note: 3 neighbors implies a T-junction, 4 neighbors implies a full X intersection.
    intersection_mask = (binary == 1) & (neighbor_count >= 3)

    # Extract the X and Y coordinates of these intersection points
    y_coords, x_coords = np.where(intersection_mask)
    
    # Store them as a list of (x, y) tuples
    intersection_points = list(zip(x_coords, y_coords))
    
    return len(intersection_points), intersection_points

def main(input_folder):
    # Iterate over the processed binary images
    if not os.path.exists(input_folder):
        print(f"Error: The directory '{input_folder}' does not exist.")
        print("Please make sure you have run the Grayscale Converter script first.")
        return

    processed_count = 0
    image_extensions = ('.jpg', '.jpeg', '.png')

    for filename in os.listdir(input_folder):
        if filename.lower().endswith(image_extensions):
            image_path = os.path.join(input_folder, filename)
            
            try:
                count, points = find_intersections(image_path)
                print(f"File: {filename} -> Intersections detected: {count}")
                processed_count += 1
            except Exception as e:
                print(f"Error processing {filename}: {e}")

    if processed_count == 0:
        print(f"No images found in '{input_folder}'.")

if __name__ == "__main__":
    # We process the images from the Output Image folder
    TARGET_DIR = "Output Image"
    
    print("Starting intersection counting process...")
    main(TARGET_DIR)
