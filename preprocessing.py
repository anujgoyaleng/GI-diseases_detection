import cv2
import numpy as np
from skimage.filters import gaussian
from skimage import img_as_ubyte
import os

def process_image(image):
    # Erosion
    kernel = np.ones((5, 5), np.uint8)
    eroded = cv2.erode(image, kernel, iterations=1)

    # Convert to LAB color space
    lab_image = cv2.cvtColor(eroded, cv2.COLOR_BGR2LAB)

    # Apply CLAHE on the L channel
    l_channel, a_channel, b_channel = cv2.split(lab_image)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_l = clahe.apply(l_channel)

    # Merge the CLAHE-enhanced L channel back with A and B channels
    lab_clahe_image = cv2.merge((clahe_l, a_channel, b_channel))

    # Convert back to BGR color space
    clahe_image = cv2.cvtColor(lab_clahe_image, cv2.COLOR_LAB2BGR)

    # Sharpening
    kernel_sharpening = np.array([[0, -1, 0],
                                  [-1, 5, -1],
                                  [0, -1, 0]])
    sharpened = cv2.filter2D(clahe_image, -1, kernel_sharpening)

    # Apply Gaussian filter separately on each channel
    gaussian_filtered = np.zeros_like(sharpened)
    for i in range(3):  # Apply on each color channel (BGR)
        gaussian_filtered[:, :, i] = gaussian(sharpened[:, :, i], sigma=1, preserve_range=True)

    # Convert to 8-bit
    final_image_8bit = cv2.convertScaleAbs(gaussian_filtered)

    return final_image_8bit

def process_single_image(input_path, output_path):
    # Read image
    image = cv2.imread(input_path)

    if image is not None:
        processed_image = process_image(image)

        # Save processed image
        cv2.imwrite(output_path, processed_image)
        print(f"Processed and saved: {output_path}")
    else:
        print(f"Error reading image: {input_path}")

def process_images_in_folder(input_folder, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for filename in os.listdir(input_folder):
        if filename.endswith('.jpg') or filename.endswith('.png'):
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, filename)

            process_single_image(input_path, output_path)

# Example usage
input_folder = '/content/input_images'
output_folder = '/content/output_images'
process_images_in_folder(input_folder, output_folder)
