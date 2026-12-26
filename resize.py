import cv2
import os
import glob

INPUT_DIR = 'Bad_Apple_frames'
OUTPUT_DIR = 'Bad_Apple_resized_frames'
TARGET_SIZE = (32, 32)

def main():
    # Create output directory if it doesn't exist
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Get all frame files from the input directory
    frame_files = glob.glob(os.path.join(INPUT_DIR, '*.jpg'))

    for frame_file in frame_files:
        # Read the image
        img = cv2.imread(frame_file)

        # Resize the image to the target size
        resized_img = cv2.resize(img, TARGET_SIZE)

        # Save the resized image to the output directory
        base_name = os.path.basename(frame_file)
        output_path = os.path.join(OUTPUT_DIR, base_name)
        cv2.imwrite(output_path, resized_img)

    print(f"Resized {len(frame_files)} frames to {TARGET_SIZE} and saved to '{OUTPUT_DIR}'.")

if __name__ == "__main__":
    main()