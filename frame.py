import os
import cv2

VIDEO_PATH = 'Bad_Apple.mp4'
OUTPUT_PATH = 'Bad_Apple_frames'

def main():
    # Create output directory if it doesn't exist
    os.makedirs(OUTPUT_PATH, exist_ok=True)

    # Open the video file
    cap = cv2.VideoCapture(VIDEO_PATH)

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Save the frame as an image
        frame_path = os.path.join(OUTPUT_PATH, f'frame_{frame_count:04d}.jpg')
        cv2.imwrite(frame_path, frame)
        frame_count += 1

    cap.release()
    print(f"Total frames extracted: {frame_count}")

if __name__ == "__main__":
    main()