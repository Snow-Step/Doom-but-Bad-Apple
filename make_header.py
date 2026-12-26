import cv2
import os
import glob
import numpy as np

INPUT_DIR = 'Bad_Apple_resized_frames'
OUTPUT_H = 'badapple_table.h'

def main():
    # Read in file name order (frame_0000.png, frame_0001.png ...)
    file_list = sorted(glob.glob(os.path.join(INPUT_DIR, 'frame_*.jpg')))
    if not file_list:
        print("No images found.")
        return

    raw_frames = []
    print("Analyzing frames...")
    for idx, file_path in enumerate(file_list):
        img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        avg_brightness = float(np.mean(img))
        # Store (original frame number, average brightness) tuples
        raw_frames.append((idx, avg_brightness))

    # The key step: sort by average brightness, ascending!
    raw_frames.sort(key=lambda x: x[1])

    print(f"Writing header file '{OUTPUT_H}'...")
    with open(OUTPUT_H, 'w', encoding='utf-8') as f:
        f.write("#ifndef __BADAPPLE_TABLE_H__\n")
        f.write("#define __BADAPPLE_TABLE_H__\n\n")
        f.write("#include <stdint.h>\n\n")
        f.write(f"#define NUM_BADAPPLE_FRAMES {len(raw_frames)}\n\n")

        # 1. Write the brightness array (float)
        f.write("static const float badapple_brightness[NUM_BADAPPLE_FRAMES] = {\n    ")
        brightness_list = [str(x[1]) for x in raw_frames]
        f.write(", ".join(brightness_list))
        f.write("\n};\n\n")

        # 2. Write the matching original frame numbers (uint16_t)
        f.write("static const uint16_t badapple_frame_id[NUM_BADAPPLE_FRAMES] = {\n    ")
        id_list = [str(x[0]) for x in raw_frames]
        f.write(", ".join(id_list))
        f.write("\n};\n\n")

        f.write("#endif // __BADAPPLE_TABLE_H__\n")

    print("Done! The sorted table has been saved.")

if __name__ == '__main__':
    main()