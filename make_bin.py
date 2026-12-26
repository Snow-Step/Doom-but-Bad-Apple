import glob
import os
from PIL import Image

INPUT_DIR = "Bad_Apple_resized_frames"   # frames in order, starting with frame_0000.jpg
OUTPUT_FILE = "badapple_atlas.bin"
TILE_SIZE = 32

def main():
    num_frames = len(glob.glob(os.path.join(INPUT_DIR, "frame_*.jpg")))
    if num_frames == 0:
        raise SystemExit(f"No frames in {INPUT_DIR}")

    with open(OUTPUT_FILE, "wb") as out:
        for i in range(num_frames):
            path = os.path.join(INPUT_DIR, f"frame_{i:04d}.jpg")
            img = Image.open(path).convert("RGB")

            if img.size != (TILE_SIZE, TILE_SIZE):
                raise ValueError(f"{path} is {img.size}, expected {TILE_SIZE}x{TILE_SIZE}")

            # OpenGL textures start at the bottom left, so flip vertically
            img = img.transpose(Image.FLIP_TOP_BOTTOM)

            out.write(img.tobytes())  # 3 bytes of RGB per pixel, row by row

            if i % 500 == 0:
                print(f"Processing {i}/{num_frames}...")

    expected_size = num_frames * TILE_SIZE * TILE_SIZE * 3
    actual_size = os.path.getsize(OUTPUT_FILE)
    print(f"Done: {OUTPUT_FILE} ({actual_size} bytes, expected {expected_size})")
    assert actual_size == expected_size, "Wrong size: check the number and size of the frames"

if __name__ == "__main__":
    main()
