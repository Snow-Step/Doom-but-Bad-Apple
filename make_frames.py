"""Pack the full-size frames used for zooming into one file, as PNGs.

Format (little endian): "BAFRAMES", frame count, width, height, offset table
(count + 1 entries), then the PNGs. Offsets are in bytes from the start of the
file. All numbers are uint32.
"""
import glob
import os
import struct
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

INPUT_DIR = "Bad_Apple_frames"
OUTPUT_FILE = "badapple_frames.bin"

# JPEG noise keeps black and white from being clean. Clipping both ends halves the
# size without a visible difference.
BLACK, WHITE = 16, 239


def encode(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype(np.int32)
    img = np.clip((img - BLACK) * 255 // (WHITE - BLACK), 0, 255).astype(np.uint8)
    ok, png = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if not ok:
        raise RuntimeError(f"Could not compress {path}")
    return img.shape, png.tobytes()


def main():
    paths = sorted(glob.glob(os.path.join(INPUT_DIR, "frame_*.jpg")))
    with ThreadPoolExecutor() as pool:
        results = list(pool.map(encode, paths))

    (height, width), _ = results[0]
    if any(shape != (height, width) for shape, _ in results):
        raise ValueError("The frames are not all the same size")

    offsets = [8 + 4 * 3 + 4 * (len(results) + 1)]
    for _, png in results:
        offsets.append(offsets[-1] + len(png))

    with open(OUTPUT_FILE, "wb") as out:
        out.write(b"BAFRAMES")
        out.write(struct.pack("<3I", len(results), width, height))
        out.write(struct.pack(f"<{len(offsets)}I", *offsets))
        for _, png in results:
            out.write(png)

    print(f"Done: {OUTPUT_FILE} ({len(results)} frames, {offsets[-1] / 2**20:.1f} MB)")


if __name__ == "__main__":
    main()
