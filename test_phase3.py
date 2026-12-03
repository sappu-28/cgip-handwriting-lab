import os
import sys
import cv2
import numpy as np
from src.preprocessing import load_image, to_grayscale
from src.enhancement import denoise_median, apply_clahe
from src.binarization import otsu_threshold
from src.morphology import clean_binary
from src.deskew import remove_ruled_lines, deskew

path = sys.argv[1] if len(sys.argv) > 1 else "samples/sample1.jpg"
os.makedirs("outputs", exist_ok=True)

image = load_image(path)
gray, _ = to_grayscale(image)
den, _, _ = denoise_median(gray)
enh, _, _ = apply_clahe(den)
binary, thr, _ = otsu_threshold(enh)
morph, _, _ = clean_binary(binary)
noline, lines, klen, t1 = remove_ruled_lines(morph)
straight, straight_gray, angle, t2 = deskew(noline, gray)

print("Image size: %d x %d" % (image.shape[1], image.shape[0]))
print("Otsu threshold: %d" % thr)
print("Ruled-line kernel length: %d px, line pixels removed: %d (%.5fs)"
      % (klen, int(np.count_nonzero(lines)), t1))
print("Detected skew angle: %.2f degrees, corrected in %.5fs" % (angle, t2))

steps = [("Binary (morphology)", morph), ("Detected ruled lines", lines),
         ("Lines removed", noline), ("Deskewed %.2f deg" % angle, straight)]
tiles = []
for name, img in steps:
    t = img.copy()
    cv2.putText(t, name, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 128, 2)
    tiles.append(t)
cv2.imwrite("outputs/phase3_comparison.png", np.vstack(tiles))
print("Saved outputs/phase3_comparison.png")
