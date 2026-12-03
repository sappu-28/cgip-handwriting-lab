import os
import sys
import cv2
import numpy as np
from src.preprocessing import load_image, to_grayscale
from src.enhancement import denoise_median, apply_clahe
from src.deskew import rotate_image

path = sys.argv[1] if len(sys.argv) > 1 else "samples/real1.jpg"
os.makedirs("outputs", exist_ok=True)
image = load_image(path)
gray, _ = to_grayscale(image)
den, _, _ = denoise_median(gray)
enh, _, _ = apply_clahe(den)

binary = cv2.adaptiveThreshold(enh, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 41, 18)
binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

# Detect only very long horizontal lines (>= 40% of page width)
w = binary.shape[1]
klen = int(w * 0.40)
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (klen, 1))
# Close small gaps first so a slightly broken ruled line is still detected
joined = cv2.morphologyEx(binary, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1)))
lines = cv2.morphologyEx(joined, cv2.MORPH_OPEN, kernel)
lines = cv2.dilate(lines, np.ones((5, 1), np.uint8))
# Only remove line pixels that are also ink (do not touch other pixels)
noline = cv2.subtract(binary, lines)
# Repair small breaks in letters crossed by the lines
noline = cv2.morphologyEx(noline, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

# Skew by projection profile
small = cv2.resize(noline, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
best_angle, best_score = 0.0, -1.0
for a in np.arange(-5.0, 5.01, 0.25):
    score = float(np.var(rotate_image(small, a, 0).sum(axis=1)))
    if score > best_score:
        best_angle, best_score = float(a), score
print("Skew angle: %.2f degrees" % best_angle)

straight = rotate_image(noline, best_angle, 0)
print("Line pixels removed: %d" % int(np.count_nonzero(lines)))
print("Ink pixels left: %d" % int(np.count_nonzero(straight)))
cv2.imwrite("outputs/phase3c_lines_found.png", 255 - lines)
cv2.imwrite("outputs/phase3c_clean.png", 255 - straight)
print("Saved outputs/phase3c_lines_found.png and outputs/phase3c_clean.png")
