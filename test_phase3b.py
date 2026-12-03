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

# Adaptive threshold: ink = 255
binary = cv2.adaptiveThreshold(enh, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 41, 18)

# Remove tiny specks
binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

# Skew by projection profile: best angle = sharpest row profile
small = cv2.resize(binary, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
best_angle, best_score = 0.0, -1.0
for a in np.arange(-5.0, 5.01, 0.25):
    rot = rotate_image(small, a, 0)
    score = float(np.var(rot.sum(axis=1)))
    if score > best_score:
        best_angle, best_score = float(a), score
print("Skew angle (projection profile): %.2f degrees" % best_angle)

straight = rotate_image(binary, best_angle, 0)
cv2.imwrite("outputs/phase3b_binary.png", 255 - binary)
cv2.imwrite("outputs/phase3b_deskewed.png", 255 - straight)
print("Ink pixels: %d of %d" % (int(np.count_nonzero(binary)), binary.size))
print("Saved outputs/phase3b_binary.png and outputs/phase3b_deskewed.png")
