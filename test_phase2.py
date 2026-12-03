import os
import sys
import cv2
import numpy as np
from src.preprocessing import load_image, to_grayscale
from src.enhancement import denoise_median, apply_clahe
from src.binarization import global_threshold, otsu_threshold, adaptive_threshold
from src.morphology import clean_binary

path = sys.argv[1] if len(sys.argv) > 1 else "samples/sample1.jpg"
os.makedirs("outputs", exist_ok=True)

image = load_image(path)
gray, _ = to_grayscale(image)
denoised, k, t1 = denoise_median(gray)
enhanced, clip, t2 = apply_clahe(denoised)
g_img, g_t, t3 = global_threshold(enhanced)
o_img, o_t, t4 = otsu_threshold(enhanced)
a_img, a_b, t5 = adaptive_threshold(enhanced)
m_img, m_k, t6 = clean_binary(o_img)

steps = [("Grayscale", gray, 0), ("Denoised (median k=%d)" % k, denoised, t1),
         ("CLAHE clip=%.1f" % clip, enhanced, t2),
         ("Global T=127", g_img, t3), ("Otsu T=%d" % o_t, o_img, t4),
         ("Adaptive block=%d" % a_b, a_img, t5),
         ("Otsu + Morphology", m_img, t6)]

tiles = []
for name, img, secs in steps:
    tile = img.copy()
    cv2.putText(tile, name, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 128, 2)
    tiles.append(tile)
    fg = int(np.count_nonzero(img == 255)) if name.startswith(("Global", "Otsu", "Adaptive")) else "-"
    print("%-26s time=%.5fs  foreground_pixels=%s" % (name, secs, fg))

cv2.imwrite("outputs/phase2_comparison.png", np.vstack(tiles))
print("Saved outputs/phase2_comparison.png")
