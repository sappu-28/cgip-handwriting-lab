import time
import cv2

# Ink is made white (255) = foreground, paper is black (0) = background.


def global_threshold(gray, t=127):
    start = time.perf_counter()
    _, out = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY_INV)
    return out, t, time.perf_counter() - start


def otsu_threshold(gray):
    start = time.perf_counter()
    t, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return out, t, time.perf_counter() - start


def adaptive_threshold(gray, block=31, c=10):
    start = time.perf_counter()
    out = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, block, c)
    return out, block, time.perf_counter() - start
