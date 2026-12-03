import time
import cv2


def denoise_median(gray, k=3):
    start = time.perf_counter()
    out = cv2.medianBlur(gray, k)
    return out, k, time.perf_counter() - start


def apply_clahe(gray, clip=2.0, tile=8):
    start = time.perf_counter()
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    out = clahe.apply(gray)
    return out, clip, time.perf_counter() - start
