import time
import cv2
import numpy as np


def load_image(path):
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not read the image. Check the file path and format.")
    return image


def to_grayscale(image_bgr):
    start = time.perf_counter()
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    elapsed = time.perf_counter() - start
    return gray, elapsed


def image_statistics(image):
    height, width = image.shape[:2]
    channels = 1 if image.ndim == 2 else image.shape[2]
    return {
        "width": width,
        "height": height,
        "channels": channels,
        "total_pixels": width * height,
        "bit_depth": image.dtype.itemsize * 8,
        "min": int(image.min()),
        "max": int(image.max()),
        "mean": float(image.mean()),
    }
