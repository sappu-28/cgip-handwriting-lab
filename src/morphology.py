import time
import cv2


def clean_binary(binary, k=3):
    """Opening removes tiny specks, closing fills tiny gaps in strokes."""
    start = time.perf_counter()
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    return closed, k, time.perf_counter() - start
