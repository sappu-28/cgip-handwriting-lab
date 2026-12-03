import time
import cv2
import numpy as np


def remove_ruled_lines(binary, min_len_ratio=0.25):
    """Detect long horizontal strokes (ruled lines) with a wide, thin kernel
    and subtract them from the binary image (ink = 255)."""
    start = time.perf_counter()
    width = binary.shape[1]
    kernel_len = max(15, int(width * min_len_ratio))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_len, 1))
    lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    lines = cv2.dilate(lines, np.ones((3, 1), np.uint8))
    cleaned = cv2.subtract(binary, lines)
    return cleaned, lines, kernel_len, time.perf_counter() - start


def detect_skew_angle(binary):
    """Estimate the tilt angle in degrees from the minimum-area rectangle
    around all ink pixels. Returns 0.0 if there is too little ink."""
    coords = np.column_stack(np.where(binary > 0))
    if len(coords) < 50:
        return 0.0
    pts = coords[:, ::-1].astype(np.float32)
    angle = cv2.minAreaRect(pts)[-1]
    if angle > 45:
        angle -= 90
    elif angle < -45:
        angle += 90
    return float(angle)


def rotate_image(image, angle, border=0):
    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(image, m, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def deskew(binary, gray):
    """Returns deskewed binary, deskewed gray, angle used, time taken."""
    start = time.perf_counter()
    angle = detect_skew_angle(binary)
    if abs(angle) < 0.2:
        angle = 0.0
    out_bin = rotate_image(binary, angle, 0)
    out_gray = rotate_image(gray, angle, 255)
    return out_bin, out_gray, angle, time.perf_counter() - start
