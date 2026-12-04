import cv2
import math
import numpy as np

from numpy.typing import NDArray
from typing import Sequence

from utils import display_image

def augment_contrast_avm(
    img: NDArray[np.uint8], contrast: float = 2.5
) -> NDArray[np.uint8]:
    """Enhance image contrast using max-normalization and power (gamma) transform."""
    if img is None or img.size == 0:
        raise ValueError("Input image is empty")

    if img.ndim == 2:
        img_3c = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        img_3c = img[:, :, :3]

    mat_float = img_3c.astype(np.float32) / 255.0
    max_val = float(np.max(mat_float))
    if max_val > 0.0:
        mat_float = mat_float / max_val

    mat_float = np.power(mat_float, contrast) * 255.0
    return np.clip(np.rint(mat_float), 0, 255).astype(np.uint8)

def _gradient_of_histogram_256(hist: Sequence[int]) -> list[int]:
    grad_hist = [0] * 256
    prev_grad = 0
    for i in range(1, 255):
        grad = hist[i - 1] - hist[i + 1]
        if abs(grad) < 100:
            grad = -100 if prev_grad == 0 else prev_grad
        grad_hist[i] = grad
        prev_grad = grad
    grad_hist[255] = 0
    return grad_hist


def _smooth_histogram_256(hist: Sequence[int], width: int = 1) -> list[int]:
    smooth = [0] * 256
    for i in range(256):
        idx_min = max(0, i - width)
        idx_max = min(255, i + width)
        smooth[i] = sum(hist[idx_min : idx_max + 1]) // (2 * width + 1)
    return smooth


def binarize_histogram_avm(
    img: NDArray[np.uint8], fish_undis_flag: int = 0
) -> NDArray[np.uint8]:
    """Binarize a single-channel (or BGR) uint8 image using AVM's histogram method."""
    if img is None or img.size == 0:
        raise ValueError("Input image is empty")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("Expected 2D uint8 grayscale image or BGR uint8 image")

    rows, cols = gray.shape
    max_pix = rows * cols
    max_pix_1 = max_pix // 100
    max_pos_limit = 20

    hist_intensity = np.bincount(gray.ravel(), minlength=256).tolist()
    hist_smooth = _smooth_histogram_256(hist_intensity, width=1)
    hist_grad = _gradient_of_histogram_256(hist_smooth)

    max_positions: list[int] = []
    i = 254
    while i > 2 and len(max_positions) < max_pos_limit:
        if hist_grad[i - 1] < 0 and hist_grad[i] > 0:
            sum_around_max = hist_smooth[i - 1] + hist_smooth[i] + hist_smooth[i + 1]
            if not (sum_around_max < max_pix_1 and i < 64):
                max_positions.append(i)
        i -= 1

    cnt_maxima = len(max_positions)
    thresh = 0

    if cnt_maxima == 0:
        max_pix_2 = max_pix // 2
        acc = 0
        for idx in range(256):
            acc += hist_intensity[idx]
            if acc > max_pix_2:
                thresh = idx
                break
    elif cnt_maxima == 1:
        thresh = max_positions[0] // 2
    elif cnt_maxima == 2:
        thresh = (max_positions[0] + max_positions[1]) // 2
    else:
        idx_acc_sum = 0
        accum = 0
        for idx in range(255, 0, -1):
            accum += hist_intensity[idx]
            if accum > (max_pix // 5):
                idx_acc_sum = idx
                break

        idx_bg_max = 0
        bright_max = max_positions[0]
        for n in range(cnt_maxima - 1):
            idx_bg_max = n + 1
            if max_positions[n] < idx_acc_sum:
                break
            bright_max = max_positions[n]

        max_val = hist_intensity[max_positions[idx_bg_max]]
        if max_positions[idx_bg_max] >= 250 and idx_bg_max + 1 < cnt_maxima:
            idx_bg_max += 1
            max_val = hist_intensity[max_positions[idx_bg_max]]

        for n in range(idx_bg_max + 1, cnt_maxima):
            if hist_intensity[max_positions[n]] >= max_val:
                max_val = hist_intensity[max_positions[n]]
                idx_bg_max = n

        dist_2 = (bright_max - max_positions[idx_bg_max]) // 2
        thresh = bright_max - dist_2

        if fish_undis_flag == 0:
            thresh = int(float(thresh) * 0.8)

    if thresh > 0:
        return np.where(gray >= thresh, 255, 0).astype(np.uint8)
    return np.zeros_like(gray, dtype=np.uint8)

def find_rectangles_avm(
    img: NDArray[np.uint8],
    valid_region_y: tuple[float, float] | None = None,
    max_sz: float = 200000.0,
    fish_scale: float = 0,
    fish_undis_flag: int = 0,
) -> list[tuple[float, float]]:
    """Find quadrilateral candidates near square shape inside valid Y region."""
    if img is None or img.size == 0:
        raise ValueError("Input binary image is empty")

    binary = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if binary.ndim != 2 or binary.dtype != np.uint8:
        raise ValueError("Expected 2D uint8 binary image")

    rows, cols = binary.shape
    if valid_region_y is None:
        min_y_thresh = 0.2 * float(rows)
        max_y_thresh = 0.7 * float(rows)
    else:
        min_y_thresh, max_y_thresh = float(valid_region_y[0]), float(valid_region_y[1])

    min_size = int(max_sz * (fish_scale**2))
    if fish_undis_flag == 0:
        min_size = int(float(min_size) * 0.5)

    approx_level = 10.0 * fish_scale
    contours, _ = cv2.findContours(
        binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )

    detect_points: list[tuple[float, float]] = []
    for idx in range(len(contours) - 1, -1, -1):
        contour = contours[idx]
        _, _, rect_w, rect_h = cv2.boundingRect(contour)
        if rect_w * rect_h < min_size:
            continue

        approx = cv2.approxPolyDP(contour, approx_level, True)
        if len(approx) != 4:
            continue

        pts = approx.reshape(4, 2).astype(np.float64)
        x_label = int((pts[0, 0] + pts[2, 0]) / 2.0)
        y_label = int((pts[0, 1] + pts[2, 1]) / 2.0)

        if not (0 <= y_label < rows and 0 <= x_label < cols):
            continue
        if binary[y_label, x_label] != 0:
            continue

        perimeter = cv2.arcLength(approx, True)
        area = cv2.contourArea(approx, False)

        d1 = math.hypot(pts[0, 0] - pts[2, 0], pts[0, 1] - pts[2, 1])
        d2 = math.hypot(pts[1, 0] - pts[3, 0], pts[1, 1] - pts[3, 1])
        d3 = math.hypot(pts[0, 0] - pts[1, 0], pts[0, 1] - pts[1, 1])
        d4 = math.hypot(pts[1, 0] - pts[2, 0], pts[1, 1] - pts[2, 1])

        if not (
            d3 * 5.0 > d4
            and d4 * 5.0 > d3
            and d3 * d4 < area * 10.0
            and area > min_size
            and d1 >= 0.1 * perimeter
            and d2 >= 0.1 * perimeter
        ):
            continue

        contour_y_avg = float(np.mean(pts[:, 1]))
        if contour_y_avg < min_y_thresh or contour_y_avg > max_y_thresh:
            continue

        for px, py in pts:
            detect_points.append((float(px), float(py)))

    return detect_points

def detectPoints(img):
    if img is None or img.size == 0:
        return None
    
    min_y_thresh = 1 * img.shape[0]
    max_y_thresh = 1 * img.shape[0]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()
    display_image("gray", gray)

    contrast = augment_contrast_avm(gray)
    display_image("contrast", contrast)

    img_binary = binarize_histogram_avm(contrast)
    display_image("img_binary", img_binary)

    points = find_rectangles_avm(img_binary)
    print(points)
    # ve point len
    pass

if __name__ == "__main__":
    img = cv2.imread("assets/images/find_corner/test.jpg")
    detectPoints(img)