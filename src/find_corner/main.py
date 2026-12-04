from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class CalibrationConfig:
    max_sz: float = 20000.0
    fish_scale: float = 0.5
    focal_length: float = 910.0
    dx: float = 3.0
    dy: float = 3.0
    fish_width: float = 1280.0
    fish_height: float = 960.0
    undistort_scale: float = 1.55
    contrast: float = 2.5
    fish_undis_flag: int = 0
    fish_to_undist_params: tuple[float, float, float, float] = (
        -0.05611147,
        -0.05377447,
        0.0115717,
        0.0030788,
    )

    @property
    def fish_intrinsic(self) -> NDArray[np.float32]:
        return np.array(
            [
                [self.focal_length / self.dx, 0.0, self.fish_width / 2.0],
                [0.0, self.focal_length / self.dy, self.fish_height / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

    @property
    def undistort_intrinsic(self) -> NDArray[np.float32]:
        return np.array(
            [
                [
                    self.focal_length / self.dx * self.fish_scale,
                    0.0,
                    self.fish_width / 2.0 * self.undistort_scale,
                ],
                [
                    0.0,
                    self.focal_length / self.dy * self.fish_scale,
                    self.fish_height / 2.0 * self.undistort_scale,
                ],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )


DEFAULT_CONFIG = CalibrationConfig()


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
        total = sum(hist[idx_min : idx_max + 1])
        smooth[i] = total // (2 * width + 1)
    return smooth


def _binarization_histogram_based(
    img: NDArray[np.uint8], fish_undis_flag: int
) -> NDArray[np.uint8]:
    if img.ndim != 2 or img.dtype != np.uint8:
        raise ValueError("Expected single-channel uint8 image for histogram binarization")

    rows, cols = img.shape
    max_pix = rows * cols
    max_pix_1 = max_pix // 100
    max_pos_limit = 20

    hist_intensity = np.bincount(img.ravel(), minlength=256).tolist()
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
        return np.where(img >= thresh, 255, 0).astype(np.uint8)
    return np.zeros_like(img, dtype=np.uint8)


def _aug_for_point_detect(
    img: NDArray[np.uint8], contrast: float
) -> NDArray[np.uint8]:
    # Giữ sát hành vi của imgAugForPointDetect trong avm.cpp (đọc theo float32 3 kênh)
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


def _find_rectangles(
    img: NDArray[np.uint8],
    min_y_thresh: float,
    max_y_thresh: float,
    max_sz: float,
    fish_scale: float,
    fish_undis_flag: int,
) -> list[tuple[float, float]]:
    detect_points: list[tuple[float, float]] = []

    min_size = int(max_sz * (fish_scale**2))
    if fish_undis_flag == 0:
        min_size = int(float(min_size) * 0.5)

    approx_level = 10.0 * fish_scale
    contours, _ = cv2.findContours(
        img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )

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

        if not (0 <= y_label < img.shape[0] and 0 <= x_label < img.shape[1]):
            continue
        if img[y_label, x_label] != 0:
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


def _sort_8_points(points: NDArray[np.float32]) -> NDArray[np.float32]:
    # Sắp theo Y tăng dần, chia 2 hàng (mỗi hàng 4 điểm), rồi sắp theo X tăng dần từng hàng
    order_y = np.argsort(points[:, 1], kind="mergesort")
    sorted_by_y = points[order_y]

    row1 = sorted_by_y[:4]
    row2 = sorted_by_y[4:8]

    row1_sorted = row1[np.argsort(row1[:, 0], kind="mergesort")]
    row2_sorted = row2[np.argsort(row2[:, 0], kind="mergesort")]

    return np.vstack([row1_sorted, row2_sorted]).astype(np.float32)


def _warp_fisheye_to_undist(
    point: tuple[float, float], config: CalibrationConfig
) -> tuple[float, float]:
    intrinsic = config.fish_intrinsic
    undist_intrinsic = config.undistort_intrinsic

    f_dx = float(intrinsic[0, 0])
    f_dy = float(intrinsic[1, 1])
    fish_center_x = float(intrinsic[0, 2])
    fish_center_y = float(intrinsic[1, 2])
    undis_center_x = float(undist_intrinsic[0, 2])
    undis_center_y = float(undist_intrinsic[1, 2])

    x, y = float(point[0]), float(point[1])
    y_norm = (y - fish_center_y) / f_dy
    x_norm = (x - fish_center_x) / f_dx
    r_distorted = math.hypot(x_norm, y_norm)

    r2 = r_distorted * r_distorted
    r3 = r2 * r_distorted
    r4 = r2 * r2
    r5 = r2 * r3

    p0, p1, p2, p3 = config.fish_to_undist_params
    angle_undistorted = (
        r_distorted + p0 * r2 + p1 * r3 + p2 * r4 + p3 * r5
    )
    r_undistorted = math.tan(angle_undistorted)
    scale = r_undistorted / (r_distorted + 1e-5)

    xx = (x - fish_center_x) * config.fish_scale
    yy = (y - fish_center_y) * config.fish_scale

    warp_x = xx * scale + undis_center_x
    warp_y = yy * scale + undis_center_y
    return (float(warp_x), float(warp_y))


def detect_points(
    img: NDArray[np.uint8],
    config: CalibrationConfig = DEFAULT_CONFIG,
) -> NDArray[np.float32] | None:
    """Detect 8 calibration board corners in `img` and map them to undistorted coordinates.

    Returns a `(8, 2)` float32 array if 8 corners are found, or `None` otherwise.
    """
    if img is None or img.size == 0:
        return None

    min_y_thresh = 0.2 * img.shape[0]
    max_y_thresh = 0.7 * img.shape[0]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()
    contrast_img = _aug_for_point_detect(img, config.contrast)

    # Trong avm.cpp, icvBinarizationHistogramBased(img_contrast, 0) dùng flag=0 ở bước đầu
    thresh_img = _binarization_histogram_based(
        cv2.cvtColor(contrast_img, cv2.COLOR_BGR2GRAY), 0
    )

    raw_points = _find_rectangles(
        thresh_img,
        min_y_thresh=min_y_thresh,
        max_y_thresh=max_y_thresh,
        max_sz=config.max_sz,
        fish_scale=config.fish_scale,
        fish_undis_flag=config.fish_undis_flag,
    )

    if len(raw_points) != 8:
        thresh_img = cv2.adaptiveThreshold(
            cv2.cvtColor(contrast_img, cv2.COLOR_BGR2GRAY),
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            401,
            5,
        )
        raw_points = _find_rectangles(
            thresh_img,
            min_y_thresh=min_y_thresh,
            max_y_thresh=max_y_thresh,
            max_sz=config.max_sz,
            fish_scale=config.fish_scale,
            fish_undis_flag=config.fish_undis_flag,
        )

    if len(raw_points) != 8:
        return None

    points_arr = np.asarray(raw_points, dtype=np.float32).reshape(-1, 1, 2)
    criteria = (
        cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS,
        30,
        0.1,
    )
    refined = cv2.cornerSubPix(gray, points_arr, (9, 9), (-1, -1), criteria)
    sorted_pts = _sort_8_points(refined.reshape(8, 2))

    mapped_pts = np.asarray(
        [_warp_fisheye_to_undist((pt[0], pt[1]), config) for pt in sorted_pts],
        dtype=np.float32,
    )
    return mapped_pts

img = cv2.imread("assets/images/an1/front.jpg")
corners_undist = detect_points(img)  # trả về mảng (8, 2) float32 hoặc None
print(corners_undist)

### Một vài chi tiết giữ đúng theo `avm.cpp`
# * **Tăng tương phản (`_aug_for_point_detect`):** Chuyển sang ảnh float 3 kênh, chia cho giá trị max toàn ảnh rồi nâng lũy thừa `contrast = 2.5`[cite: 1].
# * **Nhị phân hóa 2 tầng:** Thử nhị phân hóa theo histogram 256 mức (`_binarization_histogram_based`); nếu `_find_rectangles` không ra đủ 8 điểm thì chuyển sang `cv2.adaptiveThreshold(..., 401, 5)` rồi dò lại[cite: 1].
# * **Sub-pixel, sắp xếp & quy đổi tọa độ:** Tinh chỉnh trên ảnh xám gốc bằng `cv2.cornerSubPix` cửa sổ `(9, 9)`, sắp 2 hàng × 4 cột theo `y` rồi `x`, cuối cùng ánh xạ từ hệ tọa độ fisheye sang hệ tọa độ ảnh undistorted (`_warp_fisheye_to_undist`)[cite: 1].