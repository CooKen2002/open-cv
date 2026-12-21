import os

import cv2
import numpy as np

GAIN_MIN, GAIN_MAX = 0.5, 2.0


def save_image(path, image):
    """cv2.imwrite chỉ trả False khi lỗi, ở đây báo lỗi hẳn."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not cv2.imwrite(path, image):
        raise OSError(f"Không ghi được ảnh {path}")


def adjust_luminance(gray, factor):
    return np.minimum(gray * np.float32(factor), 255).astype(np.uint8)


def soft_gain(x):
    """Giảm nhẹ hệ số sáng nhưng luôn tăng theo x, chặn trong [GAIN_MIN, GAIN_MAX]."""
    return float(np.clip(np.sqrt(x), GAIN_MIN, GAIN_MAX))


def channel_means(image, mask):
    """Trung bình từng kênh trong vùng mask (uint8, 0/255)."""
    return np.array(cv2.mean(image, mask=mask)[:3])


# ---------------- weights ----------------
def _grow(mask):
    return cv2.dilate(mask, np.ones((2, 2), np.uint8), iterations=2)


def outmost_polygon(mask):
    """Đa giác bao ngoài của vùng lớn nhất trong mask, None nếu mask rỗng."""
    contours = cv2.findContours(_grow(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    return cv2.approxPolyDP(c, 0.009 * cv2.arcLength(c, True), True)


def get_weight_mask_matrix(cover_a, cover_b, dist_threshold=5):
    """
    Trọng số G của ảnh A (ảnh B là 1 - G) từ vùng phủ (0/255) của hai cam trong một góc.
    Trả về (G, vùng chồng lấn, đa giác chỉ A thấy, đa giác chỉ B thấy).
    """
    overlap = _grow(cv2.bitwise_and(cover_a, cover_b))
    outside = cv2.bitwise_not(overlap)
    poly_a = outmost_polygon(cv2.bitwise_and(cover_a, outside))
    poly_b = outmost_polygon(cv2.bitwise_and(cover_b, outside))

    G = (cover_a > 0).astype(np.float32)
    if poly_a is None or poly_b is None:
        # một cam phủ kín phần của cam kia -> không có vùng chuyển tiếp, ưu tiên ảnh A
        return G, overlap, poly_a, poly_b

    for y, x in zip(*np.where(overlap == 255)):
        pt = (int(x), int(y))
        dist_b = cv2.pointPolygonTest(poly_b, pt, True)
        if dist_b < dist_threshold:
            dist_a = cv2.pointPolygonTest(poly_a, pt, True)
            total = dist_a ** 2 + dist_b ** 2
            G[y, x] = dist_b ** 2 / total if total > 0 else 0.5
    return G, overlap, poly_a, poly_b


def make_white_balance(image):
    """Cân bằng trắng theo trung bình từng kênh (pixel đen không ảnh hưởng tỉ lệ)."""
    means = np.array(cv2.mean(image)[:3])
    gains = means.mean() / np.maximum(means, 1e-6)
    return cv2.merge([adjust_luminance(ch, g) for ch, g in zip(cv2.split(image), gains)])
