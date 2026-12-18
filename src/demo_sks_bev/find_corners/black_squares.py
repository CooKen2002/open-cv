"""
Tự detect 2 ô đen hai bên bàn cờ để lấy 4 điểm project keypoint.

Bố cục trong ảnh của mỗi camera (nhìn theo hướng camera, "trên" = xa xe):

    [ô đen trái]   [bàn cờ]   [ô đen phải]
          TR  *               *  TL
          BR  *               *  BL

Thứ tự trả về khớp settings.project_keypoints[camera]:
    0: góc trên-phải ô đen trái
    1: góc trên-trái ô đen phải
    2: góc dưới-phải ô đen trái
    3: góc dưới-trái ô đen phải
"""
import cv2
import numpy as np

from .chessboard import find_chessboard


def order_quad(pts):
    """Sắp 4 đỉnh tứ giác thành TL, TR, BR, BL."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]])


def dark_mask(gray):
    """Vùng tối -> 255 (Otsu), đã lọc nhiễu."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask


def chessboard_region(gray, chess_grid):
    """Mask vùng bàn cờ (nới thêm ~1 ô) và tâm bàn cờ, hoặc (None, None) nếu không thấy."""
    corners = find_chessboard(gray, chess_grid)
    if corners is None:
        return None, None
    pts = corners.reshape(-1, 2)
    hull = cv2.convexHull(pts.astype(np.int32))
    cols, rows = chess_grid
    # kích thước 1 ô ~ khoảng cách trung bình giữa 2 góc liền nhau theo hàng
    grid = pts.reshape(rows, cols, 2)
    cell = float(np.mean(np.linalg.norm(np.diff(grid, axis=1), axis=2)))
    region = np.zeros(gray.shape, np.uint8)
    cv2.fillConvexPoly(region, hull, 255)
    ksize = max(3, int(cell * 2.5) | 1)
    region = cv2.dilate(region, cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize)))
    return region, pts.mean(axis=0)


def find_quads(mask, min_area, border=2):
    """Các contour gần như tứ giác lồi, đủ lớn, không chạm mép ảnh."""
    h, w = mask.shape
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    quads = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if x <= border or y <= border or x + bw >= w - border or y + bh >= h - border:
            continue
        hull_area = cv2.contourArea(cv2.convexHull(c))
        if hull_area <= 0 or area / hull_area < 0.9:
            continue
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        quads.append((area, approx.reshape(4, 2)))
    return quads


def refine_corners(gray, pts, win=7):
    pts = np.float32(pts).reshape(-1, 1, 2)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 40, 0.01)
    return cv2.cornerSubPix(gray, pts, (win, win), (-1, -1), criteria).reshape(-1, 2)


def detect_black_squares(image, chess_grid=None, min_area_ratio=0.003):
    """
    Trả về (points, debug_img, message).
    points: np.float32 (4, 2) theo thứ tự project_keypoints, hoặc None nếu thất bại.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    mask = dark_mask(gray)

    chess_center = None
    if chess_grid is not None:
        region, chess_center = chessboard_region(gray, chess_grid)
        if region is not None:
            mask[region > 0] = 0

    min_area = min_area_ratio * gray.shape[0] * gray.shape[1]
    quads = find_quads(mask, min_area)

    debug = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    overlay = debug.copy()
    overlay[mask > 0] = (255, 0, 255)
    cv2.addWeighted(overlay, 0.3, debug, 0.7, 0, debug)
    for _, q in quads:
        cv2.polylines(debug, [q.astype(np.int32).reshape(-1, 1, 2)], True, (255, 255, 0), 2)
    if chess_center is not None:
        cv2.drawMarker(debug, tuple(int(v) for v in chess_center), (0, 255, 0), cv2.MARKER_CROSS, 40, 3)

    if len(quads) < 2:
        return None, debug, f"chỉ tìm thấy {len(quads)} ô đen (cần 2)"

    if chess_center is not None:
        # ô lớn nhất mỗi bên bàn cờ
        cx = chess_center[0]
        left = [q for q in quads if q[1][:, 0].mean() < cx]
        right = [q for q in quads if q[1][:, 0].mean() >= cx]
        if not left or not right:
            return None, debug, "không có ô đen ở cả hai bên bàn cờ"
        left_q = max(left, key=lambda q: q[0])[1]
        right_q = max(right, key=lambda q: q[0])[1]
    else:
        q1, q2 = sorted(quads, key=lambda q: q[0], reverse=True)[:2]
        left_q, right_q = sorted((q1[1], q2[1]), key=lambda q: q[:, 0].mean())

    L = order_quad(left_q)    # TL, TR, BR, BL
    R = order_quad(right_q)
    points = np.float32([L[1], R[0], L[2], R[3]])
    points = refine_corners(gray, points)

    if not (points[0, 0] < points[1, 0] and points[2, 0] < points[3, 0]):
        return None, debug, "thứ tự điểm sai (ô trái nằm bên phải ô phải?)"

    for i, p in enumerate(points):
        pt = tuple(int(round(v)) for v in p)
        cv2.circle(debug, pt, 8, (0, 0, 255), -1)
        cv2.putText(debug, str(i), (pt[0] + 10, pt[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    return points, debug, "ok"
