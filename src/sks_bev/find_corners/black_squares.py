"""
Detect 2 ô đen hai bên bàn cờ để lấy 4 điểm project keypoint.

Bố cục trong ảnh của mỗi camera (nhìn theo hướng camera, "trên" = xa xe):

    [ô đen trái]   [bàn cờ]   [ô đen phải]
          TR  0               1  TL
          BR  2               3  BL

Mỗi điểm được trả riêng: ô bị che hoặc bị cắt ở mép ảnh thì chỉ điểm đó là None.
"""
import itertools

import cv2
import numpy as np

from .chessboard import find_chessboard

BORDER = 6.0             # px, đỉnh cách mép vùng ảnh ít hơn mức này coi như bị mép cắt
AMBIGUOUS = 0.75         # cạnh thứ hai hướng vào giữa gần bằng cạnh nhất -> không chắc cạnh trong


class Detection(object):
    def __init__(self, points, squares, debug, message):
        self.points = points        # list 4 phần tử: (x, y) hoặc None
        self.squares = squares      # {"left"/"right": 4 đỉnh nếu thấy trọn ô, không thì None}
        self.debug = debug
        self.message = message

    @property
    def n_found(self):
        return sum(p is not None for p in self.points)


def dark_mask(gray, valid):
    """Vùng tối -> 255. Ngưỡng Otsu chỉ tính trên vùng có ảnh thật."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    pixels = blur[valid > 0]
    if pixels.size == 0:
        return np.zeros_like(gray)
    level, _ = cv2.threshold(pixels.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = np.where((blur <= level) & (valid > 0), 255, 0).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)


def chessboard_region(gray, chess_grid):
    """Mask vùng bàn cờ (nới thêm ~1 ô) và tâm bàn cờ, hoặc (None, None) nếu không thấy."""
    corners = find_chessboard(gray, chess_grid)
    if corners is None:
        return None, None
    pts = corners.reshape(-1, 2)
    cols, rows = chess_grid
    cell = float(np.mean(np.linalg.norm(np.diff(pts.reshape(rows, cols, 2), axis=1), axis=2)))
    region = np.zeros(gray.shape, np.uint8)
    cv2.fillConvexPoly(region, cv2.convexHull(pts.astype(np.int32)), 255)
    ksize = max(3, int(cell * 2.5) | 1)
    region = cv2.dilate(region, cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize)))
    return region, pts.mean(axis=0)


class Candidate(object):
    """Một vùng tối gần giống ô vuông. `cut[i]` = đỉnh i do mép ảnh cắt ra, không phải góc thật."""

    def __init__(self, pts, area, cut, score):
        self.pts, self.area, self.cut, self.score = pts, area, cut, score
        self.center = pts.mean(axis=0)


def find_candidates(gray, mask, valid, min_area):
    padded = cv2.copyMakeBorder(valid, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    to_edge = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    max_area = 0.25 * gray.size
    out = []
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]:
        area = cv2.contourArea(c)
        if not min_area <= area <= max_area:
            continue
        if area / max(cv2.contourArea(cv2.convexHull(c)), 1e-6) < 0.9:
            continue
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        pts = approx.reshape(-1, 2).astype(np.float64)
        if not 3 <= len(pts) <= 6 or not cv2.isContourConvex(approx):
            continue
        cut = np.array([to_edge[int(y), int(x)] < BORDER for x, y in pts])
        if not cut.any() and len(pts) != 4:
            continue
        if cut.any() and not 1 <= (~cut).sum() <= 4:
            continue

        # độ tương phản so với nền ngay quanh vùng tối
        inner = np.zeros_like(mask)
        cv2.drawContours(inner, [c], -1, 255, -1)
        ring = cv2.dilate(inner, np.ones((15, 15), np.uint8)) & ~cv2.dilate(inner, np.ones((7, 7), np.uint8)) & valid
        dark = cv2.mean(gray, mask=inner)[0]
        around = cv2.mean(gray, mask=ring)[0] if ring.any() else dark
        contrast = (around - dark) / max(around, 1.0)
        if contrast < 0.25:
            continue
        score = np.sqrt(area / gray.size) * contrast * (0.6 if cut.any() else 1.0)
        out.append(Candidate(pts, area, cut, score))
    return sorted(out, key=lambda q: q.score, reverse=True)[:10]


def pick_pair(candidates, center_x, has_board, height):
    """Chọn (ô trái, ô phải). Ưu tiên cặp cân đối về kích thước và độ cao."""
    best, best_score = (None, None), 0.0
    for p, q in itertools.combinations(candidates, 2):
        left, right = sorted((p, q), key=lambda c: c.center[0])
        if has_board and not left.center[0] < center_x < right.center[0]:
            continue
        similar = np.sqrt(min(p.area, q.area) / max(p.area, q.area))
        level = np.exp(-3.0 * abs(p.center[1] - q.center[1]) / height)
        score = np.sqrt(p.score * q.score) * similar * level
        if score > best_score:
            best, best_score = (left, right), score
    if best[0] is None and candidates:
        only = candidates[0]
        best = (only, None) if only.center[0] < center_x else (None, only)
    return best


def inner_corners(cand, side):
    """
    (chỉ số đỉnh góc xa, góc gần) của cạnh trong, None nếu góc bị mép ảnh cắt.
    Cạnh trong là cạnh có pháp tuyến ngoài hướng vào giữa view mạnh nhất, nên vẫn đúng
    khi ô bị nghiêng nhiều do phối cảnh.
    """
    pts, n = cand.pts, len(cand.pts)
    toward = 1.0 if side == "left" else -1.0
    edges = []
    for i in range(n):
        j = (i + 1) % n
        if cand.cut[i] and cand.cut[j]:
            continue            # cạnh nằm dọc mép ảnh
        d = pts[j] - pts[i]
        normal = np.array([d[1], -d[0]]) / max(np.linalg.norm(d), 1e-6)
        if normal @ (pts.mean(axis=0) - (pts[i] + pts[j]) / 2) > 0:
            normal = -normal
        edges.append((normal[0] * toward, i, j))
    edges.sort(reverse=True)
    if not edges or edges[0][0] <= 0.1:
        return None, None
    if len(edges) > 1 and edges[1][0] > AMBIGUOUS * edges[0][0]:
        return None, None
    _, i, j = edges[0]
    far, near = (i, j) if pts[i, 1] < pts[j, 1] else (j, i)
    return tuple(None if cand.cut[k] else k for k in (far, near))


def fit_edge(gray, p, q, reach=6):
    """Khớp đường thẳng vào cạnh p-q theo vị trí đổi sáng mạnh nhất. Trả về (điểm, hướng) hoặc None."""
    d = q - p
    length = np.linalg.norm(d)
    if length < 8:
        return None
    d = d / length
    normal = np.array([-d[1], d[0]])
    t = np.linspace(0.12, 0.88, int(np.clip(length / 2, 8, 80))) * length
    offsets = np.arange(-reach, reach + 0.25, 0.5)
    base = p + t[:, None] * d
    xy = np.float32(base[:, None, :] + offsets[None, :, None] * normal)
    profile = cv2.remap(gray, xy[..., 0], xy[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    grad = np.abs(np.diff(cv2.GaussianBlur(profile.astype(np.float32), (5, 1), 0), axis=1))
    total = grad.max(axis=1)
    good = total > 0.4 * np.median(total)
    if good.sum() < 5 or np.median(total) < 2:
        return None
    # trọng tâm gradient quanh đỉnh -> vị trí dưới pixel
    grad = np.where(grad > 0.5 * total[:, None], grad, 0)
    mid = (offsets[:-1] + offsets[1:]) / 2
    shift = (grad * mid).sum(axis=1) / np.maximum(grad.sum(axis=1), 1e-6)
    pts = np.float32(base + shift[:, None] * normal)[good]
    vx, vy, x, y = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
    return np.float64([x, y]), np.float64([vx, vy])


def refine(gray, pts, i, limit=20.0):
    """Đỉnh i = giao điểm hai cạnh kề. Chính xác hơn cornerSubPix khi góc nhọn do phối cảnh."""
    n = len(pts)
    e1, e2 = fit_edge(gray, pts[i - 1], pts[i]), fit_edge(gray, pts[i], pts[(i + 1) % n])
    if e1 is None or e2 is None:
        return None
    (p, u), (q, v) = e1, e2
    A = np.column_stack([u, -v])
    if abs(np.linalg.det(A)) < 0.03:
        return None
    x = p + np.linalg.solve(A, q - p)[0] * u
    return tuple(float(k) for k in x) if np.linalg.norm(x - pts[i]) <= limit else None


def detect_black_squares(image, chess_grid=None, valid=None, min_area_ratio=0.0015):
    """valid: vùng có ảnh thật (255), dùng cho ảnh đã undistort có phần đen ở rìa."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    debug = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if valid is None:
        valid = np.full(gray.shape, 255, np.uint8)
    mask = dark_mask(gray, valid)

    board = None
    if chess_grid is not None:
        region, board = chessboard_region(gray, chess_grid)
        if region is not None:
            mask[region > 0] = 0
    center_x = gray.shape[1] / 2 if board is None else board[0]

    candidates = find_candidates(gray, mask, valid, min_area_ratio * gray.size)
    chosen = dict(zip(("left", "right"), pick_pair(candidates, center_x, board is not None, gray.shape[0])))

    points, squares, notes = [None] * 4, {"left": None, "right": None}, []
    for side, slots, vi in (("left", (0, 2), "trái"), ("right", (1, 3), "phải")):
        cand = chosen[side]
        if cand is None:
            notes.append(f"không thấy ô {vi}")
            continue
        found = inner_corners(cand, side)
        for slot, i in zip(slots, found):
            if i is not None:
                points[slot] = refine(gray, cand.pts, i)
        if None in [points[s] for s in slots]:
            notes.append(f"ô {vi} bị cắt hoặc không chắc góc")
        if not cand.cut.any():
            quad = [refine(gray, cand.pts, i) for i in range(4)]
            squares[side] = None if None in quad else np.float64(quad)

    # cặp trái/phải mâu thuẫn nhau thì không tin điểm nào
    for a, b in ((0, 1), (2, 3)):
        if points[a] is not None and points[b] is not None and points[a][0] >= points[b][0]:
            points, squares = [None] * 4, {"left": None, "right": None}
            notes.append("hai ô chồng thứ tự trái/phải")
            break

    overlay = debug.copy()
    overlay[mask > 0] = (255, 0, 255)
    cv2.addWeighted(overlay, 0.3, debug, 0.7, 0, debug)
    for cand in candidates:
        color = (0, 255, 0) if cand in chosen.values() else (255, 255, 0)
        cv2.polylines(debug, [np.int32(cand.pts)], True, color, 2)
    if board is not None:
        cv2.drawMarker(debug, tuple(int(v) for v in board), (0, 255, 0), cv2.MARKER_CROSS, 40, 3)
    for i, p in enumerate(points):
        if p is not None:
            pt = tuple(int(round(v)) for v in p)
            cv2.circle(debug, pt, 8, (0, 0, 255), 2)
            cv2.putText(debug, str(i), (pt[0] + 10, pt[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    found = sum(p is not None for p in points)
    return Detection(points, squares, debug, f"thấy {found}/4 điểm" + (f" ({'; '.join(notes)})" if notes else ""))
