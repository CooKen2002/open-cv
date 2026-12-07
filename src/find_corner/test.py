import sys
from pathlib import Path
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.save_data import save_to_txt


def extract_segments_from_contours(
    contours,
    min_area: float = 20.0,
    epsilon_ratio: float = 0.008,
    min_len: float = 30.0,
):
    """Trích xuất các đoạn thẳng (x1, y1, x2, y2, angle_deg) từ danh sách contours."""
    segments = []
    for cnt in contours:
        peri = cv2.arcLength(cnt, closed=True)
        if cv2.contourArea(cnt) < min_area and peri < min_len:
            continue

        epsilon = max(1.0, epsilon_ratio * peri)
        approx = cv2.approxPolyDP(cnt, epsilon, closed=True)
        pts = approx.reshape(-1, 2)
        if len(pts) < 2:
            continue

        for i in range(len(pts)):
            x1, y1 = float(pts[i][0]), float(pts[i][1])
            x2, y2 = float(pts[(i + 1) % len(pts)][0]), float(pts[(i + 1) % len(pts)][1])
            length = float(np.hypot(x2 - x1, y2 - y1))
            if length >= min_len:
                # Chuẩn hóa góc về [0, 180) để so sánh hướng dễ dàng
                angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180.0)
                segments.append((x1, y1, x2, y2, angle))

    return segments


def intersect_infinite_lines(seg1, seg2):
    """Tính giao điểm (x, y) của 2 đường thẳng đi qua seg1 và seg2."""
    x1, y1, x2, y2, _ = seg1
    x3, y3, x4, y4, _ = seg2

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None

    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return float(px), float(py)


def merge_nearby_points(points, merge_dist: float = 12.0):
    """Gộp các điểm gần nhau thành điểm trung bình của từng cụm."""
    if not points:
        return []

    pts_arr = np.array(points, dtype=np.float32)
    visited = np.zeros(len(pts_arr), dtype=bool)
    merged = []

    for i in range(len(pts_arr)):
        if visited[i]:
            continue
        dists = np.linalg.norm(pts_arr - pts_arr[i], axis=1)
        cluster_mask = (~visited) & (dists <= merge_dist)
        visited[cluster_mask] = True
        cluster_mean = pts_arr[cluster_mask].mean(axis=0)
        merged.append((float(cluster_mean[0]), float(cluster_mean[1])))

    return merged


def angle_diff_deg(a1: float, a2: float) -> float:
    """Khoảng cách góc nhỏ nhất trong [0, 90] độ cho đường không hướng."""
    diff = abs(a1 - a2) % 180.0
    return min(diff, 180.0 - diff)


if __name__ == "__main__":
    img_path = "assets/images/find_corner/test_paint.jpg"
    img = cv2.imread(img_path)
    if img is None or img.size == 0:
        raise FileNotFoundError(f"{img_path} reading failed")

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Ngưỡng nhị phân: cân nhắc dùng Otsu hoặc tinh chỉnh ngưỡng tùy ảnh
    _, thresh = cv2.threshold(blur, 167, 255, cv2.THRESH_BINARY)

    contours, hierarchy = cv2.findContours(
        thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )
    save_to_txt((contours, hierarchy), "results/test.txt")

    contour_vis = img.copy()
    cv2.drawContours(contour_vis, contours, -1, (0, 255, 0), 2)

    # 1. Trích xuất đoạn thẳng từ contours
    segments = extract_segments_from_contours(
        contours,
        min_area=15.0,
        epsilon_ratio=0.008,
        min_len=30.0,
    )

    vis = img.copy()
    for x1, y1, x2, y2, _ in segments:
        cv2.line(
            vis,
            (int(round(x1)), int(round(y1))),
            (int(round(x2)), int(round(y2))),
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    # 2. Tìm giao điểm giữa các cặp đoạn thẳng không gần song song
    margin = 50.0
    raw_intersections = []
    n_seg = len(segments)
    for i in range(n_seg):
        for j in range(i + 1, n_seg):
            if angle_diff_deg(segments[i][4], segments[j][4]) < 10.0:
                continue

            pt = intersect_infinite_lines(segments[i], segments[j])
            if pt is None:
                continue

            ix, iy = pt
            if -margin <= ix <= w + margin and -margin <= iy <= h + margin:
                raw_intersections.append((ix, iy))

    # 3. Gộp giao điểm gần nhau theo cụm
    merged_pts = merge_nearby_points(raw_intersections, merge_dist=12.0)

    # 4. Vẽ giao điểm và tọa độ
    for idx, (ix, iy) in enumerate(merged_pts):
        cx, cy = int(round(ix)), int(round(iy))
        cv2.circle(vis, (cx, cy), 6, (0, 0, 255), -1)
        cv2.circle(vis, (cx, cy), 10, (0, 255, 255), 1)
        cv2.putText(
            vis,
            f"{idx + 1}: ({cx},{cy})",
            (cx + 8, cy - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    print(f"Số đoạn thẳng: {len(segments)} | Số giao điểm sau gộp: {len(merged_pts)}")
    cv2.imshow("gray", gray)
    cv2.imshow("thresh", thresh)
    cv2.imshow("contour", contour_vis)
    cv2.imshow("contours_and_intersections", vis)

    cv2.waitKey(0)
    cv2.destroyAllWindows()