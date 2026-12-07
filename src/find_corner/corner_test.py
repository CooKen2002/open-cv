import sys
from pathlib import Path
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.save_data import save_to_txt

def extract_black_square_corners(
    contours,
    black_mask: np.ndarray,
    min_area: float = 25.0,
    max_area: float = 15000.0,
    epsilon_ratio: float = 0.02,
    radius: int = 5,
    min_quad_black_ratio: float = 0.25,
    angle_min: float = 35.0,
    angle_max: float = 145.0,
):
    """
    Trích xuất các đỉnh thực sự thuộc biên các ô vuông/chữ nhật đen.
    """
    h, w = black_mask.shape[:2]
    candidates = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue

        peri = cv2.arcLength(cnt, closed=True)
        approx = cv2.approxPolyDP(cnt, max(1.0, epsilon_ratio * peri), closed=True)
        pts = approx.reshape(-1, 2)
        n = len(pts)
        if n < 3:
            continue

        for i in range(n):
            p_prev = pts[(i - 1) % n]
            p_curr = pts[i]
            p_next = pts[(i + 1) % n]

            v1 = p_prev - p_curr
            v2 = p_next - p_curr
            n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
            if n1 < 4.0 or n2 < 4.0:
                continue

            cos_theta = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
            corner_angle = float(np.degrees(np.arccos(cos_theta)))
            if not (angle_min <= corner_angle <= angle_max):
                continue

            cx, cy = int(round(p_curr[0])), int(round(p_curr[1]))
            x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
            y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
            if (x1 - x0) < 3 or (y1 - y0) < 3:
                continue

            patch = black_mask[y0:y1, x0:x1] > 0
            total_ratio = float(np.mean(patch))
            if not (0.08 <= total_ratio <= 0.92):
                continue

            rel_x = int(np.clip(cx - x0, 1, patch.shape[1] - 1))
            rel_y = int(np.clip(cy - y0, 1, patch.shape[0] - 1))
            quads = [
                patch[:rel_y, :rel_x],
                patch[:rel_y, rel_x:],
                patch[rel_y:, :rel_x],
                patch[rel_y:, rel_x:],
            ]
            quad_ratios = [float(np.mean(q)) for q in quads if q.size > 0]
            if quad_ratios and max(quad_ratios) >= min_quad_black_ratio:
                candidates.append((float(p_curr[0]), float(p_curr[1])))

    return merge_nearby_points(candidates, merge_dist=6.0)

def extract_segments_from_contours(
    contours,
    min_area: float = 20.0,
    epsilon_ratio: float = 0.008,
    min_len: float = 25.0,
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


def is_point_inside_poly(pt, poly_pts, pad: float = 0.0) -> bool:
    """Kiểm tra điểm (x, y) có nằm bên trong hoặc trên biên đa giác 4 điểm không."""
    if len(poly_pts) < 3:
        return False
    contour = np.array(poly_pts, dtype=np.float32).reshape((-1, 1, 2))
    dist = cv2.pointPolygonTest(contour, (float(pt[0]), float(pt[1])), measureDist=True)
    return dist >= -pad


def is_black_square_corner(
    pt: tuple[float, float],
    black_mask: np.ndarray,
    ang1: float,
    ang2: float,
    radius: int = 6,
    min_black_ratio: float = 0.08,
    max_black_ratio: float = 0.95,
    min_quad_black_ratio: float = 0.25,
    angle_min: float = 35.0,
    angle_max: float = 145.0,
) -> bool:
    diff = angle_diff_deg(ang1, ang2)
    if not (angle_min <= diff <= angle_max):
        return False

    h, w = black_mask.shape[:2]
    cx, cy = int(round(pt[0])), int(round(pt[1]))

    x0 = max(0, cx - radius)
    x1 = min(w, cx + radius + 1)
    y0 = max(0, cy - radius)
    y1 = min(h, cy + radius + 1)

    if (x1 - x0) < 3 or (y1 - y0) < 3:
        return False

    patch = black_mask[y0:y1, x0:x1] > 0
    total_ratio = float(np.mean(patch))
    if not (min_black_ratio <= total_ratio <= max_black_ratio):
        return False

    rel_x = int(np.clip(cx - x0, 1, patch.shape[1] - 1))
    rel_y = int(np.clip(cy - y0, 1, patch.shape[0] - 1))

    quadrants = [
        patch[:rel_y, :rel_x],
        patch[:rel_y, rel_x:],
        patch[rel_y:, :rel_x],
        patch[rel_y:, rel_x:],
    ]
    quad_ratios = [float(np.mean(q)) for q in quadrants if q.size > 0]
    if not quad_ratios:
        return False

    return max(quad_ratios) >= min_quad_black_ratio

def detect_corners_in_roi(img, roi_pts, thresh_val: int = 125, pad_inside: float = 5.0):
    """
    Detect các góc của ô vuông đen nằm trong vùng tứ giác roi_pts (4 điểm).
    Trả về (vis_img, black_mask_roi, corners).
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Mask vùng đen (pixel tối < thresh_val => 255)
    _, black_mask = cv2.threshold(blur, thresh_val, 255, cv2.THRESH_BINARY_INV)

    # Tạo mask chỉ giữ lại vùng bên trong 4 điểm đã chọn
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    poly = np.array(roi_pts, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(roi_mask, [poly], 255)
    black_roi = cv2.bitwise_and(black_mask, black_mask, mask=roi_mask)

    contours, hierarchy = cv2.findContours(
        black_roi, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )
    save_to_txt((roi_pts, len(contours), hierarchy), "results/test_roi.txt")

    segments = extract_segments_from_contours(
        contours,
        min_area=20.0,
        epsilon_ratio=0.008,
        min_len=20.0,
    )

    vis = img.copy()
    cv2.polylines(vis, [poly], isClosed=True, color=(255, 180, 0), thickness=2, lineType=cv2.LINE_AA)

    # for x1, y1, x2, y2, _ in segments:
    #     cv2.line(
    #         vis,
    #         (int(round(x1)), int(round(y1))),
    #         (int(round(x2)), int(round(y2))),
    #         (0, 255, 0),
    #         1,
    #         cv2.LINE_AA,
    #     )

    raw_intersections = []
    n_seg = len(segments)
    for i in range(n_seg):
        for j in range(i + 1, n_seg):
            s1, s2 = segments[i], segments[j]
            pt = intersect_infinite_lines(s1, s2)
            if pt is None:
                continue

            ix, iy = pt
            if not (0 <= ix <= w and 0 <= iy <= h):
                continue
            if not is_point_inside_poly((ix, iy), roi_pts, pad=pad_inside):
                continue

            # Chỉ giữ nếu là góc của ô vuông/chữ nhật đen
            if is_black_square_corner(
                (ix, iy),
                black_mask=black_roi,
                ang1=s1[4],
                ang2=s2[4],
                radius=12,
                min_black_ratio=0.15,
                max_black_ratio=0.90,
                min_quad_black_ratio=0.45,
                angle_min=55.0,
                angle_max=125.0,
            ):
                raw_intersections.append((ix, iy))

    corners = [
        pt for pt in extract_black_square_corners(contours, black_roi, radius=5)
        if is_point_inside_poly(pt, roi_pts, pad=2.0)
    ]

    for idx, (cx_f, cy_f) in enumerate(corners):
        cx, cy = int(round(cx_f)), int(round(cy_f))
        # cv2.circle(vis, (cx, cy), 6, (0, 0, 255), -1)
        cv2.circle(vis, (cx, cy), 2, (0, 255, 255), -1)
        # cv2.putText(
        #     vis,
        #     f"SQ{idx + 1}({cx},{cy})",
        #     (cx + 8, cy - 6),
        #     cv2.FONT_HERSHEY_SIMPLEX,
        #     0.5,
        #     (0, 255, 255),
        #     1,
        #     cv2.LINE_AA,
        # )
        print(f"SQ{idx + 1}({cx},{cy})\n")
    print(f"Segments: {len(segments)} | Raw intersections: {len(raw_intersections)}")
    return vis, black_roi, corners


class FourPointSelectorGUI:
    """GUI chọn 4 điểm trên ảnh bằng chuột và detect góc ô vuông đen trong vùng đó."""

    def __init__(self, img: np.ndarray, window_name: str = "Select 4 Points"):
        self.img = img
        self.window_name = window_name
        self.points: list[tuple[int, int]] = []
        self.should_detect = False
        self.should_exit = False

    def _mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(self.points) < 4:
                self.points.append((int(x), int(y)))
                if len(self.points) == 4:
                    self.should_detect = True

    def _render_selector_view(self) -> np.ndarray:
        canvas = self.img.copy()
        help_text = "Left-Click: 4 pts | z: undo | r: reset | Enter: run | q: quit"
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (25, 25, 25), -1)
        cv2.putText(
            canvas,
            help_text,
            (10, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        for idx, (px, py) in enumerate(self.points):
            cv2.circle(canvas, (px, py), 6, (0, 255, 255), -1)
            cv2.circle(canvas, (px, py), 9, (0, 0, 255), 2)
            cv2.putText(
                canvas,
                f"P{idx + 1}({px},{py})",
                (px + 10, py - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

        if len(self.points) >= 2:
            pts_arr = np.array(self.points, dtype=np.int32).reshape((-1, 1, 2))
            is_closed = len(self.points) == 4
            cv2.polylines(
                canvas,
                [pts_arr],
                isClosed=is_closed,
                color=(255, 180, 0),
                thickness=2,
                lineType=cv2.LINE_AA,
            )

        return canvas

    def run(self):
        cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.window_name, self._mouse_callback)

        while True:
            view = self._render_selector_view()
            cv2.imshow(self.window_name, view)

            if self.should_detect and len(self.points) == 4:
                self.should_detect = False
                vis, black_roi, corners = detect_corners_in_roi(
                    self.img,
                    self.points,
                    thresh_val=167,
                    pad_inside=5.0,
                )
                print(f"4 ROI points: {self.points}")
                print(f"Detected {len(corners)} black-square corners inside ROI:", corners)
                cv2.imshow("black_mask_in_roi", black_roi)
                cv2.imshow("detected_corners_in_roi", vis)

            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):
                self.should_exit = True
                break
            elif key in (ord("z"), ord("u")):
                if self.points:
                    self.points.pop()
            elif key == ord("r"):
                self.points.clear()
            elif key in (13, 32):
                if len(self.points) == 4:
                    self.should_detect = True

        cv2.destroyAllWindows()


if __name__ == "__main__":
    img_path = "assets/images/find_corner/two_black_rec.jpg"
    img = cv2.imread(img_path)
    if img is None or img.size == 0:
        raise FileNotFoundError(f"{img_path} reading failed")

    gui = FourPointSelectorGUI(img, window_name="Select 4 Points")
    gui.run()