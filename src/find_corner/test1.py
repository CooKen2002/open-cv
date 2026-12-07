import sys
from pathlib import Path
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def line_intersection(line1, line2):
    """Tính giao điểm (x, y) của 2 đoạn thẳng [x1, y1, x2, y2]. Trả về None nếu song song."""
    x1, y1, x2, y2 = line1
    x3, y3, x4, y4 = line2

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None

    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return (px, py)


def order_points(pts):
    """Sắp xếp 4 điểm theo thứ tự: trên-trái, trên-phải, dưới-phải, dưới-trái."""
    pts = np.array(pts, dtype="float32")
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)

    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype="float32")


def average_line(lines):
    """Gộp nhiều đoạn thẳng cùng nhóm thành 1 đường thẳng đại diện [x1, y1, x2, y2]."""
    points = []
    for x1, y1, x2, y2 in lines:
        points.append((x1, y1))
        points.append((x2, y2))
    pts = np.array(points, dtype="float32")
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
    vx, vy, x0, y0 = float(vx[0]), float(vy[0]), float(x0[0]), float(y0[0])

    # Kéo dài đường thẳng để dễ cắt nhau
    scale = 2000
    return [x0 - vx * scale, y0 - vy * scale, x0 + vx * scale, y0 + vy * scale]


if __name__ == "__main__":
    img_path = "assets/images/find_corner/test.jpg"
    img = cv2.imread(img_path)
    if img is None or img.size == 0:
        raise FileNotFoundError(f"{img_path} reading failed")

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Dùng Canny để bắt biên đường kẻ rõ hơn ngưỡng nhị phân cứng
    edges = cv2.Canny(blur, 50, 150, apertureSize=3)

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=80,
        minLineLength=80,
        maxLineGap=25,
    )

    left_lines, right_lines, horiz_lines = [], [], []

    if lines is not None:
        for l in lines:
            x1, y1, x2, y2 = l[0]
            dx = x2 - x1
            dy = y2 - y1
            if abs(dx) < 1e-5 and abs(dy) < 1e-5:
                continue

            angle = np.degrees(np.arctan2(dy, dx))  # [-180, 180]
            abs_angle = abs(angle)

            # Đường gần ngang (góc lệch khỏi phương ngang < 20 độ)
            if abs_angle < 20 or abs_angle > 160:
                horiz_lines.append([x1, y1, x2, y2])
            else:
                # Phân loại đường xiên trái / xiên phải theo vị trí x trung bình
                mx = (x1 + x2) / 2.0
                if mx < w * 0.5:
                    left_lines.append([x1, y1, x2, y2])
                else:
                    right_lines.append([x1, y1, x2, y2])

    vis = img.copy()
    corners = []

    if left_lines and right_lines and len(horiz_lines) >= 2:
        l_main = average_line(left_lines)
        r_main = average_line(right_lines)

        # Sắp xếp các đường ngang theo tung độ y trung bình từ trên xuống dưới
        horiz_lines.sort(key=lambda seg: (seg[1] + seg[3]) / 2.0)
        top_h = average_line([horiz_lines[0]])
        bot_h = average_line([horiz_lines[-1]])

        # 4 giao điểm: (trên-trái), (trên-phải), (dưới-phải), (dưới-trái)
        raw_pts = [
            line_intersection(l_main, top_h),
            line_intersection(r_main, top_h),
            line_intersection(r_main, bot_h),
            line_intersection(l_main, bot_h),
        ]

        if all(p is not None for p in raw_pts):
            corners = order_points(raw_pts)
            for idx, (cx, cy) in enumerate(corners):
                pt = (int(round(cx)), int(round(cy)))
                cv2.circle(vis, pt, 7, (0, 0, 255), -1)
                cv2.putText(
                    vis,
                    f"P{idx+1}({pt[0]},{pt[1]})",
                    (pt[0] + 8, pt[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    2,
                )

            cv2.polylines(vis, [corners.astype(np.int32)], isClosed=True, color=(0, 255, 0), thickness=2)
            print("4 corners (TL, TR, BR, BL):\n", corners)

    cv2.imshow("edges", edges)
    cv2.imshow("4_corners", vis)
    cv2.waitKey(0)
    cv2.destroyAllWindows()