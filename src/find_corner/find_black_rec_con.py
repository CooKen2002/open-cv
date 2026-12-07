"""
Detect tự động 4 góc (sub-pixel) của các ô chữ nhật đen trên ảnh.

Pipeline xử lý:
    1. Làm mờ (GaussianBlur) để triệt tiêu hoa văn/nhiễu hạt trên bề mặt ô đen, sau đó nhị phân hóa (Otsu hoặc ngưỡng cố định).
    2. Phép toán hình thái học (Close + Open) để lấp lỗ rỗng bên trong ô và loại bỏ các chi tiết mảnh bên ngoài.
    3. Trích xuất contour và lọc theo diện tích, độ đặc (solidity) và độ vuông vức (rectangularity).
    4. Xấp xỉ đa giác 4 đỉnh ban đầu, sau đó dùng hồi quy tuyến tính (cv2.fitLine) trên từng cạnh
       (loại bỏ vùng bo tròn ở gần góc) và lấy giao điểm các cạnh kề nhau để đạt tọa độ sub-pixel.
"""

import json
from pathlib import Path

import cv2
import numpy as np

# --- Cấu hình mặc định ------------------------------------------------------
IMAGE_PATH = "assets/images/find_corner/two_black_rec_2.jpg"
THRESH = None        # None = tự chọn bằng Otsu; hoặc số nguyên 1..255 để ép ngưỡng
OUT_DIR = "results"  # Thư mục xuất ảnh kết quả, mask và file tọa độ JSON
SHOW = True          # (Chế độ tự động) True: hiển thị cửa sổ kết quả
USE_GUI = True       # True: mở GUI chọn ROI & chỉnh tham số; False: chạy tự động toàn ảnh
MAX_REC = 5          # Số lượng ô đen tối đa giữ lại ở chế độ tự động


# ----------------------------------------------------------------------------
# 1. Tiện ích hình học
# ----------------------------------------------------------------------------
def order_corners(pts: np.ndarray) -> np.ndarray:
    """Sắp xếp 4 điểm bất kỳ theo thứ tự chuẩn: Top-Left, Top-Right, Bottom-Right, Bottom-Left."""
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    s = pts.sum(axis=1)        # x + y: nhỏ nhất là TL, lớn nhất là BR
    d = pts[:, 1] - pts[:, 0]  # y - x: nhỏ nhất là TR, lớn nhất là BL
    tl, br = pts[np.argmin(s)], pts[np.argmax(s)]
    tr, bl = pts[np.argmin(d)], pts[np.argmax(d)]
    return np.array([tl, tr, br, bl], dtype=np.float64)


def intersect_lines(l1: np.ndarray, l2: np.ndarray) -> np.ndarray | None:
    """Tính giao điểm của 2 đường thẳng có dạng vector (vx, vy, x0, y0) trả về từ cv2.fitLine."""
    vx1, vy1, x1, y1 = l1
    vx2, vy2, x2, y2 = l2
    # Giải hệ phương trình tham số: P1 + t*V1 = P2 + s*V2
    a = np.array([[vx1, -vx2], [vy1, -vy2]], dtype=np.float64)
    if abs(np.linalg.det(a)) < 1e-9:  # Hai đường thẳng song song hoặc trùng nhau
        return None
    t, _ = np.linalg.solve(a, np.array([x2 - x1, y2 - y1], dtype=np.float64))
    return np.array([x1 + t * vx1, y1 + t * vy1], dtype=np.float64)


def point_segment_dist(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Tính khoảng cách vuông góc từ tập điểm `pts` tới đoạn thẳng AB.
    Trả về: (mảng khoảng cách, mảng tham số hình chiếu t nằm trong [0, 1]).
    """
    ab = b - a
    # Chiếu vector AP lên AB và chuẩn hóa về đoạn [0, 1]
    t = np.clip(((pts - a) @ ab) / max(float(ab @ ab), 1e-9), 0.0, 1.0)
    proj = a + t[:, None] * ab
    return np.linalg.norm(pts - proj, axis=1), t


# ----------------------------------------------------------------------------
# 2. Phân đoạn vùng tối (Segmentation)
# ----------------------------------------------------------------------------
def segment_dark(
    gray: np.ndarray,
    thresh: int | None = None,
    blur_ksize: int = 15,
    close_ksize: int = 9,
    open_ksize: int = 9,
    roi_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """
    Tách vùng màu đen thành mask nhị phân (0/255).
    Nếu truyền vào `roi_mask`, ngưỡng Otsu chỉ được tính toán trên các pixel nằm trong ROI.
    """
    # Ép kích thước các kernel về số lẻ >= 1 để tránh lệch tâm pixel khi lọc
    k_blur = max(1, int(blur_ksize) | 1)
    k_close = max(1, int(close_ksize) | 1)
    k_open = max(1, int(open_ksize) | 1)

    blur = cv2.GaussianBlur(gray, (k_blur, k_blur), 0)

    # Xác định ngưỡng nhị phân hóa
    if thresh is None:
        if roi_mask is not None:
            vals = blur[roi_mask > 0].reshape(-1, 1)
            if vals.size == 0:
                return np.zeros_like(gray), 0.0
            t, _ = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        else:
            t, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    else:
        t = float(thresh)

    # Tạo mask nhị phân (vùng tối mang giá trị 255) và giới hạn trong ROI nếu có
    _, mask = cv2.threshold(blur, t, 255, cv2.THRESH_BINARY_INV)
    if roi_mask is not None:
        mask = cv2.bitwise_and(mask, roi_mask)

    # Xử lý hình thái học làm sạch mask
    kc = cv2.getStructuringElement(cv2.MORPH_RECT, (k_close, k_close))
    ko = cv2.getStructuringElement(cv2.MORPH_RECT, (k_open, k_open))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kc)  # Lấp các lỗ trắng nhỏ bên trong ô đen
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ko)   # Xóa các vệt nhiễu/nét mảnh bên ngoài
    return mask, float(t)


# ----------------------------------------------------------------------------
# 3. Tìm tứ giác & Tinh chỉnh góc Sub-pixel
# ----------------------------------------------------------------------------
def approx_quad(cnt: np.ndarray) -> np.ndarray | None:
    """Xấp xỉ đường viền (contour) thành đa giác đúng 4 đỉnh bằng cách tăng dần sai số epsilon."""
    peri = cv2.arcLength(cnt, True)
    for eps in np.linspace(0.005, 0.08, 40):
        approx = cv2.approxPolyDP(cnt, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float64)
        if len(approx) < 4:
            break

    # Phương án dự phòng: lấy hình chữ nhật xoay nhỏ nhất bao quanh bao lồi
    hull = cv2.convexHull(cnt)
    box = cv2.boxPoints(cv2.minAreaRect(hull))
    return box.astype(np.float64) if box is not None else None


def refine_quad_by_line_fit(
    contour_pts: np.ndarray,
    quad: np.ndarray,
    corner_margin: float = 0.12,
    iters: int = 2,
) -> np.ndarray:
    """
    Tinh chỉnh tọa độ 4 góc bằng cách fit đường thẳng cho 4 cạnh rồi tìm giao điểm:
    - Lấy các điểm contour nằm dọc theo từng cạnh ban đầu.
    - Bỏ qua đoạn `corner_margin` ở hai đầu mỗi cạnh để tránh phần góc bị bo tròn do GaussianBlur.
    - Dùng chuẩn DIST_HUBER để kháng nhiễu ngoại lai (outliers).
    """
    quad = order_corners(quad)
    for _ in range(iters):
        lines = []
        for i in range(4):
            a, b = quad[i], quad[(i + 1) % 4]
            side_len = np.linalg.norm(b - a)
            tol = max(3.0, 0.03 * side_len)  # Khoảng cách tối đa từ điểm contour tới cạnh

            dist, t = point_segment_dist(contour_pts, a, b)
            sel = (dist < tol) & (t > corner_margin) & (t < 1.0 - corner_margin)
            pts = contour_pts[sel]

            if len(pts) < 8:  # Không đủ điểm tin cậy để fit đường thẳng
                return quad

            line = cv2.fitLine(pts.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            lines.append(line)

        # Giao các cặp cạnh kề nhau để tạo lại 4 đỉnh mới
        new_quad = []
        for i in range(4):
            p = intersect_lines(lines[i - 1], lines[i])
            if p is None:
                return quad
            new_quad.append(p)
        quad = np.array(new_quad, dtype=np.float64)

    return quad


def detect_black_rect_corners(
    img: np.ndarray,
    thresh: int | None = None,
    blur_ksize: int = 15,
    close_ksize: int = 9,
    open_ksize: int = 9,
    min_area: float = 1500.0,
    max_area_ratio: float = 0.5,
    min_rectangularity: float = 0.9,
    min_solidity: float = 0.9,
    corner_margin: float = 0.12,
    max_rects: int | None = None,
    roi: list[tuple[int, int]] | None = None,
) -> tuple[list[np.ndarray], np.ndarray]:
    """
    Hàm chính tìm tọa độ 4 góc của các ô chữ nhật đen.
    Trả về:
        rects: Danh sách mảng (4, 2) float64 theo thứ tự [TL, TR, BR, BL], xếp từ trái sang phải.
        mask : Ảnh nhị phân sau xử lý hình thái học.
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

    # Tạo mask vùng quan tâm (ROI) nếu người dùng chỉ định 4 điểm
    roi_mask = None
    if roi is not None and len(roi) == 4:
        roi_mask = np.zeros((h, w), dtype=np.uint8)
        ordered_roi = order_corners(np.array(roi)).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(roi_mask, [ordered_roi], 255)

    mask, _ = segment_dark(
        gray,
        thresh=thresh,
        blur_ksize=blur_ksize,
        close_ksize=close_ksize,
        open_ksize=open_ksize,
        roi_mask=roi_mask,
    )

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    rects = []

    for cnt in contours:
        # 1. Lọc theo diện tích
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area_ratio * h * w:
            continue

        # 2. Lọc theo độ đặc (Solidity = diện tích contour / diện tích bao lồi) -> loại hình bị khuyết/lõm
        hull_area = cv2.contourArea(cv2.convexHull(cnt))
        if hull_area <= 0 or area / hull_area < min_solidity:
            continue

        # 3. Xấp xỉ 4 đỉnh & kiểm tra độ lấp đầy tứ giác (Rectangularity)
        quad0 = approx_quad(cnt)
        if quad0 is None:
            continue
        quad_area = cv2.contourArea(quad0.astype(np.float32).reshape(-1, 1, 2))
        if quad_area <= 0 or area / quad_area < min_rectangularity:
            continue

        # 4. Tinh chỉnh góc sub-pixel bằng hồi quy cạnh
        rw, rh = cv2.minAreaRect(cnt)[1]
        quad = refine_quad_by_line_fit(
            cnt.reshape(-1, 2).astype(np.float64),
            quad0,
            corner_margin=corner_margin,
        )

        # Kiểm tra an toàn: nếu góc tinh chỉnh bị văng quá xa so với góc gốc (>10% cạnh) thì giữ góc gốc
        if np.max(np.linalg.norm(order_corners(quad0) - quad, axis=1)) > 0.1 * max(rw, rh):
            quad = order_corners(quad0)

        # Đảm bảo tứ giác cuối cùng là đa giác lồi
        if not cv2.isContourConvex(quad.astype(np.float32).reshape(-1, 1, 2)):
            continue

        rects.append(quad)

    # Sắp xếp kết quả theo trục X từ trái sang phải
    rects.sort(key=lambda q: q[:, 0].mean())
    if max_rects is not None:
        rects = sorted(rects, key=lambda q: -cv2.contourArea(q.astype(np.float32)))[:max_rects]
        rects.sort(key=lambda q: q[:, 0].mean())

    return rects, mask


# ----------------------------------------------------------------------------
# 4. Hiển thị trực quan & Giao diện tương tác (GUI)
# ----------------------------------------------------------------------------
def draw_result(img: np.ndarray, rects: list[np.ndarray]) -> np.ndarray:
    """Vẽ khung tứ giác, điểm góc sub-pixel và nhãn tọa độ lên ảnh."""
    vis = img.copy()
    names = ("TL", "TR", "BR", "BL")
    for r, quad in enumerate(rects):
        poly = np.round(quad).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [poly], True, (255, 180, 0), 1, cv2.LINE_AA)
        for name, (x, y) in zip(names, quad):
            # Tham số shift=4 cho phép OpenCV vẽ chính xác tới 1/16 pixel
            cv2.circle(
                vis, (int(round(x * 16)), int(round(y * 16))), 3 * 16,
                (0, 0, 255), -1, cv2.LINE_AA, 4
            )
            cv2.putText(
                vis, f"R{r}-{name} ({x:.1f},{y:.1f})", (int(x) + 8, int(y) - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1, cv2.LINE_AA
            )
    return vis


class FourPointSelectorGUI:
    """
    Giao diện tương tác cho phép chọn 4 điểm bao quanh vùng ROI
    và tinh chỉnh trực tiếp các tham số xử lý ảnh qua thanh trượt (Trackbar).
    """

    NAMES = ("TL", "TR", "BR", "BL")

    def __init__(
        self,
        img: np.ndarray,
        window_name: str = "Select 4 Points",
        out_dir: str = OUT_DIR,
        stem: str = "image",
    ):
        self.img = img
        self.window_name = window_name
        self.ctrl_window = "Parameters"
        self.out_dir = out_dir
        self.stem = stem

        self.points: list[tuple[int, int]] = []
        self.rects: list[np.ndarray] = []
        self.mask: np.ndarray | None = None
        self.saved: list[np.ndarray] = []
        self.should_detect = False

        # Bộ tham số động điều khiển qua Trackbar
        self.params = {
            "thresh": int(THRESH or 0),  # 0 = Otsu tự động
            "blur": 15,                  # Kernel làm mờ (sẽ ép lẻ)
            "close": 9,                  # Kernel lấp lỗ (sẽ ép lẻ)
            "open": 9,                   # Kernel lọc nhiễu mảnh (sẽ ép lẻ)
            "min_area_100": 15,          # Diện tích tối thiểu (x100 px) -> mặc định 1500
            "rect_pct": 90,              # Độ vuông vức tối thiểu (%) -> mặc định 0.90
            "margin_pct": 12,            # Tỉ lệ cắt góc khi fit line (%) -> mặc định 0.12
            "max_rect": 5,
        }

    # --- Callbacks sự kiện chuột & thanh trượt -----------------------------
    def _mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(self.points) < 4:
            self.points.append((int(x), int(y)))
            if len(self.points) == 4:
                self.should_detect = True

    def _make_trackbar_cb(self, key: str, min_val: int = 0):
        """Tạo hàm callback dùng chung cho các thanh trượt tham số."""
        def _callback(val):
            self.params[key] = max(min_val, int(val))
            if len(self.points) == 4:
                self.should_detect = True
        return _callback

    # --- Thực thi Detect & Lưu file ----------------------------------------
    def _detect(self):
        p = self.params
        rects, mask = detect_black_rect_corners(
            self.img,
            thresh=p["thresh"] or None,
            blur_ksize=p["blur"],
            close_ksize=p["close"],
            open_ksize=p["open"],
            min_area=float(p["min_area_100"] * 100),
            min_rectangularity=p["rect_pct"] / 100.0,
            corner_margin=p["margin_pct"] / 100.0,
            max_rects=p["max_rect"],
            roi=self.points,
        )
        self.mask = mask
        self.rects = rects

        print(f"\n--- ROI: {self.points} | Params: {p} ---")
        print(f"Found {len(rects)} black rectangle(s) in ROI")
        if not rects:
            print("Gợi ý: Mở rộng vùng ROI bao gồm cả nền sáng xung quanh hoặc chỉnh lại Thresh/Min Area.")
        for r, quad in enumerate(rects):
            for name, (x, y) in zip(self.NAMES, quad):
                print(f"  R{r}-{name}: ({x:.2f}, {y:.2f})")

        cv2.imshow("black_mask_in_roi", mask)

    def _save(self):
        if not self.rects:
            print("Chưa có kết quả mới để lưu.")
            return
        self.saved.extend(self.rects)
        out = Path(self.out_dir)
        out.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(str(out / f"{self.stem}_roi_corners.png"), draw_result(self.img, self.saved))
        with open(out / f"{self.stem}_roi_corners.json", "w", encoding="utf-8") as f:
            json.dump({"order": list(self.NAMES), "rects": [q.tolist() for q in self.saved]}, f, indent=2)

        print(f"Đã lưu {len(self.rects)} ô (Tổng cộng: {len(self.saved)}) -> {out}")
        self.points.clear()
        self.rects = []

    # --- Vẽ giao diện ------------------------------------------------------
    def _render(self) -> np.ndarray:
        canvas = draw_result(self.img, self.saved + self.rects)

        # Vẽ các điểm ROI đang chọn
        for idx, (px, py) in enumerate(self.points):
            cv2.circle(canvas, (px, py), 6, (0, 255, 255), -1)
            cv2.circle(canvas, (px, py), 9, (0, 0, 255), 2)
            cv2.putText(
                canvas, f"P{idx + 1}({px},{py})", (px + 10, py - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA
            )

        # Nối khung đa giác ROI theo thứ tự chuẩn để hiển thị đúng vùng cắt
        if len(self.points) >= 2:
            pts_draw = (
                order_corners(np.array(self.points)).astype(np.int32)
                if len(self.points) == 4
                else np.array(self.points, dtype=np.int32)
            )
            cv2.polylines(
                canvas, [pts_draw.reshape((-1, 1, 2))],
                isClosed=(len(self.points) == 4),
                color=(0, 200, 0), thickness=2, lineType=cv2.LINE_AA
            )

        # Thanh hướng dẫn phím tắt trên cùng
        help_text = "Click: 4 pts ROI | z: undo | r: reset ROI | c: clear saved | s: save | q: quit"
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (25, 25, 25), -1)
        cv2.putText(
            canvas, help_text, (10, 19), cv2.FONT_HERSHEY_SIMPLEX,
            0.50, (255, 255, 255), 1, cv2.LINE_AA
        )
        return canvas

    def run(self):
        cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.window_name, self._mouse_callback)

        # Tạo cửa sổ bảng điều khiển riêng cho các thanh trượt tham số
        cv2.namedWindow(self.ctrl_window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.ctrl_window, 420, 320)

        trackbars = [
            ("Thresh (0=Otsu)", "thresh", 255, 0),
            ("Blur Ksize", "blur", 51, 1),
            ("Close Ksize", "close", 51, 1),
            ("Open Ksize", "open", 51, 1),
            ("Min Area x100", "min_area_100", 500, 1),
            ("Rect %", "rect_pct", 100, 50),
            ("Corner Margin %", "margin_pct", 35, 0),
            ("Max rect found", "max_rect", 10, 0),
        ]
        for label, key, max_v, min_v in trackbars:
            cv2.createTrackbar(
                label, self.ctrl_window, self.params[key], max_v,
                self._make_trackbar_cb(key, min_v)
            )

        while True:
            if self.should_detect and len(self.points) == 4:
                self.should_detect = False
                self._detect()

            cv2.imshow(self.window_name, self._render())

            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):       # Thoát
                break
            elif key in (ord("z"), ord("u")): # Xóa điểm ROI vừa click
                if self.points:
                    self.points.pop()
                self.rects = []
            elif key == ord("r"):             # Đặt lại 4 điểm ROI hiện tại
                self.points.clear()
                self.rects = []
            elif key == ord("c"):             # Xóa toàn bộ các ô đã lưu trước đó
                self.saved.clear()
                print("Đã xóa danh sách các ô đã lưu.")
            elif key in (13, 32):             # Enter / Space: chạy lại detect
                if len(self.points) == 4:
                    self.should_detect = True
            elif key == ord("s"):             # Lưu kết quả
                self._save()

        cv2.destroyAllWindows()


# ----------------------------------------------------------------------------
# 5. Điểm khởi chạy chương trình
# ----------------------------------------------------------------------------
def main(
    image_path: str = IMAGE_PATH,
    thresh: int | None = THRESH,
    out_dir: str = OUT_DIR,
    show: bool = SHOW,
    use_gui: bool = USE_GUI,
):
    img = cv2.imread(image_path)
    if img is None or img.size == 0:
        raise FileNotFoundError(f"Không thể đọc ảnh từ đường dẫn: {image_path}")

    if use_gui:
        FourPointSelectorGUI(img, out_dir=out_dir, stem=Path(image_path).stem).run()
        return

    # Chế độ chạy tự động trên toàn ảnh
    rects, mask = detect_black_rect_corners(img, thresh=thresh)
    vis = draw_result(img, rects)

    names = ("TL", "TR", "BR", "BL")
    print(f"Found {len(rects)} black rectangle(s)")
    for r, quad in enumerate(rects):
        for name, (x, y) in zip(names, quad):
            print(f"R{r}-{name}: ({x:.2f}, {y:.2f})")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(image_path).stem
    cv2.imwrite(str(out / f"{stem}_corners.png"), vis)
    cv2.imwrite(str(out / f"{stem}_mask.png"), mask)
    with open(out / f"{stem}_corners.json", "w", encoding="utf-8") as f:
        json.dump({"order": list(names), "rects": [q.tolist() for q in rects]}, f, indent=2)

    if show:
        cv2.imshow("mask", mask)
        cv2.imshow("corners", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()