"""
Detect tự động 4 góc (sub-pixel) của các ô chữ nhật đen trên ảnh, không cần chọn ROI bằng tay.

Ý tưởng (khác corner_test.py: không giao các đoạn thẳng + heuristic trên patch):
    1. Blur mạnh để hoa văn dithering của ô đen thành một mảng xám đều, rồi threshold Otsu.
    2. Close + open để lấp lỗ và bỏ các nét mảnh (khe gạch, bánh xe...).
    3. Lọc contour theo diện tích, độ "chữ nhật" (rectangularity) và solidity.
    4. Lấy xấp xỉ tứ giác ban đầu, sau đó FIT ĐƯỜNG THẲNG cho từng cạnh từ các điểm contour
       (bỏ phần gần góc), rồi giao 2 đường kề nhau -> góc sub-pixel.
       Vì fit trên cả cạnh nên không bị lệch do blur bo tròn góc.

Dùng:
    Sửa IMAGE_PATH / THRESH / OUT_DIR / SHOW / USE_GUI ở đầu file rồi chạy:
    python detect_black_rect_corners.py

    USE_GUI = True : mở cửa sổ, click 4 điểm quanh một hoặc nhiều ô đen (ROI), script detect mọi ô trong vùng đó.
                     Phím: z = undo | r = reset | Enter/Space = chạy lại | s = lưu kết quả hiện tại | q = thoát
                     Thanh "thresh": 0 = Otsu tự động, kéo để ép ngưỡng (ROI tự detect lại).
    USE_GUI = False: tự tìm tất cả ô đen trên cả ảnh.

Dùng trong code khác:
    from detect_black_rect_corners import detect_black_rect_corners
    rects, mask = detect_black_rect_corners(img)   # rects: list (4, 2) float, thứ tự TL, TR, BR, BL
"""
import json
from pathlib import Path

import cv2
import numpy as np

# --- Cấu hình ---------------------------------------------------------------
IMAGE_PATH = "assets/images/find_corner/two_black_rec_2.jpg"
THRESH = None        # None = tự chọn bằng Otsu; hoặc ép một số (vd 140) nếu Otsu chọn sai
OUT_DIR = "results"  # nơi lưu ảnh kết quả, mask và json
SHOW = True          # (chế độ tự động) True: mở cửa sổ hiển thị kết quả
USE_GUI = True      # True: chọn ROI bằng chuột rồi detect trong vùng đó; False: tự động toàn ảnh

MAX_REC = 5

# ----------------------------------------------------------------------------
# Tiện ích hình học
# ----------------------------------------------------------------------------
def order_corners(pts: np.ndarray) -> np.ndarray:
    """Sắp xếp 4 điểm theo thứ tự TL, TR, BR, BL (ổn với tứ giác phối cảnh)."""
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    s = pts.sum(axis=1)          # x + y
    d = pts[:, 1] - pts[:, 0]    # y - x
    tl, br = pts[np.argmin(s)], pts[np.argmax(s)]
    tr, bl = pts[np.argmin(d)], pts[np.argmax(d)]
    return np.array([tl, tr, br, bl], dtype=np.float64)


def intersect_lines(l1, l2):
    """Giao điểm của 2 đường thẳng dạng (vx, vy, x0, y0) từ cv2.fitLine."""
    vx1, vy1, x1, y1 = l1
    vx2, vy2, x2, y2 = l2
    a = np.array([[vx1, -vx2], [vy1, -vy2]], dtype=np.float64)
    if abs(np.linalg.det(a)) < 1e-9:
        return None
    t, _ = np.linalg.solve(a, np.array([x2 - x1, y2 - y1], dtype=np.float64))
    return np.array([x1 + t * vx1, y1 + t * vy1], dtype=np.float64)


def point_segment_dist(pts: np.ndarray, a: np.ndarray, b: np.ndarray):
    """Khoảng cách từ mảng điểm tới đoạn ab, trả về (dist, t) với t là tham số chiếu trong [0, 1]."""
    ab = b - a
    t = np.clip(((pts - a) @ ab) / max(float(ab @ ab), 1e-9), 0.0, 1.0)
    proj = a + t[:, None] * ab
    return np.linalg.norm(pts - proj, axis=1), t


# ----------------------------------------------------------------------------
# Tách vùng đen
# ----------------------------------------------------------------------------
def segment_dark(gray: np.ndarray, thresh: int | None = None, blur_ksize: int = 15,
                 close_ksize: int = 9, open_ksize: int = 9,
                 roi_mask: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """
    Trả về (mask nhị phân 0/255 của vùng tối, ngưỡng đã dùng).
    Nếu có roi_mask thì Otsu chỉ tính trên các pixel trong ROI và mask bị cắt theo ROI.
    """
    k = blur_ksize | 1  # ép về số lẻ
    blur = cv2.GaussianBlur(gray, (k, k), 0)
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
    _, mask = cv2.threshold(blur, t, 255, cv2.THRESH_BINARY_INV)
    if roi_mask is not None:
        mask = cv2.bitwise_and(mask, roi_mask)

    kc = cv2.getStructuringElement(cv2.MORPH_RECT, (close_ksize, close_ksize))
    ko = cv2.getStructuringElement(cv2.MORPH_RECT, (open_ksize, open_ksize))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kc)   # lấp lỗ do hoa văn
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ko)    # bỏ nét mảnh (khe gạch...)
    return mask, float(t)


# ----------------------------------------------------------------------------
# Tìm tứ giác + tinh chỉnh góc
# ----------------------------------------------------------------------------
def approx_quad(cnt: np.ndarray) -> np.ndarray | None:
    """Xấp xỉ contour thành đúng 4 đỉnh bằng cách tăng dần epsilon."""
    peri = cv2.arcLength(cnt, True)
    for eps in np.linspace(0.005, 0.08, 40):
        approx = cv2.approxPolyDP(cnt, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float64)
        if len(approx) < 4:
            break
    hull = cv2.convexHull(cnt)  # dự phòng: lấy hộp xoay nhỏ nhất
    box = cv2.boxPoints(cv2.minAreaRect(hull))
    return box.astype(np.float64) if box is not None else None


def refine_quad_by_line_fit(contour_pts: np.ndarray, quad: np.ndarray,
                            corner_margin: float = 0.12, iters: int = 2) -> np.ndarray:
    """
    Fit đường thẳng cho 4 cạnh từ các điểm contour rồi giao các cạnh kề nhau.
    corner_margin: bỏ phần đầu/cuối mỗi cạnh (tỉ lệ) để không lấy điểm bị bo tròn gần góc.
    """
    quad = order_corners(quad)
    for _ in range(iters):
        lines = []
        for i in range(4):
            a, b = quad[i], quad[(i + 1) % 4]
            side_len = np.linalg.norm(b - a)
            tol = max(3.0, 0.03 * side_len)
            dist, t = point_segment_dist(contour_pts, a, b)
            sel = (dist < tol) & (t > corner_margin) & (t < 1.0 - corner_margin)
            pts = contour_pts[sel]
            if len(pts) < 8:
                return quad
            line = cv2.fitLine(pts.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            lines.append(line)

        new_quad = []
        for i in range(4):
            p = intersect_lines(lines[i - 1], lines[i])  # giao cạnh (i-1) và cạnh i = đỉnh i
            if p is None:
                return quad
            new_quad.append(p)
        quad = np.array(new_quad, dtype=np.float64)
    return quad


def detect_black_rect_corners(
    img: np.ndarray,
    thresh: int | None = None,
    min_area: float = 1500.0,
    max_area_ratio: float = 0.5,
    min_rectangularity: float = 0.9,
    min_solidity: float = 0.9,
    max_rects: int | None = None,
    roi=None,
):
    """
    Detect các ô chữ nhật đen. Trả về (rects, mask):
        rects: list các mảng (4, 2) float64, thứ tự TL, TR, BR, BL, sắp theo x từ trái sang phải.
        mask : mask vùng đen sau xử lý.
    roi: danh sách các điểm (x, y) của đa giác ROI; nếu có thì chỉ detect bên trong vùng đó.
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    roi_mask = None
    if roi is not None:
        roi_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(roi_mask, [np.array(roi, dtype=np.int32).reshape(-1, 1, 2)], 255)
    mask, _ = segment_dark(gray, thresh=thresh, roi_mask=roi_mask)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    rects = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area_ratio * h * w:
            continue

        hull_area = cv2.contourArea(cv2.convexHull(cnt))
        if hull_area <= 0 or area / hull_area < min_solidity:
            continue

        quad0 = approx_quad(cnt)
        if quad0 is None:
            continue
        # độ "chữ nhật": contour phải lấp đầy gần hết tứ giác xấp xỉ (đúng cả khi bị méo phối cảnh)
        quad_area = cv2.contourArea(quad0.astype(np.float32).reshape(-1, 1, 2))
        if quad_area <= 0 or area / quad_area < min_rectangularity:
            continue
        rw, rh = cv2.minAreaRect(cnt)[1]
        quad = refine_quad_by_line_fit(cnt.reshape(-1, 2).astype(np.float64), quad0)

        # bỏ kết quả nếu góc tinh chỉnh lệch quá xa so với xấp xỉ ban đầu
        if np.max(np.linalg.norm(order_corners(quad0) - quad, axis=1)) > 0.1 * max(rw, rh):
            quad = order_corners(quad0)
        if not cv2.isContourConvex(quad.astype(np.float32).reshape(-1, 1, 2)):
            continue
        rects.append(quad)

    rects.sort(key=lambda q: q[:, 0].mean())
    if max_rects is not None:
        rects = sorted(rects, key=lambda q: -cv2.contourArea(q.astype(np.float32)))[:max_rects]
        rects.sort(key=lambda q: q[:, 0].mean())
    return rects, mask


# ----------------------------------------------------------------------------
# Vẽ + lưu kết quả
# ----------------------------------------------------------------------------
def draw_result(img: np.ndarray, rects) -> np.ndarray:
    vis = img.copy()
    names = ("TL", "TR", "BR", "BL")
    for r, quad in enumerate(rects):
        poly = np.round(quad).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [poly], True, (255, 180, 0), 1, cv2.LINE_AA)
        for name, (x, y) in zip(names, quad):
            # shift=4 -> vẽ vòng tròn ở toạ độ sub-pixel (1/16 px)
            cv2.circle(vis, (int(round(x * 16)), int(round(y * 16))), 3 * 16, (0, 0, 255), -1,
                       cv2.LINE_AA, 4)
            cv2.putText(vis, f"R{r}-{name} ({x:.1f},{y:.1f})", (int(x) + 8, int(y) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1, cv2.LINE_AA)
    return vis


class FourPointSelectorGUI:
    """Click 4 điểm quanh một hoặc nhiều ô đen (ROI) rồi detect góc của mọi ô trong vùng đã chọn."""

    TRACKBAR = "thresh (0=Otsu)"
    NAMES = ("TL", "TR", "BR", "BL")

    def __init__(self, img: np.ndarray, window_name: str = "Select 4 Points",
                 out_dir: str = OUT_DIR, stem: str = "image"):
        self.img = img
        self.window_name = window_name
        self.out_dir = out_dir
        self.stem = stem
        self.points: list[tuple[int, int]] = []
        self.thresh = int(THRESH or 0)          # 0 = Otsu tự động
        self.rects: list[np.ndarray] = []       # các ô detect được ở lần chạy gần nhất, mỗi ô (4, 2)
        self.mask: np.ndarray | None = None
        self.saved: list[np.ndarray] = []       # tất cả ô đã lưu bằng phím 's'
        self.should_detect = False

    # --- sự kiện -----------------------------------------------------------
    def _mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(self.points) < 4:
            self.points.append((int(x), int(y)))
            if len(self.points) == 4:
                self.should_detect = True

    def _on_trackbar(self, val):
        self.thresh = int(val)
        if len(self.points) == 4:
            self.should_detect = True

    # --- xử lý -------------------------------------------------------------
    def _detect(self):
        rects, mask = detect_black_rect_corners(
            self.img, thresh=self.thresh or None, roi=self.points)
        self.mask = mask
        self.rects = rects
        print(f"4 ROI points: {self.points}")
        print(f"Found {len(rects)} black rectangle(s) in ROI")
        if not rects:
            print("Không thấy ô đen trong ROI: thử vẽ ROI rộng hơn (gồm cả viền giấy trắng) "
                  "hoặc kéo thanh thresh.")
        for r, quad in enumerate(rects):
            for name, (x, y) in zip(self.NAMES, quad):
                print(f"R{r}-{name}: ({x:.2f}, {y:.2f})")
        cv2.imshow("black_mask_in_roi", mask)

    def _save(self):
        if not self.rects:
            print("Chưa có kết quả để lưu.")
            return
        self.saved.extend(self.rects)
        out = Path(self.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / f"{self.stem}_roi_corners.png"), draw_result(self.img, self.saved))
        with open(out / f"{self.stem}_roi_corners.json", "w", encoding="utf-8") as f:
            json.dump({"order": list(self.NAMES), "rects": [q.tolist() for q in self.saved]},
                      f, indent=2)
        print(f"Saved {len(self.rects)} rect(s), total {len(self.saved)} -> {out}")
        self.points.clear()
        self.rects = []

    # --- vẽ ----------------------------------------------------------------
    def _render(self) -> np.ndarray:
        canvas = draw_result(self.img, self.saved + self.rects)

        for idx, (px, py) in enumerate(self.points):
            cv2.circle(canvas, (px, py), 6, (0, 255, 255), -1)
            cv2.circle(canvas, (px, py), 9, (0, 0, 255), 2)
            cv2.putText(canvas, f"P{idx + 1}({px},{py})", (px + 10, py - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        if len(self.points) >= 2:
            pts_arr = np.array(self.points, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [pts_arr], isClosed=len(self.points) == 4,
                          color=(0, 200, 0), thickness=2, lineType=cv2.LINE_AA)

        help_text = "Click: 4 pts quanh cac o den | z: undo | r: reset | Enter: run | s: save | q: quit"
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (25, 25, 25), -1)
        cv2.putText(canvas, help_text, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                    (255, 255, 255), 1, cv2.LINE_AA)
        return canvas

    def run(self):
        cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.window_name, self._mouse_callback)
        cv2.createTrackbar(self.TRACKBAR, self.window_name, self.thresh, 255, self._on_trackbar)

        while True:
            if self.should_detect and len(self.points) == 4:
                self.should_detect = False
                self._detect()
            cv2.imshow(self.window_name, self._render())

            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key in (ord("z"), ord("u")):
                if self.points:
                    self.points.pop()
                self.rects = []
            elif key == ord("r"):
                self.points.clear()
                self.rects = []
            elif key in (13, 32):
                if len(self.points) == 4:
                    self.should_detect = True
            elif key == ord("s"):
                self._save()

        cv2.destroyAllWindows()


def main(image_path: str = IMAGE_PATH, thresh: int | None = THRESH,
         out_dir: str = OUT_DIR, show: bool = SHOW, use_gui: bool = USE_GUI):
    img = cv2.imread(image_path)
    if img is None or img.size == 0:
        raise FileNotFoundError(f"{image_path} reading failed")

    if use_gui:
        FourPointSelectorGUI(img, out_dir=out_dir, stem=Path(image_path).stem).run()
        return

    rects, mask = detect_black_rect_corners(img, thresh=thresh, max_rects=MAX_REC)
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