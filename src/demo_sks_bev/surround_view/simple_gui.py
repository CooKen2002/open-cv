import cv2
import numpy as np


def fit_to_screen(image, max_w=1280, max_h=720):
    """Thu nhỏ ảnh (giữ tỉ lệ) để vừa màn hình."""
    h, w = image.shape[:2]
    s = min(max_w / w, max_h / h, 1.0)
    if s >= 1.0:
        return image
    return cv2.resize(image, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def display_image(window_title, image, wait=True, max_w=1280, max_h=720):
    """
    Hiện ảnh (tự thu nhỏ cho vừa màn hình).
    Trả về True nếu nhấn Enter/Space (xác nhận), False nếu nhấn q/Esc hoặc đóng cửa sổ.
    Khi wait=False chỉ hiện ảnh và trả về True ngay (trừ khi nhấn q/Esc).
    """
    cv2.namedWindow(window_title, cv2.WINDOW_AUTOSIZE)
    cv2.imshow(window_title, fit_to_screen(image, max_w, max_h))
    if not wait:
        key = cv2.waitKey(1) & 0xFF
        return key not in (ord("q"), 27)

    while True:
        key = cv2.waitKey(30) & 0xFF
        if key in (13, 32):
            return True
        if key in (ord("q"), 27):
            return False
        if cv2.getWindowProperty(window_title, cv2.WND_PROP_VISIBLE) < 1:
            return False


class PointSelector(object):
    """
    GUI chọn 4 điểm trên ảnh.
    - Click trái: thêm điểm (tối đa `max_points`), click gần điểm có sẵn rồi kéo để di chuyển.
    - d: xoá điểm cuối, r: chọn lại từ đầu.
    - Enter/Space: xác nhận, q/Esc: huỷ.
    `on_change(points)` được gọi mỗi khi điểm thay đổi (dùng để preview realtime).
    Toạ độ điểm luôn tính theo ảnh gốc, kể cả khi ảnh hiển thị đã bị thu nhỏ.
    """

    POINT_COLOR = (0, 0, 255)
    ACTIVE_COLOR = (0, 255, 255)
    LINE_COLOR = (0, 255, 0)
    FILL_COLOR = (0, 255, 255)

    def __init__(self, image, title="PointSelector", max_points=4, on_change=None,
                 initial_points=None, hit_radius=15, max_w=1280, max_h=720):
        self.image = image
        self.title = title
        self.max_points = max_points
        self.on_change = on_change
        self.hit_radius = hit_radius
        self.keypoints = [tuple(map(int, p)) for p in (initial_points or [])][:max_points]
        self.drag_idx = None

        h, w = image.shape[:2]
        self.scale = min(max_w / w, max_h / h, 1.0)

    # ---------------- toạ độ ----------------
    def _to_image(self, x, y):
        return int(round(x / self.scale)), int(round(y / self.scale))

    def _nearest(self, x, y):
        best, best_d = None, self.hit_radius / self.scale
        for i, (px, py) in enumerate(self.keypoints):
            d = np.hypot(x - px, y - py)
            if d <= best_d:
                best, best_d = i, d
        return best

    # ---------------- vẽ ----------------
    def draw_image(self):
        canvas = self.image.copy()
        thick = max(1, int(round(2 / self.scale)))
        radius = max(3, int(round(6 / self.scale)))
        font_scale = 0.6 / self.scale

        if len(self.keypoints) > 2:
            hull = cv2.convexHull(np.int32(self.keypoints).reshape(-1, 2))
            overlay = canvas.copy()
            cv2.fillConvexPoly(overlay, hull, self.FILL_COLOR)
            cv2.addWeighted(overlay, 0.3, canvas, 0.7, 0, canvas)
        if len(self.keypoints) >= 2:
            poly = np.int32(self.keypoints).reshape(-1, 1, 2)
            cv2.polylines(canvas, [poly], len(self.keypoints) == self.max_points,
                          self.LINE_COLOR, thick)

        for i, pt in enumerate(self.keypoints):
            color = self.ACTIVE_COLOR if i == self.drag_idx else self.POINT_COLOR
            cv2.circle(canvas, pt, radius, color, -1)
            cv2.putText(canvas, str(i), (pt[0] + radius, pt[1] - radius),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thick)

        if self.scale < 1.0:
            canvas = cv2.resize(canvas, None, fx=self.scale, fy=self.scale,
                                interpolation=cv2.INTER_AREA)
        hint = f"{len(self.keypoints)}/{self.max_points} | keo tha | d: xoa | r: lam lai | Enter: OK | q: huy"
        cv2.putText(canvas, hint, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.imshow(self.title, canvas)

    def _changed(self):
        self.draw_image()
        if self.on_change is not None:
            self.on_change(list(self.keypoints))

    # ---------------- chuột ----------------
    def onclick(self, event, x, y, flags, param):
        x, y = self._to_image(x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            idx = self._nearest(x, y)
            if idx is not None:
                self.drag_idx = idx
                self.keypoints[idx] = (x, y)
            elif len(self.keypoints) < self.max_points:
                self.keypoints.append((x, y))
            else:
                return
            self._changed()
        elif event == cv2.EVENT_MOUSEMOVE and self.drag_idx is not None \
                and (flags & cv2.EVENT_FLAG_LBUTTON):
            self.keypoints[self.drag_idx] = (x, y)
            self._changed()
        elif event == cv2.EVENT_LBUTTONUP and self.drag_idx is not None:
            self.keypoints[self.drag_idx] = (x, y)
            self.drag_idx = None
            self._changed()

    def loop(self):
        """Trả về True nếu xác nhận đủ điểm, False nếu huỷ."""
        cv2.namedWindow(self.title, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.title, self.onclick)
        self._changed()

        while True:
            if cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1:
                return False
            key = cv2.waitKey(15) & 0xFF
            if key in (ord("q"), 27):
                return False
            if key == ord("d") and self.keypoints:
                print("Xoá điểm", self.keypoints.pop())
                self._changed()
            if key == ord("r"):
                self.keypoints.clear()
                self._changed()
            if key in (13, 32):
                if len(self.keypoints) == self.max_points:
                    return True
                print(f"Cần chọn đủ {self.max_points} điểm")
