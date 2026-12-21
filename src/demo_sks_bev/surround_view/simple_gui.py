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


def _window_closed(title):
    return cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1


def _close(title):
    try:
        cv2.destroyWindow(title)
    except cv2.error:
        pass   # cửa sổ đã bị đóng bằng nút X


class PointSelector(object):
    """
    GUI đặt 4 điểm vào 4 ô cố định 0..3.
    - Click trái: đặt điểm vào ô đang chọn (mặc định là ô trống đầu tiên), kéo để di chuyển.
    - 0..3: chọn ô cho lần click kế tiếp, d: xoá điểm vừa chọn, r: xoá hết.
    - c: chụp lại (nếu có), Enter/Space: xác nhận, q/Esc: huỷ.
    Quanh ảnh có viền xám để đặt được điểm nằm ngoài khung hình.
    `on_change(points)` gọi mỗi khi điểm thay đổi, `validate(points)` trả về danh sách lỗi.
    Toạ độ luôn tính theo ảnh gốc và giữ số thực, chỉ đổi khi người dùng kéo.
    """

    COLORS = {"auto": (0, 200, 0), "saved": (255, 160, 0), "manual": (0, 0, 255), "estimated": (0, 140, 255)}
    ACTIVE_COLOR = (0, 255, 255)
    LINE_COLOR = (0, 255, 0)
    ORDER = (0, 1, 3, 2)   # thứ tự nối các điểm thành tứ giác

    def __init__(self, image, title, labels, points=None, states=None, on_change=None, validate=None,
                 can_recapture=False, hit_radius=15, pad_ratio=0.25, max_w=1280, max_h=720):
        n = len(labels)
        self.title, self.labels = title, labels
        self.points = [None if p is None else (float(p[0]), float(p[1])) for p in (points or [None] * n)]
        self.states = list(states or ["manual"] * n)
        self.on_change, self.validate = on_change, validate
        self.can_recapture = can_recapture
        self.drag = None        # (ô, lệch x, lệch y)
        self.selected = None
        self.message = ""

        self.h, self.w = image.shape[:2]
        self.pad = (int(self.w * pad_ratio), int(self.h * pad_ratio))
        px, py = self.pad
        full_w, full_h = self.w + 2 * px, self.h + 2 * py
        self.scale = min(max_w / full_w, max_h / full_h, 1.0)
        self.hit_radius = hit_radius / self.scale
        padded = cv2.copyMakeBorder(image, py, py, px, px, cv2.BORDER_CONSTANT, value=(70, 70, 70))
        cv2.rectangle(padded, (px - 1, py - 1), (px + self.w, py + self.h), (200, 200, 200), 1)
        self.background = cv2.resize(padded, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)

    # ---------------- toạ độ ----------------
    def to_image(self, x, y):
        return (x + 0.5) / self.scale - 0.5 - self.pad[0], (y + 0.5) / self.scale - 0.5 - self.pad[1]

    def to_screen(self, p):
        return (int(round((p[0] + self.pad[0] + 0.5) * self.scale - 0.5)),
                int(round((p[1] + self.pad[1] + 0.5) * self.scale - 0.5)))

    def nearest(self, x, y):
        hits = [(np.hypot(p[0] - x, p[1] - y), i) for i, p in enumerate(self.points) if p is not None]
        d, i = min(hits, default=(np.inf, None))
        return i if d <= self.hit_radius else None

    def next_slot(self):
        if self.selected is not None and self.points[self.selected] is None:
            return self.selected
        return next((i for i, p in enumerate(self.points) if p is None), None)

    def place(self, i, x, y):
        self.points[i] = (x, y)
        inside = 0 <= x <= self.w - 1 and 0 <= y <= self.h - 1
        self.states[i] = "manual" if inside else "estimated"

    # ---------------- vẽ ----------------
    def draw_image(self):
        canvas = self.background.copy()
        pts = [None if p is None else self.to_screen(p) for p in self.points]
        if all(p is not None for p in pts):
            cv2.polylines(canvas, [np.int32([pts[i] for i in self.ORDER])], True, self.LINE_COLOR, 2)
        for i, p in enumerate(pts):
            if p is None:
                continue
            color = self.ACTIVE_COLOR if self.drag and self.drag[0] == i else self.COLORS[self.states[i]]
            cv2.circle(canvas, p, 7, color, 2)
            cv2.circle(canvas, p, 1, color, -1)
            cv2.putText(canvas, str(i), (p[0] + 9, p[1] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        slot = self.next_slot()
        lines = [("Du 4 diem, Enter de luu" if slot is None else f"Click diem {slot}: {self.labels[slot]}",
                  (0, 255, 0)),
                 ("keo: chinh | 0-3: chon diem | d: xoa | r: xoa het | "
                  + ("c: chup lai | " if self.can_recapture else "") + "Enter: luu | q: bo qua", (255, 255, 255))]
        if self.message:
            lines.append((self.message, (0, 0, 255)))
        for k, (text, color) in enumerate(lines):
            cv2.putText(canvas, text, (10, 25 + 24 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
            cv2.putText(canvas, text, (10, 25 + 24 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
        cv2.imshow(self.title, canvas)

    def changed(self):
        self.message = ""
        self.draw_image()
        if self.on_change is not None:
            self.on_change(list(self.points))

    # ---------------- chuột / phím ----------------
    def onclick(self, event, x, y, flags, param):
        x, y = self.to_image(x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            i = self.nearest(x, y)
            if i is not None:           # chưa di chuyển thì chưa đổi toạ độ
                self.drag = (i, self.points[i][0] - x, self.points[i][1] - y)
            else:
                i = self.next_slot()
                if i is None:
                    return
                self.place(i, x, y)
                self.drag = (i, 0.0, 0.0)
            self.selected = i
            self.changed()
        elif event == cv2.EVENT_MOUSEMOVE and self.drag and flags & cv2.EVENT_FLAG_LBUTTON:
            i, dx, dy = self.drag
            self.place(i, x + dx, y + dy)
            self.changed()
        elif event == cv2.EVENT_LBUTTONUP and self.drag:
            self.drag = None
            self.draw_image()

    def on_key(self, key):
        """Trả về "ok" / "cancel" / "recapture" khi kết thúc, None nếu tiếp tục."""
        if key in (ord("q"), 27):
            return "cancel"
        if key == ord("c") and self.can_recapture:
            return "recapture"
        if ord("0") <= key < ord("0") + len(self.points):
            self.selected = key - ord("0")
            self.draw_image()
        elif key == ord("d"):
            i = self.selected
            if i is None or self.points[i] is None:
                i = next((k for k in reversed(range(len(self.points))) if self.points[k] is not None), None)
            if i is not None:
                self.points[i], self.selected = None, i
                self.changed()
        elif key == ord("r"):
            self.points, self.selected = [None] * len(self.points), None
            self.changed()
        elif key in (13, 32):
            problems = self.validate(self.points) if self.validate else []
            if not problems and all(p is not None for p in self.points):
                return "ok"
            self.message = "Chua luu duoc: " + "; ".join(problems or ["thieu diem"])
            self.draw_image()
        return None

    def loop(self):
        cv2.namedWindow(self.title, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.title, self.onclick)
        self.changed()
        while True:
            result = "cancel" if _window_closed(self.title) else self.on_key(cv2.waitKey(15) & 0xFF)
            if result is not None:
                _close(self.title)
                return result


class PolygonSelector(object):
    """Vẽ một đa giác. Click: thêm đỉnh, d: xoá đỉnh cuối, Enter: xong, q: huỷ."""

    def __init__(self, image, title, max_w=1280, max_h=720):
        self.title, self.size = title, image.shape[:2]
        self.background = fit_to_screen(image, max_w, max_h)
        self.scale = self.background.shape[1] / image.shape[1]
        self.points = []

    def draw(self):
        canvas = self.background.copy()
        if self.points:
            pts = np.int32([(x * self.scale, y * self.scale) for x, y in self.points])
            cv2.polylines(canvas, [pts], True, (0, 0, 255), 2)
            for p in pts:
                cv2.circle(canvas, tuple(int(v) for v in p), 4, (0, 255, 255), -1)
        cv2.putText(canvas, "click: them dinh | d: xoa | Enter: luu (0 dinh = khong loai) | q: bo qua",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.imshow(self.title, canvas)

    def onclick(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.points.append((x / self.scale, y / self.scale))
            self.draw()

    def mask(self):
        out = np.zeros(self.size, np.uint8)
        if len(self.points) >= 3:
            cv2.fillPoly(out, [np.int32(np.round(self.points))], 255)
        return out

    def loop(self):
        """Mask vùng loại (255), hoặc None nếu huỷ."""
        cv2.namedWindow(self.title, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.title, self.onclick)
        self.draw()
        result = None
        while not _window_closed(self.title):
            key = cv2.waitKey(15) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("d") and self.points:
                self.points.pop()
                self.draw()
            if key in (13, 32):
                result = self.mask()
                break
        _close(self.title)
        return result
