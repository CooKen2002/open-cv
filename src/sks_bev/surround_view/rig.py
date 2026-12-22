"""
Config của một bộ cam: yaml/<bộ>/rig.json. Cả 4 bước setup đều đọc từ đây.

    source        nguồn ảnh: {"type": "live", "front": 0, ...} hoặc {"type": "images"|"videos", "path": ...}
    camera        fisheye, undistort (mặc định = fisheye), resolution [w, h]: chung cho cả bộ
    override      ghi đè "camera" cho từng cam, vd {"back": {"fisheye": false}}
    chess_grid    số góc trong của bàn cờ [cột, hàng]
    shift_cm      tầm nhìn bev tính từ mép car area, theo từng hướng
    square_cm     (tuỳ chọn) cạnh ô đen; bỏ trống = ô đen rộng đúng bằng shift_cm.
                  Ô đen luôn đặt chạm góc car area, cạnh thẳng hàng mép car area
    inn_shift_cm  phần nhìn lấn vào trong car area
    car_area_cm   [rộng, dài] = khoảng cách giữa các cạnh trong của ô đen
"""
import hashlib
import json
import math
import os

import numpy as np

from .param_settings import DEFAULT_RIG, camera_names

RIG_FILE = "rig.json"
SOURCE_TYPES = ("images", "videos", "live")


class RigError(ValueError):
    """Config hoặc dữ liệu setup không dùng được."""


def _digest(data):
    return hashlib.sha1(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


def _number(value, what, minimum=0.0, strict=True):
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if not ok or value < minimum or (strict and value == minimum):
        raise RigError(f"{what} phải là số {'>' if strict else '>='} {minimum:g}, đang là {value!r}")
    return float(value)


class Layout(object):
    """Kích thước khung bev (px) tính từ số đo thật (cm)."""

    def __init__(self, shift_cm, inn_shift_cm, car_area_cm, px_per_cm, square_cm=None):
        self.px_per_cm = _number(px_per_cm, "px_per_cm")
        px = lambda cm: int(round(cm * self.px_per_cm))

        shift, inn = {}, {}
        for side in camera_names:
            if side not in shift_cm or side not in inn_shift_cm:
                raise RigError(f"shift_cm / inn_shift_cm thiếu '{side}'")
            shift[side] = px(_number(shift_cm[side], f"shift_cm.{side}"))
            inn[side] = px(_number(inn_shift_cm[side], f"inn_shift_cm.{side}", strict=False))
        if len(car_area_cm) != 2:
            raise RigError("car_area_cm phải là [rộng, dài]")
        self.car_w, self.car_h = (px(_number(v, "car_area_cm")) for v in car_area_cm)
        self.shift, self.inn_shift = shift, inn

        self.total_w = self.car_w + shift["left"] + shift["right"]
        self.total_h = self.car_h + shift["front"] + shift["back"]
        # khung ảnh xe
        self.xl = shift["left"] + inn["left"]
        self.xr = self.total_w - shift["right"] - inn["right"]
        self.yt = shift["front"] + inn["front"]
        self.yb = self.total_h - shift["back"] - inn["back"]
        if self.xr <= self.xl or self.yb <= self.yt:
            raise RigError("inn_shift_cm quá lớn so với car_area_cm, không còn chỗ cho xe")

        # (rộng, cao) ảnh chiếu của mỗi cam, theo hướng nhìn của cam
        self.project_shapes = {
            "front": (self.total_w, self.yt),
            "back": (self.total_w, self.total_h - self.yb),
            "left": (self.total_h, self.xl),
            "right": (self.total_h, self.total_w - self.xr),
        }

        square = None if square_cm is None else px(_number(square_cm, "square_cm"))
        if square is not None and square > min(shift.values()):
            raise RigError("square_cm lớn hơn shift_cm, ô đen sẽ nằm ngoài ảnh bev")
        self.square = square

        def keypoints(left_side, width, depth):
            far = 0 if square is None else depth - square
            return [(left_side, far), (left_side + width, far),
                    (left_side, depth), (left_side + width, depth)]

        self.project_keypoints = {
            "front": keypoints(shift["left"], self.car_w, shift["front"]),
            "back": keypoints(shift["right"], self.car_w, shift["back"]),
            "left": keypoints(shift["back"], self.car_h, shift["left"]),
            "right": keypoints(shift["front"], self.car_h, shift["right"]),
        }

    @property
    def hash(self):
        return _digest([self.shift, self.inn_shift, self.car_w, self.car_h, self.square])

    def corner_view(self, image, camera_name, corner):
        """Phần ảnh đã chiếu+flip của một cam nằm trong góc FL/FR/BL/BR."""
        if camera_name in ("front", "back"):
            return image[:, :self.xl] if corner[1] == "L" else image[:, self.xr:]
        return image[:self.yt] if corner[0] == "F" else image[self.yb:]

    def middle_view(self, image, camera_name):
        """Phần ảnh đã chiếu+flip của một cam nằm giữa hai góc."""
        if camera_name in ("front", "back"):
            return image[:, self.xl:self.xr]
        return image[self.yt:self.yb]

    def region(self, bev, name):
        """Một ô trong bố cục FL F FR / L C R / BL B BR của ảnh bev (view, ghi được)."""
        rows = {"F": slice(0, self.yt), "B": slice(self.yb, None)}
        cols = {"L": slice(0, self.xl), "R": slice(self.xr, None)}
        y = rows.get(name[0], slice(self.yt, self.yb))
        x = cols.get(name[-1], slice(self.xl, self.xr))
        return bev[y, x]

    def to_bev(self, camera_name, points):
        """Toạ độ trong ảnh chiếu của cam (trước khi flip) -> toạ độ trên ảnh bev."""
        x, y = np.asarray(points, np.float64).reshape(-1, 2).T
        if camera_name == "front":
            out = (x, y)
        elif camera_name == "back":
            out = (self.total_w - 1 - x, self.total_h - 1 - y)
        elif camera_name == "left":
            out = (y, self.total_h - 1 - x)
        else:
            out = (self.total_w - 1 - y, x)
        return np.stack(out, axis=1)


class CameraConfig(object):
    def __init__(self, name, data):
        self.name = name
        for key in ("fisheye", "undistort"):
            if key in data and not isinstance(data[key], bool):
                raise RigError(f"camera {name}: {key} phải là true/false")
        self.fisheye = data.get("fisheye", False)
        self.undistort = data.get("undistort", self.fisheye)
        res = data.get("resolution")
        if not isinstance(res, (list, tuple)) or len(res) != 2:
            raise RigError(f"camera {name}: resolution phải là [w, h]")
        self.resolution = tuple(int(_number(v, f"camera {name}: resolution")) for v in res)


class Rig(object):
    def __init__(self, data, folder):
        self.folder = str(folder)
        self.name = os.path.basename(os.path.normpath(self.folder))
        for key in ("source", "camera", "chess_grid", "px_per_cm", "shift_cm", "inn_shift_cm", "car_area_cm"):
            if key not in data:
                raise RigError(f"{RIG_FILE} thiếu '{key}'")

        self.source = dict(data["source"])
        self.check_source()

        override = data.get("override", {})
        unknown = set(override) - set(camera_names)
        if unknown:
            raise RigError(f"override có tên cam lạ: {sorted(unknown)}")
        self.cameras = {name: CameraConfig(name, {**data["camera"], **override.get(name, {})})
                        for name in camera_names}

        grid = data["chess_grid"]
        if len(grid) != 2 or any(not isinstance(v, int) or v < 3 for v in grid):
            raise RigError("chess_grid phải là [cột, hàng], mỗi số >= 3 (đếm góc trong)")
        self.chess_grid = tuple(grid)
        self.layout = Layout(data["shift_cm"], data["inn_shift_cm"], data["car_area_cm"], data["px_per_cm"],
                             data.get("square_cm"))

    def check_source(self):
        kind = self.source.get("type")
        if kind not in SOURCE_TYPES:
            raise RigError(f"source.type phải là một trong {SOURCE_TYPES}, đang là {kind!r}")
        if kind == "live":
            missing = [n for n in camera_names if n not in self.source]
            if missing:
                raise RigError(f"source thiếu index/url của cam: {missing}")
        elif not self.source.get("path"):
            raise RigError(f"source.type = {kind} cần 'path'")

    def path(self, *parts):
        return os.path.join(self.folder, *parts)

    def yaml_path(self, name):
        return self.path(f"{name}.yaml")

    def snapshot_path(self, name):
        return self.path("snapshots", f"{name}.png")

    def exclude_path(self, name):
        return self.path(f"exclude_{name}.png")

    @property
    def weights_path(self):
        return self.path("weights.npz")

    @property
    def output_dir(self):
        return os.path.join("results", self.name)


def load_rig(folder, create=False):
    """Đọc rig.json. create=True: chưa có thì tạo file mẫu rồi báo người dùng điền."""
    path = os.path.join(folder, RIG_FILE)
    if not os.path.isfile(path):
        if not create:
            raise RigError(f"Không thấy {path}, hãy chạy calibrate_camera.py -y {folder} để tạo file mẫu")
        os.makedirs(folder, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_RIG, f, indent=2, ensure_ascii=False)
        raise RigError(f"Đã tạo file mẫu {path}. Hãy điền nguồn cam, loại cam và số đo rồi chạy lại.")
    try:
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise RigError(f"{path} sai cú pháp JSON: {e}")
    return Rig(data, folder)
