"""Cam ảo nhìn xuống một mặt nền biết trước, để test cả 4 bước không cần camera thật."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

RES = (1280, 720)
MARGIN = 600       # cm nền vẽ thêm quanh khung bev
AXES = {           # (hướng nhìn, bên phải) trên mặt nền: x sang phải, y về đuôi xe
    "front": ((0, -1), (1, 0)), "back": ((0, 1), (-1, 0)),
    "left": ((-1, 0), (0, -1)), "right": ((1, 0), (0, 1)),
}


def rig_data(folder, fisheye=False, shift=150, square=100, car=(200, 400), px=2, **extra):
    sides = shift if isinstance(shift, dict) else {k: shift for k in AXES}
    data = {"source": {"type": "images", "path": str(folder)},
            "camera": {"fisheye": fisheye, "resolution": list(RES)},
            "chess_grid": [8, 5], "px_per_cm": px, "shift_cm": sides,
            "inn_shift_cm": {k: 10 for k in AXES}, "car_area_cm": list(car)}
    if square is not None:
        data["square_cm"] = square
    data.update(extra)
    return data


class World(object):
    """Mặt nền 1 px = 1 cm, gốc toạ độ là góc trên-trái khung bev."""

    def __init__(self, data, black=20, squares=("FL", "FR", "BL", "BR"), seed=0):
        s, (cw, ch) = data["shift_cm"], data["car_area_cm"]
        size = data.get("square_cm")
        self.s, self.cw, self.ch = s, cw, ch
        self.w, self.h = int(cw + s["left"] + s["right"]), int(ch + s["front"] + s["back"])
        rng = np.random.default_rng(seed)
        small = rng.integers(130, 200, ((self.h + 2 * MARGIN) // 40, (self.w + 2 * MARGIN) // 40, 3), np.uint8)
        self.image = cv2.resize(small, (self.w + 2 * MARGIN, self.h + 2 * MARGIN), interpolation=cv2.INTER_CUBIC)
        x0, x1, y0, y1 = s["left"], s["left"] + cw, s["front"], s["front"] + ch
        for name in squares:
            sx = size or s["left" if name[1] == "L" else "right"]
            sy = size or s["front" if name[0] == "F" else "back"]
            xa = x0 - sx if name[1] == "L" else x1
            ya = y0 - sy if name[0] == "F" else y1
            m = MARGIN
            self.image[int(ya + m):int(ya + sy + m), int(xa + m):int(xa + sx + m)] = black

    def camera_center(self, name):
        s, cw, ch = self.s, self.cw, self.ch
        return {"front": (s["left"] + cw / 2, s["front"]), "back": (s["left"] + cw / 2, s["front"] + ch),
                "left": (s["left"], s["front"] + ch / 2), "right": (s["left"] + cw, s["front"] + ch / 2)}[name]


class Cam(object):
    def __init__(self, name, height=120, pitch=45, yaw=0, f=500, fisheye=False, set_back=0):
        self.name, self.height, self.fisheye = name, height, fisheye
        self.K = np.array([[f, 0, RES[0] / 2], [0, f, RES[1] / 2], [0, 0, 1]], np.float64)
        self.D = np.array([0.05, -0.02, 0.004, -0.001]).reshape(4, 1) if fisheye else None
        fw, rt = (np.array([*v, 0.0]) for v in AXES[name])
        a, p = np.radians(yaw), np.radians(pitch)
        fw, rt = fw * np.cos(a) + rt * np.sin(a), rt * np.cos(a) - fw * np.sin(a)
        up = np.array([0, 0, 1.0])
        self.R = np.stack([rt, -up * np.cos(p) - fw * np.sin(p), fw * np.cos(p) - up * np.sin(p)])
        self.set_back = set_back * np.array(AXES[name][0], float)

    def center(self, world):
        return np.array([*(np.array(world.camera_center(self.name)) - self.set_back), self.height])

    def render(self, world):
        w, h = RES
        grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1).reshape(-1, 1, 2).astype(np.float64)
        if self.fisheye:
            rays = cv2.fisheye.undistortPoints(grid, self.K, self.D).reshape(-1, 2)
        else:
            rays = (grid.reshape(-1, 2) - self.K[:2, 2]) / self.K[[0, 1], [0, 1]]
        rays = np.column_stack([rays, np.ones(len(rays))]) @ self.R
        c = self.center(world)
        down = rays[:, 2] < -1e-3
        t = np.where(down, -c[2] / np.where(down, rays[:, 2], -1), 0)
        xy = c[:2] + rays[:, :2] * t[:, None] + MARGIN - 0.5   # mép pixel k nằm ở k - 0.5
        xy[~down] = -1e6
        maps = xy.reshape(h, w, 2).astype(np.float32)
        return cv2.remap(world.image, maps[..., 0], maps[..., 1], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(225, 220, 215))

    def to_pixel(self, world, ground, distort=None):
        """Điểm nền (cm) -> pixel. distort=False: vị trí trên ảnh đã undistort."""
        p = np.column_stack([np.float64(ground), np.zeros(len(ground))]) - self.center(world)
        p = p @ self.R.T
        if self.fisheye if distort is None else distort:
            return cv2.fisheye.projectPoints(p.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.D)[0].reshape(-1, 2)
        return p[:, :2] / p[:, 2:] @ np.diag([self.K[0, 0], self.K[1, 1]]) + self.K[:2, 2]


def true_points(rig, world, cam, distort=False):
    """4 điểm keypoint thật trên ảnh (đã undistort)."""
    layout = rig.layout
    bev = {"front": lambda x, y: (x, y), "back": lambda x, y: (layout.total_w - x, layout.total_h - y),
           "left": lambda x, y: (y, layout.total_h - x), "right": lambda x, y: (layout.total_w - y, x)}[cam.name]
    ground = np.float64([bev(*p) for p in layout.project_keypoints[cam.name]]) / layout.px_per_cm
    return cam.to_pixel(world, ground, distort)
