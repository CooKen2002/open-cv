"""Hằng số dùng chung. Số đo của từng bộ cam nằm trong yaml/<bộ>/rig.json (xem rig.py)."""
import os

camera_names = ["front", "back", "left", "right"]

# 4 góc giao thoa của ảnh bev: (tên góc, cam A = trước/sau, cam B = trái/phải)
corners = [("FL", "front", "left"),
           ("FR", "front", "right"),
           ("BL", "back", "left"),
           ("BR", "back", "right")]

# tìm theo vị trí repo, không phụ thuộc thư mục chạy lệnh
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
CAR_IMAGE_PATH = os.path.join(ROOT_DIR, "assets", "images", "bev_simu", "car.png")

# mẫu rig.json cho bộ cam mới
DEFAULT_RIG = {
    "source": {"type": "live", "front": 0, "back": 1, "left": 2, "right": 3},
    "camera": {"fisheye": False, "resolution": [1280, 720]},
    "override": {},
    "chess_grid": [8, 5],
    "px_per_cm": 3,
    "shift_cm": {"front": 200, "back": 200, "left": 200, "right": 200},
    "inn_shift_cm": {"front": 10, "back": 10, "left": 10, "right": 10},
    "car_area_cm": [275, 550],
}
