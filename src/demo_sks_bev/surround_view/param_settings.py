import os
import cv2

camera_names = ["front", "back", "left", "right"]

def pxcm(cm: int, px_per_cm=3):
    return px_per_cm*cm

shift_front = pxcm(200)
shift_back  = pxcm(200)
shift_left  = pxcm(200)
shift_right = pxcm(200)

inn_shift_front = pxcm(10)
inn_shift_back  = pxcm(10)
inn_shift_left  = pxcm(10)
inn_shift_right = pxcm(10)

car_area = [pxcm(275), pxcm(550)] # width, height

total_w = car_area[0] + shift_left + shift_right
total_h = car_area[1] + shift_back + shift_front

# correct cordinate of car in car area
xl = shift_left + inn_shift_left
xr = total_w - shift_right - inn_shift_right
yt = shift_front + inn_shift_front
yb = total_h - shift_back - inn_shift_back

project_shapes = {
    "front": (total_w, yt),
    "back":  (total_w, total_h - yb),
    "left":  (total_h, xl),
    "right": (total_h, total_w - xr)
}

project_keypoints = {
    "front": [(shift_left              , 0),
              (shift_left + car_area[0], 0),
              (shift_left              , shift_front),
              (shift_left + car_area[0], shift_front)],

    "back":  [(shift_right              , 0),
              (shift_right + car_area[0], 0),
              (shift_right              , shift_back),
              (shift_right + car_area[0], shift_back)],

    "left":  [(shift_back              , 0),
              (shift_back + car_area[1], 0),
              (shift_back              , shift_left),
              (shift_back + car_area[1], shift_left)],

    "right": [(shift_front              , 0),
              (shift_front + car_area[1], 0),
              (shift_front              , shift_right),
              (shift_front + car_area[1], shift_right)],
}

# tìm theo vị trí repo, không phụ thuộc thư mục chạy lệnh
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
CAR_IMAGE_PATH = os.path.join(ROOT_DIR, "assets", "images", "bev_simu", "car.png")

car_image = cv2.imread(CAR_IMAGE_PATH)
if car_image is None:
    raise FileNotFoundError(f"Không tìm thấy ảnh xe: {CAR_IMAGE_PATH}")
car_image = cv2.resize(car_image, (xr - xl, yb - yt))
