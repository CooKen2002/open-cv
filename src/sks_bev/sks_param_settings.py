import os
import cv2


camera_names = ["front", "back", "left", "right"]

px_per_cm = 5
# --------------------------------------------------------------------
# (shift_width, shift_height): how far away the birdview looks outside
# of the calibration pattern in horizontal and vertical directions
shift_w = 10
shift_h = 10

# size of the gap between the calibration pattern and the car
# in horizontal and vertical directions
inn_shift_w = 0
inn_shift_h = 0

# total width/height of the stitched image
total_w = 180 + 2 * shift_w
total_h = 180 + 2 * shift_h

# four corners of the rectangular region occupied by the car
# top-left (x_left, y_top), bottom-right (x_right, y_bottom)
xl = shift_w + 60 + inn_shift_w
xr = total_w - xl
yt = shift_h + 60 + inn_shift_h
yb = total_h - yt
# --------------------------------------------------------------------

project_shapes = {
    "front": ((total_w) * px_per_cm, (yt) * px_per_cm),
    "back":  ((total_w) * px_per_cm, (yt) * px_per_cm),
    "left":  ((xl) * px_per_cm, (total_h) * px_per_cm),
    "right": ((xl) * px_per_cm, (total_h) * px_per_cm)
}

# pixel locations of the four points to be chosen.
# you must click these pixels in the same order when running
# the get_projection_map.py script
project_keypoints = {
    "front":    [((xl) * px_per_cm, (shift_h) * px_per_cm),
                 ((xr) * px_per_cm, (shift_h) * px_per_cm),
                 ((xl) * px_per_cm, (shift_h + 60) * px_per_cm),
                 ((xr) * px_per_cm, (shift_h + 60) * px_per_cm)],

    "back":     [((xl) * px_per_cm, (inn_shift_h + 60) * px_per_cm),
                 ((xr) * px_per_cm, (inn_shift_h + 60) * px_per_cm),
                 ((xl) * px_per_cm, (inn_shift_h) * px_per_cm),
                 ((xr) * px_per_cm, (inn_shift_h) * px_per_cm)],

    "left":     [((shift_w) * px_per_cm, (yb) * px_per_cm),
                 ((shift_w) * px_per_cm, (yt) * px_per_cm),
                 ((xl) * px_per_cm, (yb) * px_per_cm),
                 ((xl) * px_per_cm, (yt) * px_per_cm)],

    "right":    [((inn_shift_w + 60) * px_per_cm, (yt) * px_per_cm),
                 ((inn_shift_w + 60) * px_per_cm, (yb) * px_per_cm),
                 ((0) * px_per_cm, (yt) * px_per_cm),
                 ((0) * px_per_cm, (yb) * px_per_cm)],
}
# car_image = cv2.imread(os.path.join(os.getcwd(), "images", "car.png"))
# car_image = cv2.imread("./assets/images/bev_test/car.png")
# car_width = (xr - xl) * px_per_cm
# car_heigth = (yb - yt) * px_per_cm
# car_image = cv2.resize(car_image, (car_width, car_heigth))

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
car_image = cv2.imread(os.path.join(ROOT, "assets", "images", "bev_simu", "car.png"))
car_width = xr - xl
car_heigth = yb - yt
car_image = cv2.resize(car_image, (car_width, car_heigth))