import os
import cv2


camera_names = ["front", "back", "left", "right"]

px_per_cm = 5
# --------------------------------------------------------------------
# LAYOUT IN CENTIMETRES (physical size on the floor)
# --------------------------------------------------------------------
# (shift_width, shift_height): how far away the birdview looks outside
# of the calibration pattern in horizontal and vertical directions
shift_w = 0
shift_h = 0

# size of the gap between the calibration pattern and the car
# in horizontal and vertical directions
inn_shift_w = 0
inn_shift_h = 0 

# total width/height of the stitched image (cm)
total_w_cm = 180 + 2 * shift_w
total_h_cm = 180 + 2 * shift_h

# four corners of the rectangular region occupied by the car (cm)
# top-left (x_left, y_top), bottom-right (x_right, y_bottom)
xl_cm = shift_w + 60 + inn_shift_w
xr_cm = total_w_cm - xl_cm
yt_cm = shift_h + 60 + inn_shift_h
yb_cm = total_h_cm - yt_cm

# --------------------------------------------------------------------
# SAME LAYOUT IN PIXELS
# birdview.py / utils.py slice and allocate images with these names
# (FI = front[:, :xl], LI = left[:yt, :], np.zeros((total_h, total_w)), ...)
# so they MUST be pixels, not cm.
# --------------------------------------------------------------------
total_w = total_w_cm * px_per_cm
total_h = total_h_cm * px_per_cm
xl = xl_cm * px_per_cm
xr = xr_cm * px_per_cm
yt = yt_cm * px_per_cm
yb = yb_cm * px_per_cm

# (width, height) in pixels, as expected by cv2.warpPerspective
project_shapes = {
    "front": (total_w, yt),
    "back":  (total_w, yt),
    "left":  (xl, total_h),
    "right": (xl, total_h)
}

# pixel locations of the four points to be chosen.
# you must click these pixels in the same order when running
# the get_projection_map.py script
project_keypoints = {
    "front":    [((shift_h + 60)* px_per_cm, shift_h * px_per_cm),
                 (xr_cm * px_per_cm, shift_h * px_per_cm),
                 (xl_cm * px_per_cm, (shift_h + 60) * px_per_cm),
                 (xr_cm * px_per_cm, (shift_h + 60) * px_per_cm)],

    "back":     [(xl_cm * px_per_cm, (inn_shift_h + 60) * px_per_cm),
                 (xr_cm * px_per_cm, (inn_shift_h + 60) * px_per_cm),
                 (xl_cm * px_per_cm, inn_shift_h * px_per_cm),
                 (xr_cm * px_per_cm, inn_shift_h * px_per_cm)],

    "left":     [(shift_w * px_per_cm, yb_cm * px_per_cm),
                 (shift_w * px_per_cm, yt_cm * px_per_cm),
                 (xl_cm * px_per_cm, yb_cm * px_per_cm),
                 (xl_cm * px_per_cm, yt_cm * px_per_cm)],

    "right":    [((inn_shift_w + 60) * px_per_cm, yt_cm * px_per_cm),
                 ((inn_shift_w + 60) * px_per_cm, yb_cm * px_per_cm),
                 (0, yt_cm * px_per_cm),
                 (0, yb_cm * px_per_cm)],
}

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
car_image = cv2.imread(os.path.join(ROOT, "assets", "images", "bev_simu", "car.png"))
car_width = xr - xl      # px
car_heigth = yb - yt     # px
car_image = cv2.resize(car_image, (car_width, car_heigth))