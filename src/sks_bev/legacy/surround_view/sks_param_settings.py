import os
import cv2


camera_names = [
    "left", 
    "right",
    "front", 
    "back", 
]

px_per_cm = 5
# --------------------------------------------------------------------
# LAYOUT IN CENTIMETRES (physical size on the floor)
# --------------------------------------------------------------------
# (shift_width, shift_height): how far away the birdview looks outside
# of the calibration pattern in horizontal and vertical directions (cm)
shift_w_cm = 0
shift_h_cm = 0

# size of the gap between the calibration pattern and the car
# in horizontal and vertical directions (cm)
inn_shift_w_cm = 0
inn_shift_h_cm = 0

# total width/height of the stitched image (cm)
total_w_cm = 130 + 2 * shift_w_cm
total_h_cm = 120 + 2 * shift_h_cm

chess_cm = 10
# four corners of the rectangular region occupied by the car (cm)
# top-left (x_left, y_top), bottom-right (x_right, y_bottom)
xl_cm = shift_w_cm + chess_cm * 4 + inn_shift_w_cm
xr_cm = total_w_cm - xl_cm
yt_cm = shift_h_cm + chess_cm * 4 + inn_shift_h_cm
yb_cm = total_h_cm - yt_cm

# --------------------------------------------------------------------
# SAME LAYOUT IN PIXELS
# birdview.py / utils.py slice and allocate images with these names
# (FI = front[:, :xl], LI = left[:yt, :], np.zeros((total_h, total_w)), ...)
# so they MUST be pixels, not cm.
# --------------------------------------------------------------------
chess = chess_cm * px_per_cm

shift_w = shift_w_cm * px_per_cm
shift_h = shift_h_cm * px_per_cm
inn_shift_w = inn_shift_w_cm * px_per_cm
inn_shift_h = inn_shift_h_cm * px_per_cm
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
    "left":  (total_h, xl),
    "right": (total_h, xl)
}

# pixel locations of the four points to be chosen.
# you must click these pixels in the same order when running
# the get_projection_map.py script
project_keypoints = {
    "front":[
        (shift_w + chess    , shift_h + chess),
        (shift_w + chess * 12, shift_h + chess),
        (shift_w + chess    , shift_h + chess * 4),
        (shift_w + chess * 12, shift_h + chess * 4),
    ],

    "back":[
        (shift_w + chess    , shift_h + chess),
        (shift_w + chess * 12, shift_h + chess),
        (shift_w + chess    , shift_h + chess * 4),
        (shift_w + chess * 12, shift_h + chess * 4),
    ],

    "left":[
        (shift_h + chess    , shift_w + chess),
        (shift_h + chess * 11, shift_w + chess),
        (shift_h + chess    , shift_w + chess * 4),
        (shift_h + chess * 11, shift_w + chess * 4),
    ],

    "right":[
        (shift_h + chess    , shift_w + chess),
        (shift_h + chess * 11, shift_w + chess),
        (shift_h + chess    , shift_w + chess * 4),
        (shift_h + chess * 11, shift_w + chess * 4),
    ],
}

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# car_image = cv2.imread(os.path.join(ROOT, "assets", "images", "bev_simu", "car.png"))
car_image = cv2.imread("E:/workspace/Cuong/open-cv/assets/images/bev_simu/car.png")
car_width = xr - xl      # px
car_heigth = yb - yt     # px
print("car size w h",car_width, car_heigth)
car_image = cv2.resize(car_image, (car_width, car_heigth))


# import os
# import cv2


# camera_names = ["front", "back", "left", "right"]

# px_per_cm = 3
# # --------------------------------------------------------------------
# # LAYOUT IN CENTIMETRES (physical size on the floor)
# # --------------------------------------------------------------------
# # (shift_width, shift_height): how far away the birdview looks outside
# # of the calibration pattern in horizontal and vertical directions (cm)
# shift_w_cm = 40
# shift_h_cm = 40

# # size of the gap between the calibration pattern and the car
# # in horizontal and vertical directions (cm)
# inn_shift_w_cm = 10
# inn_shift_h_cm = 20

# # total width/height of the stitched image (cm)
# total_w_cm = 120 + 2 * shift_w_cm
# total_h_cm = 160 + 2 * shift_h_cm

# chess_cm = 40
# # four corners of the rectangular region occupied by the car (cm)
# # top-left (x_left, y_top), bottom-right (x_right, y_bottom)
# xl_cm = shift_w_cm + chess_cm + inn_shift_w_cm
# xr_cm = total_w_cm - xl_cm
# yt_cm = shift_h_cm + chess_cm + inn_shift_h_cm
# yb_cm = total_h_cm - yt_cm

# # --------------------------------------------------------------------
# # SAME LAYOUT IN PIXELS
# # birdview.py / utils.py slice and allocate images with these names
# # (FI = front[:, :xl], LI = left[:yt, :], np.zeros((total_h, total_w)), ...)
# # so they MUST be pixels, not cm.
# # --------------------------------------------------------------------
# chess = chess_cm * px_per_cm

# shift_w = shift_w_cm * px_per_cm
# shift_h = shift_h_cm * px_per_cm
# inn_shift_w = inn_shift_w_cm * px_per_cm
# inn_shift_h = inn_shift_h_cm * px_per_cm
# total_w = total_w_cm * px_per_cm
# total_h = total_h_cm * px_per_cm
# xl = xl_cm * px_per_cm
# xr = xr_cm * px_per_cm
# yt = yt_cm * px_per_cm
# yb = yb_cm * px_per_cm


# # (width, height) in pixels, as expected by cv2.warpPerspective
# project_shapes = {
#     "front": (total_w, yt),
#     "back":  (total_w, yt),
#     "left":  (xl, total_h),
#     "right": (xl, total_h)
# }

# # pixel locations of the four points to be chosen.
# # you must click these pixels in the same order when running
# # the get_projection_map.py script
# project_keypoints = {
#     "front":    [(shift_w + chess       , shift_h),
#                  (shift_w + chess * 2   , shift_h),
#                  (shift_w + chess       , shift_h + chess),
#                  (shift_w + chess * 2   , shift_h + chess)],

#     "back":     [(shift_w + chess       , inn_shift_h + chess),
#                  (shift_w + chess * 2   , inn_shift_h + chess),
#                  (shift_w + chess       , inn_shift_h),
#                  (shift_w + chess * 2   , inn_shift_h)],

#     "left":     [(shift_w               , shift_h + chess * 2),
#                  (shift_w               , shift_h + chess),
#                  (shift_w + chess       , shift_h + chess * 2),
#                  (shift_w + chess       , shift_h + chess)],

#     "right":    [(inn_shift_w + chess   , shift_h + chess),
#                  (inn_shift_w + chess   , shift_h + chess * 2),
#                  (inn_shift_w           , shift_h + chess),
#                  (inn_shift_w           , shift_h + chess * 2)],
# }

# ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# car_image = cv2.imread(os.path.join(ROOT, "assets", "images", "bev_simu", "car.png"))
# car_width = xr - xl      # px
# car_heigth = yb - yt     # px
# car_image = cv2.resize(car_image, (car_width, car_heigth))