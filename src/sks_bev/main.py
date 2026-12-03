import os
import cv2
import numpy as np
from PIL import Image

import surround_view.sks_param_settings as settings
from surround_view.fisheye_camera import FisheyeCameraModel
from surround_view.simple_gui import display_image, PointSelector
from surround_view.birdview import BirdView

def project(image, project_matrix, project_shape):
    result = cv2.warpPerspective(image, project_matrix, project_shape)
    return result

def flip(image, camera_name):
    if camera_name == "front":
        return image.copy()

    elif camera_name == "back":
        return image.copy()[::-1, ::-1, :]

    elif camera_name == "left":
        return cv2.transpose(image)[::-1]

    else:
        return np.flip(cv2.transpose(image), 1)
    

def main():
    camera_names = settings.camera_names
    images = [os.path.join(os.getcwd(), "assets/images/an1/", name + ".jpg") for name in camera_names]

    project_shapes = settings.project_shapes
    
    print(project_shapes)
    project_keypoints = settings.project_keypoints
    print(settings.total_w, settings.total_h)
    projected = []

    for image_file, name in zip(images, camera_names):
        img = cv2.imread(image_file)
        gui = PointSelector(img, title=name)
        dst_points = project_keypoints[name]
        print(dst_points)
        choice = gui.loop()
        if choice > 0:
            src = np.float32(gui.keypoints)
            dst = np.float32(dst_points)
            project_matrix = cv2.getPerspectiveTransform(src, dst)

        proj_image = project(img, project_matrix, project_shapes[name])
        # proj_image = flip(proj_image, name)
        print(f"proj_image{name}", proj_image.shape[:2])
        display_h, display_w = project_shapes[name]
        display_image(f"{name}_projected", proj_image, width = display_w, height= display_h)
        cv2.imwrite(f"./results/{name}.png", proj_image)
        projected.append(proj_image)
        cv2.destroyAllWindows()

    try:
        birdview = BirdView()
        Gmat, Mmat = birdview.get_weights_and_masks(projected)
        birdview.update_frames(projected)

        birdview.make_luminance_balance().stitch_all_parts()
        birdview.make_white_balance()
        birdview.copy_car_image()

        ret = display_image("BirdView Result", birdview.image, width=settings.total_w, height=settings.total_h)
        cv2.imwrite("./results/finalbev.png", birdview.image)

        if ret > 0:
            Image.fromarray((Gmat * 255).astype(np.uint8)).save("weights.png")
            Image.fromarray(Mmat.astype(np.uint8)).save("masks.png")

    except Exception as e:
        print(f"BirdView gặp lỗi: {e}")
        total_h = settings.total_h
        total_w = settings.total_w
        canvas = np.zeros((total_h, total_w, 3), dtype=np.uint8)

        for name, proj in zip(camera_names, projected):
            if proj is None or proj.size == 0:
                continue

            # Đúng thứ tự: shape[:2] là (height, width)
            proj_h, proj_w = proj.shape[:2]

            # Xác định tọa độ góc trên-trái (x, y) trên canvas
            if name == "front":
                x, y = 0, 0
            elif name == "back":
                x, y = 0, total_h - proj_h
            elif name == "left":
                x, y = 0, 0
            elif name == "right":
                x, y = total_w - proj_w, 0
            else:
                print(f"Camera không xác định: {name}")
                continue

            # Giới hạn tọa độ trong phạm vi canvas (0..total_w, 0..total_h)
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(total_w, x + proj_w)
            y2 = min(total_h, y + proj_h)

            if x2 > x1 and y2 > y1:
                crop_x1 = x1 - x
                crop_y1 = y1 - y
                crop_x2 = crop_x1 + (x2 - x1)
                crop_y2 = crop_y1 + (y2 - y1)
                canvas[y1:y2, x1:x2] = proj[crop_y1:crop_y2, crop_x1:crop_x2]

        cv2.imwrite("./results/fallback_bev.png", canvas)
        display_image("fallback bev", canvas, width=total_w, height=total_h)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()