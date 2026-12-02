import os
import cv2
import numpy as np
from PIL import Image

import src.sks_bev.surround_view.sks_param_settings as settings
from src.sks_bev.surround_view.fisheye_camera import FisheyeCameraModel
from src.sks_bev.surround_view.simple_gui import display_image, PointSelector
from src.sks_bev.surround_view.birdview import BirdView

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
    
def get_matrix(src, dst):
    return

def main():
    camera_names = settings.camera_names
    images = [os.path.join(os.getcwd(), "assets/images/an1", name + ".jpg") for name in camera_names]

    project_shapes = settings.project_shapes
    project_keypoints = settings.project_keypoints

    projected = []

    for image_file, name in zip(images, camera_names):
        print(project_shapes[name])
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
        display_image(f"{name}_projected", proj_image)

        cv2.imwrite(f"./results/{name}.png", proj_image)
        projected.append(proj_image)
        cv2.destroyAllWindows()

    birdview = BirdView()
    Gmat, Mmat = birdview.get_weights_and_masks(projected)
    birdview.update_frames(projected)
    birdview.make_luminance_balance().stitch_all_parts()
    birdview.make_white_balance()
    birdview.copy_car_image()
    ret = display_image("BirdView Result", birdview.image)
    cv2.imwrite(f"./results/finalbev.png", proj_image)

    if ret > 0:
        Image.fromarray((Gmat * 255).astype(np.uint8)).save("weights.png")
        Image.fromarray(Mmat.astype(np.uint8)).save("masks.png")

if __name__ == "__main__":
    main()