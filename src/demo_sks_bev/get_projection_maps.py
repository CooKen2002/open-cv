import argparse
import os
from pathlib import Path
import cv2
import numpy as np

from surround_view.fisheye_camera import *
import surround_view.param_settings as settings
from surround_view.fisheye_camera import undistort, project, flip

def get_projection_map(camera_name, frame, src_points):

    und_frame = undistort(frame)
    dst_points = settings.project_keypoints[camera_name]
    src = np.float32(src_points)
    dst = np.float32(dst_points)
    project_matrix = cv2.getPerspectiveTransform(src, dst)
    proj_frame = project(und_frame, project_matrix, settings.project_shapes[camera_name])

    return proj_frame


def project_with_images(images_folder_path, scale, shift, debug):
    folder = Path(images_folder_path)

    if not folder.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục: {images_folder_path}")

    for name in settings.camera_names:
        p = folder / f"{name}.png"
        if not p.is_file():
            print(f"Không tìm thấy {p}")
            return None

        frame = cv2.imread(p)
        if frame is None:
            print(f"Không đọc được: {p}")
            continue
        while True:
            und_frame = undistort(frame)
            dst_points = settings.project_keypoints[name]
            # src = np.float32(src_points) TODO: thêm gui lấy bốn điểm
            dst = np.float32(dst_points)
            project_matrix = cv2.getPerspectiveTransform(src, dst)
            proj_frame = project(und_frame, project_matrix, settings.project_shapes[name])
            proj_frame = flip(proj_frame, name)

            # TODO: GUI HIỆN canva ghép vào bev


def parse_args():
    parser = argparse.ArgumentParser()

    # choose input
    parser.add_argument("-i", "--images", type=str, default="assets", help="input images folder")

    # scale and shift
    parser.add_argument("-scale", nargs="+", default=None,
                        help="scale the undistorted image")
    parser.add_argument("-shift", nargs="+", default=None,
                        help="shift the undistorted image")
    # debug mode
    parser.add_argument("-debug", "--debug", action="store_true", help="display for debug")

    return parser.parse_args()

if __name__ == "__main__":

    args = parse_args()
    print(args)
    if args.images is not None:
        project_with_images()