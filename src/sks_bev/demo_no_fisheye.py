import os
import cv2
import numpy as np
from PIL import Image
from pathlib import Path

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
    

def projection_maps():
    camera_names = settings.camera_names
    images = [os.path.join(os.getcwd(), "assets/images/no_fisheye_gr/", name + ".jpg ") for name in camera_names]

    project_shapes = settings.project_shapes
    project_keypoints = settings.project_keypoints

    projected = []
    project_matrices = {}

    for image_file, name in zip(images, camera_names):
        img = cv2.imread(image_file)
        gui = PointSelector(img, title=name)
        dst_points = project_keypoints[name]
        choice = gui.loop()

        if choice <= 0:
            print(f"Chưa chọn điểm cho camera {name}, dừng lại")
            return
        
        src = np.float32(gui.keypoints)
        dst = np.float32(dst_points)
        project_matrix = cv2.getPerspectiveTransform(src, dst)
        project_matrices[name] = project_matrix

        proj_image = project(img, project_matrix, project_shapes[name])
        proj_image = flip(proj_image, name)
        projected.append(proj_image)

        display_w, display_h = proj_image.shape[:2]
        display_image(f"{name}_projected", proj_image, width = display_w, height= display_h)

        cv2.imwrite(f"./results/{name}.png", proj_image)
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
            np.savez("project_matrices.npz", **project_matrices)

    except Exception as e:
        print(f"BirdView gặp lỗi: {e}")
        total_h = settings.total_h
        total_w = settings.total_w
        canvas = np.zeros((total_h, total_w, 3), dtype=np.uint8)

        for name, proj in zip(camera_names, projected):
            if proj is None or proj.size == 0:
                continue

            proj_h, proj_w = proj.shape[:2]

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

SRC_POINTS = {
    "front": [(397, 288), (935, 287), (361, 323), (984, 321)],
    "back":  [(361, 212), (953, 223), (313, 256), (999, 269)],
    "left":  [(338, 229), (991, 256), (261, 331), (1034, 370)],
    "right": [(364, 165), (1005, 153), (333, 278), (1081, 259)],
}

def projection_maps_nopoint():
    camera_names = settings.camera_names
    images = [os.path.join(os.getcwd(), "assets/images/no_fisheye_gr/", name + ".jpg ") for name in camera_names]

    project_shapes = settings.project_shapes
    project_keypoints = settings.project_keypoints

    projected = []
    project_matrices = {}

    for image_file, name in zip(images, camera_names):
        img = cv2.imread(image_file)
        dst_points = project_keypoints[name]
        src_points = SRC_POINTS[name]

        src = np.float32(src_points)
        dst = np.float32(dst_points)

        project_matrix = cv2.getPerspectiveTransform(src, dst)
        project_matrices[name] = project_matrix

        proj_image = project(img, project_matrix, project_shapes[name])
        proj_image = flip(proj_image, name)
        projected.append(proj_image)

        display_w, display_h = proj_image.shape[:2]
        display_image(f"{name}_projected", proj_image, width = display_w, height= display_h)

        cv2.imwrite(f"./results/{name}.png", proj_image)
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
            np.savez("project_matrices.npz", **project_matrices)

    except Exception as e:
        print(f"BirdView gặp lỗi: {e}")
        total_h = settings.total_h
        total_w = settings.total_w
        canvas = np.zeros((total_h, total_w, 3), dtype=np.uint8)

        for name, proj in zip(camera_names, projected):
            if proj is None or proj.size == 0:
                continue

            proj_h, proj_w = proj.shape[:2]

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


def demo(save_path=None, show=True):
    names = settings.camera_names  # front, back, left, right
    data = np.load("project_matrices.npz")
    mats = {name: data[name] for name in names}

    birdview = BirdView()
    birdview.load_weights_and_masks("./weights.png", "./masks.png")

    caps = {name: cv2.VideoCapture(f"assets/videos/{name}_cut.mp4") for name in names}
    fps = caps[names[0]].get(cv2.CAP_PROP_FPS) or 30
    delay = int(1000 / fps)

    writer = None
    n_frames = 0

    while True:
        frames = {}
        for name, cap in caps.items():
            ret, frame = cap.read()
            if not ret:
                break
            frames[name] = frame

        if len(frames) < len(names):       # có video đã hết
            if save_path:                  # đang lưu file -> dừng sau một lượt
                break
            for cap in caps.values():      # đang xem -> tua lại cả 4 cùng lúc
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        projected = []
        for name in names:
            p = project(frames[name], mats[name], settings.project_shapes[name])
            projected.append(flip(p, name))

        birdview.update_frames(projected)
        birdview.make_luminance_balance().stitch_all_parts()
        birdview.make_white_balance()
        birdview.copy_car_image()
        bev = birdview.image

        if save_path:
            if writer is None:
                h, w = bev.shape[:2]
                writer = cv2.VideoWriter(
                    save_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
                )
                if not writer.isOpened():
                    print("Không mở được VideoWriter, kiểm tra lại save_path/codec")
                    break
            writer.write(bev)
            n_frames += 1
            if n_frames % 100 == 0:
                print(f"Đã ghi {n_frames} frame")

        if show:
            cv2.imshow("BEV", bev)
            if cv2.waitKey(delay if not save_path else 1) & 0xFF == ord("q"):
                break

    for cap in caps.values():
        cap.release()
    if writer:
        writer.release()
        print(f"Đã lưu {n_frames} frame vào {save_path}")
    cv2.destroyAllWindows()

if __name__ == "__main__":
    if not Path("project_matrices.npz").is_file():
        # projection_maps()   
        projection_maps_nopoint()
    # demo("results/bev.mp4")  