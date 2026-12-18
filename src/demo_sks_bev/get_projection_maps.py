"""
Chọn 4 điểm trên ảnh đã undistort để tính ma trận chiếu (project_matrix) cho từng camera.
Ma trận được lưu thêm vào yaml/<dataset>/<camera>.yaml.

Thứ tự 4 điểm khớp với settings.project_keypoints[camera] (theo hướng nhìn camera, "trên" = xa xe):
    0: góc trên-phải ô đen trái      1: góc trên-trái ô đen phải
    2: góc dưới-phải ô đen trái      3: góc dưới-trái ô đen phải

--auto: tự detect 2 ô đen hai bên bàn cờ, mở GUI với điểm đã detect để kiểm tra/kéo chỉnh.
--auto --yes: detect xong lưu luôn, không mở GUI.

Ví dụ:
    python src/demo_sks_bev/get_projection_maps.py -i assets/images/demo1 -y yaml/demo1
    python src/demo_sks_bev/get_projection_maps.py -i assets/images/demo1 -y yaml/demo1 -camera front -scale 0.7 0.8 -shift -150 -100
    python src/demo_sks_bev/get_projection_maps.py -i assets/images/demo2 -y yaml/demo2 --auto -grid 8x5 --debug -o results/demo2
"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np

import surround_view.param_settings as settings
from surround_view import CameraModel, PointSelector, display_image, flip, project
from surround_view.simple_gui import fit_to_screen
from find_corners.black_squares import detect_black_squares

PREVIEW_WINDOW = "BEV preview"


def paste_on_canvas(canvas, proj_image, camera_name):
    """Dán ảnh đã chiếu + flip vào đúng vị trí trên khung bev (chỉ pixel khác đen)."""
    h, w = proj_image.shape[:2]
    if camera_name == "back":
        y, x = settings.total_h - h, 0
    elif camera_name == "right":
        y, x = 0, settings.total_w - w
    else:  # front, left
        y, x = 0, 0
    region = canvas[y:y + h, x:x + w]
    mask = np.any(proj_image > 0, axis=2)
    region[mask] = proj_image[mask]
    return canvas


def draw_layout(canvas):
    """Vẽ khung xe và các điểm đích để dễ căn chỉnh."""
    out = canvas.copy()
    cv2.rectangle(out, (settings.xl, settings.yt), (settings.xr, settings.yb), (0, 255, 0), 3)
    return out


def initial_points_from_matrix(model):
    """Nếu yaml đã có project_matrix thì tính ngược lại 4 điểm nguồn để sửa tiếp."""
    if model.project_matrix is None:
        return None
    dst = np.float32(settings.project_keypoints[model.camera_name]).reshape(-1, 1, 2)
    try:
        src = cv2.perspectiveTransform(dst, np.linalg.inv(model.project_matrix))
    except np.linalg.LinAlgError:
        return None
    return [tuple(map(int, p)) for p in src.reshape(-1, 2)]


def get_projection_map(model, und_image, base_canvas, initial_points=None):
    """Mở GUI chọn điểm. Trả về ảnh đã chiếu+flip nếu xác nhận, None nếu huỷ."""
    name = model.camera_name
    dst = np.float32(settings.project_keypoints[name])

    def on_change(points):
        canvas = base_canvas.copy()
        if len(points) == 4:
            M = cv2.getPerspectiveTransform(np.float32(points), dst)
            proj = flip(project(und_image, M, model.project_shape), name)
            paste_on_canvas(canvas, proj, name)
        cv2.imshow(PREVIEW_WINDOW, fit_to_screen(draw_layout(canvas), 720, 900))

    gui = PointSelector(und_image, title=f"{name} - chon 4 diem", on_change=on_change,
                        initial_points=initial_points or initial_points_from_matrix(model))
    ok = gui.loop()
    cv2.destroyWindow(gui.title)
    if not ok:
        return None

    model.project_matrix = cv2.getPerspectiveTransform(np.float32(gui.keypoints), dst)
    print(f"[{name}] src points = {gui.keypoints}")
    return model.flip(model.project(und_image))


def find_image(folder, name, extension):
    for ext in (extension, "jpg", "png", "jpeg"):
        p = folder / f"{name}.{ext}"
        if p.is_file():
            return p
    return None


def auto_detect(model, und_image, chess_grid, debug, out_folder):
    """Detect 4 điểm từ 2 ô đen. Trả về list 4 điểm (int) hoặc None."""
    name = model.camera_name
    points, debug_img, msg = detect_black_squares(und_image, chess_grid)
    print(f"[{name}] auto detect: {msg}" + (f" -> {points.round(1).tolist()}" if points is not None else ""))
    if debug:
        if out_folder:
            cv2.imwrite(os.path.join(out_folder, f"{name}_detect.png"), debug_img)
        display_image(f"{name} - detect (Enter/q)", debug_img)
        cv2.destroyAllWindows()
    if points is None:
        return None
    return [tuple(int(round(v)) for v in p) for p in points], points


def project_with_images(images_folder, yaml_folder, cameras, extension, scale, shift, out_folder,
                        auto=False, yes=False, chess_grid=None, debug=False):
    folder = Path(images_folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục: {images_folder}")

    # load toàn bộ camera để preview cả các camera đã có ma trận
    models, images = {}, {}
    for name in settings.camera_names:
        yaml_file = os.path.join(yaml_folder, f"{name}.yaml")
        img_file = find_image(folder, name, extension)
        if not os.path.isfile(yaml_file) or img_file is None:
            print(f"Bỏ qua {name}: thiếu {yaml_file if not os.path.isfile(yaml_file) else 'ảnh'}")
            continue
        model = CameraModel(yaml_file, name)
        if name in cameras and (scale is not None or shift is not None):
            model.set_scale_and_shift(scale or model.scale_xy, shift or model.shift_xy)
        models[name] = model
        images[name] = cv2.imread(str(img_file))

    canvas = np.zeros((settings.total_h, settings.total_w, 3), np.uint8)
    for name, model in models.items():
        if name not in cameras and model.project_matrix is not None:
            paste_on_canvas(canvas, model.process(images[name]), name)

    if out_folder:
        os.makedirs(out_folder, exist_ok=True)

    for name in cameras:
        if name not in models:
            continue
        model = models[name]
        und = model.undistort(images[name])

        detected = auto_detect(model, und, chess_grid, debug, out_folder) if auto else None
        if detected is not None and yes:
            dst = np.float32(settings.project_keypoints[name])
            model.project_matrix = cv2.getPerspectiveTransform(detected[1], dst)
            proj = model.flip(model.project(und))
        else:
            if auto and detected is None:
                if yes:
                    print(f"[{name}] detect thất bại, bỏ qua (đang chạy --yes)")
                    continue
                print(f"[{name}] detect thất bại -> chọn điểm bằng tay")
            proj = select_points(model, und, canvas, detected[0] if detected else None,
                                 show_input=not auto)
            if proj is None:
                print(f"[{name}] huỷ, không lưu")
                continue

        model.save_data()
        print(f"[{name}] đã lưu project_matrix vào {model.camera_file}")
        paste_on_canvas(canvas, proj, name)
        if out_folder:
            cv2.imwrite(os.path.join(out_folder, f"{name}_proj.png"), proj)

    cv2.destroyAllWindows()
    if out_folder:
        cv2.imwrite(os.path.join(out_folder, "bev_preview.png"), draw_layout(canvas))
    if not yes:
        display_image("BEV (chua tron) - Enter/q de dong", draw_layout(canvas), max_w=720, max_h=900)
        cv2.destroyAllWindows()


def select_points(model, und, canvas, initial_points, show_input=True):
    """Hiện ảnh đầu vào (tuỳ chọn) rồi mở GUI chọn điểm."""
    name = model.camera_name
    if show_input:
        if not display_image(f"{name} - {'undistorted' if model.fisheye else 'anh goc'} (Enter: tiep, q: bo qua)", und):
            cv2.destroyAllWindows()
            print(f"[{name}] bỏ qua. Có thể chỉnh -scale/-shift rồi chạy lại.")
            return None
        cv2.destroyAllWindows()
    return get_projection_map(model, und, canvas, initial_points)


def parse_args():
    parser = argparse.ArgumentParser(description="Tính project_matrix cho từng camera")
    parser.add_argument("-i", "--images", required=True, help="folder chứa ảnh front/back/left/right")
    parser.add_argument("-y", "--yaml", required=True, help="folder chứa các file yaml đã calibrate")
    parser.add_argument("-camera", "--camera", nargs="+", choices=settings.camera_names,
                        default=settings.camera_names, help="camera cần chọn điểm (mặc định: cả 4)")
    parser.add_argument("-ext", "--extension", default="jpg", help="đuôi file ảnh")
    parser.add_argument("-scale", nargs=2, type=float, default=None, help="scale x y của ảnh undistort")
    parser.add_argument("-shift", nargs=2, type=float, default=None, help="shift x y của ảnh undistort")
    parser.add_argument("-o", "--output", default=None, help="folder lưu ảnh đã chiếu / debug (tuỳ chọn)")
    parser.add_argument("--auto", action="store_true", help="tự detect 2 ô đen hai bên bàn cờ")
    parser.add_argument("--yes", action="store_true", help="với --auto: lưu luôn, không mở GUI")
    parser.add_argument("-grid", "--grid", default=None,
                        help="số góc trong bàn cờ (vd 8x5), giúp loại bàn cờ khi detect ô đen")
    parser.add_argument("--debug", action="store_true", help="hiện/lưu ảnh debug của bước detect")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(args)
    chess_grid = tuple(int(x) for x in args.grid.split("x")) if args.grid else None
    project_with_images(args.images, args.yaml, args.camera, args.extension,
                        args.scale, args.shift, args.output,
                        auto=args.auto, yes=args.yes, chess_grid=chess_grid, debug=args.debug)
