"""
Calibrate camera bằng bàn cờ -> yaml/<dataset>/<camera>.yaml

Ví dụ:
    # 4 ảnh front/back/left/right.jpg trong một folder
    python src/demo_sks_bev/calibrate_camera.py -i assets/images/demo1 -r 1170x537 -grid 8x5 -o yaml/demo1 --debug

    # 4 video front/back/left/right.mp4 trong một folder
    python src/demo_sks_bev/calibrate_camera.py -v assets/videos/demo1 -grid 8x5 -framestep 10 -o yaml/demo1

    # 1 camera trực tiếp (c: calibrate, q: thoát)
    python src/demo_sks_bev/calibrate_camera.py -c 0 -name front -grid 8x5 -o yaml/demo1
"""
import argparse
import os
from pathlib import Path

import numpy as np
import cv2

from surround_view import param_settings as settings
from find_corners.chessboard import chess_board_corners

DEFAULT_OUTPUT_DIR = os.path.join(os.getcwd(), "yaml")
VIDEO_EXTENSIONS = ("mp4", "avi", "mov", "mkv")


MAX_RMS = 3.0          # px, lớn hơn coi như calibrate hỏng
MIN_FISHEYE_SAMPLES = 3


def check_result(rms, K, resolution):
    """Loại kết quả vô lý: tiêu cự âm/quá lớn, tâm ảnh nằm ngoài ảnh, sai số lớn."""
    w, h = resolution
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    problems = []
    if not (0 < fx < 10 * w and 0 < fy < 10 * w):
        problems.append(f"tiêu cự vô lý (fx={fx:.0f}, fy={fy:.0f})")
    if not (0 < cx < w and 0 < cy < h):
        problems.append(f"tâm ảnh nằm ngoài ảnh (cx={cx:.0f}, cy={cy:.0f})")
    if rms > MAX_RMS:
        problems.append(f"RMS quá lớn ({rms:.2f} px > {MAX_RMS})")
    return problems


def calibrate(objpoints, imgpoints, resolution, fisheye: bool):
    n_ok = len(objpoints)
    if n_ok == 0:
        return None
    if fisheye and n_ok < MIN_FISHEYE_SAMPLES:
        print(f"  Fisheye cần nhiều góc nhìn bàn cờ (>= {MIN_FISHEYE_SAMPLES}, nên >= 10), "
              f"mới có {n_ok}. Dùng -v / -c để lấy nhiều frame, hoặc bỏ -fisheye.")
        return None

    try:
        if fisheye:
            K = np.zeros((3, 3), dtype=np.float64)
            D = np.zeros((4, 1), dtype=np.float64)
            rvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(n_ok)]
            tvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(n_ok)]
            flags = (
                cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC
                + cv2.fisheye.CALIB_CHECK_COND
                + cv2.fisheye.CALIB_FIX_SKEW
            )
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-6)
            rms, K, D, _, _ = cv2.fisheye.calibrate(
                objpoints, imgpoints, resolution, K, D, rvecs, tvecs, flags, criteria
            )
        else:
            rms, K, D, _, _ = cv2.calibrateCamera(objpoints, imgpoints, resolution, None, None)
    except cv2.error as e:
        print(f"Lỗi khi calibrate: {e}")
        return None

    print(f"  RMS reprojection error: {rms:.4f} ({n_ok} mẫu)")
    problems = check_result(rms, K, resolution)
    if problems:
        print("  Kết quả không dùng được: " + "; ".join(problems))
        return None
    return resolution, K, D


def save_data(output_path, resolution, camera_matrix, dist_coeff, fisheye: bool):
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fs = cv2.FileStorage(str(out), cv2.FILE_STORAGE_WRITE)
    fs.write("resolution", np.int32(resolution))
    fs.write("camera_matrix", camera_matrix)
    fs.write("dist_coeffs", dist_coeff)
    fs.write("fisheye", int(fisheye))
    fs.release()
    print(f"Đã lưu thông số vào: {out}")


def calibrate_and_save(name, objpoints, imgpoints, resolution, output_dir, fisheye):
    result = calibrate(objpoints, imgpoints, resolution, fisheye)
    if result is None:
        print(f"[{name}] Calibrate thất bại (không đủ mẫu hợp lệ hoặc ma trận ill-conditioned).")
        return False
    res_out, K, D = result
    save_data(os.path.join(output_dir, f"{name}.yaml"), res_out, K, D, fisheye)
    return True


def calibrate_with_image(folder_path, extension, grid, resolution, output_path, fisheye, debug):
    folder = Path(folder_path)
    if not folder.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục: {folder_path}")

    for name in settings.camera_names:
        # mỗi camera có thông số riêng -> reset điểm cho từng camera
        objpoints, imgpoints = [], []

        p = folder / f"{name}.{extension}"
        if not p.is_file():
            print(f"Không tìm thấy {p}")
            continue

        img = cv2.imread(str(p))
        if img is None:
            print(f"Không đọc được: {p}")
            continue

        if resolution is not None and (img.shape[1], img.shape[0]) != resolution:
            img = cv2.resize(img, resolution)
        img_res = (img.shape[1], img.shape[0])

        found, objp, imgp, corners = chess_board_corners(img, grid, fisheye)
        if not found:
            print(f"Không tìm thấy bàn cờ ở {name}")
            continue

        objpoints.append(objp)
        imgpoints.append(imgp)
        if debug:
            vis = img.copy()
            cv2.drawChessboardCorners(vis, grid, corners, found)
            cv2.imshow(f"Chessboard - {name}", vis)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        print(f"[{name}] {img_res[0]}x{img_res[1]}")
        calibrate_and_save(name, objpoints, imgpoints, img_res, output_path, fisheye)


def collect_from_capture(cap, name, grid, resolution, framestep, fisheye, debug,
                         min_frames, interactive):
    """
    Đọc frame từ cap, lấy mỗi `framestep` frame một lần để tìm bàn cờ.
    interactive=True (camera): nhấn c để calibrate, q để thoát.
    interactive=False (video): chạy tới hết video (q để dừng sớm).
    Trả về (objpoints, imgpoints) hoặc None nếu huỷ.
    """
    objpoints, imgpoints = [], []
    i = -1
    font = cv2.FONT_HERSHEY_SIMPLEX
    show = interactive or debug
    frame_res = resolution

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if resolution is not None and (frame.shape[1], frame.shape[0]) != resolution:
            frame = cv2.resize(frame, resolution)
        frame_res = (frame.shape[1], frame.shape[0])

        if i % framestep == 0:
            found, objp, imgp, corners = chess_board_corners(frame, grid, fisheye)
            if found:
                objpoints.append(objp)
                imgpoints.append(imgp)
                if show:
                    cv2.drawChessboardCorners(frame, grid, corners, found)

        if show:
            cv2.putText(frame, f"{name} | mau: {len(objpoints)}/{min_frames}", (20, 30),
                        font, 0.7, (255, 200, 0), 2)
            if interactive:
                cv2.putText(frame, "c: calibrate | q: thoat", (20, 65), font, 0.7, (255, 200, 0), 2)
            cv2.imshow("calibrate", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                cv2.destroyWindow("calibrate")
                return None
            if interactive and key == ord("c"):
                if len(objpoints) < min_frames:
                    print(f"Mới có {len(objpoints)} mẫu, cần ít nhất {min_frames}")
                    continue
                break

    if show:
        cv2.destroyWindow("calibrate")
    return objpoints, imgpoints, frame_res


def calibrate_with_video(folder_path, grid, resolution, framestep, output_path, fisheye, debug,
                         min_frames=10):
    folder = Path(folder_path)
    if not folder.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục: {folder_path}")

    for name in settings.camera_names:
        video = next((folder / f"{name}.{ext}" for ext in VIDEO_EXTENSIONS
                      if (folder / f"{name}.{ext}").is_file()), None)
        if video is None:
            print(f"Không tìm thấy video cho {name} trong {folder}")
            continue

        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            print(f"Không mở được: {video}")
            continue
        print(f"[{name}] đang đọc {video} ...")
        result = collect_from_capture(cap, name, grid, resolution, framestep, fisheye, debug,
                                      min_frames, interactive=False)
        cap.release()
        if result is None:
            print("Đã huỷ.")
            return
        objpoints, imgpoints, frame_res = result
        if len(objpoints) < min_frames:
            print(f"[{name}] chỉ có {len(objpoints)} mẫu (< {min_frames}), vẫn thử calibrate")
        calibrate_and_save(name, objpoints, imgpoints, frame_res, output_path, fisheye)


def calibrate_with_camera(camera, name, grid, resolution, framestep, output_path, fisheye, debug,
                          min_frames=10):
    source = int(camera) if str(camera).isdigit() else camera
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Không mở được camera: {camera}")
        return
    if resolution is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])

    result = collect_from_capture(cap, name, grid, resolution, framestep, fisheye, debug,
                                  min_frames, interactive=True)
    cap.release()
    cv2.destroyAllWindows()
    if result is None:
        print("Đã huỷ.")
        return
    objpoints, imgpoints, frame_res = result
    calibrate_and_save(name, objpoints, imgpoints, frame_res, output_path, fisheye)


def parse_args():
    parser = argparse.ArgumentParser(description="Calibrate camera bằng bàn cờ")

    # chọn 1 trong 3 nguồn
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("-i", "--images", type=str, help="folder chứa front/back/left/right.jpg")
    src.add_argument("-v", "--videos", type=str, help="folder chứa front/back/left/right.mp4")
    src.add_argument("-c", "--camera", type=str, help="index hoặc url của camera")

    parser.add_argument("-name", "--name", choices=settings.camera_names, default="front",
                        help="tên camera khi calibrate bằng camera trực tiếp")
    parser.add_argument("-ext", "--extension", default="jpg", help="đuôi file ảnh")
    parser.add_argument("-grid", "--grid", default="9x6", help="số góc trong của bàn cờ, vd 8x5")
    parser.add_argument("-r", "--resolution", default=None,
                        help="resize ảnh về WxH trước khi calibrate (mặc định: giữ kích thước gốc)")
    parser.add_argument("-framestep", type=int, default=1, help="lấy 1 frame mỗi n frame (video/camera)")
    parser.add_argument("-min", "--min_frames", type=int, default=10,
                        help="số mẫu tối thiểu với video/camera")
    parser.add_argument("-o", "--output", default=DEFAULT_OUTPUT_DIR, help="folder lưu các file yaml")
    parser.add_argument("-fisheye", "--fisheye", action="store_true", help="camera fisheye")
    parser.add_argument("-debug", "--debug", action="store_true", help="hiện ảnh để debug")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    grid = tuple(int(x) for x in args.grid.split("x"))
    resolution = tuple(int(x) for x in args.resolution.split("x")) if args.resolution else None
    os.makedirs(args.output, exist_ok=True)

    if args.images is not None:
        calibrate_with_image(args.images, args.extension, grid, resolution,
                             args.output, args.fisheye, args.debug)
    elif args.videos is not None:
        calibrate_with_video(args.videos, grid, resolution, args.framestep,
                             args.output, args.fisheye, args.debug, args.min_frames)
    else:
        calibrate_with_camera(args.camera, args.name, grid, resolution, args.framestep,
                              args.output, args.fisheye, args.debug, args.min_frames)
