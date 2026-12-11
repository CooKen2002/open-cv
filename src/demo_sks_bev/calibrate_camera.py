import argparse
import os
import numpy as np
import cv2
from pathlib import Path

from surround_view import param_settings as settings

TARGET_DIR = os.path.join(os.getcwd(), "yaml/")
DEFAULT_PARAM_FILE = os.path.join(TARGET_DIR, "camera_params.yaml")

def chess_board_corners(frame: np.ndarray, grid_size: tuple[int, int], fisheye: bool):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        + cv2.CALIB_CB_NORMALIZE_IMAGE
        + cv2.CALIB_CB_FILTER_QUADS
    )

    found, corners = cv2.findChessboardCorners(gray, grid_size, flags)

    if not found or corners is None:
        return False, None, None, None
    
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)

    cols, rows = grid_size
    objp = np.zeros((1, cols * rows, 3), np.float64)
    grid_x, grid_y = np.meshgrid(np.arange(cols), np.arange(rows))
    objp[0, :, 0] = grid_x.reshape(-1)
    objp[0, :, 1] = grid_y.reshape(-1)

    if fisheye:
        imgp = corners.reshape(1, -1, 2).astype(np.float64)
    else:
        objp = objp.reshape(-1, 3).astype(np.float32)
        imgp = corners.astype(np.float32)

    return True, objp, imgp, corners

def calibrate(objpoints, imgpoints, resolution, fisheye: bool):
    n_ok = len(objpoints)
    if n_ok == 0:
        return None
    
    if fisheye:
        K = np.zeros((3, 3), dtype=np.float64)
        D = np.zeros((4, 1), dtype=np.float64)
        rvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(n_ok)]
        tvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(n_ok)]
        calibration_flags = (
            cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC
            + cv2.fisheye.CALIB_CHECK_COND
            + cv2.fisheye.CALIB_FIX_SKEW
        )
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-6)
        ret, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
            objpoints, imgpoints, resolution, K, D, rvecs, tvecs, calibration_flags, criteria
        )
    else:
        ret, K, D, rvecs, tvecs = cv2.calibrateCamera(
            objpoints, imgpoints, resolution, None, None
        )

    if not ret:
        return None
    return resolution, K, D

def save_data(output_path: str, resolution: tuple[int, int], camera_matrix, dist_coeff):
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fs = cv2.FileStorage(str(out), cv2.FILE_STORAGE_WRITE)
    fs.write("resolution", np.int32(resolution))
    fs.write("camera_matrix", camera_matrix)
    fs.write("dist_coeffs", dist_coeff)
    fs.release()

def calibrate_with_image(
    folder_path: str,
    extension: str,
    grid: tuple[int, int],
    resolution: tuple[int, int],
    output_path: str,
    fisheye: bool,
    debug: bool
):
    folder = Path(folder_path)
    if not folder.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục: {folder_path}")

    objpoints = []
    imgpoints = []

    for name in settings.camera_names:
        p = folder / f"{name}.{extension}"
        if not p.is_file():
            print(f"Không tìm thấy {p}")
            continue

        img = cv2.imread(p)
        if img is None:
            print(f"Không đọc được: {p}")
            continue

        if (img.shape[1], img.shape[0]) != resolution:
            img = cv2.resize(img, resolution)

        found, objp, imgp, corners = chess_board_corners(img, grid, fisheye)

        if found:
            objpoints.append(objp)
            imgpoints.append(imgp)
            if debug:
                vis = img.copy()
                cv2.drawChessboardCorners(vis, grid, corners, found)
                cv2.imshow(f"Chessboard - {name}", vis)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
        else:
            print(f"Không tìm thấy bàn cờ ở {name}")

        result = calibrate(objpoints, imgpoints, resolution, fisheye)
        if result is None:
            print("Calibrate thất bại (không đủ ảnh hợp lệ hoặc ma trận ill-conditioned).")
            return

        res_out, K, D = result
        save_data(f"{output_path}/{name}.yaml", res_out, K, D)
        print(f"Đã lưu thông số vào: {output_path}/{name}.yaml")

def calibrate_with_video(folder_path, grid, resolution, framestep, output_path, fisheye, debug):
    #TODO: làm với video có bàn cờ -> đọc từng frame 
    pass

def calibrate_with_camera(camera, grid, resolution, framestep, output_path, fisheye, debug):
    #TODO: làm với luồng cam trực tiếp có bàn cờ -> đọc từng frame
    pass

def parse_args():
    parser = argparse.ArgumentParser()

    # choose input
    parser.add_argument("-i", "--images", type=str, default="assets", help="input images folder")
    parser.add_argument("-v", "--videos", type=str, default="assets", help="input videos folder")
    parser.add_argument("-c", "--camera", type=int, default=0, help="input camera device")
    
    # chessboard pattern size
    parser.add_argument("-grid", "--grid", default="9x6", help="size of the calibrate grid pattern")
    parser.add_argument("-r", "--resolution", default="640x480", help="resolution of the camera image")
    parser.add_argument("-framestep", type=int, default=1, help="use every nth frame in the video")
    parser.add_argument("-o", "--output", default=DEFAULT_PARAM_FILE, help="path to output yaml file")
    parser.add_argument("-fisheye", "--fisheye", action="store_true", help="set true if this is a fisheye camera")

    # debug mode
    parser.add_argument("-debug", "--debug", action="store_true", help="display for debug")

    return parser.parse_args()

if __name__ == "__main__":
    os.makedirs(TARGET_DIR, exist_ok=True)

    args = parse_args()
    grid = tuple(int(x) for x in args.grid.split("x"))
    resolution = tuple(int(x) for x in args.resolution.split("x"))
    framestep = args.framestep
    output = args.output
    fisheye = args.fisheye
    debug = args.debug
    print(args)
    
    if args.images is not None:
        calibrate_with_image(
            folder_path=args.images,
            extension="jpg", 
            grid=grid, 
            resolution=resolution, 
            output_path=output, 
            fisheye=fisheye,
            debug=debug
        )
    elif args.videos is not None:
        calibrate_with_video(
            folder_path=args.videos, 
            grid=grid, 
            resolution=resolution, 
            framestep=framestep, 
            output_path=output, 
            fisheye=fisheye,
            debug=debug
        )
    elif args.camera is not None:
        calibrate_with_camera(
            camera=args.videos, 
            grid=grid, 
            resolution=resolution, 
            framestep=framestep, 
            output_path=output, 
            fisheye=fisheye,
            debug=debug
        )