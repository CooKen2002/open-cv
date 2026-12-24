import cv2
import numpy as np

# OpenCV 5 moved the cv2.fisheye.CALIB_* flags to cv2.CALIB_*
FISHEYE_FLAGS = cv2.fisheye if hasattr(cv2.fisheye, "CALIB_FIX_SKEW") else cv2

def calibrate_with_images(img: np.ndarray, grid_size: tuple[int, int]):
    grid_points = np.zeros((1, np.prod(grid_size), 3), np.float32)
    grid_points[0, :, :2] = np.indices(grid_size).T.reshape(-1, 2)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(
            gray,
            grid_size,
            cv2.CALIB_CB_ADAPTIVE_THRESH +
            cv2.CALIB_CB_NORMALIZE_IMAGE +
            cv2.CALIB_CB_FILTER_QUADS
    )
    if found:
        term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), term)
    
    return found, corners

def calibrate_with_videos():
    W = 640
    H = 480
    grid_size = (8,5)
    grid_points = np.zeros((1, np.prod(grid_size), 3), np.float32)
    grid_points[0, :, :2] = np.indices(grid_size).T.reshape(-1, 2)

    objpoints = []  # 3d point in real world space
    imgpoints = []  # 2d points in image plane

    cap = cv2.VideoCapture("./assets/videos/11_10_19_27_11_2026/chess_around_640x480.mp4")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        found, corners = calibrate_with_images(frame, grid_size)
        if found:
            cv2.drawChessboardCorners(frame, grid_size, corners, found)
            cv2.imshow('Video Playback', frame) 
        else: 
            continue

        key = cv2.waitKey(0) & 0xFF

        if key == ord("q"):  # Press 'q' to quit
            break
        elif key == ord("a"):  # Press a for add 
            imgpoints.append(corners)
            objpoints.append(grid_points)
            continue
        elif key == ord("c"):  # Press Spacebar for the next frame
            N_OK = len(objpoints)
            K = np.zeros((3, 3))
            D = np.zeros((4, 1))
            rvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(N_OK)]
            tvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(N_OK)]
            calibration_flags = (FISHEYE_FLAGS.CALIB_RECOMPUTE_EXTRINSIC +
                                FISHEYE_FLAGS.CALIB_CHECK_COND +
                                FISHEYE_FLAGS.CALIB_FIX_SKEW)

            ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
                objpoints,
                imgpoints,
                (W, H),
                None,
                None)
            K = mtx
            D = dist

            fs = cv2.FileStorage('./yaml/new.yaml', cv2.FILE_STORAGE_WRITE)
            fs.write("resolution", np.int32([W, H]))
            fs.write("camera_matrix", K)
            fs.write("dist_coeffs", D)
            fs.release()
            break
        elif key == ord(" "):  # Press Spacebar for the next frame
            continue

    cap.release()
    cv2.destroyAllWindows()

def live_calibrate():
    W = 640
    H = 480
    grid_size = (8, 5)
    grid_points = np.zeros((1, np.prod(grid_size), 3), np.float32)
    grid_points[0, :, :2] = np.indices(grid_size).T.reshape(-1, 2)

    objpoints = []
    imgpoints = []

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)

    if not cap.isOpened():
        raise RuntimeError("Could not open camera")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        image_size = (w, h)

        found, corners = calibrate_with_images(frame, grid_size)
        display = frame.copy()
        if found:
            cv2.drawChessboardCorners(display, grid_size, corners, found)

        cv2.imshow("Live Calibration", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("a") and found:
            imgpoints.append(corners)
            objpoints.append(grid_points)
            print(f"Added sample #{len(objpoints)}")
        elif key == ord("c"):
            if len(objpoints) < 5:
                print("Need at least 5 captured samples before calibrating.")
                continue

            ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
                objpoints,
                imgpoints,
                image_size,
                None,
                None,
            )

            fs = cv2.FileStorage("./yaml/new.yaml", cv2.FILE_STORAGE_WRITE)
            fs.write("resolution", np.int32(list(image_size)))
            fs.write("camera_matrix", mtx)
            fs.write("dist_coeffs", dist)
            fs.release()
            print("Saved calibration to ./yaml/new.yaml")
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    live_calibrate()
    # calibrate_with_videos()

    # img = cv2.imread("./assets/images/test_img/11302026.jpg")
    # img = cv2.resize(img, (480,640))
    # height, width = (480,640) #img.shape[:2]
    # objpoints = []  # 3d point in real world space
    # imgpoints = []  # 2d points in image plane
    # grid_size = (8,5)
    # grid_points = np.zeros((1, np.prod(grid_size), 3), np.float32)
    # grid_points[0, :, :2] = np.indices(grid_size).T.reshape(-1, 2)
    # found, corners = calibrate_with_images(img, grid_size)
    # print(found)
    # imgpoints.append(corners)
    # objpoints.append(grid_points)
    # N_OK = len(objpoints)
    # K = np.zeros((3, 3))
    # D = np.zeros((4, 1))
    # rvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(N_OK)]
    # tvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(N_OK)]
    # calibration_flags = (cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC +
    #                     cv2.fisheye.CALIB_CHECK_COND +
    #                     cv2.fisheye.CALIB_FIX_SKEW)

    # ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
    #     objpoints,
    #     imgpoints,
    #     (width, height),
    #     None,
    #     None)
    # K = mtx
    # D = dist

    # fs = cv2.FileStorage('./yaml/new.yaml', cv2.FILE_STORAGE_WRITE)
    # fs.write("resolution", np.int32([width, height]))
    # fs.write("camera_matrix", K)
    # fs.write("dist_coeffs", D)
    # fs.release()