import cv2
import numpy as np

CHESS_FLAGS = (
    cv2.CALIB_CB_ADAPTIVE_THRESH
    + cv2.CALIB_CB_NORMALIZE_IMAGE
    + cv2.CALIB_CB_FILTER_QUADS
)


def find_chessboard(gray, grid_size):
    """Tìm các góc trong của bàn cờ (đã refine subpixel). Trả về corners (N,1,2) hoặc None."""
    found, corners = cv2.findChessboardCorners(gray, grid_size, CHESS_FLAGS)
    if not found or corners is None:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    return cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)


def chess_board_corners(frame: np.ndarray, grid_size: tuple[int, int], fisheye: bool):
    """Tìm bàn cờ + tạo cặp (objp, imgp) cho calibrate."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners = find_chessboard(gray, grid_size)
    if corners is None:
        return False, None, None, None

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
