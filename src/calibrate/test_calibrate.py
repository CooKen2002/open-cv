import cv2
import glob
import numpy as np

from src.calibrate.gui import PointSelector

def load_camera_params(camera_file):
    fs = cv2.FileStorage(camera_file, cv2.FILE_STORAGE_READ)
    K = fs.getNode("camera_matrix").mat()
    D = fs.getNode("dist_coeffs").mat()
    res = fs.getNode("resolution").mat().flatten()
    fs.release()
    return K, D, (int(res[0]), int(res[1]))


def undistort(image, camera_matrix, dist_coeffs, resolution):
    width, height = resolution

    new_matrix, _ = cv2.getOptimalNewCameraMatrix(
        camera_matrix,
        dist_coeffs,
        (width, height),
        alpha=0,
    )
    # new_matrix[0, 0] *= scale_xy[0]
    # new_matrix[1, 1] *= scale_xy[1]
    # new_matrix[0, 2] += shift_xy[0]
    # new_matrix[1, 2] += shift_xy[1]

    map1, map2 = cv2.initUndistortRectifyMap(
        camera_matrix,
        dist_coeffs,
        np.eye(3),
        new_matrix,
        (width, height),
        cv2.CV_16SC2
    )
    result = cv2.remap(image, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return result

def project(image, src, w_cm, h_cm, px_per_cm=10, margin=150):
    w, h = w_cm * px_per_cm, h_cm * px_per_cm
    dst = [(margin, margin), (margin + w, margin),
           (margin, margin + h), (margin + w, margin + h)]      # đúng thứ tự TL, TR, BL, BR
    H, _ = cv2.findHomography(np.float64(src), np.float64(dst))
    return cv2.warpPerspective(image, H, (int(w + 2 * margin), int(h + 2 * margin)))

def main():
    K, D, res = load_camera_params("E:/workspace/Cuong/open-cv/yaml/new.yaml")
    img = cv2.imread("./assets/images/test_img/11302026.jpg")
    
    if img is None:
        raise SystemExit("Không đọc được ảnh")
    if (img.shape[1], img.shape[0]) != res:
        print(f"Cảnh báo: ảnh {img.shape[1]}x{img.shape[0]} khác calibrate {res[0]}x{res[1]}")
        img = cv2.resize(img, res)

    # undis_img = undistort(img, K, D, res)
    # cv2.imshow("after_undis", undis_img)

    gui = PointSelector(img, title = "choose point")
    gui.loop()
    print(gui.keypoints)

    # img = cv2.resize(img, (640, 480))
    cv2.imshow("b4", img)

    new_img = project(img, gui.keypoints, w_cm=30, h_cm= 22 )
    cv2.imshow("after", new_img)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()