import os
import numpy as np
import cv2

from . import param_settings as settings


def align_to_calibration_resolution(image, resolution):
    """Resize ảnh về đúng resolution (w, h) lúc calibrate."""
    width, height = (int(v) for v in resolution)
    if image.shape[1] == width and image.shape[0] == height:
        return image
    interpolation = cv2.INTER_AREA if image.shape[1] > width else cv2.INTER_LINEAR
    return cv2.resize(image, (width, height), interpolation=interpolation)


def project(image, project_matrix, project_shape):
    return cv2.warpPerspective(image, project_matrix, project_shape)


def flip(image, camera_name):
    """Xoay ảnh đã chiếu về đúng hướng trong khung bev."""
    if camera_name == "front":
        return image.copy()
    elif camera_name == "back":
        return image.copy()[::-1, ::-1, :]
    elif camera_name == "left":
        return cv2.transpose(image)[::-1]
    else:
        return np.flip(cv2.transpose(image), 1)


class FisheyeCameraModel(object):
    """
    Camera model: undistort -> project -> flip.
    Hỗ trợ cả camera fisheye (4 hệ số D) và camera thường (5+ hệ số D).
    """

    def __init__(self, camera_param_file, camera_name, fisheye=None):
        if not os.path.isfile(camera_param_file):
            raise ValueError(f"Không tìm thấy file thông số camera: {camera_param_file}")
        if camera_name not in settings.camera_names:
            raise ValueError(f"Tên camera không hợp lệ: {camera_name}")

        self.camera_file = camera_param_file
        self.camera_name = camera_name
        self.fisheye = fisheye
        self.scale_xy = (1.0, 1.0)
        self.shift_xy = (0.0, 0.0)
        self.undistort_maps = None
        self.project_matrix = None
        self.project_shape = settings.project_shapes[camera_name]
        self.load_camera_params()

    def load_camera_params(self):
        fs = cv2.FileStorage(self.camera_file, cv2.FILE_STORAGE_READ)
        self.camera_matrix = fs.getNode("camera_matrix").mat()
        self.dist_coeffs = fs.getNode("dist_coeffs").mat()
        self.resolution = fs.getNode("resolution").mat().flatten()

        if self.fisheye is None:
            node = fs.getNode("fisheye")
            if not node.empty():
                self.fisheye = bool(int(node.real()))
            else:
                # không có cờ -> đoán theo số hệ số méo
                self.fisheye = self.dist_coeffs.size == 4

        node = fs.getNode("scale_xy")
        if not node.empty():
            self.scale_xy = tuple(node.mat().flatten())

        node = fs.getNode("shift_xy")
        if not node.empty():
            self.shift_xy = tuple(node.mat().flatten())

        node = fs.getNode("project_matrix")
        if not node.empty():
            self.project_matrix = node.mat()

        fs.release()
        self.update_undistort_maps()

    def update_undistort_maps(self):
        new_matrix = self.camera_matrix.copy()
        new_matrix[0, 0] *= self.scale_xy[0]
        new_matrix[1, 1] *= self.scale_xy[1]
        new_matrix[0, 2] += self.shift_xy[0]
        new_matrix[1, 2] += self.shift_xy[1]
        size = (int(self.resolution[0]), int(self.resolution[1]))

        if self.fisheye:
            self.undistort_maps = cv2.fisheye.initUndistortRectifyMap(
                self.camera_matrix, self.dist_coeffs, np.eye(3), new_matrix, size, cv2.CV_16SC2
            )
        else:
            # camera thường: không undistort, dùng ảnh gốc
            self.undistort_maps = None
        return self

    def set_scale_and_shift(self, scale_xy=(1.0, 1.0), shift_xy=(0.0, 0.0)):
        self.scale_xy = tuple(scale_xy)
        self.shift_xy = tuple(shift_xy)
        self.update_undistort_maps()
        return self

    def undistort(self, image):
        """Fisheye: khử méo. Camera thường: chỉ resize về resolution trong yaml, không khử méo."""
        image = align_to_calibration_resolution(image, self.resolution)
        if self.undistort_maps is None:
            return image
        return cv2.remap(image, *self.undistort_maps, interpolation=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT)

    def project(self, image):
        if self.project_matrix is None:
            raise ValueError(f"{self.camera_name}: chưa có project_matrix, hãy chạy get_projection_maps.py")
        return project(image, self.project_matrix, self.project_shape)

    def flip(self, image):
        return flip(image, self.camera_name)

    def process(self, image):
        """undistort -> project -> flip, dùng cho mỗi frame khi chạy."""
        return self.flip(self.project(self.undistort(image)))

    def save_data(self):
        fs = cv2.FileStorage(self.camera_file, cv2.FILE_STORAGE_WRITE)
        fs.write("resolution", np.int32(self.resolution))
        fs.write("camera_matrix", self.camera_matrix)
        fs.write("dist_coeffs", self.dist_coeffs)
        fs.write("fisheye", int(self.fisheye))
        if self.project_matrix is not None:
            fs.write("project_matrix", self.project_matrix)
        fs.write("scale_xy", np.float32(self.scale_xy))
        fs.write("shift_xy", np.float32(self.shift_xy))
        fs.release()


# tên ngắn gọn hơn, vì model này không chỉ dùng cho fisheye
CameraModel = FisheyeCameraModel
