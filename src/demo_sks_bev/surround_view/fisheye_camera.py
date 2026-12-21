import hashlib
import os

import cv2
import numpy as np

from .rig import RigError


def project(image, project_matrix, project_shape, flags=cv2.INTER_LINEAR):
    return cv2.warpPerspective(image, project_matrix, project_shape, flags=flags)


def flip(image, camera_name):
    """Xoay ảnh đã chiếu về đúng hướng trong khung bev."""
    if camera_name == "front":
        return image
    if camera_name == "back":
        return cv2.flip(image, -1)
    if camera_name == "left":
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)


def depth_sign(project_matrix, project_shape):
    """
    Dấu của "độ sâu" tại từng pixel ảnh chiếu. Pixel khác dấu với 4 điểm đích nằm bên kia
    đường chân trời: warpPerspective vẫn trả ảnh nhưng là ảnh ma.
    """
    w, h = project_shape
    a, b, c = np.linalg.inv(project_matrix)[2]
    return a * np.arange(w)[None, :] + b * np.arange(h)[:, None] + c


class CameraModel(object):
    """
    undistort (nếu bật) -> project -> flip.
    Thông số nằm trong yaml/<bộ>/<cam>.yaml; loại cam và undistort lấy từ rig.json.
    """

    def __init__(self, rig, name):
        self.rig = rig
        self.layout = rig.layout
        self.camera_name = name
        self.config = rig.cameras[name]
        self.camera_file = rig.yaml_path(name)
        self.project_shape = self.layout.project_shapes[name]

        self.camera_matrix = None
        self.dist_coeffs = None
        self.scale_xy = (1.0, 1.0)
        self.shift_xy = (0.0, 0.0)
        self.project_matrix = None
        self.src_points = None
        self.point_state = None
        self.layout_hash = None
        self.undistort_maps = None
        self.load()

    # ---------------- đọc / ghi ----------------
    def load(self):
        if not os.path.isfile(self.camera_file):
            raise RigError(f"Thiếu {self.camera_file}, hãy chạy calibrate_camera.py")
        fs = cv2.FileStorage(self.camera_file, cv2.FILE_STORAGE_READ)

        def mat(key):
            node = fs.getNode(key)
            return None if node.empty() else node.mat()

        def text(key):
            node = fs.getNode(key)
            return None if node.empty() else node.string()

        resolution = mat("resolution")
        fisheye = fs.getNode("fisheye")
        fisheye = None if fisheye.empty() else bool(int(fisheye.real()))
        self.camera_matrix, self.dist_coeffs = mat("camera_matrix"), mat("dist_coeffs")
        self.project_matrix, self.src_points = mat("project_matrix"), mat("src_points")
        if mat("scale_xy") is not None:
            self.scale_xy = tuple(float(v) for v in mat("scale_xy").flatten())
        if mat("shift_xy") is not None:
            self.shift_xy = tuple(float(v) for v in mat("shift_xy").flatten())
        self.point_state, self.layout_hash = text("point_state"), text("layout_hash")
        fs.release()

        name, redo = self.camera_name, "hãy chạy lại calibrate_camera.py"
        if resolution is None or tuple(int(v) for v in resolution.flatten()) != self.config.resolution:
            raise RigError(f"[{name}] resolution lúc calibrate khác rig.json, {redo} -camera {name}")
        if self.config.undistort:
            if self.camera_matrix is None or self.dist_coeffs is None:
                raise RigError(f"[{name}] rig.json bật undistort nhưng chưa calibrate, {redo} -camera {name}")
            if fisheye is not None and fisheye != self.config.fisheye:
                raise RigError(f"[{name}] loại cam lúc calibrate khác rig.json, {redo} -camera {name}")
        self.update_undistort_maps()

    def save(self):
        fs = cv2.FileStorage(self.camera_file, cv2.FILE_STORAGE_WRITE)
        if not fs.isOpened():
            raise OSError(f"Không ghi được {self.camera_file}")
        fs.write("resolution", np.int32(self.config.resolution))
        fs.write("fisheye", int(self.config.fisheye))
        for key in ("camera_matrix", "dist_coeffs", "project_matrix", "src_points"):
            if getattr(self, key) is not None:
                fs.write(key, getattr(self, key))
        for key in ("point_state", "layout_hash"):
            if getattr(self, key):
                fs.write(key, getattr(self, key))
        fs.write("scale_xy", np.float64(self.scale_xy))
        fs.write("shift_xy", np.float64(self.shift_xy))
        fs.release()

    def set_projection(self, matrix, src_points, states):
        self.project_matrix = matrix
        self.src_points = np.float64(src_points)
        self.point_state = ",".join(states)
        self.layout_hash = self.layout.hash

    def check_projection(self):
        name = self.camera_name
        if self.project_matrix is None:
            raise RigError(f"[{name}] chưa có project_matrix, hãy chạy get_projection_maps.py")
        if self.layout_hash != self.layout.hash:
            raise RigError(f"[{name}] số đo trong rig.json đã đổi sau khi tính project_matrix, "
                           "hãy chạy lại get_projection_maps.py và get_weight_mask.py")

    @property
    def fingerprint(self):
        """Đổi khi bất kỳ thứ gì ảnh hưởng tới ảnh chiếu của cam thay đổi."""
        parts = [str(self.config.resolution), str(self.config.undistort), str(self.config.fisheye)]
        arrays = [self.project_matrix]
        if self.config.undistort:
            arrays += [self.camera_matrix, self.dist_coeffs, self.scale_xy, self.shift_xy]
        for a in arrays:
            parts.append(",".join(f"{v:.9e}" for v in np.asarray(a, np.float64).flatten()))
        exclude = self.load_exclude()
        if exclude is not None:
            parts.append(hashlib.sha1(exclude.tobytes()).hexdigest())
        return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]

    # ---------------- xử lý ảnh ----------------
    def update_undistort_maps(self):
        if not self.config.undistort:
            self.undistort_maps = None
            return self
        new_matrix = self.camera_matrix.copy()
        new_matrix[0, 0] *= self.scale_xy[0]
        new_matrix[1, 1] *= self.scale_xy[1]
        new_matrix[0, 2] += self.shift_xy[0]
        new_matrix[1, 2] += self.shift_xy[1]
        init = cv2.fisheye.initUndistortRectifyMap if self.config.fisheye else cv2.initUndistortRectifyMap
        self.undistort_maps = init(self.camera_matrix, self.dist_coeffs, np.eye(3), new_matrix,
                                   self.config.resolution, cv2.CV_16SC2)
        return self

    def set_scale_and_shift(self, scale_xy=None, shift_xy=None):
        self.scale_xy = tuple(scale_xy or self.scale_xy)
        self.shift_xy = tuple(shift_xy or self.shift_xy)
        return self.update_undistort_maps()

    def undistort(self, image):
        """Khử méo nếu rig.json bật undistort cho cam này, không thì trả ảnh gốc."""
        if (image.shape[1], image.shape[0]) != self.config.resolution:
            raise RigError(f"[{self.camera_name}] ảnh {image.shape[1]}x{image.shape[0]} "
                           f"khác resolution {self.config.resolution}")
        if self.undistort_maps is None:
            return image
        return cv2.remap(image, *self.undistort_maps, interpolation=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT)

    def valid_mask(self):
        """Vùng có ảnh thật sau undistort (255), loại phần đen do khử méo."""
        w, h = self.config.resolution
        white = self.undistort(np.full((h, w), 255, np.uint8))
        return np.where(white >= 250, 255, 0).astype(np.uint8)

    def load_exclude(self):
        """Vùng thân xe cần loại (255), hoặc None nếu không dùng."""
        path = self.rig.exclude_path(self.camera_name)
        if not os.path.isfile(path):
            return None
        mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if mask is None or (mask.shape[1], mask.shape[0]) != self.config.resolution:
            raise RigError(f"{path} hỏng hoặc khác resolution, hãy vẽ lại bằng get_weight_mask.py --exclude")
        return mask

    def project(self, image, flags=cv2.INTER_LINEAR):
        return project(image, self.project_matrix, self.project_shape, flags)

    def flip(self, image):
        return flip(image, self.camera_name)

    def coverage(self):
        """Vùng bev (sau flip) mà cam nhìn thấy thật, tính từ hình học nên không phụ thuộc nội dung ảnh."""
        mask = self.valid_mask()
        exclude = self.load_exclude()
        if exclude is not None:
            mask[exclude > 0] = 0
        cover = self.project(mask)
        depth = depth_sign(self.project_matrix, self.project_shape)
        x, y = self.layout.project_keypoints[self.camera_name][2]
        ref = np.linalg.inv(self.project_matrix)[2] @ (x, y, 1)
        cover[(cover < 250) | (depth * ref <= 0)] = 0
        return self.flip(np.where(cover > 0, 255, 0).astype(np.uint8))

    def process(self, image):
        """undistort -> project -> flip, dùng cho mỗi frame khi chạy."""
        image = self.undistort(image)
        if not hasattr(self, "_exclude"):
            self._exclude = self.load_exclude()
        if self._exclude is not None:
            image = image.copy()
            image[self._exclude > 0] = 0
        return self.flip(self.project(image))
