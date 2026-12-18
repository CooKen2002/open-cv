import os

import cv2
import numpy as np

from . import param_settings as settings
from .fisheye_camera import CameraModel
from .birdview import BirdView

WEIGHTS_FILE = "weights.png"
MASKS_FILE = "masks.png"


def load_camera_models(yaml_folder, require_projection=True):
    """Đọc 4 file yaml -> dict {name: CameraModel}."""
    models = {}
    for name in settings.camera_names:
        path = os.path.join(yaml_folder, f"{name}.yaml")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Thiếu {path}, hãy chạy calibrate_camera.py")
        model = CameraModel(path, name)
        if require_projection and model.project_matrix is None:
            raise ValueError(f"{path} chưa có project_matrix, hãy chạy get_projection_maps.py")
        models[name] = model
    return models


def project_all(models, frames):
    """frames: dict {name: ảnh gốc} -> dict {name: ảnh đã undistort+project+flip}."""
    return {name: models[name].process(frames[name]) for name in settings.camera_names}


def save_weights_and_masks(yaml_folder, G, M):
    """Lưu G (HxWx4, float 0..1) và M (HxWx4, 0/255) thành ảnh RGBA."""
    g = cv2.cvtColor((G * 255).astype(np.uint8), cv2.COLOR_RGBA2BGRA)
    m = cv2.cvtColor(M.astype(np.uint8), cv2.COLOR_RGBA2BGRA)
    w_path = os.path.join(yaml_folder, WEIGHTS_FILE)
    m_path = os.path.join(yaml_folder, MASKS_FILE)
    cv2.imwrite(w_path, g)
    cv2.imwrite(m_path, m)
    return w_path, m_path


def load_birdview(yaml_folder):
    """Tạo BirdView đã nạp sẵn weights/masks."""
    w_path = os.path.join(yaml_folder, WEIGHTS_FILE)
    m_path = os.path.join(yaml_folder, MASKS_FILE)
    if not (os.path.isfile(w_path) and os.path.isfile(m_path)):
        raise FileNotFoundError(f"Thiếu {w_path} / {m_path}, hãy chạy get_weight_mask.py")
    bv = BirdView()
    bv.load_weights_and_masks(w_path, m_path)
    expected = (settings.yt, settings.xl)
    if bv.weights[0].shape[:2] != expected:
        raise ValueError(
            f"weights.png không khớp param_settings hiện tại ({bv.weights[0].shape[:2]} != {expected}), "
            "hãy chạy lại get_projection_maps.py và get_weight_mask.py"
        )
    return bv
