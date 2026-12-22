import os

import numpy as np

from .birdview import BirdView
from .fisheye_camera import CameraModel
from .param_settings import camera_names, corners
from .rig import RigError

REDO = "hãy chạy lại get_weight_mask.py"


def load_camera_models(rig, require_projection=True):
    """Đọc 4 file yaml -> dict {cam: CameraModel}, chặn dữ liệu không khớp rig.json."""
    models = {name: CameraModel(rig, name) for name in camera_names}
    if require_projection:
        for model in models.values():
            model.check_projection()
    return models


def project_all(models, frames):
    """frames: dict {cam: ảnh hoặc None} -> dict {cam: ảnh đã undistort+project+flip hoặc None}."""
    return {name: None if frames.get(name) is None else model.process(frames[name])
            for name, model in models.items()}


def save_weights(rig, models, result):
    data = {"layout_hash": rig.layout.hash}
    for name, model in models.items():
        data[f"camera_{name}"] = model.fingerprint
    for corner, item in result.items():
        data[f"G_{corner}"], data[f"M_{corner}"] = item["G"], item["overlap"]
    np.savez_compressed(rig.weights_path, **data)
    return rig.weights_path


def load_birdview(rig, models):
    """Tạo BirdView từ weights.npz, dừng nếu weights được tính từ config hoặc ma trận cũ."""
    path = rig.weights_path
    if not os.path.isfile(path):
        raise RigError(f"Thiếu {path}, hãy chạy get_weight_mask.py")
    with np.load(path, allow_pickle=False) as data:
        if str(data["layout_hash"]) != rig.layout.hash:
            raise RigError(f"{path} được tính với số đo khác rig.json hiện tại, {REDO}")
        changed = [n for n, m in models.items() if str(data[f"camera_{n}"]) != m.fingerprint]
        if changed:
            raise RigError(f"Cam {', '.join(changed)} đã được setup lại sau khi tính {path}, {REDO}")
        weights = {c: data[f"G_{c}"] for c, _, _ in corners}
        masks = {c: data[f"M_{c}"] for c, _, _ in corners}
    return BirdView(rig.layout, weights, masks)
