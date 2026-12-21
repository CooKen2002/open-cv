"""
Chuyển một bộ yaml kiểu cũ (v0.1) sang rig.json: tạo rig.json với số đo mặc định cũ (200 / 275x550 cm),
suy lại 4 điểm đã click từ project_matrix và lưu ảnh nguồn vào snapshots/.
Chỉ đúng khi project_matrix cũ được tính với đúng bộ số đo mặc định đó.

    python src/demo_sks_bev/migrate_rig.py -y yaml/demo1 -i assets/images/demo1
"""
import argparse
import copy
import json
import os

import cv2
import numpy as np

from surround_view import CameraModel, RigError
from surround_view.param_settings import DEFAULT_RIG, camera_names
from surround_view.projection import solve
from surround_view.rig import RIG_FILE, Rig
from surround_view.sources import open_streams
from surround_view.utils import save_image


def read_old(path):
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened() or fs.getNode("project_matrix").empty():
        raise RigError(f"{path} không có hoặc chưa có project_matrix")
    out = {"matrix": fs.getNode("project_matrix").mat(),
           "fisheye": bool(int(fs.getNode("fisheye").real())),
           "resolution": [int(v) for v in fs.getNode("resolution").mat().flatten()]}
    fs.release()
    return out


def migrate(folder, images):
    path = os.path.join(folder, RIG_FILE)
    if os.path.exists(path):
        raise RigError(f"{path} đã có, không cần chuyển")
    old = {name: read_old(os.path.join(folder, f"{name}.yaml")) for name in camera_names}

    data = copy.deepcopy(DEFAULT_RIG)
    data["source"] = {"type": "images", "path": images.replace("\\", "/")}
    per_cam = {n: {"fisheye": o["fisheye"], "resolution": o["resolution"]} for n, o in old.items()}
    data["camera"] = per_cam["front"]
    data["override"] = {n: c for n, c in per_cam.items() if c != data["camera"]}
    rig = Rig(data, folder)

    models = {}
    for name in camera_names:
        model = CameraModel(rig, name)
        dst = np.float64(rig.layout.project_keypoints[name]).reshape(-1, 1, 2)
        src = cv2.perspectiveTransform(dst, np.linalg.inv(old[name]["matrix"])).reshape(-1, 2).round(4)
        M, problems = solve(list(src), rig.layout, name, model.config.resolution)
        if problems:
            raise RigError(f"[{name}] điểm suy ra không hợp lệ: {problems}")
        model.set_projection(M, src, ["manual"] * 4)
        print(f"[{name}] src points = {src.tolist()}")
        models[name] = model
    frames = {name: stream.wait_ready() for name, stream in open_streams(rig).items()}
    for name, model in models.items():
        save_image(rig.snapshot_path(name), frames[name])
        model.save()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Đã tạo {path}. Chạy tiếp get_weight_mask.py -y {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chuyển yaml v0.1 sang rig.json")
    parser.add_argument("-y", "--yaml", required=True)
    parser.add_argument("-i", "--images", required=True)
    args = parser.parse_args()
    try:
        migrate(args.yaml, args.images)
    except RigError as e:
        raise SystemExit(f"Lỗi: {e}")
