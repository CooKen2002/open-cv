"""
Tính ma trận trọng số (weights) và mask cho 4 vùng chồng lấn ở các góc bev.
Lưu vào yaml/<dataset>/weights.png và masks.png.

Ví dụ:
    python src/demo_sks_bev/get_weight_mask.py -i assets/images/demo1 -y yaml/demo1
"""
import argparse
import os
from pathlib import Path

import cv2

import surround_view.param_settings as settings
from surround_view import BirdView, display_image
from surround_view.loader import load_camera_models, project_all, save_weights_and_masks


def read_images(folder, extension):
    folder = Path(folder)
    frames = {}
    for name in settings.camera_names:
        p = folder / f"{name}.{extension}"
        img = cv2.imread(str(p))
        if img is None:
            raise FileNotFoundError(f"Không đọc được ảnh: {p}")
        frames[name] = img
    return frames


def main():
    parser = argparse.ArgumentParser(description="Tính weights.png và masks.png")
    parser.add_argument("-i", "--images", required=True, help="folder chứa ảnh front/back/left/right")
    parser.add_argument("-y", "--yaml", required=True, help="folder chứa yaml đã có project_matrix")
    parser.add_argument("-ext", "--extension", default="jpg", help="đuôi file ảnh")
    parser.add_argument("-o", "--output", default="results", help="folder lưu ảnh bev kết quả")
    args = parser.parse_args()

    models = load_camera_models(args.yaml)
    projected = project_all(models, read_images(args.images, args.extension))

    print("Đang tính weights/masks (có thể mất một lúc) ...")
    birdview = BirdView()
    G, M = birdview.get_weights_and_masks(projected)
    image = birdview.process(projected)

    if display_image("BirdView - Enter: luu, q: huy", image, max_w=720, max_h=900):
        w_path, m_path = save_weights_and_masks(args.yaml, G, M)
        os.makedirs(args.output, exist_ok=True)
        out = os.path.join(args.output, "bev.png")
        cv2.imwrite(out, image)
        print(f"Đã lưu {w_path}, {m_path}, {out}")
    else:
        print("Không lưu.")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
