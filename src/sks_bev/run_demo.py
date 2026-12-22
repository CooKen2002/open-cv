"""
Chạy trọn quy trình cho một bộ demo chuẩn hoá.

Đầu vào  assets/demo/<case>/   front back left right .png (cho bước projection)
                               front back left right .mp4 (cho bước chạy bev)
Config   yaml/demo/<case>/rig.json   (chưa có thì tạo từ mẫu setup chuẩn)
Đầu ra   results/demo/<case>/        ảnh debug từng bước + <case>_bev[_<tag>].mp4

    python src/sks_bev/run_demo.py standard
    python src/sks_bev/run_demo.py overlap --tag seam_lech
    python src/sks_bev/run_demo.py all --steps weights run
"""
import argparse
import json
import os
import re
import subprocess
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CASES = ("standard", "no_overlap", "overlap")
CAMERAS = ("front", "back", "left", "right")
STEPS = ("calibrate", "projection", "weights", "run")
VIDEO_EXT = ("mp4", "avi", "mov", "mkv")

# Setup chuẩn đã chốt: car area 100x100, ô đen 40, tầm nhìn 50 mỗi phía. Cả 3 bộ dùng chung
# sân, chỉ khác vị trí/độ cao cam. Số đo thật khác thì sửa trong rig.json.
TEMPLATE = {
    "camera": {"fisheye": False},
    "override": {},
    "chess_grid": [8, 5],
    "px_per_cm": 4,
    "shift_cm": {name: 50 for name in CAMERAS},
    "inn_shift_cm": {name: 10 for name in CAMERAS},
    "car_area_cm": [100, 100],
    "square_cm": 40,
}


def paths(case):
    return (os.path.join("assets", "demo", case),
            os.path.join("yaml", "demo", case),
            os.path.join("results", "demo", case))


def find_video(folder, name):
    return next((p for ext in VIDEO_EXT if os.path.isfile(p := os.path.join(folder, f"{name}.{ext}"))), None)


def check_inputs(case, src):
    """Đủ 4 ảnh + 4 video và cùng một resolution. Trả về resolution [w, h]."""
    problems, sizes = [], {}
    for name in CAMERAS:
        img_path = os.path.join(src, f"{name}.png")
        image = cv2.imread(img_path) if os.path.isfile(img_path) else None
        if image is None:
            problems.append(f"thiếu/không đọc được {img_path}")
        else:
            sizes[f"{name}.png"] = image.shape[1::-1]
        video = find_video(src, name)
        if video is None:
            problems.append(f"thiếu video {name}.mp4 trong {src}")
            continue
        cap = cv2.VideoCapture(video)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            problems.append(f"không đọc được {video}")
        else:
            sizes[os.path.basename(video)] = frame.shape[1::-1]
    if problems:
        raise SystemExit(f"[{case}] đầu vào chưa đủ:\n  " + "\n  ".join(problems))
    if len(set(sizes.values())) > 1:
        detail = ", ".join(f"{k} {w}x{h}" for k, (w, h) in sizes.items())
        raise SystemExit(f"[{case}] ảnh và video phải cùng resolution: {detail}")
    return list(next(iter(sizes.values())))


def ensure_rig(case, src, cfg, resolution):
    path = os.path.join(cfg, "rig.json")
    if os.path.isfile(path):
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
        if not data["camera"].get("resolution"):        # file tạo sẵn: lấy resolution từ ảnh
            data["camera"]["resolution"] = resolution
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            print(f"[{case}] ghi resolution {resolution} vào {path}")
        elif list(data["camera"]["resolution"]) != resolution:
            print(f"[{case}] CẢNH BÁO: rig.json ghi resolution {data['camera'].get('resolution')}, "
                  f"đầu vào là {resolution}. Nếu đã quay lại thì xoá yaml/demo/{case} và chạy lại.")
        return
    data = json.loads(json.dumps(TEMPLATE))
    data = {"source": {"type": "images", "path": src.replace(os.sep, "/")}, **data}
    data["camera"]["resolution"] = resolution
    os.makedirs(cfg, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"[{case}] tạo {path} theo setup chuẩn, kiểm tra lại số đo nếu sân khác")


def call(step, script, *args):
    cmd = [sys.executable, os.path.join(HERE, script), *args]
    print(f"\n=== {step}: {' '.join(cmd[1:])}")
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    if subprocess.call(cmd, cwd=ROOT, env=env) != 0:
        raise SystemExit(f"Dừng ở bước {step}.")


def output_name(case, tag):
    tag = re.sub(r"[^\w\-]+", "_", tag or "").strip("_")
    return f"{case}_bev{'_' + tag if tag else ''}.mp4"


def run_case(case, steps, tag):
    src, cfg, out = paths(case)
    print(f"\n##### {case}")
    resolution = check_inputs(case, src)
    ensure_rig(case, src, cfg, resolution)
    os.makedirs(out, exist_ok=True)
    if "calibrate" in steps:
        call("calibrate", "calibrate_camera.py", "-y", cfg, "-i", src)
    if "projection" in steps:
        call("projection", "get_projection_maps.py", "-y", cfg, "-i", src, "-o", out, "--debug")
    if "weights" in steps:
        call("weights", "get_weight_mask.py", "-y", cfg, "-o", out, "--debug")
    if "run" in steps:
        video = os.path.join(out, output_name(case, tag))
        call("run", "run.py", "-y", cfg, "-v", src, "-s", video)
        print(f"[{case}] video bev: {video}")


def main():
    parser = argparse.ArgumentParser(description="Chạy quy trình bev cho bộ demo trong assets/demo")
    parser.add_argument("case", choices=CASES + ("all",))
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS),
                        help="chỉ chạy các bước này (mặc định cả 4)")
    parser.add_argument("--tag", help="ghi chú case/lỗi gắn vào tên video, vd seam_lech")
    args = parser.parse_args()
    os.chdir(ROOT)
    for case in CASES if args.case == "all" else (args.case,):
        run_case(case, args.steps, args.tag)


if __name__ == "__main__":
    main()
