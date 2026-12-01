from pathlib import Path
import cv2
import os

def extract_frames(
    video_path: str | Path,
    output_dir: str | Path,
    every_n_frames: int = 1,
    image_ext: str = "png",
    prefix: str = "frame",
) -> list[Path]:
    """
    Trích xuất khung hình từ file video và lưu vào thư mục output_dir.

    Args:
        video_path: Đường dẫn tới file video đầu vào.
        output_dir: Thư mục lưu các ảnh khung hình.
        every_n_frames: Lưu mỗi N khung hình (1 = lưu mọi khung hình, 5 = lưu 5 frame/lần).
        image_ext: Định dạng ảnh lưu ('jpg', 'png', v.v.).
        prefix: Tiền tố tên file ảnh.

    Returns:
        Danh sách đường dẫn (Path) tới các file ảnh đã lưu.
    """
    if every_n_frames < 1:
        raise ValueError("every_n_frames phải lớn hơn hoặc bằng 1.")

    video_file = Path(video_path)
    if not video_file.is_file():
        raise FileNotFoundError(f"Không tìm thấy file video: {video_file}")

    ext_clean = image_ext.lstrip(".").lower()
    out_folder = Path(output_dir)
    out_folder.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_file))
    if not cap.isOpened():
        raise RuntimeError(f"Không thể mở video: {video_file}")
    else:
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps    = cap.get(cv2.CAP_PROP_FPS)

        print(f"Width: {width}, Height: {height}, FPS: {fps}")

    saved_paths: list[Path] = []
    frame_index = 0
    saved_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_index % every_n_frames == 0:
                out_file = out_folder / f"{prefix}_{saved_count:06d}.{ext_clean}"
                if cv2.imwrite(str(out_file), frame):
                    saved_paths.append(out_file)
                    saved_count += 1

            frame_index += 1
    finally:
        cap.release()

    print(f"Đã trích xuất {saved_count} khung hình (tổng {frame_index} frame đọc) vào: {out_folder}")
    return saved_paths


def main() -> None:
    input_video = "./assets/videos/11_10_19_27_11_2026/chess_around_640x480.mp4"
    frames_folder = "./assets/images/11_10_19_27_11_2026"
    os.makedirs(frames_folder, exist_ok=True)
    extract_frames(
        video_path=input_video,
        output_dir=frames_folder,
        every_n_frames=300,  # Đổi thành 10 nếu chỉ muốn lấy 1 ảnh sau mỗi 10 frame
        image_ext="png",
        prefix="chess_around",
    )


if __name__ == "__main__":
    main()