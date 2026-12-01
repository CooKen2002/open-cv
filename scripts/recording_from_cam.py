
import os
import time
from pathlib import Path
import cv2
from datetime import datetime

def record_video(
    output_dir: str | Path,
    width: int,
    height: int,
    ext: str = "mp4",
    fallback_fps: float = 20.0,
    duration_sec: float | None = None,
    camera_index: int = 0,
    filename_prefix: str = "recording",
) -> Path:
    ext_clean = ext.lstrip(".").lower()
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)

    output_path = folder / f"{filename_prefix}_{width}x{height}.{ext_clean}"

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Không thể mở nguồn video (camera_index={camera_index}).")

    # Lấy FPS thực tế từ VideoCapture; nếu <= 0 hoặc NaN thì dùng fallback_fps
    capture_fps = cap.get(cv2.CAP_PROP_FPS)
    fps = capture_fps if capture_fps and capture_fps > 0 else fallback_fps

    fourcc_map = {
        "mp4": cv2.VideoWriter_fourcc(*"mp4v"),
        "avi": cv2.VideoWriter_fourcc(*"XVID"),
        "mkv": cv2.VideoWriter_fourcc(*"X264"),
    }
    fourcc = fourcc_map.get(ext_clean, cv2.VideoWriter_fourcc(*"mp4v"))

    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Không thể khởi tạo VideoWriter cho file: {output_path}")

    start_time = time.time()
    print(f"Đang ghi video -> {output_path} ({width}x{height}, {fps:.2f} fps)...")
    if duration_sec is None:
        print("Nhấn 'q' trên cửa sổ xem trước để dừng.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Không đọc được khung hình, dừng ghi.")
                break

            resized_frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            writer.write(resized_frame)

            if duration_sec is None:
                cv2.imshow("Recording (press 'q' to stop)", resized_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            else:
                if (time.time() - start_time) >= duration_sec:
                    break
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    print(f"Đã lưu video thành công tại: {output_path}")
    return output_path


def main() -> None:
    time_record = datetime.now().strftime("%H_%M_%S_%d_%m_%Y")
    folder_path = f"./assets/videos/{time_record}"
    os.makedirs(folder_path, exist_ok=True)
    target_width = 640
    target_height = 480
    file_format = "mp4"

    record_video(
        output_dir=folder_path,
        width=target_width,
        height=target_height,
        ext=file_format,
        fallback_fps=20.0,
        duration_sec=60.0,  # Quay 5 giây; đổi thành None nếu muốn tự nhấn 'q' để dừng
        camera_index=0,
        filename_prefix="chess_around"
    )

if __name__ == "__main__":
    main()
