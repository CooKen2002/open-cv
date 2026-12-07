from pathlib import Path
from PIL import Image, ImageOps


def resize_image_exact(
    input_path: str,
    output_path: str,
    width: int,
    height: int,
    keep_aspect_ratio: bool = False,
) -> None:
  """Đọc ảnh từ input_path, resize về kích thước mong muốn và lưu ra output_path.

  - keep_aspect_ratio=False: ép trực tiếp về (width, height) (có thể bị méo nếu lệch tỷ lệ).
  - keep_aspect_ratio=True: giữ đúng tỷ lệ gốc, căn giữa và pad viền đen cho khớp (width, height).
  """
  Path(output_path).parent.mkdir(parents=True, exist_ok=True)

  with Image.open(input_path) as img:
    # Xoay ảnh đúng chiều theo EXIF (nếu ảnh chụp từ điện thoại/máy ảnh bị xoay)
    img = ImageOps.exif_transpose(img)

    if keep_aspect_ratio:
      # Chuyển sang RGB nếu lưu JPEG để tránh lỗi chế độ màu (RGBA/P)
      if Path(output_path).suffix.lower() in {".jpg", ".jpeg"} and img.mode in {
          "RGBA",
          "P",
      }:
        img = img.convert("RGB")
      resized = ImageOps.pad(
          img,
          (width, height),
          method=Image.Resampling.LANCZOS,
          color=(0, 0, 0),
      )
    else:
      if Path(output_path).suffix.lower() in {".jpg", ".jpeg"} and img.mode in {
          "RGBA",
          "P",
      }:
        img = img.convert("RGB")
      resized = img.resize((width, height), resample=Image.Resampling.LANCZOS)

    resized.save(output_path, quality=95)


if __name__ == "__main__":
    W = int(2340 / 2)
    H = int(1074 / 2)
    folder = "find_corner"
    # resize_image_exact(
    #     input_path=f"./assets/images/{folder}/right.jpg",
    #     output_path=f"./assets/images/{folder}/right.jpg",
    #     width=W,
    #     height=H,
    #     keep_aspect_ratio=False,  # Đổi thành True nếu muốn giữ tỷ lệ và thêm viền
    # )
    # print("Resize right thành công!")
    # resize_image_exact(
    #     input_path=f"./assets/images/{folder}/left.jpg",
    #     output_path=f"./assets/images/{folder}/left.jpg",
    #     width=W,
    #     height=H,
    #     keep_aspect_ratio=False,  # Đổi thành True nếu muốn giữ tỷ lệ và thêm viền
    # )
    # print("Resize left thành công!")
    # resize_image_exact(
    #     input_path=f"./assets/images/{folder}/back.jpg",
    #     output_path=f"./assets/images/{folder}/back.jpg",
    #     width=W,
    #     height=H,
    #     keep_aspect_ratio=False,  # Đổi thành True nếu muốn giữ tỷ lệ và thêm viền
    # )
    # print("Resize back thành công!")
    # resize_image_exact(
    #     input_path=f"./assets/images/{folder}/front.jpg",
    #     output_path=f"./assets/images/{folder}/front.jpg",
    #     width=W,
    #     height=H,
    #     keep_aspect_ratio=False,  # Đổi thành True nếu muốn giữ tỷ lệ và thêm viền
    # )
    # print("Resize front thành công!")
    resize_image_exact(
        input_path=f"./assets/images/{folder}/two_black_rec_2.jpg",
        output_path=f"./assets/images/{folder}/two_black_rec_2.jpg",
        width=W,
        height=H,
        keep_aspect_ratio=False,  # Đổi thành True nếu muốn giữ tỷ lệ và thêm viền
    )
    print("Resize folder thành công!")