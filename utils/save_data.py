import json
import pprint
from pathlib import Path
from typing import Any

def save_to_txt(data: Any, file_path: str, append: bool = False, encoding: str = "utf-8") -> None:
    """
    Lưu bất kỳ kiểu dữ liệu nào vào file .txt.
    
    :param data: Dữ liệu cần lưu (str, int, dict, list, object,...)
    :param file_path: Đường dẫn file đích (VD: 'output/data.txt')
    :param append: True để ghi nối tiếp vào cuối file, False để ghi đè
    :param encoding: Bảng mã ký tự (mặc định utf-8 để hỗ trợ tiếng Việt)
    """
    # Tự động tạo thư mục cha nếu chưa tồn tại
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Chuyển đổi dữ liệu bất kỳ sang chuỗi dễ đọc
    if isinstance(data, str):
        content = data
    elif isinstance(data, bytes):
        content = data.decode(encoding, errors="replace")
    else:
        try:
            # Ưu tiên format dạng JSON cho dict, list, tuple...
            # default=str giúp tự động ép kiểu các object như datetime, set, custom class
            content = json.dumps(data, indent=4, ensure_ascii=False, default=str)
        except Exception:
            # Fallback sang pprint nếu gặp cấu trúc tham chiếu vòng (circular reference)
            content = pprint.pformat(data, indent=4)

    mode = "a" if append else "w"
    with open(path, mode, encoding=encoding) as f:
        f.write(content)
        if append and not content.endswith("\n"):
            f.write("\n")

# --- Ví dụ sử dụng ---
if __name__ == "__main__":
    sample_data = {
        "user": "Nguyễn Văn A",
        "scores": [9.5, 8.0, 10],
        "tags": {"python", "utils"},  # kiểu set
        "active": True
    }
    save_to_txt(sample_data, "logs/result.txt", append=False)
    save_to_txt("Dòng log bổ sung sau đó", "logs/result.txt", append=True)