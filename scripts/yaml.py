from pathlib import Path
from typing import Any
import yaml


def load_yaml(file_path: str | Path, default: Any = None) -> Any:
    """Đọc dữ liệu từ file YAML một cách an toàn.

    Args:
        file_path: Đường dẫn tới file YAML.
        default: Giá trị trả về nếu file rỗng hoặc không tồn tại.

    Returns:
        Dữ liệu đã parse (thường là dict hoặc list), hoặc `default`.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file YAML: {path}")

    if not path.is_file():
        raise IsADirectoryError(f"Đường dẫn không phải là file: {path}")

    try:
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return default if data is None else data
    except yaml.YAMLError as exc:
        raise ValueError(f"Lỗi cú pháp YAML trong file '{path}': {exc}") from exc


def save_yaml(
    data: Any,
    file_path: str | Path,
    *,
    sort_keys: bool = False,
    indent: int = 2,
    create_dirs: bool = True,
) -> Path:
    """Lưu dữ liệu ra file YAML.

    Args:
        data: Dữ liệu cần lưu (dict, list, str, int, ...).
        file_path: Đường dẫn file YAML đích.
        sort_keys: Có sắp xếp key theo thứ tự bảng chữ cái hay không.
        indent: Số khoảng trắng thụt lề.
        create_dirs: Tự động tạo thư mục cha nếu chưa tồn tại.

    Returns:
        Đối tượng `Path` của file đã lưu.
    """
    path = Path(file_path)

    if create_dirs and path.parent:
        path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(
                data,
                f,
                allow_unicode=True,
                sort_keys=sort_keys,
                indent=indent,
                default_flow_style=False,
            )
        return path
    except yaml.YAMLError as exc:
        raise ValueError(f"Không thể serialize dữ liệu sang YAML: {exc}") from exc