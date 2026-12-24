# open-cv

Ghép ảnh 4 camera quanh xe thành ảnh nhìn từ trên xuống (BEV). Mỗi bộ cam làm 4 bước: calibrate, projection, weight, chạy.
File này viết theo nhánh `demo`.

## Luật chung

- **Phạm vi:** chỉ đọc và sửa trong repo này, chỉ sửa phần liên quan tới task. Gặp thay đổi chưa commit không phải của task thì giữ nguyên và báo Ken.
- **Git:** chỉ thao tác khi Ken yêu cầu, và chỉ đúng thao tác đó (bảo commit thì không tự push). Lệnh chỉ đọc như `status`, `log`, `diff` thì chạy tự do. Commit không có dòng `Co-Authored-By`.
- **Giao kết quả:** sau mỗi lần thay đổi chỉ đưa kết quả, không gửi diff, trừ khi Ken hỏi. Code thì đưa kết quả test, giao diện thì đưa ảnh chụp, ảnh BEV thì đưa ảnh đầu ra, sản phẩm chạy được thì đưa link chạy local hoặc URL sau deploy. Test lỗi hay phần chưa chạy thử thì nói rõ, kèm lệnh để Ken tự chạy.
- **Cài đặt:** hỏi Ken chỗ cài trước khi cài bất kể cái gì. Thư viện Python chỉ cài vào `.venv` của repo, không cài vào Python chung của máy.
- **An toàn:** không commit mật khẩu, token, file `.env`, video hay model. Hỏi Ken trước khi xoá dữ liệu.

## Môi trường

- Python 3.12, `.venv` trong repo, thư viện ghim trong `requirements.txt` (OpenCV 5.0.0.93, numpy 2.5.1, PyQt5).
- Chạy mọi lệnh từ thư mục gốc repo, bằng `.venv\Scripts\python.exe`.

## Cấu trúc

- `src/sks_bev/`: code chính. Mỗi bước một script, phần dùng chung ở `surround_view/`, tìm ô đen và bàn cờ ở `find_corners/`.
- `src/sks_bev/note.txt`: hướng dẫn setup đầy đủ. Đọc khi cần tham số, phím tắt GUI hoặc cách đặt ô đen.
- `src/sks_bev/legacy/`: bản cũ, chỉ để tham khảo.
- `src/calibrate/`, `src/find_corner/`: code thử nghiệm riêng, `sks_bev` không dùng.
- `yaml/<bộ>/rig.json`: config của một bộ cam, là file duy nhất trong `yaml/` được commit. Dữ liệu setup khác và `results/` do script sinh ra, Git bỏ qua.

## Tra cứu code bằng graphify

Luôn tra kết quả graphify trong `graphify-out/` trước, không quét toàn bộ thư mục. Tìm ra đúng chỗ rồi mới mở file nguồn, và luôn đọc phần code thật trước khi sửa.

Chạy từ thư mục gốc repo, trong PowerShell. Công cụ nằm cạnh repo, chưa có thì hỏi Ken trước khi cài.

```
$g = "..\_tools\graphify\Scripts\graphify.exe"; $env:PYTHONUTF8 = 1
& $g outline src/sks_bev/run.py          # các hàm trong một file, kèm số dòng
& $g def solve_fisheye                   # hàm định nghĩa ở đâu
& $g callers solve_fisheye --depth 4     # ai gọi hàm này, qua nhiều tầng
& $g callees calibrate_one               # hàm này gọi những gì
& $g affected solve_fisheye --depth 6    # sửa hàm này thì ảnh hưởng tới đâu, gồm cả test
& $g update .                            # cập nhật sau khi sửa code, khoảng 2 giây
```

- Không đọc `graph.json` và `graph.html` (mỗi file hơn 600 KB). Cần cái nhìn chung thì đọc `GRAPH_REPORT.md`.
- Đồ thị thiếu lời gọi qua đối tượng (`layout.corner_view()`) và property (`model.fingerprint`). `callers` không ra kết quả thì chưa chắc là không ai gọi: tìm đúng tên đó trong `src/` bằng grep trước khi kết luận hoặc sửa.
- Đồ thị không gồm `legacy/`, `yaml/`, `assets/`, `results/` và các file `.md`, `.txt`.
- Chưa có `graphify-out/` thì tạo lại, chạy trên máy và không gửi code ra ngoài:

```
& $g extract . --code-only --exclude .venv --exclude __pycache__ --exclude src/sks_bev/legacy --exclude results --exclude assets --exclude yaml
& $g cluster-only . --no-label
```

## Cách chạy

```
python src/sks_bev/calibrate_camera.py    -y yaml/<bộ>
python src/sks_bev/get_projection_maps.py -y yaml/<bộ> --debug
python src/sks_bev/get_weight_mask.py     -y yaml/<bộ> --debug
python src/sks_bev/run.py                 -y yaml/<bộ> -s results/<bộ>/bev.mp4
python src/sks_bev/run_demo.py standard        # cả 4 bước cho bộ demo: standard | no_overlap | overlap | all
```

- Nguồn ảnh lấy từ `rig.json`, tạm đổi bằng `-i` (ảnh), `-v` (video), `-l` (4 cam). Nguồn ảnh thì `-s` là file `.png`.
- Đổi loại cam, ống kính, resolution: làm lại bước 1, 2, 3. Đổi số đo hoặc xê dịch cam: bước 2, 3.

## Kiểm tra

```
python src/sks_bev/tests/run_tests.py             # tất cả 34 test, không cần camera hay cửa sổ
python src/sks_bev/tests/run_tests.py test_units  # vài giây; tham số là chuỗi lọc theo tên test
```

- Test không thay được: click điểm trên GUI, camera thật, chất lượng đường nối trên ảnh thật. Phần này đưa lệnh để Ken tự chạy.

## Quy ước trong code

- Số đo và cấu hình của bộ cam chỉ nằm trong `rig.json`, không viết cứng trong code. Đơn vị là cm, đổi sang px qua `px_per_cm`.
- Thứ tự cam luôn là `front, back, left, right`. Thứ tự điểm: 0 trên-trái, 1 trên-phải, 2 dưới-trái, 3 dưới-phải theo hướng nhìn của cam, "trên" là xa xe.
- Lỗi do config hoặc dữ liệu setup thì ném `RigError`, kèm câu chỉ rõ cần chạy lại lệnh nào.
- Giữ cơ chế chặn dữ liệu cũ (`layout_hash`, `fingerprint`). Thêm tham số ảnh hưởng tới ảnh chiếu thì phải đưa vào đó.
- Docstring, comment và thông báo viết tiếng Việt. Chữ vẽ lên ảnh bằng `cv2.putText` viết không dấu.

## Lỗi và giới hạn đã biết

- OpenCV 5 chuyển `cv2.fisheye.CALIB_*` sang `cv2.CALIB_*`. Code mới dùng `FISHEYE_FLAGS` trong `calibrate_camera.py`, không gọi thẳng tên cờ. `legacy/calibrate_camera.py` vẫn dùng tên cũ nên chưa calibrate được với OpenCV 5.
- `run_demo.py` cần `assets/demo/<bộ>/` có 4 ảnh `.png` và 4 video cùng resolution. Dữ liệu này không có trong repo.
- `yaml/demo1` chỉ có `rig.json`, phải làm bước 1 đến 3 trước khi chạy `run.py`.
- Đường dẫn cứng `E:/workspace/Cuong/...` còn trong `src/calibrate/test_calibrate.py` và `legacy/surround_view/sks_param_settings.py`.

## Quy tắc khi sửa code

- Không sửa `legacy/`, trừ khi Ken yêu cầu.
- Sửa lỗi trong `sks_bev` thì thêm test tái hiện lỗi đó.
- Đổi tham số hoặc cách chạy thì cập nhật `note.txt` trong cùng task.
- Trong lúc sửa thì chạy test liên quan, trước khi giao kết quả thì chạy cả 34 test.
