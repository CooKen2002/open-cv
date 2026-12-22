# Bản cũ (trước v0.2), chỉ để tham khảo. Code đang dùng nằm ở src/sks_bev, xem src/sks_bev/note.txt

flow: từ 4 yaml + 4 ảnh -> tái hiện bev từ src/bev

calibrate ra 4 file yaml cua front, back, left, right chạy qua file calibrate_camera.py

```
python src\sks_bev\legacy\calibrate_camera.py -i 0 -o right.yaml -grid 8x5 -framestep 1 -fisheye --no_gst
python src\sks_bev\legacy\calibrate_camera.py -i 0 -o right.yaml -grid 8x5 -framestep 1 -fisheye --no_gst
python src\sks_bev\legacy\calibrate_camera.py -i 0 -o right.yaml -grid 8x5 -framestep 1 -fisheye --no_gst
python src\sks_bev\legacy\calibrate_camera.py -i 0 -o right.yaml -grid 8x5 -framestep 1 -fisheye --no_gst
```
Một số tham số 

-i là input camera
-grid là size calibrate pattern
-r là resolution