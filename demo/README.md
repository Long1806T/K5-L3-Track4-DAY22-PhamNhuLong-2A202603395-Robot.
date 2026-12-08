# Demo 01 · Depth Completion — cần bao nhiêu điểm depth?

**Câu hỏi:** chỉ có ảnh RGB-D với một phần nhỏ điểm depth (giả lập LiDAR/ToF thưa), cần tối thiểu bao nhiêu % điểm để sai số 3D p95 ≤ mức cho phép (5 cm / 10 cm)?

**Dữ liệu:** 8 khung thật TUM RGB-D `freiburg1_xyz` (Kinect v1, CC BY 4.0), 320×240, lấy từ repo Day 22. Chạy trên CPU, khoảng 2 phút.

**Cách làm**
- Giữ 0,2 / 0,5 / 1 / 2 / 5 / 10 / 20 % điểm depth hợp lệ theo 2 kiểu lấy mẫu:
  - `random`: điểm ngẫu nhiên đều (lạc quan);
  - `lines`: kiểu LiDAR — 20 dòng quét (cách nhau 12 hàng), thưa theo cột trên mỗi dòng.
- Lấp đầy bằng nội suy `nearest` và `linear` (scipy griddata).
- **Chỉ chấm các pixel hợp lệ không được đưa vào làm đầu vào** (nếu không, chép lại đầu vào cũng đạt sai số 0).
- Chỉ số: AbsRel, RMSE, `xyz_p95` (sai số 3D theo mét dọc tia camera), tách riêng pixel **mép vật** (lân cận 3×3 chênh > 10 cm) và **mặt phẳng**.

Chạy từ thư mục gốc repo: `src/robot/.venv/Scripts/python.exe demo/demo.py` (dùng `.venv` của nhánh Robot). Ảnh `.png` bị `.gitignore` chặn nên không có trong repo; chạy lệnh trên để sinh lại → `results.csv`, `summary.txt`, `curve.png`, `example.png`.

## Kết quả (trung bình 8 khung)

| % điểm cần để `xyz_p95` ≤ … | nearest / random | linear / random | nearest / lines | linear / lines |
|---|---|---|---|---|
| 10 cm | **2 %** | 10 % | **2 %** | 20 % |
| 5 cm | **10 %** | 20 % | 20 % | chưa đạt ở 20 % |

| random, `xyz_p95` (m) | 1 % | 5 % | 10 % |
|---|---|---|---|
| nearest | 0.142 | 0.054 | 0.033 |
| linear | 0.262 | 0.118 | 0.072 |
| RMSE nearest / linear | 0.146 / 0.127 | 0.092 / 0.081 | 0.072 / 0.064 |

![đường cong](curve.png)
![ví dụ 1 %](example.png)

## Nhận xét để nói khi demo

1. **RMSE và p95 xếp hạng ngược nhau.** `linear` có RMSE thấp hơn ở mọi mật độ, nhưng p95 cao gấp khoảng 2 lần `nearest`. Với robot, p95 quan trọng hơn (va chạm đến từ điểm sai nhiều nhất), nên **`nearest` cần ít điểm hơn hẳn**: 2 % so với 10 % cho ngưỡng 10 cm.
2. **Vì sao:** với điểm thưa, tam giác nội suy của `linear` bắc qua mép vật (ví dụ quanh màn hình trong `example.png`), làm hỏng cả một dải pixel phẳng cạnh mép. Pixel phẳng: p95 của linear 0.224 m so với 0.109 m của nearest ở 1 %.
3. **Mép vật là phần khó nhất và không cải thiện bằng cách thêm điểm:** p95 ở mép vẫn 0.55–0.87 m ngay cả với 20 % điểm. Ở mép, `linear` lại nhỉnh hơn `nearest` (nó cho giá trị lưng chừng, còn nearest chọn sai hẳn phía). Cần thông tin ảnh RGB (mép màu) để biết nên lấy depth bên nào — đó là lý do có các mô hình depth completion dùng RGB.
4. **Mẫu kiểu LiDAR bão hoà:** với `lines`, từ 2 % đến 10 % p95 gần như không giảm (0.091 → 0.077 m) vì khoảng trống giữa các dòng quét (12 hàng) mới là giới hạn; thêm điểm dọc dòng không giúp. Muốn đạt 5 cm phải tăng số dòng quét, không phải tăng điểm trên mỗi dòng. Kết luận "random 1–2 % là đủ" vì vậy lạc quan so với cảm biến thật.

## Giới hạn
- Chỉ 8 khung, một cảnh văn phòng; không tách tập chọn / tập báo vì không có tham số nào được tinh chỉnh.
- Chỉ nội suy thuần, chưa dùng mô hình học (Depth Anything V2 căn bằng điểm thưa là bước tiếp theo).
- Depth Kinect v1 có lỗ và nhiễu ở mép; pixel không có GT bị bỏ khỏi chấm điểm.
