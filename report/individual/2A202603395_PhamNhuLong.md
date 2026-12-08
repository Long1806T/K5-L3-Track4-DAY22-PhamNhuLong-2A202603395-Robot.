# Báo cáo Day 22 · Nhánh Robot · Nhận thức 3D

Họ tên: Pham Nhu Long  ·  MSSV: 2A202603395  ·  Ngày: 08/12/2026

Số liệu lấy từ `src/robot/results.json`, `src/robot/results/*.csv` và `src/robot/results/ground_choice.json`, đều do `python run_all.py all` và `python run_all.py ground ... --out results/ground_choice.json` sinh ra. Ghi số với 3–4 chữ số thập phân.

## 1. Depth và median scaling

| predictor `noisy` | AbsRel | RMSE (m) | δ1 | scale |
|---|---|---|---|---|
| none | 0.2000 | 1.1610 | 0.4993 | 1.0000 |
| median | 0.0419 | 0.2994 | 1.0000 (0.99997) | 1.2671 |

Sai số 3D sau căn chỉnh: `xyz_median_m` = 0.1503, `xyz_p95_m` = 0.6909 (predictor `noisy`, seed 0, 69 870 pixel).

- **Robot sai tối đa bao nhiêu mét với 95 % điểm?** Ngay cả sau khi căn chỉnh scale/shift tối ưu bằng GT dày (`lsq_depth`), 95 % điểm 3D sai dưới **0.69 m**, trung vị 0.15 m. Cảnh có depth 1.38–9.03 m, nhiễu 5 % tỉ lệ với khoảng cách, nên đuôi p95 rơi vào vật xa và các pixel lệch tâm ảnh (tia dài hơn, `‖r‖ > 1`). Với robot cần tránh va chạm, sai 0.69 m là lớn: phải để biên an toàn cỡ đó hoặc dùng cảm biến khác cho vật xa.
- **Vì sao phải nhân median khi chấm?** Predictor `noisy` sai tỉ lệ (×0.8). Không căn thì AbsRel = 0.2000 và chỉ 49.9 % pixel qua δ1 — con số này chủ yếu đo lỗi thang đo chứ không đo hình dạng cảnh. Nhân `scale = median(gt)/median(pred)` = 1.2671 (gần 1/0.8 = 1.25) loại lỗi thang đo, còn lại sai số cấu trúc: AbsRel 0.0419, δ1 ≈ 1. Đây là giao thức KITTI/monodepth2 để so các mô hình đơn ảnh vốn không biết thang đo tuyệt đối.
- **Vì sao số sau median scaling không phải độ chính xác khi chạy thật?** `scale` được tính từ **chính GT dày của khung đang chấm**. Trên robot không có GT, nên số dùng được thực tế là hàng `none` (AbsRel 0.2000, RMSE 1.161 m), hoặc phải ước thang đo bằng nguồn khác (LiDAR thưa, stereo, chiều cao camera đã biết), và ước đó có sai số riêng. Median scaling là một "oracle", cho cận dưới lạc quan.

## 2. Mô hình tương đối và điểm thưa

| predictor `relative` | AbsRel | δ1 |
|---|---|---|
| none | 0.7454 | 0.0000 |
| median | 0.1222 | 0.9434 |
| lsq_depth | 0.0786 | 0.9241 |
| lsq_disparity | 0.0397 | 1.0000 (0.99997) |

`xyz_after_lsq` của `relative` (khớp trong không gian disparity): median 0.1483 m, p95 0.6856 m.

**Vì sao `lsq_disparity` tốt hơn?** Predictor `relative` sinh `a/depth + b` (inverse depth với scale và shift không biết), giống đầu ra Depth Anything V2 relative / MiDaS được huấn luyện với loss bất biến scale–shift trên disparity. Nghịch đảo `1/(a/z + b) = z/(a + b·z)` không phải hàm affine của `z`, nên:
- `median` chỉ sửa một hệ số nhân, bỏ qua shift `b` → AbsRel 0.1222;
- `lsq_depth` khớp `s·pred + t ≈ gt`, là một đường thẳng xấp xỉ một hàm cong → còn sai hệ thống (AbsRel 0.0786, δ1 0.9241 còn thấp hơn `median`);
- `lsq_disparity` khớp `s·pred + t ≈ 1/gt`, đúng mô hình sinh dữ liệu, nên chỉ còn nhiễu 5 %: AbsRel 0.0397, ngang `noisy` sau căn chỉnh (0.0397). Hệ số tìm được `s` = 0.3297 ≈ 1/3, `t` = −0.0635 ≈ −0.2/3, tức đúng nghịch đảo của `a = 3`, `b = 0.2`.

**Mô hình metric cần căn chỉnh thế nào?** Mô hình metric (ví dụ Depth Anything V2 Metric) đã cho mét. Nếu chỉ lệch thang đo thì median scaling (hoặc `lsq_depth`) là đủ, không cần chuyển sang disparity. Khi báo, phải ghi cả hàng `none` vì đó là số dùng được khi không có GT.

**2b.** Căn chỉnh chỉ bằng điểm LiDAR thưa (`sparse_align`, predictor `relative`, trung bình seed 0–4):

| căn bằng | % pixel | AbsRel | xyz_p95 (m) |
|---|---|---|---|
| gt_dense | 90.98 | 0.0397 | 0.6929 |
| sparse, mỗi 6 hàng | 7.54 | 0.0397 | 0.6933 |
| sparse, mỗi 12 hàng | 3.76 | 0.0398 | 0.6946 |
| sparse, mỗi 24 hàng | 1.88 | 0.0399 | 0.6944 |

AbsRel chỉ tăng từ 0.0397 lên 0.0399 và `xyz_p95` từ 0.6929 lên 0.6944 m khi giảm từ 91 % xuống 1.88 % pixel (với `noisy`: 0.0404 → 0.0406). **Trên dữ liệu tổng hợp, mật độ thấp nhất trong lưới (1.88 %, mỗi 24 hàng) đã chấp nhận được**, vì chỉ cần ước 2 tham số `s`, `t` từ hàng nghìn điểm.

Kết luận này có thể không giữ trên dữ liệu thật vì: (1) nhiễu của predictor giả lập độc lập từng pixel nên trung bình ra rất nhanh; trên ảnh thật sai số của mô hình có tương quan theo vùng (cả một vật bị đặt sai độ sâu), nên điểm thưa có thể rơi trúng vùng lệch; (2) LiDAR thật dồn điểm vào vài vòng quét, chủ yếu trên mặt đất gần, nên mẫu không đại diện cho dải độ sâu xa; (3) LiDAR và camera lệch thời gian và lệch calib, điểm ở mép vật bị chiếu sai pixel; (4) mô hình thật không đúng affine trên disparity toàn ảnh, nên 2 tham số toàn cục không đủ. Cần đo lại mật độ tối thiểu trên dữ liệu thật — Bước 2d (TUM) cho thấy ở 1 % điểm sai số đã lớn hơn rõ so với 10 %.

## 3. Ngưỡng mặt đường

Trung bình seed tuning 0–4 (`results/sweep.csv`; các chỉ số này không phụ thuộc `eps`).

| threshold | ground_recall | object_points_lost | low_obstacle_points_lost |
|---|---|---|---|
| 0.1 | 0.9665 | 0.0270 | 0.2286 |
| 0.15 | 0.9883 | 0.0505 | 0.4390 |
| 0.2 | 0.9957 | 0.0759 | 0.5866 |
| 0.3 | 0.9999 | 0.1291 | 0.9798 |

**Đánh đổi.** Ngưỡng RANSAC là độ dày lớp "mặt đường" quanh mặt phẳng. Tăng ngưỡng thì mặt đường hơi dốc và hơi cong được nuốt trọn hơn (`ground_recall` 0.9665 → 0.9999), bớt mảnh đất thừa thành cụm giả, nhưng cũng xóa phần chân của mọi vật: điểm ô tô/người bị mất tăng gần 5 lần (0.0270 → 0.1291), và chướng ngại thấp (cao 0.2–0.35 m) gần như biến mất ở 0.3 (97.98 % điểm bị xóa). Ngưỡng 0.3 cho F1 cao nhất trên seed 0–4 (0.5045 với eps 0.8) chính vì nó xóa luôn những vật không có nhãn, chứ không phải vì phát hiện tốt hơn.

**Ngưỡng chấp nhận cho robot phải tránh vật thấp:** 0.3 và 0.2 bị loại (mất 98 % và 59 % điểm vật thấp). **Tôi chọn 0.15** (mất 43.9 % điểm vật thấp trên seed 0–4, 45.5 % trên seed 5–9): vẫn còn hơn một nửa số điểm để gom cụm thấy vật, trong khi `ground_recall` còn 0.988. Ngưỡng 0.1 giữ vật thấp tốt nhất (mất 22.9 %) nhưng để lọt 3.3 % điểm mặt đường, sinh nhiều cụm đất giả (34.0–82.2 box/khung) và F1 tối đa chỉ 0.231. Nếu ưu tiên tuyệt đối an toàn thì 0.1 kèm một bộ lọc cụm đất (ví dụ bỏ cụm quá dẹt) là hướng tốt hơn; với pipeline hiện có, 0.15 là điểm cân bằng.

## 4. DBSCAN và box

**Số box nhiều hơn nhãn.** Trên seed 5–9 với cấu hình mặc định (0.15 / 0.6): **38.2 box/khung so với 9.2 box nhãn**, precision chỉ 0.1937. Lý do (tôi đếm thêm nhãn điểm đa số của từng cụm trên seed 0–4, threshold 0.15):
- Chỉ ô tô và người có nhãn. Cột (≈3.4 cụm/khung), tường, chướng ngại thấp (≈1.6 cụm/khung) đều thành box, tính là FP dù là vật thật robot phải tránh.
- Mặt đường cong lệch khỏi mặt phẳng RANSAC ở xa: với eps 0.6 có **≈24 cụm/khung là mảnh mặt đường** sót lại ngoài ngưỡng; với eps 0.4 các điểm này quá thưa nên thành nhiễu (tỉ lệ điểm nhiễu 11.7 % so với 3.2 %), số box giảm còn 23.6/khung.
- Một vật bị tách thành nhiều cụm: với eps 0.4 tường bị cắt thành ≈8.6 cụm/khung (eps 0.6 còn ≈2.6).

**Khi nào DBSCAN gộp hoặc tách.** DBSCAN nối hai điểm khi cách nhau ≤ `eps` (và có đủ `min_points` = 5 láng giềng). *Gộp* khi khe giữa hai vật nhỏ hơn `eps` (người đứng sát xe, xe đỗ sát nhau, vật dính tường). *Tách* khi khoảng cách giữa các điểm trên cùng vật lớn hơn `eps`: vật xa (tia LiDAR cách nhau xa), vật bị che một phần, hoặc mặt chỉ thấy hình chữ L. Trong sweep seed 0–4 (threshold 0.15), số box nhãn bị chia thành >1 cụm giảm dần khi eps tăng (7 → 6 → 5 trường hợp với eps 0.4 / 0.6 / 0.8 trên 5 khung), còn số cụm phủ lên >1 box nhãn bằng 0 ở cả ba eps vì vật trong cảnh tổng hợp đặt cách xa nhau; trên dữ liệu thật đông đúc, gộp sẽ xảy ra. Box thẳng trục cũng làm IoU thấp với ô tô xoay (mean IoU 0.4851 ở cấu hình mặc định), nên ngưỡng ghép là 0.3.

**`eps` theo khoảng cách.** Khoảng cách giữa hai tia kề nhau tăng tuyến tính theo tầm `r`: Δ ≈ `r·Δθ` (Δθ azimuth 0.4° ≈ 0.007 rad → 0.07 m ở 10 m, 0.28 m ở 40 m; khoảng cách giữa các vòng theo phương dọc còn lớn hơn). Vì thế một `eps` cố định vừa quá lớn ở gần (gộp vật) vừa quá nhỏ ở xa (tách vật / bỏ thành nhiễu). Nên cho `eps(r) = max(eps_min, k·r)` tăng tuyến tính theo tầm (k chọn theo độ phân giải góc, ví dụ vài lần `Δθ`), hoặc gom cụm trên lưới cực / range image, nơi lân cận tính theo chỉ số tia thay vì mét.

## 5. Stereo và ảnh thật

Chọn trên seed 0–4 theo luật "`xyz_p95_m` nhỏ nhất trong các cấu hình có độ phủ ≥ 0.8": **numDisparities 32, blockSize 7** (seed 0–4: độ phủ 0.8922, AbsRel 0.0435, p95 0.6845 m). Độ sâu gần nhất đo được `z_min = f·B/numD` = 207.85 × 0.12 / 32 = 0.779 m.

| SGBM (chọn trên seed 0–4) | numDisparities | blockSize | độ phủ | AbsRel | xyz_p95 (m) |
|---|---|---|---|---|---|
| seed 5–9, có kết cấu | 32 | 7 | 0.8935 | 0.0428 | 0.6708 |
| seed 5–9, không kết cấu | 32 | 7 | 0.7721 | 0.2884 | 4.7306 |

| TUM | 1 % | 5 % | 10 % |
|---|---|---|---|
| nearest: RMSE / xyz_p95 | 0.1455 / 0.1416 | 0.0917 / 0.0537 | 0.0718 / 0.0329 |
| linear: RMSE / xyz_p95 | 0.1268 / 0.2621 | 0.0811 / 0.1179 | 0.0639 / 0.0718 |

**Lý do chọn SGBM.** numD 16 phủ rộng nhất (0.923) nhưng z_min = 1.56 m, nên các pixel gần hơn bị khớp sai (AbsRel 0.074–0.084, p95 ~0.8–0.9 m). numD 48 phủ ít hơn (0.845) vì cột trái rộng `numD` pixel không có tương ứng. numD 32 cân bằng; trong numD 32, block 7 cho p95 thấp nhất (0.684 m so với 0.742 / 0.693 / 0.700 m của block 3 / 5 / 9).

**Vì sao ảnh không kết cấu hỏng?** SGBM so khớp khối pixel dọc cùng hàng. Trên mặt màu phẳng mọi khối đều giống nhau, chi phí khớp phẳng theo disparity, nên kết quả bị điều khiển bởi số hạng làm mượt P1/P2 và lan disparity từ mép vật vào giữa mặt — sai rất xa. Độ phủ vẫn 0.77 (bộ lọc uniqueness không bắt hết), nhưng AbsRel tăng từ 0.0428 lên 0.2884 và p95 từ 0.67 m lên 4.73 m: SGBM trả lời tự tin nhưng sai, nguy hiểm hơn việc không trả lời.

**TUM: vì sao RMSE và p95 xếp hạng ngược?** `linear` có RMSE thấp hơn ở cả ba mật độ (ví dụ 10 %: 0.0639 so với 0.0718) vì trên mặt phẳng trơn nó nội suy đúng hơn và kéo sai số trung bình xuống (xyz median 0.0023 so với 0.0036 m). Nhưng ở mép vật, nó bắc cầu giữa tiền cảnh và hậu cảnh, sinh ra điểm "bay" giữa không trung, nên đuôi p95 cao gấp đôi `nearest` (10 %: 0.0718 so với 0.0329 m; 1 %: 0.2621 so với 0.1416 m). `nearest` luôn trả về một độ sâu có thật của một bề mặt nào đó, chỉ sai vị trí mép một chút. **Robot nên tin `xyz_p95`**: va chạm và lập kế hoạch đường đi phụ thuộc vào điểm sai nhiều nhất, và một điểm ma giữa hai vật có thể chặn đường hoặc che khe hở thật. RMSE thấp của `linear` đến từ các mặt phẳng dễ, không phải chỗ quan trọng.

## 6. Đề xuất và rủi ro

| Thiết lập | threshold | eps | P | R | F1 | low lost |
|---|---|---|---|---|---|---|
| mặc định, seed 5–9 | 0.15 | 0.6 | 0.1937 | 0.8043 | 0.3122 | 0.4547 |
| chọn trên seed 0–4, báo trên seed 5–9 | 0.15 | 0.4 | 0.2283 | 0.6304 | 0.3353 | 0.4547 |

Tham chiếu (không chọn): cấu hình F1 cao nhất trên seed 0–4 là threshold 0.3, eps 0.8 — trên seed 5–9 đạt F1 0.6116 nhưng `low_obstacle_points_lost` = 0.9237.

**Cấu hình chọn: `threshold` = 0.15, `eps` = 0.4.** Số seed 5–9 lấy từ `results/ground_choice.json` (lệnh `python run_all.py ground --seeds 5 6 7 8 9 --threshold 0.15 --eps 0.4 --out results/ground_choice.json`): P 0.2283, R 0.6304, F1 0.3353, mean IoU 0.5016, 25.4 box/khung so với 9.2 nhãn.

**Lý do (chỉ dùng seed 0–4).** Tiêu chí: F1 cao nhất với ràng buộc `low_obstacle_points_lost` ≤ 0.5 trên seed tuning. Ràng buộc loại threshold 0.2 (0.5866) và 0.3 (0.9798). Trong threshold 0.1 và 0.15, F1 cao nhất là 0.15/0.4 (F1 0.3077, so với 0.2186 của 0.15/0.6 và tối đa 0.2308 của threshold 0.1). eps 0.4 cho ít box giả hơn hẳn (23.6 so với 41.8 box/khung) vì mảnh mặt đường thưa ở xa bị coi là nhiễu thay vì thành cụm. Seed 5–9 chỉ dùng để báo số sau khi đã chốt.

**Đánh đổi.** So với mặc định, cùng mức xóa vật thấp (0.4547) nhưng precision tăng 0.1937 → 0.2283 và F1 tăng 0.3122 → 0.3353; đổi lại recall giảm 0.8043 → 0.6304 vì eps nhỏ tách hoặc bỏ điểm của xe xa và xe bị che. Với robot, recall thấp hơn nghĩa là một số ô tô xa không có box — chấp nhận được khi robot chạy chậm trong vùng gần, nhưng không nên dùng cấu hình này cho xe chạy nhanh. Cấu hình 0.3/0.8 có F1 gần gấp đôi nhưng xóa 92 % điểm vật thấp, nên bị loại.

**Rủi ro khi chuyển sang dữ liệu thật (KITTI/VinFast).** Mặt đường thật không phẳng toàn cục (lề, dốc, ổ gà, vỉa hè): một mặt phẳng RANSAC duy nhất với ngưỡng 0.15 m sẽ vừa để sót mảng đường xa thành box giả, vừa xóa vật thấp ở chỗ đường dốc lên. Mật độ điểm LiDAR thật (đặc biệt LiDAR ít tia hơn HDL-64) thấp hơn khung tổng hợp, nên eps 0.4 cố định có thể làm recall giảm mạnh ở xa. Cần đo lại trên ≥ 20 khung thật, và cân nhắc mặt đường theo vùng (Patchwork++) cùng eps tăng theo tầm.

## Bonus (nếu làm)

Không làm bonus.

## Dùng AI

Dùng Claude Code (AI) để viết code TODO 1–9, chạy các lệnh thí nghiệm, đếm thêm nhãn điểm của từng cụm DBSCAN cho câu 4, và soạn bản nháp báo cáo này. Tôi đã đọc lại, đối chiếu từng số với `results.json` / `results/*.csv` / `results/ground_choice.json`, và chịu trách nhiệm giải thích được từng dòng code đã nộp.
