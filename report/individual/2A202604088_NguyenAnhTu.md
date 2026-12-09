
# Day 23 · Báo cáo · nhánh AV

- Họ tên: Nguyễn Anh Tú
- MSSV: 2A202604088
- Nhánh chính: AV
- Dùng AI thế nào (nếu có): Sử dụng AI để hỗ trợ đọc hiểu yêu cầu, giải thích thuật toán Kalman Filter và Object Tracking, hỗ trợ triển khai/debug các TODO, phân tích kết quả thực nghiệm và hỗ trợ trình bày báo cáo. Các thí nghiệm được chạy trên môi trường của cá nhân và số liệu báo cáo lấy từ kết quả chạy thực tế.

## 1. TODO

Kết quả `python -m pytest -q tests`: `24 passed in 1.08s` (có `PytestDeprecationWarning` do chưa đặt `asyncio_default_fixture_loop_scope`; test vẫn pass).

Một TODO bạn thấy khó nhất, và lỗi đầu tiên bạn mắc ở đó (1–3 câu):

TODO 6 – two-stage association là phần khó nhất vì phải kết hợp ghép detection với track ở hai giai đoạn, đồng thời tránh ghép trùng một detection. Khi triển khai cần chú ý cập nhật tập detection chưa được ghép sau từng bước association; nếu không, một detection có thể bị sử dụng nhiều lần hoặc track bị ghép sai.

## 2. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu** (chép nguyên văn `predictions.A.text` trong `results.json`):
Tôi dự đoán tăng sigma_a giúp tracker thích ứng tốt hơn với thay đổi vận tốc, nhưng nếu quá lớn sẽ làm tăng độ bất định. Tăng r_scale khiến bộ lọc tin phép đo LiDAR ít hơn, có thể giảm ảnh hưởng của nhiễu nhưng cũng làm phản ứng chậm hơn.

| | cấu hình | HOTA tuning | HOTA eval | NIS_mean eval |
|---|---|---:|---:|---:|
| mặc định | sigma_a=1.0, r_scale=1.0 | 0.457 | 0.453 | 2.633 |
| chọn | sigma_a=8.0, r_scale=3.0 | 0.609 | 0.611 | 0.437 |

- NIS_mean eval của cấu hình chọn là 0.437, thấp hơn 2 (số chiều phép đo). Theo NIS, bộ lọc đang **underconfident**: covariance dự báo lớn so với innovation, tức đánh giá mức bất định cao hơn mức dữ liệu quan sát thể hiện.
- Hai ô có cùng tỉ lệ sigma_a/r_scale là (1,1) và (2,2): trên tuning, HOTA tăng từ 0.457 lên 0.573, còn NIS_mean giảm từ 2.669 xuống 1.087. Cùng tỉ lệ Q/R không làm kết quả giống nhau vì độ lớn tuyệt đối của Q và R cũng đổi, ảnh hưởng covariance innovation, Kalman gain và gate.
- Dự đoán ban đầu đúng ở chiều hướng tăng sigma_a và r_scale có thể cải thiện tracking, nhưng dữ liệu không chứng minh rằng quá lớn chắc chắn làm HOTA giảm: ô tốt nhất của lưới là sigma_a=8, r_scale=3. HOTA eval tăng từ 0.453 lên 0.611, trong khi NIS_mean giảm xuống 0.437 và RMSE vị trí tăng từ 0.233 lên 0.269. HOTA cao hơn vì vậy không đồng nghĩa uncertainty được hiệu chỉnh tốt hơn.

## 3. Liên kết · thí nghiệm B

**Dự đoán ban đầu** (chép nguyên văn `predictions.B.text`):
Tôi dự đoán Mahalanobis sẽ ghép detection tốt hơn Euclidean vì có xét đến độ bất định của phép đo. Hungarian sẽ giảm các trường hợp ghép cặp xung đột khi nhiều xe ở gần nhau. ByteTrack có thể cải thiện khả năng duy trì track nhờ tận dụng cả detection có confidence thấp.

| bậc | HOTA eval normal | IDF1 | IDSW | HOTA eval dense |
|---|---:|---:|---:|---:|
| Euclid greedy 1-stage | 0.5770 | 0.6531 | 5.00 | 0.5314 |
| Mahalanobis greedy 1-stage | 0.5773 | 0.6596 | 5.50 | 0.5257 |
| Mahalanobis Hungarian 1-stage | 0.5780 | 0.6576 | 5.25 | 0.5190 |
| ByteTrack 2-stage | 0.6106 | 0.6992 | 4.25 | 0.5640 |
| Euclid Hungarian 2-stage | 0.6055 | 0.6982 | 3.25 | 0.5687 |

- Cặp chỉ đổi một thành phần và tăng HOTA nhiều nhất là Mahalanobis Hungarian 1-stage → ByteTrack 2-stage: bật thêm ByteTrack, HOTA normal tăng 0.0326 (0.5780 lên 0.6106). ByteTrack dùng thêm detection confidence thấp ở lượt ghép thứ hai, giúp nối các track còn unmatched mà không phải mở track mới từ chúng.
- Hungarian so với greedy ở Mahalanobis 1-stage: HOTA tăng 0.0007 ở normal (0.5773 lên 0.5780), nhưng giảm 0.0067 ở dense (0.5257 xuống 0.5190). Kết quả tổng hợp không ghi số ứng viên mỗi hàng sau gate, nên không thể khẳng định số lượng cụ thể; mức chênh nhỏ ở normal phù hợp với tình huống ít xung đột ứng viên. So cặp ByteTrack Mahalanobis với Euclid Hungarian 2-stage (chỉ đổi cost), ByteTrack nhỉnh hơn ở normal (0.6106 so với 0.6055) nhưng thấp hơn ở dense (0.5640 so với 0.5687), nên kết luận đổi theo mật độ.

## 4. Vòng đời · thí nghiệm C

**Dự đoán ban đầu** (chép nguyên văn `predictions.C.text`):
Tôi dự đoán n_init thấp giúp xác nhận đối tượng nhanh nhưng dễ tạo track giả. n_init cao giúp giảm track giả nhưng có thể bỏ lỡ đối tượng xuất hiện ngắn. max_age cao giúp duy trì ID khi xe bị bus che khuất, nhưng nếu quá cao sẽ làm tăng track lỗi thời và nguy cơ ghép nhầm.

- Cấu hình chọn: n_init=1, max_age=10. So với mặc định (n_init=3, max_age=10), HOTA eval tăng từ 0.6106 lên 0.6226; FP tăng từ 12.00 lên 19.75; IDSW tăng từ 4.25 lên 7.50.
- Đánh đổi: n_init nhỏ giúp track được xác nhận nhanh hơn, nhưng có thể tăng FP và IDSW; số liệu C-chosen tăng từ 12.00/4.25 lên 19.75/7.50 so với mặc định. max_age dài giúp track tồn tại khi detection mất hoặc bị che khuất, nhưng giữ track cũ lâu có thể làm tăng track lỗi thời: với n_init=1, max_age=40, tuning cho FP=77.00 và IDSW=36.50 (so với 31.50 và 14.50 ở max_age=10).

## 5. Lỗi còn lại · diagnose và trình xem

Bảng `diagnose` (4 seed tuning, cấu hình đang chốt D `max_age=6`; các cột swap_0gap / gap_2_10 / gap_11plus / bike / pair_bikes / after_occlusion): tổng `25 / 20 / 13 / 55 / 25 / 15` (58 ID changes; `car_bus=3`).

- Nhiều sự kiện nhất rơi vào `swap_0gap` (25; so với 20 ở `gap_2_10` và 13 ở `gap_11plus`), tức ID đổi khi vật hầu như không bị mất dấu. Loại vật nhiều nhất là xe máy (55/58); cờ ngữ cảnh xuất hiện nhiều nhất là `pair_bikes` (25; `after_occlusion` có 15). Các cờ ngữ cảnh có thể trùng với nhau và với loại vật.
- Ví dụ trong `diagnose_tuning_events.csv`: seed 489454, 1.9 s, actor 17 (bike), ID 4 → 9, sau gap 4 bước và `pair_bike=True`. Cần mở seed này trong viewer để xác nhận trực quan trước khi khẳng định đã xem.
- Tracker cần thêm thông tin gì để sửa lỗi này: Có thể bổ sung thông tin appearance/re-identification, lịch sử chuyển động dài hơn và thông tin về quan hệ giữa các đối tượng. Những thông tin này giúp phân biệt các đối tượng có vị trí gần nhau hoặc bị che khuất rồi xuất hiện trở lại.

## 6. Thí nghiệm D (mở)

- Giả thuyết (chép nguyên văn `predictions.D.text`): Tôi giả thuyết giảm max_age từ 10 xuống 6 sẽ hạn chế việc giữ các track lỗi thời, qua đó giảm false positives và ID switches. Tuy nhiên, nếu xe bị bus che khuất lâu hơn khoảng giữ track mới, tracker có thể xóa track quá sớm và không khôi phục được ID ban đầu.
- Các lần thử trên tuning:
  - C-chosen: max_age=10, HOTA normal/dense = 0.6411/0.6089.
  - max-age-6: đổi max_age từ 10 xuống 6, HOTA normal/dense = 0.6318/0.6073.
  - Chọn nhãn `max-age-6` để chạy final nhằm kiểm tra giả thuyết giảm track cũ. Tuning cho thấy FP giảm ở normal (31.50→29.75) và dense (33.00→29.25); HOTA giảm nhẹ ở cả hai mật độ.
- Thay đổi (nội dung tệp JSON):
  `configs/my.json`
  {
    "max_age": 6
  }

| | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal |
|---|---:|---:|---:|---:|---:|
| C-chosen | 0.6411 | 0.6089 | 0.6226 | 0.5923 | 7.50 |
| max-age-6 | 0.6318 | 0.6073 | 0.6238 | 0.5617 | 6.00 |

- Kết luận và cơ chế: giả thuyết được hỗ trợ một phần. Ở normal, max_age=6 giúp giảm FP từ 19.75 xuống 15.75 và IDSW từ 7.50 xuống 6.00, trong khi HOTA gần như không đổi (0.6226 lên 0.6238). Tuy nhiên ở dense, HOTA giảm từ 0.5923 xuống 0.5617, IDF1 giảm từ 0.6895 xuống 0.6367 và MOTA giảm từ 0.5814 xuống 0.5587. FP giảm từ 37.00 xuống 32.75 nhưng IDSW vẫn là 9.75. Điều này cho thấy rút ngắn thời gian giữ track có thể loại bỏ track lỗi, nhưng cũng làm mất khả năng duy trì danh tính đối tượng trong cảnh đông và có che khuất.

## 7. Metric

Một chỗ trong số của bạn mà MOTA và IDF1 (hoặc HOTA) kể hai câu chuyện khác nhau, và vì sao:

So sánh ByteTrack 2-stage với Euclid Hungarian 2-stage ở normal: ByteTrack có HOTA 0.6106, IDF1 0.6992, MOTA 0.5875; Euclid Hungarian có HOTA 0.6055, IDF1 0.6982, MOTA 0.5691. IDF1 gần như ngang nhau, nhưng Euclid Hungarian có MOTA thấp hơn dù FP thấp hơn (6.00 so với 12.00) và IDSW thấp hơn (3.25 so với 4.25), vì FN cao hơn (1283.25 so với 1223.00). MOTA cộng FP, FN và IDSW, nên số FN tăng lấn át mức giảm FP/IDSW; IDF1 tập trung vào tính nhất quán danh tính.

## 8. Bonus (không bắt buộc) · ORU (oru_reupdate)

Đã triển khai ORU và hai test ORU nằm trong bộ test 24/24 passed. Chưa bật ORU trong D tuning/final, nên chưa có kết quả thí nghiệm bonus và không tính phần bonus này.
