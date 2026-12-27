# Nhóm job nào khiến Decima mất lợi thế?

Trên 50 chuỗi test, SRPT-CP nhanh hơn Decima trung bình 1,75 giây mỗi job. Khoảng cách nhỏ này che khuất hai kết quả. Decima thường xuyên chậm hơn ở nhóm 5 và 10 GB. So với SJF-CP, Decima lại có lợi thế lớn khi xử lý nhóm 80 và 100 GB.

## 1. Kết quả theo kích thước đầu vào

Mỗi dòng lấy trung bình trong từng chuỗi rồi cho 50 chuỗi trọng số bằng nhau. Đơn vị là giây. Δ = JCT đối chứng − JCT Decima. Giá trị âm nghĩa là Decima chậm hơn. Hai cột p đã hiệu chỉnh Holm trên toàn bộ 24 phép so sánh khám phá.

| GB | Job | Decima | Δ SRPT-CP | p | Δ SJF-CP | p |
|---|---|---|---|---|---|---|
| 2 | 386 | 44,63 | −1,82 | 1,000 | −1,04 | 1,000 |
| 5 | 353 | 49,00 | −4,38 | 0,0057 | −3,09 | 0,0979 |
| 10 | 324 | 60,19 | −5,47 | 0,0382 | −4,48 | 0,1374 |
| 20 | 363 | 85,51 | −0,63 | 1,000 | −3,07 | 1,000 |
| 50 | 355 | 159,04 | +0,08 | 1,000 | +16,36 | 0,0492 |
| 80 | 358 | 277,44 | +4,10 | 1,000 | +52,18 | <0,001 |
| 100 | 361 | 362,50 | −3,80 | 1,000 | +82,99 | <0,001 |

Ở nhóm 5 GB, Decima thua SRPT-CP trên 39/50 chuỗi. Khoảng tin cậy bootstrap 95% riêng cho Δ là [−7,13, −1,47] giây. Nhóm 10 GB thua 36/50 chuỗi, khoảng [−9,06, −1,82]. Tách riêng từng mô hình vẫn cho cùng chiều chênh lệch ở hai nhóm. Với SJF-CP, chưa có nhóm nào Decima thua có ý nghĩa sau hiệu chỉnh.

## 2. Nhóm thua thường xuyên và nhóm làm tăng trung bình

Một chuỗi có thể chứa nhiều job cùng cỡ. Để cộng đúng về K8, lấy tổng Δ của tất cả job trong nhóm chia cho 2.500. Hai nhóm 5 và 10 GB đóng góp −0,58 và −0,62 giây. Nhóm 100 GB đóng góp −1,11 giây dù Decima thắng ở 33 chuỗi. Nhóm 80 GB bù +0,63 giây. Do đó, chỉ đếm số lần thắng sẽ bỏ qua độ lớn của một số lần thua. Chi tiết nằm ở cột contribution_s của groups.csv.

---

## 3. Đường găng và thứ tự đến

Chia 154 profile tại hai phân vị 1/3 và 2/3 của thời lượng đường găng lý tưởng từ K2, tương ứng 4,1833 và 4,6475 giây. Biến này đo thời gian lý tưởng theo quan hệ phụ thuộc, khác với tổng executor-giây trên đường găng. Thứ tự đến được chia đôi trong từng chuỗi.

| Nhóm | Job | Δ SRPT-CP | p | Δ SJF-CP | p |
|---|---|---|---|---|---|
| Đường ngắn | 861 | −2,86 | 0,1642 | +7,40 | 0,2663 |
| Trung bình | 834 | −2,76 | 1,000 | +8,92 | 0,0979 |
| Đường dài | 805 | −0,10 | 1,000 | +41,51 | <0,001 |
| 25 job đầu | 1.250 | −0,49 | 1,000 | +25,20 | <0,001 |
| 25 job cuối | 1.250 | −3,01 | 0,0865 | +13,46 | <0,001 |

Chưa đủ bằng chứng về bất lợi trước SRPT-CP khi tách theo đường găng hoặc thứ tự đến. Hạng đến không đo trực tiếp mức nghẽn. Cũng chưa có kiểm định tương tác cho thấy chênh lệch ở nhóm 5 GB khác nhóm 2 GB.

## 4. Đối chiếu K4 và giả thuyết cơ chế

Trên validation K4, SJF-CP có JCT gộp thấp nhất ở 2, 10 và 20 GB (37,5, 53,3 và 80,7 giây). SRPT-CP dẫn ở 5, 50 và 80 GB (40,8, 159,4 và 241,5 giây). FIFO dẫn ở 100 GB với 323,6 giây, dù trung bình toàn chuỗi kém SRPT-CP. Bảng theo nhóm K4 dùng α = −1. K8 dùng α = −1,25 đã chọn trên validation. Hai bảng khác mẫu và trọng số nên chỉ đối chiếu xu hướng.

SRPT-CP xếp lại job theo lượng việc còn lại. Có thể Decima phân tán executor khi một job gần xong, hoặc mất thời gian chuyển executor. Bản ghi job không có lịch sử cấp phát để phân biệt hai nguyên nhân. K10 đề xuất ghi vết trên validation.

## 5. Đơn vị kiểm định và nguồn

Dùng jobs.csv của K8-20261223-01, ghép theo seed và job_id, lấy trung bình 5 mô hình trước khi gộp theo chuỗi. Mỗi nhóm có 50 cặp. Wilcoxon hai phía bỏ số 0, Holm cho (7 + 3 + 2) × 2 phép thử. Bootstrap 10.000 lần theo chuỗi, seed 0. Xem docs/results/2026-12-27/k9/analyze.py, groups.csv và pairs.csv. K4 dùng docs/results/2026-12-01/k4/baselines/jct_by_size.csv. Phân tích sau test, chưa có xác nhận độc lập.
