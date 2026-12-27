# Đề xuất ưu tiên job gần hoàn tất

## 1. Câu hỏi cần kiểm chứng

Có thể giảm thời gian chờ của các job gần xong mà vẫn giữ được lợi thế của Decima với job lớn hay không? K9 phát hiện hai nhóm 5 GB và 10 GB chậm hơn SRPT-CP. Kích thước đầu vào chỉ là nhãn phân tích. Hai truy vấn cùng kích thước có thể có DAG và số task rất khác nhau. Vì vậy chính sách đề xuất chỉ sử dụng thông tin đang quan sát được, không dùng nhãn kích thước hoặc mã truy vấn để áp đặt ưu tiên.

## 2. Đóng góp dự kiến thứ nhất

Bổ sung đặc trưng xếp hạng tương đối của lượng việc còn lại tại mỗi lần gán. Với job j, ước lượng W(j) bằng tổng số task chưa xử lý nhân thời lượng ước tính theo từng stage. Lấy ObsView.job_work chia 1.000 để đổi executor-mili giây sang executor-giây như nhau ở mọi biến thể. Chỉ xét các job có ít nhất một stage có thể gán.

Đặt q(j) bằng tỷ lệ job hợp lệ có W lớn hơn W(j). Nếu tất cả bằng nhau hoặc chỉ còn một job thì q bằng 0. Nối q vào biểu diễn của mỗi stage thuộc job j trước đầu chấm điểm stage. Giữ nguyên mặt nạ, đầu chọn số executor và phần thưởng. Đối chứng dùng cùng kiến trúc mở rộng với kênh bổ sung đặt bằng 0.

Giả thuyết A là tín hiệu thứ hạng giúp mạng phân biệt hai job có lượng việc tuyệt đối tương tự nhưng khác thứ tự ưu tiên trong cụm. Dự đoán là thời gian từ khi job có stage sẵn sàng tới lần cấp đầu tiên giảm ở nhóm ít việc. Nếu độ trễ này không đổi, cơ chế dự đoán chưa được hỗ trợ ngay cả khi JCT giảm.

## 3. Đóng góp dự kiến thứ hai

Thêm cơ chế điều chỉnh ưu tiên theo chi phí chuyển executor. Khi có job nguồn còn stage hợp lệ, ước tính thời gian tối thiểu để hoàn tất lượng việc còn lại bằng W(j) chia cho số executor khả dụng, với mẫu số ít nhất 1. So sánh mức tiết kiệm dự kiến khi ưu tiên job ứng viên với moving delay cấu hình. Đưa biên lợi ích sau khi trừ chi phí vào đầu chấm điểm dưới dạng đặc trưng liên tục. Nếu không có nguồn hợp lệ, đặt đặc trưng bằng 0.

---

## 4. Cơ chế chi phí và thử nghiệm loại bỏ

Cụ thể, gọi m là số executor có thể gán và d là moving delay tính bằng giây. Với job khác nguồn, dùng b(j) = tanh(((W(nguồn) − W(j))/max(1,m) − d)/max(1,d)). Với chính job nguồn, đặt b = 0. W đo bằng executor-giây. Đây là tín hiệu xấp xỉ vì số task chạy song song còn bị giới hạn bởi DAG. Giả thuyết B dự đoán số lần chuyển không cần thiết giảm mà không kéo dài thời gian chờ của nhóm lớn.

| Biến thể | q | b | Câu hỏi |
|---|---|---|---|
| D00 | 0 | 0 | Đối chứng cùng số tham số, bổ sung Decima gốc để kiểm tra sai lệch kiến trúc. |
| D10 | Có | 0 | Chỉ cung cấp thứ hạng có giảm thời gian chờ không? |
| D01 | 0 | Có | Thông tin chi phí riêng lẻ có giảm di chuyển không? |
| D11 | Có | Có | Hai tín hiệu bổ trợ hay triệt tiêu nhau? |

## 5. Thiết kế kiểm chứng đề nghị

Trước khi học, ghi thời điểm sẵn sàng, lần cấp đầu, số executor, job nguồn, số lần chuyển và thời gian chờ trên validation. Kiểm tra rằng thêm ghi vết không đổi JCT với chính sách cố định. Nếu thời gian chờ và chuyển không giải thích sai lệch, ưu tiên kiểm tra sai số ước lượng thời lượng thay vì tăng số vòng học.

Dùng cùng 5 seed, 500 vòng PPO, 20 mốc và 20 chuỗi validation cho mỗi biến thể. Chỉ riêng bốn biến thể cần khoảng 34,8 giờ chạy tuần tự nếu chi phí giữ như K6, chưa gồm chọn checkpoint và đối chứng kiến trúc gốc. So với Decima, SRPT-CP và SJF-CP trên cùng chuỗi. Không dùng lại 50 chuỗi K8 để chọn hoặc xác nhận phương pháp.

Trước đánh giá mới, xin duyệt và chốt tập độc lập, ngân sách, ngưỡng chấp nhận p95 và độ trễ. Đề nghị tiêu chí chính là D11 giảm JCT so với D00 và SRPT-CP, với Wilcoxon ghép cặp hai phía và Holm ở mức 0,05. Báo riêng p95, nhóm 80–100 GB, chi phí quyết định và CI 95%. Thử nghiệm loại bỏ báo cả hiệu ứng D11 − D10 − D01 + D00. Chưa tuyên bố tính mới hoặc hiệu quả.

Nguồn thiết kế gồm k9_failure_analysis.md, K6 runtime_summary.csv, src/rlsched/schedulers/obs_view.py, heuristics.py và Mao và cs. (SIGCOMM 2019, §5, §7.2).
