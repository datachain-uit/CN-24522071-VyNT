# Chương 1. Cơ sở lý thuyết

## 1.1. Từ truy vấn đến quyết định cấp tài nguyên

Một truy vấn Spark có thể sinh nhiều công việc (job). Trong phạm vi mô phỏng, mỗi job là một đồ thị có hướng không chu trình (DAG). Mỗi đỉnh biểu diễn một giai đoạn xử lý (stage) gồm nhiều tác vụ (task). Một cạnh biểu diễn quan hệ phụ thuộc dữ liệu. Spark tổ chức tính toán trên các phân vùng của tập dữ liệu phân tán có khả năng phục hồi (RDD). Các thao tác cần phân phối lại dữ liệu có thể tạo ranh giới giữa các stage [1, §2–3, 2, §2].

Giả sử hai nhánh A và B cùng cấp dữ liệu cho C. Nếu A mất 8 giây và B mất 3 giây khi chạy đồng thời, C phải chờ ít nhất 8 giây. Rút B xuống 2 giây chưa giúp C bắt đầu sớm hơn. Đây là lý do cần phân biệt tổng lượng tính toán với độ dài đường găng, tức đường phụ thuộc dài nhất theo trọng số thời gian [2, §5.1, Phụ lục E].

Ngay cả trường hợp đơn giản gồm hai máy giống nhau, các việc độc lập không chia nhỏ và mục tiêu tối thiểu hóa thời điểm hoàn tất cuối cùng đã chứa bài toán phân hoạch. Với tổng thời lượng 2B, hoàn tất đúng hạn B tương đương chia các việc thành hai phần bằng nhau. Ví dụ này minh họa độ khó NP-hard của bài toán con về makespan. Nó không chứng minh độ khó của từng biến thể JCT trực tuyến [3, 4].

## 1.2. Chọn việc và chọn nơi thực thi

Lập lịch theo danh sách chọn việc hợp lệ theo thứ tự ưu tiên khi tài nguyên rảnh. HEFT xếp hạng theo chi phí tính toán và truyền dữ liệu từ đỉnh hiện tại tới cuối DAG, rồi chọn bộ xử lý cho thời điểm kết thúc dự kiến sớm nhất. HEFT xét máy không đồng nhất, còn thí nghiệm ở Chương 2 chỉ có một loại executor [3, 4, E1].

FIFO xét thứ tự đến. Fair chia đều cơ hội sử dụng tài nguyên. Với nhiều loại tài nguyên, DRF cân bằng tỷ phần tài nguyên trội của người dùng. Tetris xét độ khớp giữa nhu cầu của task và tài nguyên còn lại trên máy. Graphene kết hợp đóng gói với thứ tự phụ thuộc của DAG [5–7]. Các cách này gợi ra hai câu hỏi riêng. Job nào nên được ưu tiên, và nên cấp cho job đó bao nhiêu executor?

---

## 1.3. Thời gian hoàn tất và số job đang tồn tại

Với job i đến lúc a(i) và hoàn tất lúc c(i), JCT(i) = c(i) − a(i) bao gồm cả thời gian chờ lẫn thực thi. SJF ưu tiên công việc ngắn. SRPT xét phần việc còn lại. Trong repo, các biến thể này chỉ phân phối những executor có thể gán ở thời điểm hiện tại. Một task đang chạy vẫn tiếp tục cho tới khi xong [2, §7.1, E1, E2].

Nếu hai job cùng đến, chỉ có một executor và thời lượng lần lượt là 8 và 2 giây, xử lý job dài trước cho JCT trung bình (8 + 10)/2 = 9 giây. Đảo thứ tự cho (2 + 10)/2 = 6 giây. Cả hai lịch đều kết thúc ở giây thứ 10. Ví dụ minh họa vì sao tối ưu makespan chưa đủ để tối ưu trải nghiệm trung bình của từng job [2, §2].

Định luật Little liên hệ số job trung bình trong hệ thống L, tốc độ đến λ và thời gian lưu trung bình W qua L = λW khi các trung bình dài hạn thích hợp tồn tại [8]. Với một chuỗi hữu hạn đã xử lý hết, có thể đếm trực tiếp diện tích dưới đường số job theo thời gian. Mục 2.2 dùng cách đếm này để kiểm tra phần thưởng, tránh giả định rằng mô phỏng ngắn đã đạt trạng thái ổn định.

## 1.4. Học chính sách trong môi trường ngẫu nhiên

Trong một quá trình quyết định Markov (MDP), tác nhân chọn hành động dựa trên trạng thái, nhận thưởng và chuyển tới trạng thái mới. Return là tổng phần thưởng tương lai có thể kèm chiết khấu. Tiêu chuẩn thưởng trung bình quan tâm tốc độ tích lũy thưởng dài hạn. Với thời gian giữa các sự kiện thay đổi, chiết khấu theo thời gian thực và chiết khấu theo số quyết định có thể cho trọng số khác nhau [9, chương 3, 10, E1].

REINFORCE tăng xác suất hành động theo tín hiệu return trừ một giá trị cơ sở. Khi các chuỗi đầu vào khác nhau về độ khó, nhiều lượt thử trên cùng chuỗi giúp tách ảnh hưởng của lịch ra khỏi ảnh hưởng của tải. GAE kết hợp sai số dự báo ở nhiều chân trời để điều chỉnh đánh đổi giữa độ chệch và phương sai. GAE ở đây là kiến thức nền, chưa được xác nhận là bộ ước lượng dùng trong K6 [10–12, E3].

---

## 1.5. PPO và biểu diễn đồ thị

PPO dùng tỷ số xác suất của hành động dưới chính sách mới và cũ. Với lợi thế ước lượng A và tỷ số u, mục tiêu cắt ngưỡng lấy giá trị nhỏ hơn giữa uA và clip(u, 1−ε, 1+ε)A. Cách này hạn chế lợi ích của việc thay đổi xác suất quá mạnh trên mẫu cũ. Các lựa chọn triển khai và ngân sách cập nhật cũng ảnh hưởng đến so sánh thực nghiệm, vì vậy Bảng 2.3 ghi riêng cấu hình đã chạy [13, §3, 14, 15].

Mạng nơ-ron đồ thị (GNN) biểu diễn mỗi đỉnh bằng thông tin riêng và thông điệp từ các đỉnh kề. GCN chuẩn hóa phép tổng hợp theo bậc. GAT học trọng số chú ý. GIN dùng phép cộng và mạng nhiều lớp để phân biệt các tập lân cận có tính đến số lần xuất hiện. Với DAG, thứ tự truyền từ hậu duệ về tổ tiên giúp đưa thông tin về phần việc phía sau vào quyết định ở stage hiện tại [16–18, 2, §5.1].

Đường găng cần lấy nhánh dài nhất. Chỉ cộng hai thời lượng sẽ làm mất khác biệt giữa hai cặp (2, 6) và (4, 4). Decima biến đổi từng thông điệp bằng f trước khi cộng, rồi dùng g sau phép cộng. Trực giác của hai phép biến đổi là dùng hàm mũ để khuếch đại nhánh dài và dùng log để đưa tổng về thang ban đầu. Khi hệ số khuếch đại tăng, log tổng mũ đã chuẩn hóa tiến gần phép lấy cực đại. Đây là khả năng biểu diễn, không bảo đảm mạng sau huấn luyện đã học đúng phép max [2, §5.1, Phụ lục E, Hình 19, tr. 286].

## 1.6. Đánh giá một thuật toán học

Một mô hình có thể thắng vì gặp chuỗi dễ hoặc vì lần khởi tạo đó may mắn. So sánh theo cặp trên cùng chuỗi kiểm soát nguồn biến thiên thứ nhất. Báo cáo nhiều lần huấn luyện giúp quan sát nguồn thứ hai. Khoảng tin cậy cần nêu rõ đơn vị lấy mẫu [19–21]. Chuỗi mới sinh từ cùng các profile chỉ kiểm tra những phối hợp và thời điểm đến chưa gặp. Chưa thể suy rộng sang loại truy vấn, tải hay phần cứng khác [22, E3, E4].

---

# Chương 2. Phát biểu bài toán và môi trường thực nghiệm

## 2.1. Phạm vi và câu hỏi nghiên cứu

Mục tiêu là giảm JCT trung bình của các job DAG đến liên tục trên một cụm có N executor đồng nhất. Bộ lập lịch chỉ biết những job đã đến. Mỗi executor thực thi một task tại một thời điểm. Mô hình không tách CPU và RAM, không ngắt task giữa chừng và không đưa lỗi máy vào thí nghiệm [2, §6, E1].

### Bảng 2.1. Đầu vào, quyết định và thước đo [E1, E2, E4]

| Thành phần | Đặc tả cho một chuỗi |
|---|---|
| Đầu vào | DAG đang hoạt động, các stage khả dụng, số task còn lại, thời lượng ước tính, executor đã cấp và có thể gán, job nguồn. |
| Đầu ra | Chọn một stage có thể gán và số executor yêu cầu. Môi trường giới hạn số cấp thực tế theo nhu cầu. |
| Mục tiêu chính | Cực tiểu hóa tổng (c(i) − a(i)) chia cho 50 job. Đơn vị báo cáo là giây mỗi job. |
| Thước đo phụ | Phân vị 95 của JCT trong chuỗi, makespan, tỷ lệ sử dụng executor, thời gian ra quyết định (ms). |

Câu hỏi thứ nhất là Decima so với các quy tắc chia sẻ tài nguyên ra sao, kể cả Weighted-Fair đã chọn tham số. Câu hỏi thứ hai là liệu Decima có lợi thế trước SJF-CP và SRPT-CP và lợi thế thay đổi thế nào theo nhóm job. Câu hỏi thứ ba xét độ ổn định qua các lần huấn luyện và chi phí tính toán. Phạm vi hiện tại chỉ có một mức tải. Tiêu chí xác nhận dùng đúng bản chốt trước test tại mục 2.5 [E3–E5].

## 2.2. Trạng thái, hành động và chuyển tiếp

Trạng thái đầy đủ của mô phỏng gồm đồng hồ, hàng đợi sự kiện, DAG, tiến độ task và trạng thái executor. Chính sách chỉ nhận quan sát o(k), không nhìn hàng đợi tương lai. Mỗi stage của Decima có năm đặc trưng về khả năng cấp executor, quan hệ với job nguồn, phần executor của job, số task còn lại và lượng việc còn lại. Việc nén trạng thái có thể làm mất thông tin. Tính Markov của trạng thái đầy đủ chưa đủ để kết luận năm đặc trưng này cũng có tính Markov [E1, 9].

---

Một hành động a(k) = (v, n) chọn stage v thuộc tập có thể gán và số executor n từ 1 đến số đang có thể cam kết. Mặt nạ hành động loại các lựa chọn không hợp lệ. Chính sách phân rã thành xác suất chọn stage nhân với xác suất chọn mức song song cho job chứa stage đó. Môi trường có thể yêu cầu thêm quyết định tại cùng mốc thời gian trước khi chuyển tới sự kiện kế tiếp [2, §5.2, E1].

Chuyển tiếp phụ thuộc việc gán, thời điểm job mới đến, thời lượng task lấy mẫu từ profile và lúc executor được giải phóng. Mô phỏng phân biệt các đợt thực thi task (wave), chi phí khởi động và di chuyển. Khi huấn luyện có giới hạn thời gian ngẫu nhiên theo phân phối mũ. Khi đánh giá, mỗi chuỗi kết thúc sau khi xử lý hết 50 job [E1, E3, E4].

### Vì sao phần thưởng đo đúng tổng JCT?

Chia thời gian tại mọi sự kiện đến hoặc hoàn tất. Nếu J(k) là số job đã đến nhưng chưa xong trong khoảng thứ k, mỗi job tích lũy thêm một lượng thời gian bằng độ dài khoảng. Phần thưởng là số đối của tổng này [2, §5.3, 8, E1].

**r(k) = −(t(k) − t(k−1)) × J(k)**

Khi một bước mô phỏng đi qua nhiều sự kiện, hàm _compute_jobtime cộng độ dài phần giao của từng khoảng [a(i), c(i)) với bước đó. Một quyết định không làm đồng hồ tiến lên có thưởng bằng 0. Cộng dọc theo thời gian rồi đổi thứ tự cộng theo job cho đẳng thức sau [E1].

**−Σ(k) r(k) = ∫ J(t) dt = Σ(i) (c(i) − a(i)) = 50 × JCT trung bình.**

Ví dụ A ở trong hệ thống từ giây 0 đến 5 và B từ giây 2 đến 7. Diện tích là 2 × 1 + 3 × 2 + 2 × 1 = 10 job-giây, đúng bằng 5 + 5. Mã kiểm thử đối chiếu tổng thưởng với tổng JCT đổi từ giây sang mili giây, sai số tương đối cho phép 10⁻⁹ [E1].

Đẳng thức áp dụng cho tổng thưởng thô của chuỗi hoàn chỉnh, cùng đơn vị. Huấn luyện K6 nhân phần return tiếp theo với exp(−0,005 × Δt tính bằng giây) và có thể dừng sớm. Vì vậy chỉ số trong lúc học không thể thay cho JCT đánh giá [E1, E3].

---

## 2.3. Dữ liệu và tải

Bộ lấy mẫu dùng 22 truy vấn TPC-H ở 7 kích thước, tạo thành 154 profile. Mỗi profile mô tả một DAG và các mẫu thời lượng thực thi. Cùng một profile có thể xuất hiện nhiều lần trong một chuỗi. Việc tách tập theo seed tách các chuỗi, không tách toàn bộ loại truy vấn [E1, E3, E5].

### Bảng 2.2. Lượng việc trung bình theo kích thước [E5, tpch_by_size.csv]

| GB | Số profile | Tổng việc (executor-giây) | Việc trên đường găng (executor-giây) |
|---|---|---|---|
| 2 | 22 | 172,66 | 129,37 |
| 5 | 22 | 239,77 | 178,59 |
| 10 | 22 | 348,71 | 264,48 |
| 20 | 22 | 544,52 | 409,13 |
| 50 | 22 | 1.095,07 | 806,04 |
| 80 | 22 | 1.679,93 | 1.235,24 |
| 100 | 22 | 2.141,19 | 1.567,93 |

Trung vị tổng việc là 500,43 executor-giây, thấp hơn trung bình 888,84. Hai nhóm 80 và 100 GB chiếm 44/154 profile nhưng đóng góp 61,41% tổng việc. Trung vị tỷ lệ việc trên đường găng là 85,70%. Một stage vẫn có nhiều task chạy song song, nên tỷ lệ này không phải phần thời gian bắt buộc chạy tuần tự [E5, README, mục phân phối và mức tập trung].

Với quá trình đến Poisson, cấu hình 9,56 × 10⁻⁶ job/ms tương ứng khoảng 104,6 giây giữa hai job. Tải yêu cầu xấp xỉ 0,00956 × 888,84 / 10 = 0,8497. Đây là tỷ lệ nhu cầu trung bình so với công suất danh nghĩa. Mức sử dụng thực tế còn phụ thuộc thời gian rỗi và chi phí chuyển executor [E1, E5].

Bài gốc còn dùng bản sớm của Alibaba cluster-trace-v2018 [2, chú thích 3, tr. 271]. Dữ liệu này nằm ngoài thí nghiệm hiện tại. Việc mở rộng sang trace sản xuất cần một giao thức riêng.

---

## 2.4. Khác biệt so với Decima gốc

### Bảng 2.3. Cấu hình chạy và phạm vi khảo sát [2, E1–E5]

| Nhóm | Bài gốc | Thiết lập thực tế | Dải thử và lý do |
|---|---|---|---|
| Cụm | 25 worker × 2 executor | 10 executor, chuyển 2 s, khởi động 1 s | Cố định để so trên cùng cụm mô phỏng. |
| Chuỗi liên tục | 1.000 job, 6 cỡ, cách 45 s | 50 job, 7 cỡ, cách trung bình 104,6 s | Cố định tải xấp xỉ 0,85 theo K2. |
| Thưởng và dừng | Thưởng trung bình, cửa sổ 10⁵ bước, tăng chân trời | β = 0,005 mỗi giây, giới hạn trung bình 2 × 10⁷ ms | Một cấu hình để giữ nguyên ngân sách K6. |
| Học | REINFORCE, Adam 0,001, ít nhất 50.000 vòng, 16 worker | PPO trên CPU, Adam 0,0003, 500 vòng, 2 chuỗi × 4 rollout | Không quét tham số PPO. Lặp 5 khởi tạo để đo biến thiên. |
| Mạng | Lớp ẩn 32 và 16, 12.736 tham số | Embedding 16, GNN [32,16], mạng chính sách [64,64] | Một kiến trúc theo decima_small. |
| Chọn mô hình | Đánh giá trên chuỗi chưa gặp | Lưu theo khoảng 25 vòng, 20 ứng viên mỗi seed | Xét đủ 20 mốc cho mỗi lần học trên validation. |

Bài gốc mô tả mạng ở §6.1 (tr. 277), cụm và chuỗi đến tại §7.2 (tr. 277–278), huấn luyện tại Phụ lục C (tr. 285). PPO trong repo dùng clip 0,2, KL mục tiêu 0,01, hệ số entropy 0,04, 3 epoch, 10 batch và chặn chuẩn gradient 0,5. Máy chạy Windows 11, i5-12400F, RAM 32 GB, Python 3.11.9 và PyG gốc [E3].

Mao và cộng sự báo cáo sai số trung bình trong giới hạn 5% khi chạy riêng và 9% khi chạy chung trên simulator của họ [2, Phụ lục D, tr. 285–286]. Bản tái lập dùng spark-sched-sim tại 2ba8d80 với bản sửa lưu checkpoint, dừng worker và chỉ số 64 bit trên Windows. Kiểm thử bất biến không đo sai số so với Spark thật. Chỉ đối chiếu xu hướng và thứ hạng [E1, E3].

---

## 2.5. Giao thức và tiêu chí kết luận

### Bảng 2.4. Vai trò của các chuỗi và ngân sách [E2–E4]

| Giai đoạn | Seed hoặc ứng viên | Cách sử dụng |
|---|---|---|
| Huấn luyện | s = 0…4, bắt đầu tại 100.000 × s | Mỗi lượt học từ đầu. Dải train dành riêng là 0–999.999. |
| Validation | 1.000.000–1.000.019 | Cùng 20 chuỗi cho mọi ứng viên. Không cập nhật trọng số. |
| Weighted-Fair | 17 giá trị α từ −2 đến 2, bước 0,25 | Cực tiểu hóa JCT trung bình. Chọn α = −1,25. |
| Decima | 5 × 20 × 20 = 2.000 lượt | Chọn một checkpoint mỗi seed. Nếu hòa, ưu tiên khoảng sớm hơn. |
| Test | 2.000.000–2.000.049 | Một lần duy nhất. 6 × 50 lượt quy tắc và 5 × 50 lượt Decima. |

Random, FIFO, Fair, SJF-CP và SRPT-CP mỗi phương pháp dùng một cấu hình. Weighted-Fair dùng trọng số theo tổng việc lũy thừa α. SJF-CP xếp job theo tổng việc ước tính từ profile, SRPT-CP theo lượng việc còn lại từ quan sát. Cả hai sau đó chọn stage theo đường găng. Decima nhận các đặc trưng tại mục 2.2. Ngân sách học và chọn mô hình khác ngân sách của các quy tắc [E1–E4].

Năm nhãn thư mục được chọn là 475, 475, 475, 375, 500. Các vòng thực lưu tương ứng là 455, 451, 462, 370, 494. Tệp chốt ee22d35 có trước lượt test và giữ đủ năm mô hình [E4].

Với mỗi chuỗi, lấy trung bình chỉ số của năm mô hình rồi mới so với từng đối chứng. Đặt Δ = JCT đối chứng − JCT Decima. H1 yêu cầu Δ trung bình dương với cả Fair và FIFO cùng p hiệu chỉnh dưới 0,05. H2 so hai phía với SRPT-CP. Kiểm định Wilcoxon ghép cặp bỏ chênh lệch bằng 0, hiệu chỉnh Holm cho sáu so sánh. Báo cáo trung bình, độ lệch chuẩn mẫu, khoảng bootstrap phân vị 95% từ 10.000 lần lấy lại 50 chuỗi có hoàn lại (seed 0), CDF theo job và độ phân tán giữa năm mô hình riêng biệt [E4]. Phân tích nhóm sau test chỉ có tính khám phá.

---

# Tài liệu tham khảo và bằng chứng

## Nguồn học thuật

[1] Zaharia và cs. (2012). Resilient Distributed Datasets. NSDI, tr. 15–28.

[2] Mao và cs. (2019). Learning Scheduling Algorithms for Data Processing Clusters. SIGCOMM, tr. 270–288. DOI 10.1145/3341302.3342080.

[3] Graham (1969). Bounds on Multiprocessing Timing Anomalies. SIAM J. Appl. Math. 17, tr. 416–429.

[4] Topcuoglu, Hariri và Wu (2002). Performance-Effective and Low-Complexity Task Scheduling for Heterogeneous Computing. IEEE TPDS 13, tr. 260–274.

[5] Ghodsi và cs. (2011). Dominant Resource Fairness. NSDI.

[6] Grandl và cs. (2014). Multi-Resource Packing for Cluster Schedulers. SIGCOMM, tr. 455–466.

[7] Grandl và cs. (2016). Graphene. OSDI, tr. 81–97.

[8] Little (1961). A Proof for the Queuing Formula L = λW. Operations Research 9, tr. 383–387.

[9] Sutton và Barto (2018). Reinforcement Learning. Ấn bản 2, MIT Press.

[10] Williams (1992). Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning. Machine Learning 8, tr. 229–256.

[11] Mao và cs. (2019). Variance Reduction for Reinforcement Learning in Input-Driven Environments. ICLR.

[12] Schulman và cs. (2016). High-Dimensional Continuous Control Using Generalized Advantage Estimation. ICLR.

[13] Schulman và cs. (2017). Proximal Policy Optimization Algorithms. arXiv 1707.06347, bản tiền công bố.

[14] Engstrom và cs. (2020). Implementation Matters in Deep RL. ICLR.

[15] Andrychowicz và cs. (2021). What Matters for On-Policy Deep Actor-Critic Methods? ICLR.

---

## Biểu diễn đồ thị và phương pháp đánh giá

[16] Kipf và Welling (2017). Semi-Supervised Classification with Graph Convolutional Networks. ICLR.

[17] Veličković và cs. (2018). Graph Attention Networks. ICLR.

[18] Xu và cs. (2019). How Powerful Are Graph Neural Networks? ICLR.

[19] Henderson và cs. (2018). Deep Reinforcement Learning That Matters. AAAI, tr. 3207–3214.

[20] Agarwal và cs. (2021). Deep Reinforcement Learning at the Edge of the Statistical Precipice. NeurIPS 34, tr. 29304–29320.

[21] Patterson và cs. (2024). Empirical Design in Reinforcement Learning. JMLR 25(318), tr. 1–63.

[22] Kirk và cs. (2023). A Survey of Zero-Shot Generalisation in Deep Reinforcement Learning. JAIR 76, tr. 201–264.

## Bằng chứng triển khai

Các đường dẫn tính từ thư mục gốc của datachain-uit/CN-24522071-VyNT tại e69d4ae. Danh mục BibTeX nằm trong docs/references.bib.

[E1] docs/01_bai_toan_va_MDP.md, mục 1–2. Cấu hình configs/env/tpch_small.yaml. Mã spark_sched_sim.py, các hàm _observe, _take_action, _resume_simulation và _compute_jobtime. Xem thêm returns_calculator.py, THIRD_PARTY_NOTICES.md và tests/test_env_and_heuristics.py, dòng 27–36.

[E2] src/rlsched/schedulers/heuristics.py, các lớp WeightedFairPolicy, SJFCPPolicy. Bảng docs/results/2026-12-01/k4/tuning/weighted_fair_val.csv và best.json.

[E3] configs/train/decima_small.yaml, configs/splits.yaml, scripts/04_train_decima.py và docs/results/2026-12-21/k6 gồm training_summary.md, environment.txt, k6b_recheck.log, seed4/config.yaml.

[E4] docs/k8_freeze.md, docs/results/2026-12-23/k8a/selection.csv và k8/manifest.json trong cùng đợt. Cách tính tại scripts/07_analyze.py và src/rlsched/evaluation/stats.py.

[E5] docs/results/2026-12-01/k2 gồm README.md, tpch_by_size.csv, tpch_templates.csv và arrival_rate_for_load.csv.
