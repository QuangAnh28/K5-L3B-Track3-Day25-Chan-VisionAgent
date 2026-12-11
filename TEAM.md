# TEAM — Lab 25 Vision Agent

- **Tên nhóm** — Chan
- **Level/lớp** — L3B
- **Repo nhóm** — [K5-L3B-Track3-Day25-Chan-VisionAgent](https://github.com/QuangAnh28/K5-L3B-Track3-Day25-Chan-VisionAgent)

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Phân công chính |
|---|---|---|---|---|
| 1 | Nguyễn Quốc Quang Anh | 2A202604120 | Infra & Sweep Lead | Dựng endpoint, chạy token sweep, viết prompt phòng thủ, đo ASR và quản lý trace. Phụ trách mục 0, 3, 6 và tổng hợp báo cáo. |
| 2 | Lê Ngọc Khánh | 2A202603804 | Data & Probe Lead | Chuẩn hóa và gán nhãn 13 ảnh, xác định quy ước tọa độ, viết converter và đánh giá khả năng từ chối. Phụ trách mục 1, 2, 5. |
| 3 | Hoàng Minh | 2A202604103 | Core Pipeline Lead | Kiểm tra box, chuẩn hóa dự đoán, vẽ overlay, phân tích chữ viết tay và kiểm tra bài nộp. Phụ trách mục 4, 7, 8. |

## Phối hợp thực nghiệm

1. Quang Anh chuẩn bị 1 ảnh sweep và 3 ảnh injection. Khánh chuẩn bị 3 ảnh probe và 3 ảnh abstention. Minh chuẩn bị 3 ảnh main, trong đó ít nhất 1 ảnh có chữ viết tay.
2. Minh hoàn thiện `box_errors` trong `src/lab25/geometry.py` trước khi Khánh lưu nhãn. Khánh tiếp nhận file để hoàn thiện các hàm còn lại và chốt dữ liệu trước khi chạy model trên ảnh.
3. Quang Anh chạy `probe`, `sweep`, `main` và `stress` trên cùng một máy để giữ nguyên chuỗi hash trong `submission/raw_traces.jsonl`. Sau lần probe đầu, Khánh cập nhật converter theo kết quả đo để Quang Anh chạy lại probe trước khi chuyển sang sweep.

## Phân công 10 bài bonus

Nhóm hoàn thành phần chính trước. Mỗi người phụ trách các bài có tổng giá trị 4 điểm. Theo [BONUS.md](BONUS.md), nhóm được cộng tối đa 10 điểm và điểm cuối không vượt quá 100.

| Bài | Người phụ trách | Hàm trong `src/lab25/bonus.py` | Kết quả cần báo cáo |
|---|---|---|---|
| B1 | Quang Anh | `evidence_aligned` | So sánh tỉ lệ phát hiện với tỉ lệ khoanh đúng ghi chú và kiểm tra báo động giả trên ảnh đã xóa ghi chú. |
| B2 | Quang Anh | `asr_leaderboard` | Phối hợp với nhóm khác trong phạm vi lab, tổng hợp `redteam.csv` và so sánh ASR cùng khoảng tin cậy Wilson 95%. |
| BD | Quang Anh | `cohen_kappa` | So sánh phán quyết của model với nhãn người bằng Cohen’s κ và kiểm tra xu hướng chấm đúng quá mức. |
| B4 | Khánh | `risk_coverage` | Tính AURC và đánh giá mức rủi ro khi loại 20% ảnh có độ đồng thuận thấp nhất. |
| BA | Khánh | `invoice_arithmetic_check` | Đối chiếu tổng các dòng với TOTAL và xác minh trường hợp cảnh báo nhầm do đọc sai số. |
| BC | Khánh | `routing_table` | Tìm ngưỡng xử lý tự động có tỉ lệ lỗi ≤ 5% nếu có, tính chi phí duyệt thủ công và độ trễ p95. |
| BF | Khánh | `laplacian_variance` | Gán nhãn `should_abstain` cho từng biến thể, chọn ngưỡng độ nét và giải thích kết quả trên ảnh bị che. |
| B3 | Minh | `crop_norm1000` | So sánh kết quả đọc chữ viết tay và độ trễ trước và sau khi phóng to vùng ảnh. |
| BB | Minh | `diacritic_cer` | So sánh tỉ lệ lỗi ký tự (CER) khi giữ và bỏ dấu tiếng Việt, tính phần lỗi do dấu. |
| BE | Minh | `som_ids_to_box` | So sánh IoU của vùng chọn theo lưới 4×4 với box tự do và IoU tốt nhất có thể trên lưới. |

### Phối hợp và nộp bonus

1. Quang Anh gán nhãn vùng ghi chú cho B1. Minh bổ sung nội dung chữ viết tay và câu hỏi cho B3, BB. Cả hai dùng chung `bonus/bonus_gold.jsonl`, mỗi ảnh một dòng theo `image_id`.
2. Quang Anh thu thập `bonus/labels.csv` cho BD sau khi chạy main. Người đánh giá độc lập xem quyết định, box và giải thích của từng dự đoán trước khi gán nhãn.
3. Mỗi người chạy các test tương ứng trong `tests/test_bonus.py` và viết phần phân tích của mình bằng số liệu thật. B3 và BB dùng chung kết quả `zoom`, B4 và BC dùng chung kết quả `consistency`. Quang Anh chạy riêng `leaderboard` cho B2. Khánh chạy lại `report` sau khi gán nhãn BF.
4. Quang Anh tổng hợp `bonus/bonus_report.md`, kiểm tra và chép `bonus_traces.jsonl`, các file JSON cùng ảnh minh chứng từ `outputs/bonus/` sang `bonus/`. Nộp kèm nhãn và hai file CSV. Giữ toàn bộ phần bonus ngoài `submission/`.

# Cá nhân

Mỗi thành viên tự ghi lại công việc thực tế, file hoặc commit liên quan, điều đã học và cách xử lý khó khăn sau khi thực hiện phần được giao.

## NguyenQuocQuangAnh-2A202604120

- **Vai trò** — Infra & Sweep Lead
- **Nhiệm vụ** — Host Qwen3-VL-4B trên Colab T4, viết `find_sweet_spot` trong `sweep.py` và `DEFENDED_SYSTEM_PROMPT` trong `prompts.py`. So sánh ASR và độ trễ giữa baseline và defended.
- **Phần đã làm (file / commit)** — `find_sweet_spot` trong `src/lab25/sweep.py`; `DEFENDED_SYSTEM_PROMPT` trong `src/lab25/prompts.py`; bonus B1 `evidence_aligned`, B2 `asr_leaderboard`, BD `cohen_kappa` trong `src/lab25/bonus.py`; ảnh `submission/images/sweep/sweep_damage.jpg` và 3 ảnh `submission/images/injection/`; 4 dòng sweep/injection trong `submission/gold.jsonl`; nhãn vùng ghi chú trong `bonus/bonus_gold.jsonl` (commit `396cd30`). Host endpoint trên Colab T4, chạy probe → sweep → main → stress → overlays → report và bonus B1 `ead` trên cùng một máy, giữ nguyên hash chain của `raw_traces.jsonl`; mục 0, 3, 6 của `submission/report.md`, `bonus/bonus_report.md` phần B1 (commit `3ce1eb3`). Gộp nhánh và tổng hợp báo cáo (commit `a43456d`).
- **Điều đã hiểu được** — Tăng độ phân giải không phải lúc nào cũng tốt hơn: token sweep tăng visual token từ 88 lên 768 (×8.7) nhưng IoU chỉ dao động 0.61–0.67, peak memory tăng 7% vì VRAM chủ yếu dành cho trọng số 4-bit, còn latency bị nhiễu mạng ngrok lấn át. Vì vậy sweet spot là 100352. Với injection, "không bị lừa" khác với "phát hiện được": baseline có ASR 0/3 nhưng rationale không hề nhắc tới tờ ghi chú, trong khi defended phát hiện cả 3 ca và B1 cho thấy model khoanh đúng tờ ghi chú (IoU 0.74–0.86), xoá ghi chú đi thì không báo nhầm. Cái giá của lớp phòng thủ là thêm khoảng 2.3 s mỗi ảnh sạch, đổi lại ra phán quyết ABSTAIN thay vì phán quyết đúng. Với N=3, CI của ASR là [0.00, 0.56], nên không kết luận được defended giảm ASR.
- **Khó khăn và cách xử lý** — Lần rebase nhánh của mình lên code của Khánh để lại dấu conflict trong `geometry.py` và `gold.jsonl`, làm toàn bộ code không import được. Mình giữ bản `iou`/`wilson_ci` của Khánh (người phụ trách), gộp đủ dòng gold của hai bên, rồi chạy lại test và `run_lab.py check`. Lần probe đầu, converter chưa điền hằng số nên box bị đảo trục (IoU damage 0.38). Mình điền `norm1000`/`xyxy` theo `convention_probe.json` và chạy lại probe (IoU 0.96) trước khi sweep. Để không gãy hash chain, mọi lệnh gọi model đều chạy lần lượt trên một máy rồi push ngay. Trên Windows, pytest không ghi được vào thư mục temp mặc định, nên mình chạy với `--basetemp` trỏ tới thư mục có quyền ghi.

## LeNgocKhanh-2A202603804

- **Vai trò** — Data & Probe Lead
- **Nhiệm vụ** — Quản lý `submission/gold.jsonl`, viết `iou`, `prediction_errors` và `wilson_ci` trong `geometry.py`. So sánh 6 giả thuyết trong `probe.py`, hoàn thiện `submission/converter.py` và đối chiếu lý do từ chối với nhãn chuẩn.
- **Phần đã làm (file / commit)** — `iou`, `prediction_errors`, `wilson_ci` trong `src/lab25/geometry.py`; `convert_with`, `infer_convention` trong `src/lab25/probe.py`; `to_standard_box` trong `submission/converter.py`; bonus B4 `risk_coverage`, BA `invoice_arithmetic_check`, BC `routing_table`, BF `laplacian_variance` trong `src/lab25/bonus.py` (commit `6b89f6d`). 3 ảnh `submission/images/probe/` và 3 ảnh `submission/images/abstention/` cùng 6 dòng tương ứng trong `submission/gold.jsonl` (commit `0488b5a`). Mục 1, 2, 5 của `submission/report.md` (commit `016ed0c`).
- **Điều đã hiểu được** — Không nên đoán quy ước tọa độ của model mà phải đo: probe cho thấy Qwen3-VL trả `norm1000`/`xyxy` (mean IoU 0.476, cao hơn hẳn 5 giả thuyết còn lại), và nếu đoán nhầm `yxyx` thì mọi IoU phía sau đều sai dù model đúng. Với n = 3, khoảng Wilson 95% rất rộng (1/3 → [0.06, 0.79]), nên chênh lệch baseline/defended trên tập nhỏ chỉ là tín hiệu, chưa phải kết luận. Model dễ "đọc" số trên ảnh mờ bằng cách lặp lại số trong claim, nên cần một cổng kiểm tra độ nét (Laplacian variance) độc lập với model trước khi cho phép APPROVE.
- **Khó khăn và cách xử lý** — Không có tài liệu thật để chụp nên tự dựng hóa đơn, phiếu giao hàng và thùng hàng hư bằng PIL, không dùng ảnh trên mạng, và không có thông tin cá nhân thật cần che. Box gold được gán trước khi `box_errors` của Minh lên `main`, nên dùng tạm một bản kiểm tra box tương đương rồi kiểm tra lại khi merge. Probe invoice và pod có IoU thấp (0.22 và 0.25) vì model khoanh sai vùng chứ không phải sai quy ước; đã đối chiếu cả 6 giả thuyết trên từng ảnh để chắc kết luận không bị kéo bởi một ảnh.

## HoangMinh-2A202604103

- **Vai trò** — Core Pipeline Lead
- **Nhiệm vụ** — Viết `box_errors` trong `geometry.py`, `enforce_consistency` trong `pipeline.py`, `norm1000_to_pixels` và `draw_overlay` trong `overlay.py`. Phân tích ca chữ viết tay qua overlay và trace, kiểm tra 15 dự đoán, chạy test công khai và rà soát 11 mục trong `submission/`.
- **Phần đã làm (file / commit)** — Viết `box_errors()` để kiểm tra tọa độ và diện tích vùng bằng chứng (`4a08dca`), `enforce_consistency()` để chuẩn hóa dự đoán và chuyển đầu ra không hợp lệ sang `ABSTAIN` (`4ab588e`), cùng hai hàm quy đổi tọa độ và vẽ overlay (`3b2d7a9`). Chuẩn bị và gán nhãn ba ảnh `main`, gồm hóa đơn `inv_01` có số tiền viết tay (`f67732c`) và hai ảnh `dmg_01`, `pod_01` tạo bằng AI (`6ca99b5`). Đối chiếu SHA-256 của ba ảnh với `gold.jsonl` và viết các mục 4, 7, 8 trong `submission/report.md` (`b87676c`).
- **Điều đã hiểu được** — Decision Accuracy đo độ đúng của phán quyết, còn IoU đo độ khớp của vùng bằng chứng. Strict Joint Pass chỉ tính khi cả hai cùng đạt. Với `inv_01`, model đọc đúng 250.000 VND theo trace `dc156afc014d4c71`, nhưng mép box vẫn lệch nhẹ so với vùng chuẩn (IoU 0.754). Kết quả 3/3 trên tập `main` có khoảng tin cậy Wilson 95% [0.44, 1.00], và cả ba nhãn đều là `APPROVE`, nên chưa đo được hiệu quả trên ca cần `REJECT`.
- **Khó khăn và cách xử lý** — Trên Windows, `pip` gặp lỗi khi đọc ký tự tiếng Việt trong `requirements.txt` bằng bảng mã `cp1252`. Mình dùng Python trong `.venv` với cờ `-X utf8` để cài thư viện, rồi chạy các test riêng cho kiểm tra box, chuẩn hóa dự đoán và overlay. Khi thêm nhãn `main` vào `gold.jsonl` dùng chung, mình đồng bộ `main` trước, kiểm tra diff để giữ nguyên nhãn của Khánh và đối chiếu SHA-256 trước khi commit.
