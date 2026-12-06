# E4 — Bootstrap Teacher–Student độc lập

## Phạm vi

Phần này đo downsizing (Teacher FP32 → CE/DFD FP32, mỗi Student 3 seed), không thực hiện lại quantization FP32–INT8 của PR#9. Chỉ sử dụng metrics chung của repo `dfd/metrics.py`. 

## Chạy trên Colab

Nếu chưa clone repo, chạy `!git clone https://github.com/tuan314159265/vi-dfd.git /content/vi-dfd` trên Colab. Giải nén ZIP vào root repo `vi-dfd`. Manifest PyTorch chứa đủ 7 run ID (Teacher E1 và Student E2). Mỗi run phải có `predictions/test.csv` chứa `source_id,label,prediction`; nên có `eval_info.json` để kiểm tra checksum. Kiểm tra đường dẫn Drive thực tế. Không cần GPU hay inference nếu đã có CSV.

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/vi-dfd
!pip install rapidfuzz==3.10.1 numpy matplotlib
!python scripts/analyze_e4.py --manifest docs/e4_manifest_pytorch.example.json --mode pytorch --output '/content/drive/MyDrive/BTL DL/results/e4/teacher_student'
```

Tùy chọn `--allow-partial` chỉ cho phép thiếu mục run trong manifest, không bỏ qua file mất hoặc dữ liệu không khớp. Dùng thư mục output mới để không lẫn kết quả cũ.

Nếu sau này cần so sánh Teacher–Student ONNX FP32, tạo manifest mới với `backend: onnx` và 7 đường dẫn run FP32 đã được chấm theo cùng protocol, rồi dùng `--mode onnx`. Không cần INT8 cho script này; không trộn PyTorch/ONNX. Không thực hiện hoặc nhập kết quả quantization trong script; ghép báo cáo hai phần riêng ở giai đoạn viết báo cáo RQ1.

## Phương pháp

- Ghép toàn bộ mẫu theo source_id, kiểm tra nhãn chuẩn hóa giống nhau; không inner join bỏ mẫu. Kiểm tra checksum test giữa các run nếu có.
- `paired_bootstrap_teacher_student()` lấy mẫu có hoàn lại theo word crop trên test/all, 1.000 lần, seed 42, dùng cùng chỉ số cho Teacher và Student. Đây là triển khai độc lập theo protocol lấy mẫu của EXPERIMENTS.md, mở rộng sang downsizing theo proposal.
- Component ER = tổng lỗi component / tổng ký tự GT chuẩn hóa. Relative increase (%) = 100 × (Student ER − Teacher ER) / Teacher ER. Absolute change tính theo điểm phần trăm. CI percentile 2,5% và 97,5%.
- Nếu Teacher ER bằng 0, relative increase không xác định; vẫn báo absolute change. Nếu một số replicate có mẫu số bằng 0, chỉ tính percentile trên replicate hữu hạn và đánh dấu partial, không dùng CI partial/undefined cho decision rule.
- Ma trận tone dùng hàm chung, chỉ tính các cặp ký tự đã align có cùng base/modifier, bỏ insert/delete và ký tự không hợp lệ. Tỷ lệ theo hàng là tỷ lệ có điều kiện trên các cặp được đếm, không phải trên toàn bộ GT.
- Decision rule downsizing theo từng cặp: CI dưới của Tone relative increase > CI trên của Base relative increase. Không kết luận toàn bộ RQ1 (còn quantization), không gộp seed. Khoảng tin cậy phản ánh biến động lấy mẫu test, không phản ánh biến động huấn luyện giữa seed.

## Output

| File | Nội dung |
|---|---|
| e4_bootstrap_teacher_student.csv | 6 cặp × 3 Component ER, relative/absolute change, CI và số replicate hợp lệ |
| e4_word_accuracy_delta.csv | Word Accuracy delta và CI của 6 cặp |
| e4_all_metrics.csv | Metrics của 7 run |
| e4_tone_confusion.csv | Ma trận 6×6 từng run |
| e4_tone_pair_comparison.csv | Hỏi→ngã, ngã→hỏi, sắc→huyền, huyền→sắc, count và row rate |
| e4_rq1_decision.csv | Decision rule cho downsizing từng cặp |
| e4_bootstrap_downsizing.png | Relative increase và CI đầy đủ |
| e4_tone_*.png | Heatmap từng run |
| e4_audit.json, E4_REPORT.md | Nguồn dữ liệu, trạng thái và giới hạn |


## Kết quả thực nghiệm — PyTorch FP32 (Downsizing)

**Trạng thái:** Đã chạy thành công trên tập `test/all` của VinText. Không chạy lại inference, training hay quantization. Phần này chỉ trả lời nhánh downsizing của RQ1; kết quả quantization thuộc phần bootstrap FP32–INT8 riêng.

**Nguồn kết quả:** [Google Drive — E4 Teacher–Student](https://drive.google.com/drive/folders/1XhRLxUTCKPR6B5moAZOEIEm0u7nccTMd). Các số liệu dưới đây được tổng hợp từ CSV thực nghiệm; giá trị làm tròn để trình bày. Trung bình Student là trung bình số học của ba seed 42, 43, 44; Teacher chỉ có seed 42. Không gộp ba seed thành các mẫu độc lập.

### 1. Kiểm tra đầu vào và tính tái lập

| Hạng mục | Kết quả |
|---|---|
| Run FP32 | 7 (Teacher × 1, CE × 3, DFD × 3) |
| Word crops / ký tự GT chuẩn hóa mỗi run | 7.201 / 26.829 |
| Cặp Teacher–Student | 6 |
| Bootstrap | 1.000 lần/cặp, seed 42, paired word crop |
| Khoảng tin cậy | Percentile 95% |
| Component ER CI | 18/18 xác định; 1.000 replicate hữu hạn mỗi CI |
| Missing runs / skipped comparisons / warnings | 0 / 0 / 0 |
| Test LMDB SHA-256 | `56f30f3496f33ec1116274f1cf72c43faae1d645a087c135c1b44b112b4fe41f` (khớp giữa 7 run) |
| Checkpoint và prediction SHA-256 | Có trong audit cho cả 7 run |
| LMDB tham chiếu | Chưa đối chiếu trực tiếp (`reference_lmdb_verified=false`) |
| Teacher checkpoint dùng distillation | Chưa xác minh (`teacher_distillation_checkpoint_verified=false`) |

Nguồn: [e4_audit.json](https://drive.google.com/file/d/1-Jt-L5BUDoUmg2nMbsgvA1C8mo2WOHe6/view), [e4_all_metrics.csv](https://drive.google.com/file/d/1lfpoNU4Qbycok4KDCBZRceLrQdajEhRC/view).

Teacher run: `20261130T152315Z_teacher_s42_1887a4b1`. Hash checkpoint Teacher: `e185cec4c1cb68d970a8cdd84e4c482ecd1dd4799c26a642f244117ad37bd609`. Cần đối chiếu hash này với provenance của các run DFD trước khi khẳng định đây chính là Teacher đã dùng trong distillation.

### 2. Chất lượng nhận dạng tổng thể

Các metric bên dưới được biểu diễn dưới dạng phần trăm (ER càng thấp càng tốt).

| Model | Word Acc ↑ | 1-NED ↑ | Base ER ↓ | Modifier ER ↓ | Tone ER ↓ |
|---|---:|---:|---:|---:|---:|
| Teacher s42 | 84.60 | 91.95 | 4.007 | 1.327 | 2.199 |
| CE s42 | 82.13 | 90.86 | 4.465 | 1.614 | 2.475 |
| CE s43 | 83.07 | 91.29 | 4.443 | 1.506 | 2.333 |
| CE s44 | 82.77 | 91.10 | 4.249 | 1.446 | 2.378 |
| **CE mean** | **82.66** | **91.09** | **4.386** | **1.522** | **2.395** |
| DFD s42 | 82.89 | 91.27 | 4.387 | 1.249 | 2.307 |
| DFD s43 | 82.68 | 91.08 | 4.372 | 1.428 | 2.240 |
| DFD s44 | 82.67 | 91.10 | 4.417 | 1.491 | 2.221 |
| **DFD mean** | **82.75** | **91.15** | **4.392** | **1.389** | **2.256** |

DFD cao hơn CE khoảng 0,09 điểm phần trăm Word Accuracy; Base ER gần như tương đương (DFD hơi cao hơn). So với CE, Modifier ER trung bình của DFD thấp hơn 8,73% và Tone ER thấp hơn 5,81%. Đây là lợi ích mô tả về bảo toàn dấu, không phải bằng chứng trực tiếp về ưu thế có ý nghĩa thống kê giữa hai Student.

### 3. Paired bootstrap Teacher–Student

Mức thay đổi tương đối (%) so với Teacher, với CI 95% trong ngoặc vuông. Dương nghĩa là ER tăng (xấu hơn); âm nghĩa là ER giảm. Khác với bảng trên, các số dưới đây là **phần trăm thay đổi tương đối**, không phải điểm phần trăm.

| Student | Base ER: Δ [CI] | Modifier ER: Δ [CI] | Tone ER: Δ [CI] |
|---|---:|---:|---:|
| CE s42 | +11.44 [5.82, 18.14] | +21.63 [11.52, 33.24] | +12.54 [5.36, 19.57] |
| CE s43 | +10.88 [5.33, 17.17] | +13.48 [2.99, 24.85] | +6.10 [-1.09, 13.32] |
| CE s44 | +6.05 [0.34, 11.96] | +8.99 [-0.56, 19.44] | +8.14 [1.12, 14.91] |
| DFD s42 | +9.49 [4.04, 15.70] | -5.90 [-15.80, 4.04] | +4.92 [-2.14, 12.29] |
| DFD s43 | +9.12 [3.56, 15.16] | +7.58 [-3.06, 19.08] | +1.86 [-4.81, 8.49] |
| DFD s44 | +10.23 [4.98, 16.95] | +12.36 [1.33, 25.30] | +1.02 [-5.61, 7.87] |

| Trung bình điểm ước lượng (3 seed) | Base ER | Modifier ER | Tone ER |
|---|---:|---:|---:|
| CE | +9.46% | +14.70% | +8.93% |
| DFD | +9.61% | +4.68% | +2.60% |

- Base ER tăng với CI hoàn toàn trên 0 ở cả 6 cặp.
- Tone ER của CE tăng với CI trên 0 ở seed 42 và 44; seed 43 có CI chứa 0.
- Tone ER của DFD có CI chứa 0 ở cả ba seed. Chưa đủ bằng chứng khẳng định Tone ER tăng so với Teacher ở từng seed; không được suy ra tương đương với Teacher.
- DFD có mức tăng Tone ER trung bình thấp hơn CE khoảng 70,9% **tính trên mức gia tăng so với Teacher** (8,93% → 2,60%). Đây không phải mức giảm Tone ER tuyệt đối hay CI của hiệu ứng CE–DFD.
- Không suy ra DFD tốt hơn CE có ý nghĩa thống kê chỉ vì CI của DFD chứa 0 còn CI của CE không chứa 0. Cần kiểm định trực tiếp CE–DFD.

Nguồn: [e4_bootstrap_teacher_student.csv](https://drive.google.com/file/d/1kDBSZLzUxTXM0-IY__eJc6VVSqtgLcQU/view). Biểu đồ: [e4_bootstrap_downsizing.png](https://drive.google.com/file/d/1N7qgm7BR0huxyIEcbaczt8drWDfzleAo/view).

### 4. Word Accuracy delta

Chênh lệch Student − Teacher tính theo **điểm phần trăm**.

| Student | Δ Word Acc (pp) | CI 95% (pp) |
|---|---:|---:|
| CE s42 | -2.47 | [-3.10, -1.87] |
| CE s43 | -1.53 | [-2.15, -1.00] |
| CE s44 | -1.83 | [-2.43, -1.24] |
| DFD s42 | -1.71 | [-2.33, -1.11] |
| DFD s43 | -1.92 | [-2.53, -1.33] |
| DFD s44 | -1.93 | [-2.53, -1.36] |

Cả 6 CI nằm dưới 0, cho thấy Word Accuracy của các Student thấp hơn Teacher theo bootstrap trên các checkpoint cố định. DFD không loại bỏ toàn bộ suy giảm chất lượng nhận dạng từ downsizing.

Nguồn: [e4_word_accuracy_delta.csv](https://drive.google.com/file/d/1Nmm1LzjOUDzO2GlkPo60rNIv2s2kddGg/view).

### 5. Tone confusion matrix

Ma trận 6×6: hàng là thanh GT, cột là thanh prediction. Số ghi trong ô là count; màu heatmap là `row_rate` (0–1). Chỉ đếm cặp ký tự align có cùng base/modifier; vì vậy mẫu số theo hàng có thể khác giữa các mô hình. Các tỷ lệ dưới đây là **tỷ lệ có điều kiện**, không phải accuracy trên toàn bộ GT. Trung bình Student được tính từ tỷ lệ của từng seed, không cộng dồn count của ba seed.

#### 5.1. Tỷ lệ đúng từng thanh (đường chéo)

| Thanh | Teacher | CE mean | DFD mean |
|---|---:|---:|---:|
| Ngang (level) | 99.50% | 99.53% | 99.41% |
| Sắc (acute) | 91.36% | 90.95% | 90.99% |
| Huyền (grave) | 93.13% | 91.16% | 91.71% |
| Hỏi (hook) | 88.35% | 83.96% | 84.52% |
| Ngã (tilde) | 86.74% | 79.52% | 85.69% |
| Nặng (dot) | 97.50% | 97.02% | 96.94% |

Thanh ngã là cải thiện mô tả nổi bật nhất: DFD cao hơn CE khoảng 6,18 pp và chỉ thấp hơn Teacher khoảng 1,05 pp. Hỏi và huyền cũng có cải thiện nhỏ; không phải mọi thanh đều tốt hơn CE.

#### 5.2. Bốn hướng nhầm được quan tâm

| Ground truth → Prediction | Teacher | CE mean | DFD mean | DFD so với CE |
|---|---:|---:|---:|---|
| Hỏi → Ngã | 0.51% | 0.76% | 1.08% | Tăng |
| Ngã → Hỏi | 2.76% | 7.47% | 4.59% | Giảm |
| Sắc → Huyền | 1.31% | 1.62% | 1.43% | Giảm |
| Huyền → Sắc | 1.08% | 1.50% | 1.05% | Giảm |

DFD giảm tỷ lệ Ngã → Hỏi khoảng 38,6% tương đối so với CE. Hướng Hỏi → Ngã lại tăng, do đó không kết luận DFD khắc phục toàn bộ nhầm lẫn hỏi/ngã. DFD cải thiện 3/4 hướng về mặt mô tả. Lượng mẫu thanh ngã đủ điều kiện chỉ khoảng 171–183 ký tự/run; chưa có CI riêng cho các tỷ lệ này. Không dùng cụm “có ý nghĩa thống kê” đối với các so sánh trên.

Nguồn: [e4_tone_confusion.csv](https://drive.google.com/file/d/1L3vJmy_T0TYplXwXqCCPbUU5j-Gh3Sc-/view), [e4_tone_pair_comparison.csv](https://drive.google.com/file/d/1PmFImw7WLHhn0m5x0We5scddR4oXxpyB/view). Ví dụ heatmap: [Teacher s42](https://drive.google.com/file/d/1m4LN7BwDDYoZhcAqGfrthoxYnI2lMIZ5/view), [CE s42](https://drive.google.com/file/d/14bD3WxgBpmOunaw4HRvP-V1bdOVLt2uC/view), [DFD s42](https://drive.google.com/file/d/10pt74D0yGR91MfBod1U5024C5v8PBXEF/view).

### 6. Decision rule RQ1 — Downsizing

#### 6.1. Câu hỏi nghiên cứu và giả thuyết ban đầu

RQ1 được định nghĩa trong các tài liệu:

- `docs/proposal/01 - Bài toán và đóng góp.md`: Câu hỏi nghiên cứu RQ1.
- `docs/proposal/10 - Kế hoạch thí nghiệm E1-E7.md`: Decision rule tại mục E4.

**Giả thuyết ban đầu:** Khi thu nhỏ mô hình từ PARSeq-S (Teacher)
xuống PARSeq-Ti (Student), lỗi thanh điệu (Tone ER) được kỳ vọng
tăng bất cân xứng so với lỗi ký tự gốc (Base ER).

**Decision rule:**

`relative_ci_low(Tone) > relative_ci_high(Base)`

Nghĩa là cận dưới CI 95% của mức tăng tương đối Tone ER phải
lớn hơn cận trên CI 95% của mức tăng tương đối Base ER.

#### 6.2. Đối chiếu với kết quả thực nghiệm

Thực hiện kiểm chứng trên 6 cặp Teacher–Student FP32,
bao gồm CE và DFD với 3 seed cho mỗi phương pháp.

| Student | Tone ER tăng (%) | Base ER tăng (%) | Tone CI lower | Base CI upper | Rule |
|---|---:|---:|---:|---:|---|
| CE s42 | 12.54 | 11.44 | 5.36 | 18.14 | False |
| CE s43 | 6.10 | 10.88 | -1.09 | 17.17 | False |
| CE s44 | 8.14 | 6.05 | 1.12 | 11.96 | False |
| DFD s42 | 4.92 | 9.49 | -2.14 | 15.70 | False |
| DFD s43 | 1.86 | 9.12 | -4.81 | 15.16 | False |
| DFD s44 | 1.02 | 10.23 | -5.61 | 16.95 | False |

**Nhận xét:**

- CE s42 và s44: Tone ER tăng nhiều hơn Base ER, phù hợp
  với kỳ vọng ban đầu về mặt điểm ước lượng. Tuy nhiên,
  hai khoảng tin cậy vẫn chồng lấn.
- CE s43: Tone ER tăng ít hơn Base ER, không phù hợp
  với kỳ vọng ban đầu.
- DFD s42, s43 và s44: Tone ER đều tăng ít hơn Base ER,
  cho thấy xu hướng bảo toàn thông tin thanh điệu
  sau khi thu nhỏ mô hình.

#### 6.3. Kết luận

Có 0/6 cặp Teacher–Student thỏa mãn decision rule đã đặt trước.
Do đó, kết quả thực nghiệm chưa đủ bằng chứng để ủng hộ giả
thuyết Tone ER nhạy cảm hơn Base ER đối với downsizing.

Tuy nhiên, DFD cho thấy xu hướng bảo toàn thông tin thanh điệu
tốt hơn CE, với mức tăng Tone ER trung bình là 2.60%,
so với 8.93% của CE.

Kết quả này không chứng minh giả thuyết ngược lại và chưa
khẳng định ưu thế của DFD so với CE có ý nghĩa thống kê.

Cần kết hợp kết quả downsizing với kết quả quantization
để đưa ra kết luận tổng thể cho RQ1.

**Nguồn kết quả thực nghiệm:**

- [e4_bootstrap_teacher_student.csv](https://drive.google.com/file/d/1kDBSZLzUxTXM0-IY__eJc6VVSqtgLcQU/view):
  Mức tăng tương đối của Component ER và CI 95%.
- [e4_rq1_decision.csv](https://drive.google.com/file/d/1rsnBy9XAqYHwyJinZxVJgEn_qvrglKPT/view):
  Kết quả kiểm chứng decision rule trên 6 cặp Teacher–Student.

### 7. Kết luận và công việc còn lại

Khi thu nhỏ từ Teacher FP32 xuống Student FP32, Word Accuracy giảm khoảng 1,53–2,47 pp và Base ER tăng ở cả sáu cặp. Giả thuyết lỗi thanh điệu nhạy cảm hơn lỗi ký tự gốc chưa được dữ liệu ủng hộ theo tiêu chí RQ1 cho downsizing. So với CE, DFD có Tone ER và Modifier ER trung bình thấp hơn, trong khi Base ER và Word Accuracy tương đối gần nhau. Mức tăng Tone ER của DFD so với Teacher chỉ 2,60% (CE: 8,93%). Đặc biệt, thanh ngã có tỷ lệ nhận dạng đúng có điều kiện gần Teacher hơn và ít bị nhầm thành thanh hỏi hơn ở DFD. Các lợi ích CE–DFD hiện là kết quả mô tả, chưa có kiểm định trực tiếp.

| Công việc | Trạng thái |
|---|---|
| Bootstrap Teacher–Student và Component ER | Hoàn thành thực nghiệm |
| Tone confusion và bốn hướng nhầm | Hoàn thành tổng hợp |
| Decision rule RQ1 — downsizing | Đã đánh giá (0/6) |
| Đối chiếu LMDB tham chiếu và Teacher distillation checkpoint | Cần xác minh |
| Tổng hợp cùng kết quả FP32–INT8 của Tuấn | Cần thực hiện ở báo cáo E4 chung; không chạy lại trong script này |


Giới hạn: CI phản ánh biến động lấy mẫu word crop của tập test trên checkpoint cố định; không bao gồm biến động do train lại, tương quan giữa các crop cùng ảnh gốc hoặc bất định giữa dataset. Downsizing ở đây là so sánh các cấu hình Teacher/Student thực tế, không cô lập tác động nhân quả của kích thước mạng khỏi các khác biệt huấn luyện. Không cần train lại, export ONNX hay chờ VietOCR để báo cáo kết quả PyTorch này.
