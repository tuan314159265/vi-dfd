# Vi-DFD — Hướng dẫn chạy và báo cáo E5

## 1. Mục tiêu

E5 kiểm tra khả năng tổng quát hóa của mô hình nhận dạng văn bản tiếng Việt khi:

1. Chấm trên `test` và `unseen_test`.
2. Chấm trên các tập con `diacritic_heavy`, `small_crops`, `rare_combinations` đã đóng băng.
3. So sánh `ti_ce`, `ti_factorized`, `ti_kd`, `ti_dfd` theo 3 seed 42/43/44.
4. So sánh `ti_ce` và `ti_dfd` trên 25%/50%/100% dữ liệu (chỉ seed 42).

**Không train lại**: `scripts/analyze_e5.py` chỉ đọc kết quả của 16 run đã có và xuất bảng/hình/báo cáo. Phần VnSceneText độc lập chỉ thực hiện nếu được cấp dữ liệu hợp lệ.

## 2. Dữ liệu cần có

Trên Google Drive: `MyDrive/BTL DL/runs/<run_id>/`.

Mỗi run được chọn phải có:

- `resolved.yaml`: model/seed/stage/training fraction.
- `metadata.json`: trạng thái `completed`, không phải smoke test.
- `metrics.csv`: đủ `test`, `unseen_test` × 4 subset ở `fp32`.
- `eval_info.json`: có checksum LMDB của cả hai split.

Không cần tải LMDB, word crops, checkpoint hoặc `predictions/` để **tổng hợp** E5. Tuy nhiên vẫn cần giữ những file đó ở nơi lưu trữ gốc để truy vết và tái đánh giá khi cần.

Hai tuning run được sử dụng lại làm seed 42 được lấy từ `configs/locked_hyperparameters.json`:

- `kd.run_id` → `ti_kd` seed 42.
- `dfd.run_id` → `ti_dfd` seed 42.

Các trial tuning còn lại bị loại khỏi bảng.

## 3. Chạy trên Google Colab (CPU)

**Cell 1 — Mount Drive**

```python
from google.colab import drive
drive.mount('/content/drive')
```

**Cell 2 — Clone source có script phân tích**

```python
from pathlib import Path
import subprocess

REPO = Path('/content/vi-dfd')
if not REPO.exists():
    subprocess.run(['git', 'clone', 'https://github.com/tuan314159265/vi-dfd.git', str(REPO)], check=True)

print('Repo:', REPO)
print('Script exists:', (REPO / 'scripts/analyze_e5.py').exists())
```

Nếu `Script exists: False`, nghĩa là branch vừa clone chưa chứa PR phân tích E5. **Upload bản `analyze_e5.py` mới nhất** vào `REPO/scripts/` (hoặc checkout nhánh PR chứa file trước khi chạy). Đừng dùng lại file `e5_analyze.py` cũ vì bản cũ có thể chưa sửa lỗi key `kd`/`dfd`.

**Cell 3 — Cài thư viện**

```python
%pip install PyYAML==6.0.3 matplotlib pytest
```

**Cell 4 — Chạy kiểm thử tùy chọn**

```python
import subprocess
TEST = REPO / 'tests/test_analyze_e5.py'
if TEST.exists():
    subprocess.run(['python', '-m', 'pytest', str(TEST), '-q'], cwd=REPO, check=True)
```

**Cell 5 — Phân tích và lưu trực tiếp lên Drive**

```python
from pathlib import Path
import subprocess

RUNS = Path('/content/drive/MyDrive/BTL DL/runs')
OUTPUT = Path('/content/drive/MyDrive/BTL DL/results/e5')
SCRIPT = REPO / 'scripts/analyze_e5.py'

assert RUNS.is_dir(), f'Không thấy {RUNS}; kiểm tra tài khoản Drive hoặc shortcut'
assert SCRIPT.is_file(), f'Không thấy {SCRIPT}'

subprocess.run([
    'python', str(SCRIPT),
    '--runs', str(RUNS),
    '--output', str(OUTPUT),
], cwd=REPO, check=True)

print('Saved:', OUTPUT)
for file in sorted(OUTPUT.iterdir()):
    print(file.name)
```

Script không sửa thư mục `runs`. Nếu chạy lại, các file kết quả trong `OUTPUT` có cùng tên sẽ được cập nhật. Hãy đổi `OUTPUT` sang thư mục version riêng nếu muốn giữ báo cáo cũ.

## 4. Chạy trên Windows không cần Colab

Khi cài Google Drive for desktop ở chế độ **Stream files**, xác nhận đường dẫn thật trong File Explorer rồi chạy PowerShell:

```powershell
cd D:\BTL_DL\vi-dfd
python -m pytest tests/test_analyze_e5.py -q
python scripts/analyze_e5.py --runs "G:\My Drive\BTL DL\runs" --output results\e5
```

Thay `G:\My Drive` bằng đường dẫn Drive hiện trên máy. Có thể dùng bản sao chỉ chứa `resolved.yaml`, `metadata.json`, `metrics.csv`, `eval_info.json` của 16 run thay cho ổ Drive mount.

## 5. Các file đầu ra

| File | Nội dung |
|---|---|
| `e5_all_metrics.csv` | Toàn bộ run/seed/split/subset và năm metric |
| `e5_three_seed_summary.csv` | Mean ± SD mẫu cho bốn model ở 100% train |
| `e5_data_fraction_seed42.csv` | So sánh CE–DFD 25/50/100%, seed 42 |
| `e5_subset_comparison.csv` | Mean ± SD trên ba subset khó |
| `e5_component_errors.csv` | Base/Modifier/Tone ER trên test/unseen/subset |
| `e5_data_fraction.png` | Biểu đồ hiệu quả dữ liệu, test/unseen |
| `e5_subset_comparison.png` | Biểu đồ word accuracy theo subset |
| `e5_component_errors.png` | Biểu đồ Base/Modifier/Tone ER |
| `e5_audit.json` | Run ID đã chọn + checksum LMDB giữa các run |
| `E5_REPORT.md` | Báo cáo Markdown tổng hợp, bảng, nhận xét, giới hạn |

Nếu chưa cài `matplotlib`, ba ảnh PNG sẽ không được tạo; CSV, audit và Markdown vẫn xuất.

## 6. Cách đọc và phân tích kết quả

1. **Hiệu quả chung:** so Word Accuracy và 1-NED của bốn model trên `test/all` và `unseen_test/all`. Báo mean ± SD trên 3 seed; không gọi đây là khoảng tin cậy.
2. **Lỗi dấu:** so Base ER, Modifier ER, Tone ER. ER thấp hơn nghĩa là ít lỗi hơn; chú ý đây là tỷ lệ theo ký tự Ground Truth, không phải word accuracy.
3. **Subset khó:** xem `small_crops`, `diacritic_heavy`, `rare_combinations` riêng trên hai split. Giữ nguyên N và ghi rõ nhóm có thể chồng lấp.
4. **Data efficiency:** so CE và DFD tại 25/50/100% **chỉ seed 42**. Chênh lệch Word Accuracy báo bằng **điểm phần trăm** (DFD − CE).
5. **Diễn giải:** tách quan sát và kết luận. Không suy ra DFD chắc chắn hơn khi ít dữ liệu chỉ từ một seed; không chọn siêu tham số bằng test.
6. **Truy vết:** đối chiếu `e5_audit.json` với bảng run và hash/freeze đã khóa; script chỉ xác minh hash LMDB **giữa các run**, không chứng minh dữ liệu tuyệt đối đúng với bản tham chiếu nếu chưa đối chiếu `configs/data_reference.json`.

### Checklist trước khi ghi Task 18 Done

- [ ] Đủ 12 E2 + 4 E5 fraction run, không trùng slot.
- [ ] Đủ `test`, `unseen_test` và cả bốn subset ở FP32.
- [ ] Có bảng ba seed, bảng data-fraction và ba biểu đồ.
- [ ] Kiểm tra `E5_REPORT.md` và mọi con số dùng trong LNCS khớp CSV.
- [ ] Xác minh checkpoint/freeze/data identity với bản tham chiếu của nhóm.
- [ ] Nêu rõ VnSceneText độc lập có hay không và giới hạn thực nghiệm.

## 7. Khi gặp lỗi

- **`KeyError: 'ti_kd'`**: dùng bản `analyze_e5.py` mới nhất; file lock đặt key là `kd` và `dfd`.
- **Missing slots**: thiếu một trong 16 run hoặc run không ở trạng thái `completed`; kiểm tra `metadata.json`.
- **Missing/duplicated rows**: `metrics.csv` thiếu subset, cần khôi phục/chấm đúng run, không tự điền số giả.
- **Mismatch LMDB hashes**: dừng phân tích và kiểm tra dữ liệu; không bỏ qua guard.
- **Drive not found**: kiểm tra tài khoản mount và đường dẫn `MyDrive/BTL DL/runs`.

Không đưa VinText, LMDB, checkpoint hoặc prediction lên GitHub công khai. Chỉ commit script, test và tài liệu; artifact kết quả lưu trên Drive nhóm theo quyền truy cập đã thỏa thuận.

## 8. Kết quả E5 thực tế (28/11/2026)

Nguồn: [thư mục kết quả E5 trên Drive](https://drive.google.com/drive/folders/1RXbjWYn9AJQ-X1HQR9YJ-GVVwudo5xxD), đặc biệt `e5_three_seed_summary.csv`, `e5_data_fraction_seed42.csv`, `e5_subset_comparison.csv` và `e5_component_errors.csv`. Các số liệu dưới đây được làm tròn từ CSV, không phải kết quả huấn luyện mới.

### 8.1. Độ chính xác tổng thể (100% dữ liệu)

| Mô hình | Test Word Acc, mean ± SD (%) | Unseen Test Word Acc, mean ± SD (%) |
|---|---:|---:|
| CE | 82.66 ± 0.48 | 85.63 ± 0.26 |
| Factorized | 82.63 ± 0.10 | 85.72 ± 0.13 |
| KD | 82.74 ± 0.48 | 85.47 ± 0.34 |
| **DFD** | **82.75 ± 0.12** | **86.06 ± 0.14** |

Mỗi mô hình có ba seed 42, 43, 44; SD là độ lệch chuẩn mẫu *giữa seed*, không phải bootstrap CI. DFD có Word Accuracy trung bình cao nhất, nhưng chỉ hơn CE khoảng **0.09 điểm phần trăm trên test** và **0.43 điểm trên unseen_test**. Đây là lợi thế mô tả nhỏ; chưa thể khẳng định khác biệt có ý nghĩa thống kê.

### 8.2. Hiệu quả dữ liệu (seed 42)

| Dữ liệu train | CE Test (%) | DFD Test (%) | DFD − CE (điểm %) | CE Unseen (%) | DFD Unseen (%) | DFD − CE (điểm %) |
|---|---:|---:|---:|---:|---:|---:|
| 25% | 61.20 | 70.66 | **+9.46** | 63.01 | 74.20 | **+11.18** |
| 50% | 74.70 | 79.77 | **+5.07** | 77.30 | 83.06 | **+5.75** |
| 100% | 82.13 | 82.89 | +0.76 | 85.55 | 86.06 | +0.52 |

**Phát hiện nổi bật:** lợi thế của DFD so với CE tăng mạnh khi giảm dữ liệu huấn luyện. Tuy nhiên, thí nghiệm 25%/50% chỉ có **một seed**; chưa thể suy rộng về mức độ ổn định giữa các lần train. Các con số `DFD − CE` là **điểm phần trăm**, không phải phần trăm tăng tương đối.

### 8.3. Tập con khó (unseen_test, 3 seed)

| Mô hình | Nhiều dấu (N=776) | Crop nhỏ (N=1916) | Tổ hợp hiếm (N=33) |
|---|---:|---:|---:|
| CE | 85.09% | **71.10%** | 26.26% |
| Factorized | **86.08%** | 70.18% | **70.71%** |
| KD | 84.54% | 70.51% | 26.26% |
| DFD | 85.87% | 70.84% | 65.66% |

- **Nhiều dấu:** Factorized và DFD đạt độ chính xác cao hơn CE; KD thường không có cùng lợi thế.
- **Crop nhỏ:** CE dẫn đầu; cả bốn mô hình chỉ đạt khoảng 70–71%, thấp rõ rệt so với độ chính xác trên `unseen_test/all`. Cần phân tích ảnh mờ, dấu nhỏ, ảnh resize và chiều cao crop.
- **Tổ hợp hiếm:** Factorized và DFD vượt CE/KD rất xa, nhưng **Factorized tốt hơn DFD**. Điều này gợi ý lợi ích của *factorized representation*, chưa chứng minh riêng loss DFD tạo ra lợi ích trên subset này. Kích thước mẫu rất nhỏ: 24 mẫu trên test, 33 mẫu trên unseen_test; một dự đoán tương đương khoảng 3.03 điểm phần trăm trên unseen_test.

### 8.4. Lỗi thành phần (unseen_test/all, 3 seed)

| Mô hình | Base ER (%) ↓ | Modifier ER (%) ↓ | Tone ER (%) ↓ |
|---|---:|---:|---:|
| CE | 2.39 | 1.07 | 1.82 |
| Factorized | 2.35 | 0.97 | 1.74 |
| KD | 2.34 | 1.10 | 1.84 |
| **DFD** | **2.32** | **0.94** | **1.64** |

DFD có ER trung bình thấp nhất ở cả ba thành phần. Tone ER giảm từ khoảng **1.82% (CE)** xuống **1.64% (DFD)**, tức giảm tuyệt đối ~0.18 điểm phần trăm và tương đối khoảng 10%. Trên `unseen_test/rare_combinations`, Tone ER của CE là **18.42%**, KD **16.96%**, DFD **9.06%** và Factorized **8.48%**. Không đồng nhất các tỷ lệ thành phần này với tỷ lệ từ sai.

## 9. Kết luận và giới hạn

1. **DFD nổi bật nhất ở chế độ ít dữ liệu.** Tại 25% và 50%, chênh lệch so với CE lớn hơn nhiều so với khi sử dụng toàn bộ tập train. Đây là kết quả E5 đáng ưu tiên trình bày.
2. **Độ chính xác chung giữa bốn mô hình khá sát nhau.** DFD đứng đầu trên trung bình 3 seed, nhưng không đủ cơ sở để viết *significantly outperforms all baselines* khi chưa có kiểm định thống kê.
3. **Head phân rã có thể hữu ích cho tổ hợp dấu hiếm.** Factorized không dùng DFD vẫn tốt hơn DFD ở subset này: cần tách đóng góp của kiến trúc factorized khỏi đóng góp của marginal distillation bằng E2/E3.
4. **Small crops vẫn là hạn chế chung.** Không có mô hình factorized/KD/DFD vượt CE trên `unseen_test/small_crops` trong bảng hiện tại.
5. **Unseen_test không mặc định khó hơn test.** Cả bốn mô hình đều có Word Accuracy trên unseen_test/all cao hơn test/all; nên đối chiếu EDA về độ dài từ, kích thước crop, chất lượng ảnh và phân bố dấu trước khi giải thích nguyên nhân.

### Những giới hạn cần ghi rõ trong báo cáo LNCS

- Các thí nghiệm 25% và 50% chỉ sử dụng seed 42; không báo mean ± SD cho các mức này.
- Tập `rare_combinations` có N rất nhỏ; các subset có thể chồng lấp.
- Mean ± SD của ba seed không phải khoảng tin cậy bootstrap; chưa có kiểm định ý nghĩa thống kê cho E5.

