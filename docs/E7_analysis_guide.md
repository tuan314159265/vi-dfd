# Vi-DFD — E7 Analysis Guide

> **LƯU Ý (28/11/2026): Kết quả E7 đã có trên Google Drive tại `MyDrive/BTL DL/results/e7/`. KHÔNG CẦN CHẠY LẠI `analyze_e7.py`.** Hiện tại chỉ cần mở `e7_manual_review.xlsx` để xem ảnh và điền nguyên nhân lỗi. Chạy lại các cell phần 5 chỉ khi cần tái lập dữ liệu đầu ra; trước đó phải sao lưu workbook đã được chỉnh sửa. [Thư mục kết quả E7](https://drive.google.com/drive/folders/1h-9tz8z71akpyYUcrRBHEeAr6LSB2G1a).

## 1. Mục tiêu và trạng thái

Theo yêu cầu E7 trong `docs/EXPERIMENTS.md`: phân tích **20 lỗi trên `predictions/validation.csv` của mỗi student seed 42**, gồm `ti_ce`, `ti_factorized`, `ti_kd`, `ti_dfd`. Không dùng test/unseen_test để chọn lỗi và không train mô hình mới.

- Đã chọn **80 lượt lỗi** (20 × 4 mô hình), nhưng chỉ có **31 `source_id` phân biệt** vì một ảnh có thể sai ở nhiều mô hình.
- Đã có bảng so sánh dự đoán, bảng phân loại lỗi tự động và workbook chứa ảnh crop cho review thủ công.
- **Chưa hoàn tất phần E7 định tính**: cần xem 31 ảnh, ghi nguyên nhân, tổng hợp các nhận xét và tạo hình/bảng báo cáo.

| Model | Run ID seed 42 |
|---|---|
| `ti_ce` | `20261119T040944Z_ti_ce_s42_09b547de` |
| `ti_factorized` | `20261119T063924Z_ti_factorized_s42_51534591` |
| `ti_kd` | `20261117T194943Z_ti_kd_s42_84e95e78` |
| `ti_dfd` | `20261119T135316Z_ti_dfd_s42_e9f45665` |

## 2. Các file có sẵn và công dụng

| File | Nội dung | Sử dụng |
|---|---|---|
| **`e7_manual_review.xlsx`** | **Workbook chính** gồm `Selected Errors` (80 lượt) và `Unique Crops` (31 ảnh, GT, dự đoán 4 model). | **Chỉ file này cần nhập nguyên nhân thủ công.** |
| `e7_selected_errors.csv` | 80 lượt lỗi đã chọn, kèm các cột ghi chú ban đầu. **Trùng nội dung danh sách lỗi với tab `Selected Errors`**. | Dữ liệu trung gian để tái lập, không cần nhập lại. |
| `e7_model_comparison.csv` | Dự đoán/correct của 4 model trên từng `source_id`, gồm cờ CE sai–DFD đúng và ngược lại. | Đối chiếu cùng một crop. |
| `e7_summary.csv` | Số mẫu validation, tổng số lỗi và số mẫu được chọn của từng model. | Thống kê tổng quan. |
| `e7_classified_errors.csv` | Phân loại tự động sai khác giữa prediction và GT (Base/Modifier/Tone, Insert/Delete...). | **Gợi ý loại sai khác**, không phải kết luận nguyên nhân ảnh. |
| `e7_error_summary.csv` | Tổng hợp từ phân loại tự động. | Thống kê sơ bộ, chưa bao gồm nhãn thủ công mới. |
| `e7_audit.json` | Run IDs, quy tắc chọn mẫu, phạm vi validation và số mẫu phân biệt. | Kiểm chứng tái lập. |
| `E7_REVIEW_GUIDE.md` | Hướng dẫn ngắn do script sinh. | Tham khảo; không dùng để nhập kết quả. |



## 3. Nhận xét sơ bộ các kết quả

| Model | Tổng lỗi validation / 2.507 mẫu | Lỗi chọn review |
|---|---:|---:|
| `ti_ce` | 316 | 20 |
| `ti_factorized` | 328 | 20 |
| `ti_kd` | 305 | 20 |
| `ti_dfd` | 307 | 20 |

Trong các run seed 42 này, KD và DFD có ít lỗi validation hơn CE; Factorized có nhiều lỗi hơn CE. Đây là **quan sát mô tả**, không phải kiểm định thống kê giữa mô hình. Do 80 dòng được **chọn từ những dự đoán sai**, tuyệt đối không tính Word Accuracy hay tỉ lệ lỗi toàn tập từ 80 dòng đó. Số 31 crop duy nhất giúp tiết kiệm thời gian xem ảnh và đối chiếu bốn mô hình, **không có nghĩa chỉ có 31 lỗi**.

## 4. Quy trình thủ công hiện tại (không cần chạy Colab)

1. Mở **`e7_manual_review.xlsx` → `Unique Crops`**; mỗi dòng là một `source_id`, ảnh crop, GT và dự đoán của bốn mô hình.
2. Quan sát crop rồi chọn `visual_cause`: có thể **chọn nhiều lý do** (Ảnh mờ, Chữ nhỏ, Nền phức tạp, Chữ bị cắt, Dấu bị cắt, Ký tự khó phân biệt...). Không ghép `Ảnh rõ` với `Ảnh mờ`.
3. Ghi `notes` cho trường hợp đặc biệt: dấu câu GT không thấy trong crop (ví dụ `quần,` vs `quần`), khác quy ước đặt dấu (`thuỷ` vs `thủy`), crop mờ, annotation có thể sai, v.v. Nếu không chắc, ghi `Cần kiểm tra ảnh scene gốc`, không khẳng định lỗi dataset khi chưa xác minh.
4. Phân biệt **loại lỗi** (Tone/Base/Modifier/Insertion/Deletion/Punctuation) với **nguyên nhân hình ảnh** (blur, small text, occlusion, annotation mismatch). Một crop có thể có nhiều nguyên nhân.
5. Sau khi review **31 crop**, lưu/sao lưu workbook; kết quả phải được **join theo `source_id` vào 80 lượt lỗi** để tổng hợp theo từng model. Vì một crop có thể xuất hiện ở nhiều model, không lấy tổng 80 dòng làm số ảnh phân biệt.
6. Chọn vài hình minh họa: cả bốn cùng sai, CE sai–DFD đúng, CE đúng–DFD sai; dùng GT/prediction/crop để phân tích. Ghi rõ các nhận xét E7 là **định tính**.

> **Đặc biệt:** Việc sửa `e7_manual_review.xlsx` **không tự cập nhật** các CSV. Script tổng hợp hậu kiểm phải đọc **workbook đã nhập**, không phải `e7_selected_errors.csv` gốc. Nếu nhập trong giao diện Google Sheets, cần đảm bảo bản `.xlsx` tải xuống đã chứa mọi chỉnh sửa trước khi đọc bằng Python.

## 5. Hướng dẫn chạy lại `analyze_e7.py` trên Colab (chỉ khi cần tái lập)

Script chỉ **đọc** `runs/<run_id>/predictions/validation.csv`, lấy 20 dự đoán sai mỗi model, sắp theo `SHA256('42:'+source_id)` tăng dần; không train, không eval, **không cần GPU**. Script **ghi đè** `e7_selected_errors.csv`, `e7_model_comparison.csv`, `e7_summary.csv`, `e7_audit.json`, `E7_REVIEW_GUIDE.md` nếu chạy cùng `--output`. Nó **không tạo** `e7_manual_review.xlsx`, `e7_classified_errors.csv`, `e7_error_summary.csv`: ba file đó được sinh bởi các bước bổ sung khác.

### Cell 1 — Mount Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

### Cell 2 — Clone repo và xác nhận script

```python
from pathlib import Path
import subprocess

REPO = Path('/content/vi-dfd')
if not REPO.exists():
    subprocess.run(['git', 'clone', 'https://github.com/tuan314159265/vi-dfd.git', str(REPO)], check=True)

RUNS = Path('/content/drive/MyDrive/BTL DL/runs')
OUTPUT = Path('/content/drive/MyDrive/BTL DL/results/e7')
SCRIPT = REPO / 'scripts' / 'analyze_e7.py'
print('Script exists:', SCRIPT.is_file())
```

**Nếu `Script exists: False`:** script chưa có ở branch được clone, upload bản `analyze_e7.py` đã sử dụng trước đây bằng cell sau (không thay thuật toán giữa các lần review):

```python
from google.colab import files
import shutil

if not SCRIPT.is_file():
    uploaded = files.upload()
    matches = [name for name in uploaded if Path(name).name.startswith('analyze_e7') and name.endswith('.py')]
    assert len(matches) == 1, f'Cần đúng một file analyze_e7.py: {list(uploaded)}'
    shutil.copy2(matches[0], SCRIPT)
assert SCRIPT.is_file(), SCRIPT
```

### Cell 3 — Xác minh đủ 4 prediction CSV của validation

```python
RUN_IDS = {
    'ti_ce': '20261119T040944Z_ti_ce_s42_09b547de',
    'ti_factorized': '20261119T063924Z_ti_factorized_s42_51534591',
    'ti_kd': '20261117T194943Z_ti_kd_s42_84e95e78',
    'ti_dfd': '20261119T135316Z_ti_dfd_s42_e9f45665',
}
missing = []
for model, run_id in RUN_IDS.items():
    p = RUNS / run_id / 'predictions' / 'validation.csv'
    print('OK' if p.is_file() else 'MISSING', model, p)
    if not p.is_file():
        missing.append(model)
assert not missing, f'Thiếu validation.csv: {missing}'
```

Mỗi CSV phải có `source_id,label,prediction,raw_prediction,correct`. Script còn kiểm tra sự đồng nhất của tập `source_id` và GT giữa 4 model. **Không dùng test/unseen_test thay thế** nếu thiếu validation.

### Cell 4 — Sao lưu rồi chạy (chỉ khi thực sự cần)

```python
from datetime import datetime, timezone

if OUTPUT.exists() and any(OUTPUT.iterdir()):
    BACKUP = OUTPUT.parent / f'e7_backup_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}'
    shutil.copytree(OUTPUT, BACKUP)
    print('Backup:', BACKUP)

result = subprocess.run(
    ['python', str(SCRIPT), '--runs', str(RUNS), '--output', str(OUTPUT), '--count', '20'],
    cwd=REPO, capture_output=True, text=True,
)
print(result.stdout)
print(result.stderr)
assert result.returncode == 0, f'analyze_e7.py failed: {result.returncode}'
for p in sorted(OUTPUT.iterdir()):
    print(p.name)
```

**Không chạy lại các bước tạo Excel chứa ảnh hoặc phân loại tự động chỉ để bổ sung `visual_cause`.** Việc này dễ gây ra nhiều bản nhận xét không đồng bộ. Chỉ làm lại nếu có lỗi dữ liệu/thuật toán, kèm backup và đối chiếu kết quả trước–sau.
