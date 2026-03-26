# HƯỚNG DẪN SỬ DỤNG FRAMEWORK XGBoost (Train/Load/Predict)

Tài liệu này tập trung vào phần **mô hình XGBoost** và cách dùng đúng với dự án.

## 1) File liên quan

- `predictor.py`: class `XGBoostGraduationFramework` + hàm `train_and_save_xgboost_splits()`
- `splits/`: dữ liệu train (nhiều file CSV)
- `models/xgb_splits/`: thư mục chứa các model `.pkl` đã train (joblib)
- `app.py`: nơi gọi load/train và dùng model để predict

## 2) Dữ liệu train (`splits/`)

### 2.1 Cột mục tiêu (label)

- `Loai_tot_nghiep`: nhãn cần dự đoán (ví dụ: “Đã tốt nghiệp - Khá”, “Vượt quá thời hạn tốt nghiệp”, ...)

### 2.2 Cột feature (điểm môn)

Trong `predictor.py`, khi load data:

- Các cột bị loại trừ (không dùng làm feature):
  - `Xếp loại`, `Trạng thái`, `Loai_tot_nghiep`, `nhan`
- Tất cả cột còn lại được xem là **feature** và lưu vào `subject_columns`.

Điều quan trọng:

- Khi train xong, `subject_columns` được lưu trong từng file model ở `models/xgb_splits/<ten_file>.pkl`.
- Khi predict, input phải map đúng các key trong `subject_columns`.

## 3) Train model

### 3.1 Train bằng lệnh chạy `predictor.py`

Chạy ở thư mục project:

```bash
python predictor.py
```

Kết quả:

- In ra accuracy
- Tạo thư mục `models/` (nếu chưa có)
- Lưu các file model vào `models/xgb_splits/`

### 3.2 Train tự động khi chạy web

Trong `app.py`:

- Nếu `models/xgb_splits/` chưa có model hoặc load thất bại → app sẽ gọi `train_and_save_xgboost_splits()`.

Lưu ý:

- Lần chạy đầu tiên có thể lâu do train.

## 4) Load model

Framework dùng joblib lưu 3 thành phần:

- `xgb_model` (XGBClassifier)
- `label_encoder` (LabelEncoder)
- `subject_columns` (list tên feature)

Load bằng:

```python
from predictor import train_and_save_xgboost_splits
bundle = train_and_save_xgboost_splits()
```

`ok=True` nếu load thành công.

## 5) Predict

### 5.1 Input format

`predict(input_scores)` nhận vào dict:

```python
input_scores = {
  'NMTH': 3.0,
  'HCSDL': 2.5,
  'TOEIC': 1,
  'KLTN': 3.5,
  # ...
}
```

Framework sẽ:

- tạo vector theo đúng thứ tự `subject_columns`
- môn nào không có trong dict → điền 0

### 5.2 Output

`predict()` trả về tuple:

- `prediction`: nhãn dự đoán (string)
- `probabilities`: dict `{label: probability}`

Ví dụ:

```python
prediction, probs = framework.predict(input_scores)
print(prediction)
print(sorted(probs.items(), key=lambda x: x[1], reverse=True)[:3])
```

## 6) Validate điểm đầu vào

Framework có các rule validate:

- `TOEIC` chỉ nhận **0 hoặc 1**

  - 0: không đạt
  - 1: đạt

- `KLTN` chỉ nhận các mức:

  - `[1.5, 2.0, 2.5, 3.0, 3.5, 3.8, 4.0]`

- Các môn khác nhận theo `score_ranges`:
  - `[0, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 3.8, 4.0]`

Dùng:

```python
if not framework.validate_score('NMTH', 3.0):
    ...

msg = framework.get_score_validation_message('TOEIC', 2)
```

## 7) Những lỗi hay gặp khi dùng model

- **Sai tên cột**: key trong `input_scores` không khớp với `subject_columns` → bị coi là thiếu và bị set 0.
- **Thiếu cột TOEIC/KLTN**: nếu model đã train có các cột này, nhưng input không có → giá trị 0.
- **Không cùng format dữ liệu** giữa train và predict: nếu bạn thay đổi file CSV train (thêm/bớt cột) thì phải train lại và cập nhật file `.pkl`.
- **Chạy trực tiếp `predictor.py`**: có một số code debug dưới `__main__` tham chiếu tới phần RandomForest (không dùng trong webapp), không nên dựa vào phần đó để đánh giá.

## 8) Gợi ý thay đổi/huấn luyện lại

Nếu bạn muốn cải thiện model:

- Chuẩn hoá lại dữ liệu train trong `splits/` để không có giá trị thiếu (NaN) hoặc định nghĩa rõ cách điền.
- Điều chỉnh hyperparameters của `XGBClassifier` (depth, learning_rate, subsample...).
- Lưu thêm metrics/confusion matrix (ngoài scope hiện tại).
