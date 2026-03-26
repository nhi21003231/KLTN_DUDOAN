# GIẢI THÍCH CODE (Kiến trúc + Module)

Tài liệu này giải thích cách dự án được tổ chức và các phần code chính để bạn dễ bảo trì/mở rộng.

## 1) Cấu trúc thư mục

- `app.py`: Flask app chính (routes, auth, DB, render templates, admin/teacher/student logic)
- `predictor.py`: khung XGBoost (train/load/predict + validate input)
- `models/`: nơi lưu model đã train (mặc định `models/xgb_splits/`)
- `templates/`: giao diện Jinja2 (HTML)
- `static/`: CSS/JS/images tĩnh (dự án đã gom CSS theo từng trang)
- `uploads/avatars/`: lưu ảnh đại diện người dùng
- `sinhvien.sql`: schema + data mẫu cho MySQL
- `splits/`: dữ liệu train XGBoost đã tách thành nhiều file theo từng nhóm môn

## 2) Luồng chính trong `app.py`

### 2.1 Flask app + config

`app.py` khởi tạo Flask, cấu hình upload folder, JWT, và các helper.

Các nhóm helper đáng chú ý:

- **Avatar helpers**: `_avatar_dir()`, `_safe_avatar_basename()`, `_find_existing_avatar_path()`
- **MySQL helpers**: `_get_mysql_connection()` và nhiều hàm `_mysql_*` phục vụ truy vấn/đảm bảo schema.
- **Teacher profile helpers**:
  - `get_teacher_fullname_by_username()`
  - `get_teacher_profile_by_username()`
  - `upsert_teacher_profile()`
  - `_parse_homeroom_classes()`

### 2.2 Auth (JWT + Session)

Dự án đang dùng **kết hợp**:

- **JWT**: chủ yếu cho một số API dạng JSON (ví dụ `/scores` có `@jwt_required()`)
- **session**: dùng nhiều cho render trang, kiểm tra role khi vào `/admin/*`, `/history`...

Các route đăng nhập:

- `GET /login` (trang sinh viên)
- `POST /login` (xử lý đăng nhập, chỉ cho role=student)
- `GET /login_teacher` (trang giáo viên/admin)
- `POST /login_teacher` (xử lý đăng nhập, chặn student)

Mẫu response đăng nhập (tổng quan):

- `access_token` (JWT)
- `role`, `fullname`
- `redirect_url` (điều hướng theo role)

Đổi mật khẩu:

- `GET/POST /change_password`
  - Hỗ trợ request dạng form hoặc JSON.
  - Có kiểm tra policy mật khẩu.

### 2.3 Predictor lifecycle (mô hình)

Trong `app.py` có logic tạo predictor:

- Khởi tạo `XGBoostGraduationFramework()` từ `predictor.py`
- Thử load các model trong `models/xgb_splits/`
- Nếu chưa có thì gọi `train_and_save_xgboost_splits()` để train từ các file trong `splits/` và lưu lại.

Điều này giúp:

- Chạy lần đầu tự train
- Các lần sau chỉ load nhanh từ file `.pkl`

### 2.4 Các nhóm route chính

#### (A) Render trang

- `/` → `index.html`
- `/scores` → `scores.html`
- `/profile` → `profile.html`
- `/history` → `history.html` (student)
- `/admin/users`, `/admin/users/<id>/edit` → admin UI
- `/admin/homeroom` → admin gán lớp chủ nhiệm
- `/admin/scores` → admin xem/quản lý điểm

#### (B) API/Action routes

- `/predict` → dự đoán từ input (form)
- `/api/predict_student` → dự đoán theo MSSV dựa vào DB + optional override điểm
- `/batch_predict` → dự đoán hàng loạt từ file upload
- `/batch_predict_students` → dự đoán theo lớp/danh sách MSSV lấy từ DB
- `/api/me` → trả thông tin user hiện tại
- `/api/avatar` → upload avatar
- `/avatar/<username>` → serve avatar

### 2.5 Teacher homeroom (phân quyền theo lớp)

`teacher_profiles.homeroom_classes` lưu danh sách lớp (thường là JSON text). Backend parse bằng `_parse_homeroom_classes()`.

Các endpoint batch/list theo lớp sẽ:

- Lấy danh sách lớp được gán
- Nếu teacher yêu cầu lớp không thuộc danh sách đó → trả lỗi/không cho truy cập.

## 3) `predictor.py` (XGBoostGraduationFramework)

### 3.1 Load dữ liệu train

- `load_data(file_path)`:
  - đọc CSV bằng pandas
  - loại trừ các cột không dùng làm feature: `['Xếp loại', 'Trạng thái', 'Loai_tot_nghiep', 'nhan']`
  - phần còn lại là `subject_columns` (feature columns)

### 3.2 Train

- `train_xgboost(df)`:
  - `X = df[subject_columns]`
  - `y = df['Loai_tot_nghiep']`
  - LabelEncoder để mã hoá nhãn
  - Train/test split 80/20
  - Model: `XGBClassifier(n_estimators=100, random_state=42, eval_metric='mlogloss')`

### 3.3 Predict

- `predict(input_scores)`:
  - tạo vector feature theo đúng `subject_columns`
  - giá trị thiếu → 0
  - trả về:
    - `prediction`: nhãn dự đoán (string)
    - `probabilities`: dict `{label: prob}`

### 3.4 Validate input score

- `validate_score(subject, score)` / `get_valid_scores(subject)`:
  - TOEIC chỉ nhận 0 hoặc 1
  - KLTN chỉ nhận các mức điểm trong `subject_score_constraints`
  - các môn khác nhận theo `score_ranges`

Ghi chú: file `predictor.py` có một số đoạn code debug dưới `if __name__ == "__main__":` tham chiếu tới `rf_model`/`predict_with_rules_and_rf` (không dùng trong webapp). Nếu bạn chạy trực tiếp `predictor.py`, phần này có thể không chạy đúng vì không liên quan luồng hiện tại.

## 4) Database schema

Dữ liệu mẫu nằm trong `sinhvien.sql`:

- `users(id, username, password, role)`
- `sinhvien_scores(MSSV, Ho_dem, Ten, ... điểm môn ...)`
- `prediction_history(id, mssv, input_data, prediction_result, prediction_with_toeic, timestamp)`

### Bảng `teacher_profiles` (cần có)

Trong code có truy vấn tới bảng `teacher_profiles`. Nếu DB bạn chưa có, tạo gợi ý:

```sql
CREATE TABLE IF NOT EXISTS teacher_profiles (
  id INT NOT NULL AUTO_INCREMENT,
  username VARCHAR(100) NOT NULL,
  ho_dem VARCHAR(50) NULL,
  ten VARCHAR(50) NULL,
  email VARCHAR(100) NULL,
  phone VARCHAR(30) NULL,
  homeroom_classes TEXT NULL,
  PRIMARY KEY (id),
  UNIQUE KEY uq_teacher_profiles_username (username)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
```

## 5) UI (templates + static)

- Template nằm trong `templates/`.
- CSS đã được tách ra theo từng trang trong `static/css/` và được link bằng `url_for('static', filename='css/<page>.css')`.

Điểm mạnh của cách này:

- Template gọn hơn
- CSS theo page dễ debug
