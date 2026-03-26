# LUỒNG ĐI HỆ THỐNG (Workflow)

Tài liệu này mô tả “luồng đi” (flow) của ứng dụng theo từng vai trò.

## 1) Luồng tổng quan

1. Người dùng truy cập trang đăng nhập theo vai trò.
2. Backend xác thực `users` (MySQL) → trả JWT + set session.
3. Người dùng thao tác dự đoán (nhập tay / theo MSSV / batch).
4. Backend chuẩn hoá input → gọi predictor (`XGBoostGraduationFramework`) → trả kết quả.
5. Lưu lịch sử vào `prediction_history`.
6. UI hiển thị kết quả và cho xem lại lịch sử.

## 2) Luồng đăng nhập

### 2.1 Sinh viên

- `GET /login` → form login
- `POST /login`:
  - Check user tồn tại và role phải là `student`
  - Nếu OK → set session (`session['role']`, `session['mssv']`...) + trả JWT
  - Điều hướng về `/`

### 2.2 Giáo viên/Admin

- `GET /login_teacher` → form login
- `POST /login_teacher`:
  - Check user tồn tại và role phải là `teacher` hoặc `admin`
  - Nếu OK → set session + trả JWT
  - Điều hướng:
    - admin → `/admin/scores`
    - teacher → `/`

## 3) Luồng dự đoán (sinh viên nhập tay)

- `GET /` → form nhập điểm
- Người dùng nhập điểm → submit
- Backend (thường qua `/predict` hoặc API tương ứng):
  1. Validate điểm theo rule (đặc biệt TOEIC=0/1, KLTN theo set hợp lệ)
  2. Tạo `input_scores` dict
  3. `framework.predict(input_scores)` → (label, probabilities)
  4. Lưu `prediction_history`:
     - `input_data`: JSON string input
     - `prediction_result`: JSON string probabilities
     - `prediction_with_toeic`: (nếu có logic so sánh)

## 4) Luồng dự đoán theo MSSV (lấy điểm từ DB)

- User/teacher gọi `/api/predict_student`:
  1. Nhận MSSV
  2. Query `sinhvien_scores` để lấy điểm hiện có
  3. Merge các điểm override từ request (nếu có)
  4. Predict bằng XGBoost
  5. Save history (mssv + input + kết quả)

## 5) Luồng batch predict

### 5.1 Batch bằng file upload

- `POST /batch_predict`
  - Nhận file
  - Parse dữ liệu mỗi dòng → map thành `input_scores`
  - Predict hàng loạt
  - Trả bảng kết quả (và/hoặc file output)

### 5.2 Batch theo lớp/danh sách MSSV từ DB

- `POST /batch_predict_students`
  - Input: class_name hoặc danh sách MSSV
  - Nếu role=teacher:
    1. Lấy `teacher_profiles.homeroom_classes` theo username
    2. Parse thành list lớp
    3. Nếu lớp yêu cầu không thuộc list → chặn
  - Query `sinhvien_scores` để lấy danh sách sinh viên
  - Predict từng sinh viên
  - Lưu lịch sử (có thể thêm `_student_id` trong input_data để truy vết)

## 6) Luồng quản trị (admin)

### 6.1 Quản lý user

- `GET /admin/users` → list
- `GET/POST /admin/users/<id>/edit` → update

Khi update role:

- Nếu chuyển sang teacher/admin: đảm bảo có dữ liệu `teacher_profiles`
- Nếu chuyển sang student: có thể xoá `teacher_profiles` để tránh rác

### 6.2 Gán lớp chủ nhiệm

- `GET /admin/homeroom`:
  - Load danh sách teacher/admin
  - Load danh sách lớp (từ `classes` table nếu có)
- `POST /admin/homeroom`:
  - Admin chọn teacher → chọn list lớp
  - Backend lưu `homeroom_classes` (JSON string) vào `teacher_profiles`

### 6.3 Quản lý điểm

- `GET /admin/scores`:
  - Query `sinhvien_scores`
  - Có thể đảm bảo cột `Lop`, `Nganh` tồn tại (ALTER TABLE best-effort)

## 7) Sequence diagram (dạng chữ)

### Predict (student)

1. Browser → `GET /`
2. Browser → `POST /predict` (input scores)
3. Server → Predictor `predict()`
4. Server → MySQL `INSERT prediction_history`
5. Server → Browser (render kết quả)

### Batch predict (teacher, theo lớp)

1. Teacher → `POST /batch_predict_students` (class_name)
2. Server → MySQL `SELECT teacher_profiles.homeroom_classes`
3. Server → check quyền lớp
4. Server → MySQL `SELECT sinhvien_scores WHERE Lop=...`
5. Server → Predictor `predict()` loop
6. Server → MySQL `INSERT prediction_history` loop
7. Server → Teacher (render kết quả)
