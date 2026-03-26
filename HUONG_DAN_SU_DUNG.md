# HƯỚNG DẪN SỬ DỤNG ỨNG DỤNG (Student Score / XGBoost)

Tài liệu này hướng dẫn sử dụng **từng chức năng** theo đúng các màn hình/route hiện có trong dự án.

## 1) Vai trò & trang đăng nhập

Hệ thống có 3 vai trò:

- **student** (sinh viên)
- **teacher** (giáo viên)
- **admin** (quản trị)

### Đăng nhập

- Sinh viên: `GET /login` (trang) → đăng nhập qua form.
- Giáo viên/Admin: `GET /login_teacher` (trang) → đăng nhập qua form.

Ghi chú:

- Backend trả về **JWT** (dùng cho một số API như `/scores`) và đồng thời set **session** để phục vụ render trang/điều hướng.
- Trong dữ liệu mẫu SQL (`sinhvien.sql`), mật khẩu mặc định của nhiều tài khoản là `1`.

### Đăng xuất

- `GET /logout`

## 2) Chức năng dành cho Sinh viên (student)

### 2.1 Trang chủ & dự đoán kết quả

- Trang chủ: `GET /` (render `templates/index.html`)
- Sinh viên có thể nhập điểm các môn và bấm **Dự đoán**.

Kết quả dự đoán:

- Hệ thống trả về **nhãn dự đoán** và **xác suất theo từng lớp** (probabilities).
- Tuỳ logic trong UI/Backend, có thể hiển thị 2 tình huống có/không có TOEIC (TOEIC là biến nhị phân 0/1).

### 2.2 Xem điểm (read-only)

- Trang xem điểm: `GET /scores`
- API điểm (JWT required): `GET /scores` (cùng endpoint, backend phân biệt HTML/JSON)

Ghi chú:

- Sinh viên **không được cập nhật điểm** (POST bị chặn/403).

### 2.3 Lịch sử dự đoán

- `GET /history` (render `templates/history.html`)

Lịch sử lưu trong bảng `prediction_history` (xem thêm mục Database).

### 2.4 Thông tin cá nhân

- `GET /profile` (render `templates/profile.html`)
- Đổi mật khẩu: `GET/POST /change_password`
  - Quy tắc mật khẩu (backend kiểm tra): tối thiểu 8 ký tự, có chữ hoa, chữ thường, số và ký tự đặc biệt.

### 2.5 Ảnh đại diện (avatar)

- Upload avatar: `POST /api/avatar` (multipart form-data, field tên `avatar`)

  - Đuôi cho phép: `.png .jpg .jpeg .webp`
  - Ảnh được lưu vào thư mục: `uploads/avatars/`

- Xem avatar: `GET /avatar/<username>`
  - Nếu không có ảnh đã upload, hệ thống fallback sang `ui-avatars.com`.

## 3) Chức năng dành cho Giáo viên (teacher)

Giáo viên đăng nhập tại `GET /login_teacher`.

### 3.1 Dự đoán theo MSSV / theo lớp (quyền theo chủ nhiệm)

Các chức năng batch/teacher thường bị ràng buộc bởi **lớp chủ nhiệm** (homeroom classes) được admin gán.


- Batch predict upload file: `POST /batch_predict`

  - Dùng khi có file CSV/Excel (tuỳ UI backend hỗ trợ) để dự đoán hàng loạt.

- Batch predict theo danh sách MSSV hoặc theo lớp (từ DB): `POST /batch_predict_students`
  - Khi teacher gọi endpoint này, hệ thống sẽ kiểm tra lớp yêu cầu có nằm trong danh sách lớp chủ nhiệm được gán hay không.

### 3.2 Thông tin giáo viên

- `GET /profile` (render `templates/profile.html`)
- Đổi mật khẩu: `GET/POST /change_password`

## 4) Chức năng dành cho Admin (admin)

Admin đăng nhập tại `GET /login_teacher` (admin cũng dùng chung trang đăng nhập teacher).

### 4.1 Quản lý Users

- Danh sách user: `GET /admin/users` (render `templates/admin_users.html`)
- Sửa user: `GET/POST /admin/users/<id>/edit` (render `templates/admin_user_edit.html`)

Các thao tác thường có:

- Tạo/sửa user
- Đổi role (student/teacher/admin)
- Reset mật khẩu (tuỳ UI)

Lưu ý:

- Nếu đổi user từ teacher/admin → student, backend có thể xoá dòng ở `teacher_profiles` để tránh dữ liệu rác.

### 4.2 Gán lớp chủ nhiệm (Homeroom)

- `GET/POST /admin/homeroom` (render `templates/admin_homeroom.html`)

Mục tiêu:

- Chọn teacher/admin và gán danh sách lớp (lưu dạng JSON/text trong cột `homeroom_classes` của bảng `teacher_profiles`).

### 4.3 Quản lý điểm sinh viên

- `GET /admin/scores` (render `templates/admin_scores.html`)

Admin có thể:

- Xem danh sách điểm từ bảng `sinhvien_scores`
- Có thể lọc theo lớp/ngành (nếu UI có)
- Cập nhật/đồng bộ thông tin cá nhân (cột `Lop`, `Nganh` có thể được tự tạo bằng ALTER TABLE khi cần)

## 5) Các API tiện ích

- Thông tin user hiện tại: `GET /api/me`

  - Trả về `username`, `role`, `fullname`.
  - Hỗ trợ lấy từ JWT hoặc từ session (fallback).

- API lấy toàn bộ sinh viên: `GET /api/sinhvien_scores`

## 6) Database (MySQL/MariaDB)

Dự án dùng MySQL (thường chạy bằng XAMPP).

### Import dữ liệu mẫu

- File schema + data: `sinhvien.sql`
  - Có bảng `sinhvien_scores`, `users`, `prediction_history`.

### Bảng chính

- `users`: lưu tài khoản đăng nhập (username, password, role).
- `sinhvien_scores`: điểm các môn của sinh viên (kèm Ho_dem, Ten; có thể có thêm `Lop`, `Nganh`).
- `prediction_history`: lưu lịch sử dự đoán theo `mssv` (input_data, prediction_result, prediction_with_toeic, timestamp).

### Bảng bổ sung

- `classes`: danh mục lớp. Backend có đoạn `CREATE TABLE IF NOT EXISTS classes ...` và `INSERT IGNORE`.
- `teacher_profiles`: **cần tồn tại** để lưu hồ sơ teacher/admin và `homeroom_classes`.
  - Nếu DB bạn chưa có bảng này, hãy tạo theo gợi ý ở file `GIAI_THICH_CODE.md`.

## 7) Các lỗi thường gặp

- Không connect được DB: kiểm tra host/user/password/database trong `app.py`.
- Lỗi thiếu bảng `teacher_profiles`: tạo bảng theo hướng dẫn.
- Chạy lần đầu có thể train lâu: nếu chưa có các model trong `models/xgb_splits/` thì app sẽ tự train từ các file trong `splits/`.
