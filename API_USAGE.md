# Hướng dẫn sử dụng API web sinh viên

## 1. Đăng ký tài khoản (nếu chưa có)
- Endpoint: `POST /register`
- Body (JSON):
  ```json
  { "mssv": "MSSV", "password": "1" }
  ```
- Mặc định password là "1" nếu không nhập.

## 2. Đăng nhập
- Endpoint: `POST /login`
- Body (JSON):
  ```json
  { "mssv": "MSSV", "password": "1" }
  ```
- Trả về: `{ "access_token": "..." }`

## 3. Đổi mật khẩu
- Endpoint: `POST /change_password`
- Header: `Authorization: Bearer <access_token>`
- Body (JSON):
  ```json
  { "new_password": "mật khẩu mới" }
  ```

## 4. Xem điểm cá nhân
- Endpoint: `GET /scores`
- Header: `Authorization: Bearer <access_token>`
- Trả về: Thông tin điểm các môn, môn chưa học sẽ là 0.

## 5. Sửa điểm cá nhân
- Endpoint: `POST /scores`
- Header: `Authorization: Bearer <access_token>`
- Body (JSON):
  ```json
  { "updates": { "TênMôn": "Điểm mới" } }
  ```
- VD: `{ "updates": { "Toan": 8.5 } }`

## Lưu ý
- MSSV phải tồn tại trong file IS16_IS17_TEST_he4.csv.
- Để test API, có thể dùng Postman hoặc curl.
- Khi chạy lần đầu, hệ thống sẽ tự tạo tài khoản cho tất cả MSSV trong file điểm với mật khẩu mặc định là "1".

## Ví dụ curl
```bash
curl -X POST http://127.0.0.1:5000/login -H "Content-Type: application/json" -d "{\"mssv\":\"2012345\",\"password\":\"1\"}"
```

---
Nếu cần thêm chức năng admin hoặc hướng dẫn test tự động, hãy yêu cầu tiếp.
