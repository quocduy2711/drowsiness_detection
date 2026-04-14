# Driver Drowsiness Detection

Hệ thống cảnh báo tài xế buồn ngủ / ngáp theo thời gian thực qua webcam, dùng Python, Dlib (68 landmark), OpenCV, EAR/MAR và pygame phát âm thanh.

## Cài đặt

1. Tạo môi trường Python 3.10+ và cài gói:

```bash
pip install -r requirements.txt
```

2. Tải file mô hình `shape_predictor_68_face_landmarks.dat` từ kho [dlib-models](https://github.com/davisking/dlib-models) (hoặc bản mirror `http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2` — giải nén nếu cần), đặt vào thư mục `models/shape_predictor_68_face_landmarks.dat`.

3. File âm thanh mặc định: `sounds/alarm1.mp3` (có thể thay bằng còi báo khác).

## Cài Dlib trên Windows

Nếu `pip install dlib==19.24.2` báo lỗi biên dịch, dùng bánh xe (wheel) đúng phiên bản Python, ví dụ Python 3.10 64-bit:

```bash
pip install dlib-19.24.2-cp310-cp310-win_amd64.whl
```

(Sửa `cp310` và `win_amd64` cho khớp phiên bản Python và kiến trúc máy.)

## Chạy chương trình

```bash
python main.py
```

Nhấn **Q** để thoát.

## Ghi chú

- Ngưỡng và số frame liên tiếp cấu hình trong `config.py`.
- Không dùng MediaPipe; chỉ Dlib + OpenCV và thư viện trong `requirements.txt`.



Trong PowerShell:
`.\venv310\Scripts\Activate.ps1`

Hoặc trong Command Prompt (CMD):
`venv310\Scripts\activate.bat`



python main.py