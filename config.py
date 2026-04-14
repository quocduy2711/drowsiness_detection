# -*- coding: utf-8 -*-
"""Cấu hình hằng số cho hệ thống phát hiện buồn ngủ."""

# Ngưỡng EAR: dưới ngưỡng coi là mắt nhắm / buồn ngủ
EAR_THRESH = 0.25

# Ngưỡng MAR: trên ngưỡng coi là miệng mở rộng / ngáp
MAR_THRESH = 0.6

# Số frame liên tiếp EAR < EAR_THRESH trước khi báo buồn ngủ
EAR_CONSEC_FRAMES = 20

# Số frame liên tiếp MAR > MAR_THRESH trước khi báo ngáp
YAWN_CONSEC_FRAMES = 15

# Chỉ số webcam (0 = camera mặc định)
CAMERA_INDEX = 0

# Kích thước xử lý khung hình (rộng, cao)
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Giới hạn điểm cho đồ thị EAR lịch sử ngắn
EAR_HISTORY_MAX = 80
