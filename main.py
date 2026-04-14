# -*- coding: utf-8 -*-
"""Điểm vào chương trình: vòng lặp webcam phát hiện buồn ngủ / ngáp."""

import logging
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import imutils

from alert import AlertManager
from config import (
    CAMERA_INDEX,
    EAR_CONSEC_FRAMES,
    EAR_HISTORY_MAX,
    EAR_THRESH,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    MAR_THRESH,
    YAWN_CONSEC_FRAMES,
)
from detector import FaceDetector
from utils import draw_ear_bar, draw_ear_graph, draw_eye_hull, draw_landmarks

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
_logger = logging.getLogger(__name__)

_BASE = Path(__file__).resolve().parent
_MODEL_PATH = _BASE / "models" / "shape_predictor_68_face_landmarks.dat"
_ALARM_PATH = _BASE / "sounds" / "alarm2.mp3"


class DrowsinessApp:
    """
    Ứng dụng chạy webcam, đếm frame EAR/MAR và điều khiển cảnh báo.
    """

    def __init__(self):
        """Khởi tạo detector, alert và bộ nhớ lịch sử EAR."""
        self.detector = FaceDetector(_MODEL_PATH)
        self.alerts = AlertManager(_ALARM_PATH)
        self.ear_counter = 0
        self.yawn_counter = 0
        self._was_drowsy = False
        self._ear_history: deque[float] = deque(maxlen=EAR_HISTORY_MAX)

    def run(self) -> None:
        """
        Mở camera, xử lý từng frame cho đến khi người dùng nhấn Q.
        """
        cap = cv2.VideoCapture(CAMERA_INDEX)
        if not cap.isOpened():
            _logger.error(
                "Không mở được webcam (CAMERA_INDEX=%s). "
                "Kiểm tra kết nối camera hoặc đổi CAMERA_INDEX trong config.py.",
                CAMERA_INDEX,
            )
            return

        prev_time = time.perf_counter()
        fps_smooth = 0.0

        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    _logger.warning("Không đọc được khung hình từ camera (kết thúc luồng?).")
                    break

                # imutils co giãn theo chiều ngang, sau đó ép đúng 640x480 theo đề bài
                frame = imutils.resize(frame, width=FRAME_WIDTH)
                frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                now = time.perf_counter()
                dt = now - prev_time
                prev_time = now
                if dt > 1e-6:
                    inst_fps = 1.0 / dt
                    fps_smooth = 0.9 * fps_smooth + 0.1 * inst_fps if fps_smooth > 0 else inst_fps

                status = "NORMAL"
                ear_mean = 0.0
                mar_val = 0.0
                drowsy_on = False
                yawn_on = False
                alert_type = ""

                faces = self.detector.detect(gray)
                if faces:
                    # Chọn mặt lớn nhất (diện tích bbox)
                    faces_sorted = sorted(
                        faces,
                        key=lambda item: item[0].width() * item[0].height(),
                        reverse=True,
                    )
                    _, shape = faces_sorted[0]

                    draw_landmarks(frame, shape)
                    left_eye, right_eye = self.detector.get_eye_landmarks(shape)
                    mouth = self.detector.get_mouth_landmarks(shape)

                    ear_l = self.detector.compute_EAR(left_eye)
                    ear_r = self.detector.compute_EAR(right_eye)
                    ear_mean = float((ear_l + ear_r) / 2.0)
                    mar_val = self.detector.compute_MAR(mouth)

                    draw_eye_hull(frame, left_eye)
                    draw_eye_hull(frame, right_eye)

                    if ear_mean < EAR_THRESH:
                        self.ear_counter += 1
                    else:
                        self.ear_counter = 0

                    if mar_val > MAR_THRESH:
                        self.yawn_counter += 1
                    else:
                        self.yawn_counter = 0

                    drowsy_on = self.ear_counter >= EAR_CONSEC_FRAMES
                    yawn_on = self.yawn_counter >= YAWN_CONSEC_FRAMES

                    if drowsy_on and yawn_on:
                        status = "DROWSY"
                        alert_type = "both"
                    elif drowsy_on:
                        status = "DROWSY"
                        alert_type = "drowsy"
                    elif yawn_on:
                        status = "YAWNING"
                        alert_type = "yawn"

                    self._ear_history.append(ear_mean)
                else:
                    self.ear_counter = 0
                    self.yawn_counter = 0
                    self._ear_history.append(0.0)

                # Đồng bộ âm thanh với trạng thái phát hiện
                if drowsy_on:
                    self._was_drowsy = True
                    self.alerts.trigger_drowsy_alert()
                else:
                    if self._was_drowsy:
                        self.alerts.stop_alert()
                        self._was_drowsy = False
                    if yawn_on:
                        self.alerts.trigger_yawn_alert()
                    else:
                        self.alerts.stop_alert()

                # HUD: EAR / MAR / Status / FPS
                ear_color = (0, 0, 255) if ear_mean < EAR_THRESH else (0, 200, 0)
                cv2.putText(
                    frame,
                    f"EAR: {ear_mean:.2f}",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    ear_color,
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    f"MAR: {mar_val:.2f}",
                    (12, 58),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (200, 220, 200),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    f"Status: {status}",
                    (12, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (240, 240, 0) if status != "NORMAL" else (180, 180, 180),
                    2,
                    cv2.LINE_AA,
                )
                fps_text = f"FPS: {fps_smooth:.1f}"
                tw, th = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                cv2.putText(
                    frame,
                    fps_text,
                    (FRAME_WIDTH - tw - 10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

                draw_ear_bar(frame, ear_mean, EAR_THRESH)
                draw_ear_graph(frame, self._ear_history, EAR_THRESH)

                if alert_type:
                    self.alerts.draw_alert_overlay(frame, alert_type)

                cv2.imshow("Driver Drowsiness Detection", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == ord("Q"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.alerts.stop_alert()


def main() -> None:
    """Gọi ứng dụng và bắt lỗi mô hình / file thiếu."""
    try:
        app = DrowsinessApp()
    except FileNotFoundError as e:
        _logger.error("%s", e)
        sys.exit(1)
    app.run()


if __name__ == "__main__":
    main()
