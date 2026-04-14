# -*- coding: utf-8 -*-
"""Quản lý cảnh báo âm thanh và overlay lên khung hình."""

import logging
from pathlib import Path

import cv2

try:
    import pygame
    _PYGAME_AVAILABLE = True
except ImportError:
    _PYGAME_AVAILABLE = False

_logger = logging.getLogger(__name__)


class AlertManager:
    """
    Phát âm thanh cảnh báo và vẽ overlay khi buồn ngủ / ngáp.
    """

    def __init__(self, alarm_path: Path):
        """
        Khởi tạo mixer và tải file báo động.
        """
        alarm_path = Path(alarm_path)
        if not alarm_path.is_file():
            raise FileNotFoundError(
                f"Không tìm thấy file âm thanh: {alarm_path}. "
                "Thêm file âm thanh vào thư mục sounds/."
            )

        self.alarm_path = alarm_path
        self.sound_alarm = None
        # True khi đang phát chu kỳ vô hạn (buồn ngủ)
        self._drowsy_looping = False
        
        if _PYGAME_AVAILABLE:
            try:
                pygame.mixer.init()
                self.sound_alarm = pygame.mixer.Sound(str(alarm_path))
                _logger.info("Các thư viện pygame đã được khởi tạo cho cảnh báo âm thanh.")
            except Exception as e:
                _logger.warning(f"Không thể khởi tạo pygame mixer: {e}. Cảnh báo âm thanh sẽ bị vô hiệu hóa.")
                self.sound_alarm = None
        else:
            _logger.warning("pygame không khả dụng. Cảnh báo âm thanh sẽ bị vô hiệu hóa. Hãy cài đặt pygame để kích hoạt cảnh báo âm thanh.")

    def trigger_drowsy_alert(self) -> None:
        """
        Phát còi buồn ngủ (lặp) và đánh dấu trạng thái lặp.
        """
        if self._drowsy_looping or not self.sound_alarm:
            return
        _logger.warning("Kích hoạt cảnh báo buồn ngủ (phát âm thanh lặp).")
        if _PYGAME_AVAILABLE and self.sound_alarm:
            pygame.mixer.stop()
            self.sound_alarm.play(loops=-1)
            self._drowsy_looping = True

    def trigger_yawn_alert(self) -> None:
        """
        Phát ngắn khi ngáp; nếu đang buồn ngủ (lặp) thì không chen kênh.
        """
        if self._drowsy_looping or not self.sound_alarm:
            return
        if _PYGAME_AVAILABLE and self.sound_alarm:
            if not pygame.mixer.get_busy():
                self.sound_alarm.play(loops=2)
                _logger.info("Kích hoạt cảnh báo ngáp (phát âm ngắn).")

    def stop_alert(self) -> None:
        """
        Dừng mọi âm thanh cảnh báo và reset trạng thái lặp buồn ngủ.
        """
        if _PYGAME_AVAILABLE and self.sound_alarm:
            pygame.mixer.stop()
        self._drowsy_looping = False

    def draw_alert_overlay(self, frame, alert_type: str) -> None:
        """
        Vẽ viền đỏ và chữ cảnh báo lên frame (sửa tại chỗ).
        """
        h, w = frame.shape[:2]
        if alert_type in ("drowsy", "both"):
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), thickness=6)
            cv2.putText(
                frame,
                "CANH BAO! BUON NGU!",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.4,
                (0, 0, 255),
                3,
                cv2.LINE_AA,
            )
        if alert_type in ("yawn", "both"):
            color_y = (0, 255, 255)
            y_pos = 150 if alert_type == "both" else 80
            cv2.putText(
                frame,
                "BUON NGU!",
                (20, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                color_y,
                3,
                cv2.LINE_AA,
            )
