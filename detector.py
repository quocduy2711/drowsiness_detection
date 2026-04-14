# -*- coding: utf-8 -*-
"""Phát hiện khuôn mặt và tính EAR/MAR bằng Dlib."""

from pathlib import Path

import dlib
import numpy as np
from imutils import face_utils
from scipy.spatial.distance import euclidean


class FaceDetector:
    """
    Bọc HOG face detector và shape predictor 68 điểm của Dlib.
    """

    def __init__(self, model_path: Path):
        """
        Khởi tạo detector và nạp mô hình landmark.
        """
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Không tìm thấy mô hình Dlib: {model_path}. "
                "Tải shape_predictor_68_face_landmarks.dat từ kho dlib-models "
                "và đặt vào thư mục models/."
            )
        self.model_path = model_path
        self.hog_detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(str(model_path))

    def detect(self, frame_gray: np.ndarray):
        """
        Phát hiện mặt và landmarks trên ảnh xám.
        """
        if frame_gray.ndim != 2:
            raise ValueError("frame_gray phải là ảnh 2 kênh (xám).")
        frame_gray = np.ascontiguousarray(frame_gray, dtype=np.uint8)
        faces = self.hog_detector(frame_gray, 0)
        results = []
        for rect in faces:
            shape = self.predictor(frame_gray, rect)
            results.append((rect, shape))
        return results

    @staticmethod
    def get_eye_landmarks(shape: dlib.full_object_detection):
        """
        Lấy tọa độ 6 điểm mắt trái và phải (đúng thứ tự công thức EAR).
        """
        # Mắt trái: 36–41; thứ tự p1..p6 cho EAR chuẩn Soukupová–Čech
        pts68 = face_utils.shape_to_np(shape)
        left_eye = pts68[36:42].astype(np.float64)
        right_eye = pts68[42:48].astype(np.float64)
        return left_eye, right_eye

    @staticmethod
    def get_mouth_landmarks(shape: dlib.full_object_detection):
        """
        Lấy 20 điểm miệng (landmark Dlib 48–67).
        """
        pts68 = face_utils.shape_to_np(shape)
        return pts68[48:68].astype(np.float64)

    @staticmethod
    def compute_EAR(eye_landmarks: np.ndarray) -> float:
        """
        Tính Eye Aspect Ratio (EAR).

        Công thức: (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
        """
        if eye_landmarks.shape != (6, 2):
            raise ValueError("eye_landmarks phải có kích thước (6, 2).")
        p1, p2, p3, p4, p5, p6 = eye_landmarks
        v1 = euclidean(p2, p6)
        v2 = euclidean(p3, p5)
        h = euclidean(p1, p4)
        if h < 1e-6:
            return 0.0
        return float((v1 + v2) / (2.0 * h))

    @staticmethod
    def compute_MAR(mouth_landmarks: np.ndarray) -> float:
        """
        Tính Mouth Aspect Ratio (MAR) tương tự ý tưởng EAR theo chiều dọc/ngang miệng.

        Dùng 20 điểm (48–67): tổng khoảng cách dọc đặc trưng chia cho khoảng cách ngang
        (rộng miệng), có chuẩn hóa tương tự EAR (chia 2 * ngang).
        """
        if mouth_landmarks.shape != (20, 2):
            raise ValueError("mouth_landmarks phải có kích thước (20, 2).")
        # 48+3=51, 48+9=57, 48+14=62, 48+18=66, 48+0=48, 48+6=54
        p51 = mouth_landmarks[3]
        p57 = mouth_landmarks[9]
        p62 = mouth_landmarks[14]
        p66 = mouth_landmarks[18]
        p48 = mouth_landmarks[0]
        p54 = mouth_landmarks[6]
        vert_outer = euclidean(p51, p57)
        vert_inner = euclidean(p62, p66)
        mouth_width = euclidean(p48, p54)
        if mouth_width < 1e-6:
            return 0.0
        return float((vert_outer + vert_inner) / (2.0 * mouth_width))
