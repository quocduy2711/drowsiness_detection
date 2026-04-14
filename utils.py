# -*- coding: utf-8 -*-
"""Tiện ích hiển thị landmark, hull mắt, thanh EAR và đồ thị EAR."""

from collections import deque

import cv2
import dlib
import numpy as np


def draw_landmarks(frame, shape: dlib.full_object_detection, color=(255, 0, 0)) -> None:
    """
    Vẽ 68 điểm landmark lên khung hình (mặc định xanh dương trong không gian BGR).
    """
    for i in range(68):
        x, y = shape.part(i).x, shape.part(i).y
        cv2.circle(frame, (x, y), 2, color, -1, cv2.LINE_AA)


def draw_eye_hull(frame, eye: np.ndarray, color=(0, 255, 0)) -> None:
    """
    Vẽ convex hull bao quanh các điểm mắt.
    """
    if eye is None or len(eye) < 3:
        return
    hull = cv2.convexHull(eye.astype(np.int32))
    cv2.drawContours(frame, [hull], -1, color, 1, cv2.LINE_AA)


def draw_ear_bar(frame, ear_value: float, ear_thresh: float = 0.25) -> None:
    """
    Vẽ thanh EAR dọc cạnh phải: EAR cao (mắt mở) → thanh cao màu xanh; EAR thấp → đỏ.
    """
    h, w = frame.shape[:2]
    bar_x0 = w - 35
    bar_x1 = w - 12
    pad = 40
    inner_h = h - 2 * pad
    # Chuẩn hóa EAR đơn giản: [0.15 .. 0.40] -> chiều cao thanh
    ear_min, ear_max = 0.15, 0.40
    t = (float(ear_value) - ear_min) / (ear_max - ear_min)
    t = max(0.0, min(1.0, t))
    fill_h = int(inner_h * t)
    y_bottom = h - pad
    y_top = y_bottom - fill_h
    cv2.rectangle(frame, (bar_x0, pad), (bar_x1, h - pad), (60, 60, 60), 2, cv2.LINE_AA)
    bar_color = (0, 0, 255) if ear_value < ear_thresh else (0, 200, 0)
    cv2.rectangle(frame, (bar_x0 + 2, y_top), (bar_x1 - 2, y_bottom), bar_color, -1, cv2.LINE_AA)
    cv2.putText(
        frame,
        "EAR",
        (bar_x0 - 5, pad - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )


def draw_ear_graph(frame, ear_history: deque, ear_thresh: float = 0.25) -> None:
    """
    Vẽ biểu đồ EAR theo thời gian (đường gấp khúc) phía dưới khung hình.
    """
    h, w = frame.shape[:2]
    graph_h = 70
    y0 = h - graph_h - 8
    y1 = h - 8
    cv2.rectangle(frame, (10, y0), (w - 10, y1), (40, 40, 40), -1, cv2.LINE_AA)
    cv2.rectangle(frame, (10, y0), (w - 10, y1), (120, 120, 120), 1, cv2.LINE_AA)

    vals = list(ear_history)
    if len(vals) < 2:
        return

    ear_min, ear_max = 0.12, 0.45
    n = len(vals)
    xs = np.linspace(12, w - 12, n)
    pts = []
    for i, v in enumerate(vals):
        t = (float(v) - ear_min) / (ear_max - ear_min)
        t = max(0.0, min(1.0, t))
        gy = int(y1 - 4 - t * (graph_h - 12))
        pts.append((int(xs[i]), gy))

    for i in range(1, len(pts)):
        cv2.line(frame, pts[i - 1], pts[i], (0, 220, 100), 2, cv2.LINE_AA)

    ty = int(y0 + (y1 - y0) * (1.0 - (ear_thresh - ear_min) / (ear_max - ear_min)))
    ty = max(y0 + 2, min(y1 - 2, ty))
    cv2.line(frame, (12, ty), (w - 12, ty), (0, 0, 200), 1, cv2.LINE_AA)

