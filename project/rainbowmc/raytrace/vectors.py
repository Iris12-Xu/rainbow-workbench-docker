"""几何光线共用的向量运算和默认入射轴。"""

import numpy as np


KIN = np.array([0.0, 0.0, 1.0])
EPS = np.finfo(float).eps


def dot(a, b):
    return np.sum(a * b, axis=-1)


def unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def rainbow_angle(direction):
    # 入射沿 +z，横向分量大小等于叉积模。atan2 在 0° 和 180° 附近也稳定。
    radians = np.arctan2(np.hypot(direction[..., 0], direction[..., 1]), -direction[..., 2])
    return np.rad2deg(radians)
