"""球滴追迹与独立积分共用的输入范围。"""

import numpy as np


MAX_ORDER = 4
VALIDATED_ORDER_LIMIT = 13
RUN_ORDER_LIMIT = 256


def check_index(m):
    if not np.isfinite(m) or not 1. < m < 2.:
        raise ValueError("相对折射率须在 (1, 2) 内")


def check_water_index(m):
    if not np.isfinite(m) or not 1.30 <= m <= 1.40:
        raise ValueError("相对折射率 m 必须在 [1.30, 1.40] 内")


def check_order(max_order):
    if type(max_order) is not int or not 0 <= max_order <= RUN_ORDER_LIMIT:
        raise ValueError(f"最高内反射次数须为 0–{RUN_ORDER_LIMIT} 的整数")


def cone_angles(center_rho_deg, half_angle_deg):
    center, half_angle = float(center_rho_deg), float(half_angle_deg)
    if not 0. <= center <= 180.:
        raise ValueError("探测器中心虹角须在 0°–180° 内")
    if not 0. < half_angle <= 180.:
        raise ValueError("探测器半开角须大于 0° 且不超过 180°")
    alpha, beta = np.deg2rad([center, half_angle])
    if 4.*np.pi*np.sin(beta/2.)**2 < np.finfo(float).tiny:
        raise ValueError("探测器半开角太小，立体角超出浮点表示范围")
    return alpha, beta
