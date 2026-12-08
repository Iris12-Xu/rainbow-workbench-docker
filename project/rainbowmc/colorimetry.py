"""从光谱到显示颜色的辅助函数。功率计算与显示编码相互独立。"""

import numpy as np


COLOR_MATCHING_SOURCE = "https://jcgt.org/published/0002/02/01/paper.pdf"
SRGB_SOURCE = "https://www.w3.org/TR/css-color-4/#color-conversion-code"
VISIBLE_RANGE_NM = (360., 830.)

# Wyman, Sloan & Shirley (2013), Eq. (4), Table 1. Each lobe specifies
# amplitude, center (nm), and inverse widths on the two sides of the center.
_XYZ_LOBES = (
    ((.362, 442., .0624, .0374), (1.056, 599.8, .0264, .0323), (-.065, 501.1, .0490, .0382)),
    ((.821, 568.8, .0213, .0247), (.286, 530.9, .0613, .0322)),
    ((1.217, 437., .0845, .0278), (.681, 459., .0385, .0725)),
)

# W3C CSS Color 4, conversion from XYZ (D65) to linear-light sRGB.
_XYZ_TO_LINEAR_SRGB = np.array([
    [12831/3959, -329/214, -1974/3959],
    [-851781/878810, 1648619/878810, 36519/878810],
    [705/12673, -2585/12673, 705/667],
])


def matching_xyz(wavelength_nm):
    """返回近似 CIE 1931 2° 色匹配函数，最后一轴为 XYZ，表域外响应为零。"""
    wavelength = np.asarray(wavelength_nm, dtype=float)
    if not np.isfinite(wavelength).all():
        raise ValueError("显示波长须为有限值")
    low, high = VISIBLE_RANGE_NM
    in_range = (wavelength >= low) & (wavelength <= high)
    bounded = np.clip(wavelength, low, high)

    xyz = []
    for channel in _XYZ_LOBES:
        response = np.zeros_like(bounded)
        for amplitude, center, below, above in channel:
            offset = bounded - center
            coordinate = offset * np.where(offset < 0., below, above)
            response += amplitude * np.exp(-.5 * coordinate**2)
        xyz.append(np.where(in_range, response, 0.))
    return np.stack(xyz, axis=-1)


def _color_array(values):
    color = np.asarray(values, dtype=float)
    if color.ndim == 0 or color.shape[-1] != 3 or not np.isfinite(color).all():
        raise ValueError("颜色数组的最后一轴须包含三个有限分量")
    return color


def xyz_to_linear_srgb(xyz):
    """转换 XYZ 到线性 sRGB。保留色域外负值，以便先在物理量上线性叠加。"""
    return _color_array(xyz) @ _XYZ_TO_LINEAR_SRGB.T


def encode_display_srgb(linear_rgb, exposure=1.):
    """应用共享曝光倍数，将线性 sRGB 裁剪后按标准传递函数编码。"""
    exposure = float(exposure)
    if not np.isfinite(exposure) or exposure < 0.:
        raise ValueError("曝光倍数须为有限非负值")
    linear = _color_array(linear_rgb)
    with np.errstate(over="ignore"):
        scaled = np.clip(linear * exposure, 0., 1.)
    return np.where(scaled <= .0031308, 12.92 * scaled, 1.055 * scaled**(1./2.4) - .055)
