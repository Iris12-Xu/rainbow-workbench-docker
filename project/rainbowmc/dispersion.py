"""普通水的折射率。公式及系数来自 IAPWS R9-97，式 (1) 和表 1。"""

import numpy as np


IAPWS_SOURCE = "https://iapws.org/technical-guidance/release/Rindex"
WAVELENGTH_RANGE_NM = (200., 1100.)
DEFAULT_TEMPERATURE_K = 293.15
DEFAULT_DENSITY_KG_M3 = 998.2


def water_refractive_index(wavelength_nm, *, temperature_k=DEFAULT_TEMPERATURE_K,
                           density_kg_m3=DEFAULT_DENSITY_KG_M3):
    """计算相对于真空的折射率，波长以 nm 表示，标量温度以 K、密度以 kg/m³ 表示。

    温度和密度由调用者提供，须对应所研究的普通水状态。默认值代表
    20 °C 的近室温液态水。模拟将外介质折射率设为 1。
    """
    wavelength = np.asarray(wavelength_nm, dtype=float)
    low, high = WAVELENGTH_RANGE_NM
    if wavelength.size == 0 or not np.all((wavelength >= low) & (wavelength <= high)):
        raise ValueError(f"IAPWS 色散波长须在 [{low:g}, {high:g}] nm 内")
    temperature_k = float(temperature_k)
    density_kg_m3 = float(density_kg_m3)
    if not 261.15 <= temperature_k <= 773.15:
        raise ValueError("IAPWS 折射率公式温度范围为 261.15–773.15 K")
    if not 0. <= density_kg_m3 <= 1060.:
        raise ValueError("IAPWS 折射率公式密度范围为 0–1060 kg/m³")

    temperature = temperature_k / 273.15
    density = density_kg_m3 / 1000.
    wavelength_sq = (wavelength / 589.) ** 2
    a0, a1, a2, a3 = 0.244257733, 0.00974634476, -0.00373234996, 0.000268678472
    a4, a5, a6, a7 = 0.00158920570, 0.00245934259, 0.900704920, -0.0166626219
    ultraviolet, infrared = 0.2292020, 5.432937
    lorentz_lorenz = density * (
        a0 + a1 * density + a2 * temperature + a3 * wavelength_sq * temperature
        + a4 / wavelength_sq + a5 / (wavelength_sq - ultraviolet**2)
        + a6 / (wavelength_sq - infrared**2) + a7 * density**2
    )
    index = np.sqrt((1. + 2. * lorentz_lorenz) / (1. - lorentz_lorenz))
    return float(index) if index.ndim == 0 else index
