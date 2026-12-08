"""单滴 Debye 主虹的一维高斯角扫描响应。"""

from dataclasses import dataclass
from math import ceil, log, sqrt

import numpy as np

from ..wave import primary_cross_section


DETECTOR_MODEL = "gaussian_1d"
SCATTERING_MODEL = "debye_primary_sp_sum"


def _scattering_angles(theta_deg, *, minimum=2):
    angles = np.asarray(theta_deg, dtype=float)
    if (angles.ndim != 1 or len(angles) < minimum or not np.isfinite(angles).all()
            or angles[0] < 0. or angles[-1] > 180. or not np.all(np.diff(angles) > 0.)):
        raise ValueError(f"需要至少 {minimum} 个 [0°, 180°] 内严格递增的散射角")
    return angles


@dataclass(frozen=True)
class AngularScan:
    """传给反演的角扫描和已知仪器条件，噪声标准差与信号使用同一单位。"""

    theta_deg: np.ndarray
    signal: np.ndarray
    sigma: np.ndarray
    wavelength_nm: float
    relative_index: float
    fwhm_deg: float
    signal_unit: str
    source: str

    def __post_init__(self):
        angles = _scattering_angles(self.theta_deg, minimum=3)
        signal, sigma = np.asarray(self.signal, dtype=float), np.asarray(self.sigma, dtype=float)
        if (signal.shape != angles.shape or sigma.shape != angles.shape
                or not np.isfinite(signal).all() or not np.all(np.isfinite(sigma) & (sigma > 0.))):
            raise ValueError("每个扫描角须对应一个有限信号和一个正有限噪声标准差")
        wavelength, index, fwhm = (float(self.wavelength_nm), float(self.relative_index), float(self.fwhm_deg))
        if not np.isfinite([wavelength, index, fwhm]).all() or wavelength <= 0. or not 1. <= index < 2. or fwhm < 0.:
            raise ValueError("扫描须给出正波长、[1, 2) 内的相对折射率及非负角 FWHM")
        for value in (self.signal_unit, self.source):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("扫描须声明信号单位和观测来源")
        for field, value in (("theta_deg", angles), ("signal", signal), ("sigma", sigma),
                             ("wavelength_nm", wavelength), ("relative_index", index), ("fwhm_deg", fwhm)):
            object.__setattr__(self, field, value)

    def to_record(self):
        return {
            "schema_version": 1,
            "theta_deg": self.theta_deg.tolist(), "signal": self.signal.tolist(), "sigma": self.sigma.tolist(),
            "wavelength_nm": self.wavelength_nm, "relative_index": self.relative_index,
            "signal_unit": self.signal_unit, "scattering_model": SCATTERING_MODEL,
            "angular_response": {"model": DETECTOR_MODEL, "fwhm_deg": self.fwhm_deg},
            "observation": {"data_type": "synthetic", "source": self.source},
        }

    @classmethod
    def from_record(cls, record):
        try:
            if (record["schema_version"] != 1 or record["scattering_model"] != SCATTERING_MODEL
                    or record["angular_response"]["model"] != DETECTOR_MODEL
                    or record["observation"]["data_type"] != "synthetic"):
                raise ValueError("扫描须采用第 1 版 Debye 主虹合成观测及一维高斯角响应")
            return cls(record["theta_deg"], record["signal"], record["sigma"], record["wavelength_nm"],
                       record["relative_index"], record["angular_response"]["fwhm_deg"],
                       record["signal_unit"], record["observation"]["source"])
        except (KeyError, TypeError) as exc:
            raise ValueError("角扫描文件缺少有效的观测字段") from exc


def instrument_profiles(theta_deg, radius_um, wavelength_nm, m, *, fwhm_values_deg, step_deg, extra_terms=0):
    """输出每组高斯角点扩散函数下的 S+P 微分截面，单位 m²/sr。"""
    from scipy.ndimage import gaussian_filter1d

    angles = _scattering_angles(theta_deg)
    widths = np.asarray(fwhm_values_deg, dtype=float)
    step_deg = float(step_deg)
    if (widths.ndim != 1 or not len(widths) or not np.all((widths >= 0.) & np.isfinite(widths))
            or not np.isfinite(step_deg) or step_deg <= 0.):
        raise ValueError("需要非负有限角分辨率及正的细网格步长")
    if not np.any(widths):
        direct = primary_cross_section(180.-angles, radius_um, wavelength_nm, m, extra_terms=extra_terms).sum(axis=-1)
        return np.repeat(direct[None, :], len(widths), axis=0)
    deviations = widths/sqrt(8.*log(2.))
    pad = min(180., 5.*float(deviations.max())+step_deg)
    lo, hi = max(0., angles[0]-pad), min(180., angles[-1]+pad)
    if (hi-lo)/2_000_000 > step_deg:
        raise ValueError("仪器采样网格超出资源上限")
    intervals = ceil((hi-lo)/step_deg)
    spacing = (hi-lo)/intervals
    grid = np.linspace(lo, hi, intervals+1)
    if not np.all(np.diff(grid) > 0.):
        raise ValueError("仪器角网格步长超出浮点分辨率")
    if np.any((widths > 0.) & (widths/2. < np.nextafter(spacing, 0.))):
        raise ValueError("仪器细网格每个非零 FWHM 至少需要两个间隔")
    if deviations.max() > 400_000*spacing:
        raise ValueError("仪器点扩散函数的计算窗口超出资源上限")
    raw = primary_cross_section(180.-grid, radius_um, wavelength_nm, m, extra_terms=extra_terms).sum(axis=-1)
    if np.any(widths == 0.):
        direct = primary_cross_section(180.-angles, radius_um, wavelength_nm, m, extra_terms=extra_terms).sum(axis=-1)
    result = []
    for deviation in deviations:
        if deviation > 0.:
            response = gaussian_filter1d(raw, deviation/spacing, mode="nearest", truncate=5.)
            result.append(np.interp(angles, grid, response))
        else:
            result.append(direct)
    return np.array(result)


def instrument_profile(theta_deg, radius_um, wavelength_nm, m, *, fwhm_deg, step_deg, extra_terms=0):
    return instrument_profiles(theta_deg, radius_um, wavelength_nm, m, fwhm_values_deg=(fwhm_deg,),
                               step_deg=step_deg, extra_terms=extra_terms)[0]
