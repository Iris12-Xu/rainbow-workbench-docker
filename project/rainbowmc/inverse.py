"""球滴主虹粒径反演、解析消去光度参数及全区间似然。"""

from math import ceil

import numpy as np

from .observables.angular_scan import instrument_profile, instrument_profiles


NOMINAL_95_DELTA_CHI2 = 3.841458820694124
RADIUS_DOMAIN_UM = (65., 160.)
RADIUS_KNOT_STEP_UM = .5
RADIUS_PROFILE_STEP_UM = .05
FIT_ANGULAR_STEP_DEG = .025


def radius_template_interpolator(theta_deg, wavelength_nm, m, *, fwhm_values_deg, knots_um,
                                 step_deg=FIT_ANGULAR_STEP_DEG):
    """在半径节点计算仪器模板，并在节点范围内插值。"""
    from scipy.interpolate import CubicSpline

    knots = np.array([instrument_profiles(theta_deg, radius, wavelength_nm, m, fwhm_values_deg=fwhm_values_deg,
                                          step_deg=step_deg) for radius in knots_um])
    return CubicSpline(knots_um, knots, axis=0, extrapolate=False), knots


def _centered_whitened(data, sigma, *, relative=False):
    inverse_sigma = sigma.min()/sigma
    anchor = data[..., [sigma.argmin()]]
    offset_free = data-anchor
    if relative:
        whitened = offset_free*inverse_sigma
    else:
        whitened = offset_free/sigma
        overflow = ~np.isfinite(offset_free)
        if overflow.any():
            whitened[overflow] = (2.*((data*.5-anchor*.5)/sigma))[overflow]
    pedestal = (whitened @ inverse_sigma)/(inverse_sigma @ inverse_sigma)
    return whitened-pedestal[..., None]*inverse_sigma


def _unit_templates(templates, sigma):
    # 自由增益允许先按二进制指数缩放，避免模板范数平方上溢或下溢。
    exponents = np.frexp(np.max(np.abs(templates), axis=-1, keepdims=True))[1]
    scaled = np.ldexp(templates, -exponents)
    centered = _centered_whitened(scaled, sigma, relative=True)
    magnitude = np.max(np.abs(centered), axis=-1, keepdims=True)
    np.divide(centered, magnitude, out=centered, where=magnitude > 0.)
    norm = np.linalg.norm(centered, axis=-1, keepdims=True)
    return np.divide(centered, norm, out=np.zeros_like(centered), where=norm > 0.)


def _chi2_from_unit(unit, observations, sigma):
    y = _centered_whitened(observations, sigma)
    flat_y = y.reshape(-1, y.shape[-1])
    amplitude = np.maximum(0., flat_y @ unit.T)
    total = np.sum(flat_y*flat_y, axis=-1, keepdims=True)
    cost = total-amplitude**2
    # 残差功率远小于信号时，直接在白化坐标中复算以降低消差。
    row, col = np.nonzero((amplitude > 0.) & (cost <= 1e-4*total))
    residual = flat_y[row]-amplitude[row, col, None]*unit[col]
    cost[row, col] = np.sum(residual*residual, axis=1)
    return cost.reshape((*y.shape[:-1], len(unit)))


def profile_chi_square(templates, observation, sigma):
    """在自由底值及非负增益下对每条模板计算 χ²。"""
    y = np.asarray(observation, dtype=float)
    curves = np.asarray(templates, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    if (y.ndim != 1 or len(y) < 2 or curves.ndim < 1 or curves.shape[-1] != len(y)
            or sigma.shape not in ((), y.shape) or not np.all(np.isfinite(y)) or not np.all(np.isfinite(curves))
            or not np.all((sigma > 0.) & np.isfinite(sigma))):
        raise ValueError("观测、模板和已知噪声标准差须有限，且角度维度相容")
    noise = np.broadcast_to(sigma, y.shape)
    with np.errstate(over="ignore", invalid="ignore"):
        unit = _unit_templates(curves.reshape(-1, len(y)), noise)
        costs = _chi2_from_unit(unit, y, noise).reshape(curves.shape[:-1])
    if not np.isfinite(costs).all():
        raise ValueError("观测信号与噪声的比例超出 χ² 的浮点范围")
    return costs


def summarize_profile(radii_um, chi_square, delta_chi2=NOMINAL_95_DELTA_CHI2):
    """返回全部连通似然区间，保留搜索边界以及无信息情形。"""
    radii, costs = np.asarray(radii_um, dtype=float), np.asarray(chi_square, dtype=float)
    if (radii.ndim != 1 or len(radii) < 2 or radii.shape != costs.shape or not np.all(np.diff(radii) > 0.)
            or not np.isfinite(radii).all() or not np.isfinite(costs).all() or not np.isfinite(delta_chi2)
            or delta_chi2 <= 0.):
        raise ValueError("需要递增半径网格、有限的 χ² 和正阈值")
    winner = int(np.argmin(costs))
    minimum = float(costs[winner])
    delta = costs-minimum
    admitted = delta <= delta_chi2
    transitions = np.diff(np.r_[False, admitted, False].astype(np.int8))
    intervals = []
    for first, stop in zip(np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)):
        lo, hi = radii[first], radii[stop-1]
        if first:
            lo = radii[first-1]+(radii[first]-radii[first-1])*(delta_chi2-delta[first-1])/(delta[first]-delta[first-1])
        if stop < len(radii):
            hi = radii[stop-1]+(radii[stop]-radii[stop-1])*(delta_chi2-delta[stop-1])/(delta[stop]-delta[stop-1])
        intervals.append([float(lo), float(hi)])
    rounding = 32*np.finfo(float).eps*max(1., float(np.max(abs(costs))))
    flat = float(np.max(delta)) <= min(rounding, delta_chi2)
    return {"best_radius_um": None if flat else float(radii[winner]), "best_index": winner, "minimum_chi_square": minimum,
            "nominal_intervals_um": intervals, "touches_lower_bound": bool(admitted[0]),
            "touches_upper_bound": bool(admitted[-1]), "flat_profile": bool(flat)}


def fitted_residual(template, observation, sigma):
    """对单个模板解析拟合增益和底值，返回观测信号单位下的残差。"""
    unit = _unit_templates(template[None, :], sigma)[0]
    whitened = _centered_whitened(observation, sigma)
    amplitude = max(0., float(whitened @ unit))
    return sigma * (whitened-amplitude*unit)


def fit_radius_scan(scan, *, radius_bounds_um=RADIUS_DOMAIN_UM):
    """从带仪器条件的单份角扫描计算单半径剖面似然。"""
    lo, hi = map(float, radius_bounds_um)
    if not np.isfinite([lo, hi]).all() or not 0. < lo < hi:
        raise ValueError("半径搜索范围须为两个正有限递增值")
    intervals = (hi-lo)/RADIUS_PROFILE_STEP_UM
    if not np.isfinite(intervals) or (intervals+2)*len(scan.theta_deg) > 10_000_000:
        raise ValueError("半径与角度网格组合过大，请缩小半径搜索范围")
    radii = np.linspace(lo, hi, ceil(intervals)+1)
    knots = np.linspace(lo, hi, ceil((hi-lo)/RADIUS_KNOT_STEP_UM)+1)
    if np.any(np.diff(radii) <= 0.) or np.any(np.diff(knots) <= 0.):
        raise ValueError("浮点精度不足以分辨半径搜索网格")
    step_deg = min(FIT_ANGULAR_STEP_DEG, scan.fwhm_deg/2.) if scan.fwhm_deg > 0. else FIT_ANGULAR_STEP_DEG
    interpolator, _ = radius_template_interpolator(scan.theta_deg, scan.wavelength_nm, scan.relative_index,
                                                    fwhm_values_deg=(scan.fwhm_deg,), knots_um=knots, step_deg=step_deg)
    templates = interpolator(radii)[:, 0, :]
    chi_square = profile_chi_square(templates, scan.signal, scan.sigma)
    result = summarize_profile(radii, chi_square)
    result["fit_angular_step_deg"] = step_deg
    winner = result["best_index"]

    # 用与剖面 χ² 相同的白化和非负投影重建拟合残差。
    residual = fitted_residual(templates[winner], scan.signal, scan.sigma)
    fitted = scan.signal-residual
    if not np.isfinite(fitted).all():
        raise ValueError("拟合曲线超出浮点范围")
    return result, {
        "theta_deg": scan.theta_deg, "observed_signal": scan.signal, "sigma": scan.sigma,
        "radius_fit_knots_um": knots, "radius_profile_um": radii, "profile_chi_square": chi_square,
        "cross_section_at_best_index_m2_sr": templates[winner], "fitted_signal": fitted, "residual": residual,
    }
