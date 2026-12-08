"""球滴一次内反射的 Debye 波场及主虹 Airy 渐近式。"""

from math import asin, ceil, pi, sin, sqrt

import numpy as np


DEBYE_SOURCE = "https://opg.optica.org/josaa/abstract.cfm?uri=josaa-9-5-781"
AIRY_SOURCE = "https://www.philiplaven.com/Publications/AO-56-19-G104a.pdf"
MAX_MULTIPOLES = 100_000


def size_parameter(radius_um, wavelength_nm):
    radius, wavelength = float(radius_um), float(wavelength_nm)
    if not np.isfinite([radius, wavelength]).all() or min(radius, wavelength) <= 0.:
        raise ValueError("液滴半径和真空波长须为正有限数值")
    value = 2*pi*(radius/wavelength)*1000.
    if not 0. < value < np.inf:
        raise ValueError("尺寸参数须为正有限数值")
    return value


def _outgoing_basis(nmax, z):
    from scipy.special import jv, yv

    orders = np.arange(nmax+1, dtype=float)
    # ξ_l=z h_l^(1)。相邻半整数阶给出 ξ′；实参 Wronskian 固定对数导数虚部。
    scale = sqrt(pi*z/2.)
    wave = scale*(jv(orders+.5, z)+1j*yv(orders+.5, z))
    outgoing = wave[1:]
    derivative = wave[:-1]-(orders[1:]/z)*outgoing
    reciprocal = 1./outgoing
    logarithmic = (derivative*reciprocal).real+1j*abs(reciprocal)**2
    return outgoing, logarithmic


def primary_coefficients(x, m, *, extra_terms=0):
    """返回 [l, (a_l, b_l)]，l 从 1 开始，采用 e^(-iωt) 外行波。"""
    x, m = float(x), float(m)
    if not np.isfinite([x, m]).all() or x <= 0. or not 1. <= m < 2.:
        raise ValueError("需要正有限尺寸参数及 [1, 2) 内的无损相对折射率")
    if type(extra_terms) is not int or extra_terms < 0:
        raise ValueError("额外分波阶数须为非负整数")
    nmax = ceil(x+4.05*x**(1./3.)+2)+extra_terms
    if nmax > MAX_MULTIPOLES:
        raise ValueError(f"分波计算最多支持 {MAX_MULTIPOLES:,} 阶")
    if m == 1.:
        return np.zeros((nmax, 2), dtype=complex)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore", under="ignore"):
        external, q_external = _outgoing_basis(nmax, x)
        internal, q_internal = _outgoing_basis(nmax, m*x)
        alpha, beta = np.array([m, 1.]), np.array([1., m])
        # Hovenac & Lock 附录 A 的 p_D=2 对应项目一次内反射 p=1。
        # 将行列式除以 ξ(x) ξ(mx)*，避免直接相乘高阶的大幅值。
        scaled_determinant = -q_external[:, None]*alpha+q_internal.conj()[:, None]*beta
        inverse_determinant = ((1./external)/internal.conj())[:, None]/scaled_determinant
        interior_reflection = ((internal/internal.conj())[:, None]
                               *(q_external[:, None]*alpha-q_internal[:, None]*beta)/scaled_determinant)
        coefficients = 2.*m*interior_reflection*inverse_determinant**2
    if not np.isfinite(coefficients).all():
        raise FloatingPointError("分波在指定尺寸、折射率和截断阶数下无法稳定表示")
    return coefficients


def _angle_array(rho_deg):
    rho = np.asarray(rho_deg, dtype=float)
    if not np.all((rho >= 0.) & (rho <= 180.)):
        raise ValueError("虹角须在 [0°, 180°] 内")
    return np.deg2rad(rho)


def scattering_amplitudes(coefficients, rho_deg):
    """在 ρ=180°−θ 上返回 S、P 的无量纲散射振幅。"""
    coeff = np.asarray(coefficients, dtype=np.complex128)
    if coeff.ndim != 2 or not len(coeff) or coeff.shape[1] != 2 or not np.isfinite(coeff).all():
        raise ValueError("分波系数须为非空有限的 [l, (a_l, b_l)] 数组")
    mu = -np.cos(_angle_array(rho_deg))
    previous, current = np.zeros_like(mu), np.ones_like(mu)
    s, p = np.zeros_like(mu, dtype=complex), np.zeros_like(mu, dtype=complex)
    for n, (a, b) in enumerate(coeff, start=1):
        tau = n*mu*current-(n+1)*previous
        weight = (2*n+1)/(n*(n+1))
        s += weight*(a*current+b*tau)
        p += weight*(a*tau+b*current)
        previous, current = current, ((2*n+1)*mu*current-(n+1)*previous)/n
    return np.stack((s, p), axis=-1)


def primary_cross_section(rho_deg, radius_um, wavelength_nm, m, *, extra_terms=0):
    """返回 S/P 各自的 dσ/dΩ（m²/sr），入射非偏振总通量为归一化基准。"""
    x = size_parameter(radius_um, wavelength_nm)
    coefficients = primary_coefficients(x, m, extra_terms=extra_terms)
    amplitude = scattering_amplitudes(coefficients, rho_deg)
    inverse_wave_number_m = float(wavelength_nm)*1e-9/(2*pi)
    return abs(amplitude*inverse_wave_number_m)**2/2.


def airy_parameters(radius_um, wavelength_nm, m):
    """主虹折叠焦散位置和 Airy 参数 σ，单位为弧度。"""
    x = size_parameter(radius_um, wavelength_nm)
    m = float(m)
    if not 1. < m < 2.:
        raise ValueError("Airy 主虹需要 (1, 2) 内的相对折射率")
    ci = sqrt((m*m-1.)/3.)
    si = sqrt(1.-ci*ci)
    incidence, refraction = asin(si), asin(si/m)
    center = 4.*refraction-2.*incidence
    curvature = 4.*si*(m*m-1.)/(m*m-si*si)**1.5
    h = (9./4.)*sqrt(4.-m*m)/(m*m-1.)**1.5
    return center, h**(1./3.)*x**(-2./3.), si, ci, curvature


def airy_primary(rho_deg, radius_um, wavelength_nm, m):
    """用几何焦散内侧的振荡平均匹配 Ai² 的绝对截面，单位 m²/sr。"""
    from scipy.special import airy

    center, scale, si, ci, curvature = airy_parameters(radius_um, wavelength_nm, m)
    m = float(m)
    y = sqrt(m*m-si*si)
    a = np.array([ci, m*m*ci])
    r = ((a-y)/(a+y))**2
    t = 4.*a*y/(a+y)**2
    coefficient = (float(radius_um)*1e-6)**2*si*ci*t*t*r/(sin(center)*sqrt(2.*curvature))
    ai = airy((_angle_array(rho_deg)-center)/scale)[0]
    return ai[..., None]**2 * (2*pi*coefficient/sqrt(scale))
