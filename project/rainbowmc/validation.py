"""独立蒙特卡洛界面频率抽查。"""

import numpy as np

from .physics import interface, reflected_branch


def fresnel_rows():
    cases = [(1.0, 4/3, 0.0), (1.0, 4/3, 60.0), (4/3, 1.0, 45.0), (4/3, 1.0, 55.0)]
    count = 250_000
    rows = []
    for i, (n1, n2, degrees) in enumerate(cases):
        theta = np.deg2rad(degrees)
        ray = np.array([np.sin(theta), 0, np.cos(theta)])
        # 比较独立标量式、不重复调用矢量公式计算参考值。
        s2 = n1 * np.sin(theta) / n2
        if s2 >= 1:
            expected = 1.0
        else:
            a, b = n1 * np.cos(theta), n2 * np.sqrt(1 - s2**2)
            expected = float(((a - b) / (a + b))**2)
        _, _, observed, tir = interface(ray, np.array([0., 0., 1.]), n1, n2)
        seed = 8500 + i
        fraction = float(reflected_branch(observed, np.random.default_rng(seed).random(count)).mean())
        std = np.sqrt(expected * (1 - expected) / count)
        z = (fraction - expected) / std if std > 0 else 0.0
        if abs(observed - expected) > 2e-13 or abs(z) > 5 or (std == 0 and fraction != expected):
            raise AssertionError("单界面反射率或重复抽样频率校验失败")
        rows.append({
            "n1": n1, "n2": n2, "incidence_deg": degrees, "photons": count, "seed": seed,
            "tir": bool(tir), "fresnel_reference": expected, "vector_probability": float(observed),
            "simulated_frequency": fraction, "binomial_standard_error": std, "z_score": z,
        })
    return rows
