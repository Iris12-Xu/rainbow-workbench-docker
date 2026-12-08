"""独立复核扁球主平面几何及局部全反射相位，输出 JSON。"""

import argparse
import cmath
from hashlib import sha256
import json
import math
from pathlib import Path
import platform

import numpy as np

from .provenance import source_revision

from .raytrace import spheroid


M = 4 / 3
CAP = 13
AREAS = np.array([0., .001, .025, .2, .43, .575, .7, .758, .8, .9, .95, .99, .9999])
ASPECTS = (.84, .9, .96, .9998, 1.)
PLANES = ("xz", "yz")
LIMITS = {"position": 1e-11, "direction": 1e-11, "exited_power": 1e-12,
          "remaining_power": 1e-12, "caustic_angle_deg": 1e-8,
          "caustic_derivative_deg_per_aspect": 1e-3, "interface_amplitude": 1e-12,
          "interface_transmitted_power": 1e-12, "interface_reflected_power_error": 1e-12}


def _scaled_angle(angle, aspect):
    return math.atan2(math.sin(angle) / aspect, math.cos(angle))


def _fresnel(incidence, n1, n2):
    ci = math.cos(incidence)
    st = n1 * math.sin(incidence) / n2
    ct = cmath.sqrt(1 - st * st)
    rs = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)
    rp = (n2 * ci - n1 * ct) / (n2 * ci + n1 * ct)
    return np.array([rs, rp]), st


def _vector(angle, plane, aspect=1.):
    value = np.zeros(3)
    value[plane], value[2] = aspect * math.sin(angle), math.cos(angle)
    return value


def _reference(area, aspect, plane, order):
    # 位置写为 (c sin η, cos η)。仿射缩放后圆弦另一端为 2γ′+π−η。
    cross_aspect = aspect if plane else 1.
    eta = math.pi - math.asin(math.sqrt(area))
    gamma = 0.
    inside = np.full(2, .5)
    for j in range(order + 2):
        normal = _scaled_angle(eta, cross_aspect) + (math.pi if j == 0 else 0.)
        incidence = math.remainder(gamma - normal, math.tau)
        n1, n2 = (1., M) if j == 0 else (M, 1.)
        amplitude, st = _fresnel(incidence, n1, n2)
        reflectance = abs(amplitude) ** 2
        transmit = np.zeros(2) if abs(st) >= 1. else 1 - reflectance
        reflected = math.remainder(normal + math.pi - incidence, math.tau)
        transmitted = None if abs(st) >= 1. else math.remainder(normal + math.asin(st), math.tau)
        exit_angle = reflected if j == 0 else transmitted
        exited = inside * (reflectance if j == 0 else transmit)
        inside = inside * (transmit if j == 0 else reflectance)
        direction = None if exit_angle is None else _vector(exit_angle, plane)
        yield _vector(eta, plane, cross_aspect), direction, float(exited.sum()), float(inside.sum())
        gamma = transmitted if j == 0 else reflected
        eta = math.remainder(2 * _scaled_angle(gamma, cross_aspect) + math.pi - eta, math.tau)


def _principal_planes():
    rows = []
    for c in ASPECTS:
        for plane, name in enumerate(PLANES):
            errors = dict.fromkeys(("position", "direction", "exited_power", "remaining_power"), 0.)
            tir_count = 0
            observed = list(spheroid.trace(AREAS, np.full(len(AREAS), plane * math.pi / 2), M, c, CAP))
            for i, area in enumerate(AREAS):
                for j, (p, k, out, tail) in enumerate(_reference(area, c, plane, CAP)):
                    point, direction, power, remaining = (values[i] for values in observed[j])
                    errors["position"] = max(errors["position"], float(np.max(abs(point - p))))
                    errors["exited_power"] = max(errors["exited_power"], abs(float(power) - out))
                    errors["remaining_power"] = max(errors["remaining_power"], abs(float(remaining) - tail))
                    if k is None:
                        tir_count += 1
                    else:
                        errors["direction"] = max(errors["direction"], float(np.max(abs(direction - k))))
            rows.append({"aspect": c, "plane": name, "event_count": len(observed) * len(AREAS),
                         "reference_no_propagating_exit_events": tir_count, "max_absolute_error": errors,
                         "passed": all(error <= LIMITS[key] for key, error in errors.items())})
    return rows


def _rho(direction):
    return math.degrees(math.atan2(math.hypot(*direction[:2]), -direction[2]))


def _primary_maximum(c, plane, *, observed):
    def objective(area):
        if observed:
            steps = list(spheroid.trace(np.array([area]), np.array([plane * math.pi / 2]), M, c, 1))
            return _rho(steps[-1][1][0]) if steps[-1][2][0] > 0 else -1.
        direction = list(_reference(area, c, plane, 1))[-1][1]
        return _rho(direction) if direction is not None else -1.

    grid = np.linspace(.30, .967, 75)
    winner = int(np.argmax([objective(a) for a in grid]))
    if winner in (0, len(grid) - 1):
        raise RuntimeError("主虹驻点未落入搜索区间内部")
    lo, hi = grid[winner - 1], grid[winner + 1]
    fraction = (math.sqrt(5.) - 1.) / 2.
    for _ in range(48):
        a, b = hi - fraction * (hi - lo), lo + fraction * (hi - lo)
        if objective(a) < objective(b):
            lo = a
        else:
            hi = b
    peak_area = float((lo + hi) / 2)
    return {"area": peak_area, "rho_deg": objective(peak_area)}


def _analytic_shape_derivative():
    # 在球形驻点固定入射面积，包络条件使面积变化不贡献一阶焦散移动。
    x = math.sqrt((M * M - 1) / 3)
    incident = math.acos(x)
    b = math.sin(incident)
    refracted = math.asin(b / M)
    y = M * math.cos(refracted)
    eta0 = math.pi - incident
    gamma0 = -incident + refracted
    gamma0_slope = b * x * (1 - x / y)

    def scaled_slope(angle, slope):
        return slope - math.sin(angle) * math.cos(angle)

    eta1 = 2 * gamma0 + math.pi - eta0
    eta1_slope = 2 * scaled_slope(gamma0, gamma0_slope)
    normal1_slope = scaled_slope(eta1, eta1_slope)
    gamma1 = 2 * eta1 + math.pi - gamma0
    gamma1_slope = 2 * normal1_slope - gamma0_slope
    eta2 = 2 * gamma1 + math.pi - eta1
    eta2_slope = 2 * scaled_slope(gamma1, gamma1_slope) - eta1_slope
    normal2_slope = scaled_slope(eta2, eta2_slope)
    return math.degrees(normal2_slope + (y / x) * (gamma1_slope - normal2_slope))


def _caustics():
    analytical = [0., _analytic_shape_derivative()]
    sphere_angle = [_primary_maximum(1., p, observed=False)["rho_deg"] for p in range(2)]
    aspects = (.96, .99, .999, .9999, .99999, .999999, 1.)
    rows = []
    for plane, name in enumerate(PLANES):
        for c in aspects:
            reference = _primary_maximum(c, plane, observed=False)
            observed = _primary_maximum(c, plane, observed=True)
            error = abs(reference["rho_deg"] - observed["rho_deg"])
            if not plane:
                error = max(error, abs(observed["rho_deg"] - sphere_angle[plane]))
            slopes = None
            if c != 1.:
                slopes = {"reference": (reference["rho_deg"] - sphere_angle[plane]) / (c - 1),
                          "observed": (observed["rho_deg"] - sphere_angle[plane]) / (c - 1)}
            rows.append({"plane": name, "aspect": c, "reference": reference, "observed": observed,
                         "abs_angle_error_deg": error, "secant_derivative_deg_per_aspect": slopes})
    near = [row for row in rows if row["aspect"] == .999999]
    errors = [abs(row["secant_derivative_deg_per_aspect"]["observed"] - limit)
              for row, limit in zip(near, analytical)]
    return {"rows": rows, "analytic_derivative_deg_per_aspect": dict(zip(PLANES, analytical)),
            "near_sphere_derivative_abs_error_deg_per_aspect": dict(zip(PLANES, errors)),
            "passed": max(row["abs_angle_error_deg"] for row in rows) <= LIMITS["caustic_angle_deg"]
            and max(errors) <= LIMITS["caustic_derivative_deg_per_aspect"]}


def _interface_phase():
    # 公开 trace 仅导出功率；这个局部对照读取内部界面的 Jones 复场。
    rows = []
    for incidence_deg in (49., 50., 51., 65., 82.):
        incidence = math.radians(incidence_deg)
        k = np.array([[math.sin(incidence), 0., math.cos(incidence)]])
        n = np.array([[0., 0., 1.]])
        local_s = np.array([[0., -1., 0.]])
        input_field = (local_s + np.cross(k, local_s))[:, :, None] / math.sqrt(2)
        kr, fr, _, ft = spheroid._split(k, n, input_field, M, 1.)
        reflected_s = np.dot(local_s[0], fr[0, :, 0])
        reflected_p = np.dot(np.cross(kr, local_s)[0], fr[0, :, 0])
        observed = np.array([reflected_s, reflected_p]) * math.sqrt(2)
        reference, _ = _fresnel(incidence, M, 1.)
        error = float(abs(reference - observed).max())
        transmitted = float((abs(ft) ** 2).sum())
        reflected_error = abs(float((abs(fr) ** 2).sum()) - 1.)
        rows.append({"incidence_deg": incidence_deg, "phase_p_minus_s_reference_deg": math.degrees(
            cmath.phase(reference[1] / reference[0])), "phase_p_minus_s_observed_deg": math.degrees(
            cmath.phase(observed[1] / observed[0])), "max_absolute_amplitude_error": error,
            "observed_transmitted_power": transmitted, "observed_reflected_power_error": reflected_error,
            "passed": error <= LIMITS["interface_amplitude"]
            and transmitted <= LIMITS["interface_transmitted_power"]
            and reflected_error <= LIMITS["interface_reflected_power_error"]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    git = source_revision()
    principal = _principal_planes()
    caustics = _caustics()
    phase = _interface_phase()
    passed = all(row["passed"] for row in principal + phase) and caustics["passed"]
    report = {"schema_version": 1, "passed": passed, "python": platform.python_version(), "numpy": np.__version__,
              "git_head_at_run": git, "spheroid_source_sha256": sha256(Path(spheroid.__file__).read_bytes()).hexdigest(),
              "refractive_index": M, "max_order": CAP, "normalized_impact_squared": AREAS.tolist(),
              "scope": "Principal-plane geometrical rays at fixed index and local Fresnel Jones coefficients",
              "limits": LIMITS, "principal_planes": principal, "primary_caustic": caustics,
              "local_total_internal_reflection": phase}
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
