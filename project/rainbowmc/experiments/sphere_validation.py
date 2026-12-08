"""比较独立球形理论与三维追迹，生成 1–13 级的验收报告。"""

import numpy as np

from ..conditions import VALIDATED_ORDER_LIMIT
from ..observables.far_field import collect
from ..output import write_csv, write_summary
from ..references.sphere import deviation_from_cos, folded_rainbow_angle, sphere_angular_power, sphere_path_power, stationary_cos
from ..raytrace.sphere import exit_angles, incidence_frame, trace


CASES = ((4/3, (0., 0., 1.)), (1.30, (2., -.7, 3.)), (1.40, (-1., 2., .5)))
SAMPLE_COUNTS = (32_768, 131_072, 524_288)
BIN_WIDTHS = (1., .5, .25)
REFERENCE_LEVELS = ((32, 40), (64, 48), (128, 56))  # 积分阶数、二分次数
CHANNELS = ("S", "P", "total")
TOLERANCES = {"angle_deg": 1e-8, "geometry": 1e-12, "closure": 1e-12,
              "power_absolute": 5e-12, "power_relative": 1e-9,
              "radial_l1": .001, "azimuth_l1": .002, "reference_budget_fraction": .1}


def _with_total(power):
    return np.concatenate((power, power.sum(axis=-1, keepdims=True)), axis=-1)


def _power_limit(reference):
    return TOLERANCES["power_absolute"] + TOLERANCES["power_relative"] * np.abs(reference)


def _angle_checks(case, m, direction):
    orders = np.arange(1, VALIDATED_ORDER_LIMIT + 1)
    x_star = stationary_cos(m, orders)
    near = x_star[:, None] + np.array([-1e-4, 0., 1e-4])
    area = np.r_[np.linspace(0., 1., 1024, endpoint=False),
                 1. - np.geomspace(2**-53, 1e-3, 32), 1. - near.ravel()**2]
    azimuth = np.linspace(0., 2*np.pi, len(area), endpoint=False)
    frame = incidence_frame(direction)
    x = np.sqrt(1. - area)
    checks = []
    max_geometry = 0.
    max_closure = 0.
    for event in trace(area, azimuth, m, direction=direction, max_order=VALIDATED_ORDER_LIMIT):
        n1, n2 = (1., m) if event.order is None else (m, 1.)
        k, reflection, transmission = event.incoming.direction, event.reflected.direction, event.transmitted.direction
        normal = event.outward_normal
        residuals = [np.linalg.norm(event.point, axis=-1) - 1., np.linalg.norm(reflection, axis=-1) - 1.,
                     np.linalg.norm(transmission, axis=-1) - 1., np.sum((k + reflection)*normal, axis=-1),
                     np.cross(reflection - k, normal),
                     n1*np.cross(k, normal) - n2*np.cross(transmission, normal)]
        max_geometry = max(max_geometry, *(float(np.max(np.abs(r))) for r in residuals))
        balance = event.incoming.power_sp - event.reflected.power_sp - event.transmitted.power_sp
        max_closure = max(max_closure, float(np.max(np.abs(balance))))
        if not event.order:
            continue
        p = event.order
        actual = exit_angles(transmission, frame)[0]
        expected = folded_rainbow_angle(deviation_from_cos(m, p, x))
        local = actual[-3*len(orders):].reshape(-1, 3)[p-1]
        local_ref = expected[-3*len(orders):].reshape(-1, 3)[p-1]
        stationary = float(folded_rainbow_angle(deviation_from_cos(m, p, x_star[p-1])))
        angle_error = float(np.max(np.abs(actual - expected)))
        caustic_error = abs(float(local[1]) - stationary)
        offsets = local[[0, 2]] - local[1]
        expected_offsets = local_ref[[0, 2]] - local_ref[1]
        limit = TOLERANCES["angle_deg"]
        local_ok = bool(np.all(np.where(np.abs(expected_offsets) > 2*limit,
                                        np.sign(offsets) == np.sign(expected_offsets),
                                        np.abs(offsets - expected_offsets) <= 2*limit)))
        checks.append({"case": case, "order": p, "reference_caustic_deg": stationary,
                       "traced_caustic_deg": float(local[1]), "caustic_abs_error_deg": caustic_error,
                       "max_ray_abs_error_deg": angle_error, "local_shape_passed": local_ok,
                       "left_offset_deg": float(offsets[0]), "right_offset_deg": float(offsets[1]),
                       "reference_left_offset_deg": float(expected_offsets[0]),
                       "reference_right_offset_deg": float(expected_offsets[1]),
                       "angle_tolerance_deg": limit, "passed": max(angle_error, caustic_error) <= limit and local_ok})
    return checks, max_geometry, max_closure


def _reference(m, edges):
    order = VALIDATED_ORDER_LIMIT
    def angular_suite(degree, steps):
        return np.array([sphere_angular_power(m, p, edges, degree=degree, root_steps=steps)
                         for p in range(1, order+1)])

    powers = [sphere_path_power(m, order, degree) for degree, _ in REFERENCE_LEVELS]
    spectra = [angular_suite(degree, steps) for degree, steps in REFERENCE_LEVELS]
    power = _with_total(powers[-1])
    degree, root_steps = REFERENCE_LEVELS[-1]
    lower_degree, lower_steps = REFERENCE_LEVELS[-2]
    quadrature_delta = np.abs(_with_total(spectra[-1] - angular_suite(lower_degree, root_steps))).sum(axis=1) / power[2:-1]
    root_delta = np.abs(_with_total(spectra[-1] - angular_suite(degree, lower_steps))).sum(axis=1) / power[2:-1]
    power_delta = np.abs(_with_total(powers[-1] - powers[-2]))
    bin_closure = np.abs(_with_total(spectra[-1].sum(axis=1) - powers[-1][2:-1]))
    factor = TOLERANCES["reference_budget_fraction"]
    closure = np.max(np.abs(powers[-1].sum(axis=0) - .5))
    report = {"levels": [{"gauss_degree": d, "root_steps": s} for d, s in REFERENCE_LEVELS],
              "successive_max_power_deltas": [float(np.abs(_with_total(b-a)).max()) for a, b in zip(powers, powers[1:])],
              "successive_max_bin_l1_deltas": [float((np.abs(_with_total(b-a)).sum(axis=1) / power[2:-1]).max())
                                               for a, b in zip(spectra, spectra[1:])],
              "max_power_error_budget_ratio": float((power_delta / _power_limit(power)).max()),
              "max_bin_closure_budget_ratio": float((bin_closure / _power_limit(power[2:-1])).max()),
              "max_radial_l1_delta_from_quadrature": float(quadrature_delta.max()),
              "max_radial_l1_delta_from_root": float(root_delta.max()), "sp_closure": float(closure),
              "passed": bool(np.all(power_delta <= factor*_power_limit(power))
                             and np.all(bin_closure <= factor*_power_limit(power[2:-1]))
                             and (quadrature_delta + root_delta).max() <= factor*TOLERANCES["radial_l1"]
                             and closure <= factor*TOLERANCES["closure"])}
    return powers[-1], spectra[-1], report


def _case(case, m, direction, counts, edges):
    reference_power, reference_radial, reference_report = _reference(m, edges)
    reference_full = _with_total(reference_power)
    angle_rows, geometry, event_closure = _angle_checks(case, m, direction)
    power_rows, spectrum_rows, radial_by_count, phi_by_count, power_by_count = [], [], [], [], []
    sample_checks = []
    for count in counts:
        summary, field, _ = collect(m, direction, count, max_order=VALIDATED_ORDER_LIMIT, rho_edges=edges)
        paths = (*field["paths"], "residual")
        traced_power = np.vstack((field["path_power_sp"], field["residual_power_sp"]))
        traced_radial = field["radial_power_sp"][2:]
        traced_phi = field["power_sp"][2:].sum(axis=1)
        radial_by_count.append(traced_radial)
        phi_by_count.append(traced_phi)
        power_by_count.append(traced_power)
        high_resolution = count == counts[-1]
        for name, observed, expected in zip(paths, _with_total(traced_power), reference_full):
            for channel, a, b, limit in zip(CHANNELS, observed, expected, _power_limit(expected)):
                delta = abs(a - b)
                power_rows.append({"case": case, "rays": count, "path": name, "channel": channel,
                                   "trace_power": float(a), "reference_power": float(b), "abs_error": float(delta),
                                   "relative_error": float(delta/b) if b > 0 else "", "tolerance": float(limit),
                                   "required": high_resolution, "within_tolerance": bool(delta <= limit)})

        order_power = reference_full[2:-1]
        phi_error = np.abs(_with_total(traced_phi) - order_power[:, None, :]/traced_phi.shape[1]).sum(axis=1) / order_power
        for width in BIN_WIDTHS:
            factor = round(width / BIN_WIDTHS[-1])
            delta = _with_total(traced_radial - reference_radial).reshape(VALIDATED_ORDER_LIMIT, -1, factor, 3).sum(axis=2)
            l1 = np.abs(delta).sum(axis=1) / order_power
            peak = (edges[::factor][1:] + edges[::factor][:-1]) / 2
            modes = traced_radial.sum(axis=-1).reshape(VALIDATED_ORDER_LIMIT, -1, factor).sum(axis=2).argmax(axis=1)
            for p, (bin_delta, radial_error, azimuth_error, mode_idx) in enumerate(zip(delta, l1, phi_error, modes), 1):
                for column, channel in enumerate(CHANNELS):
                    spectrum_rows.append({"case": case, "rays": count, "bin_width_deg": width, "order": p,
                                          "channel": channel, "peak_total_bin_center_deg": float(peak[mode_idx]),
                                          "max_bin_abs_error": float(np.max(np.abs(bin_delta[:, column]))),
                                          "radial_l1": float(radial_error[column]), "azimuth_l1": float(azimuth_error[column]),
                                          "radial_tolerance": TOLERANCES["radial_l1"], "azimuth_tolerance": TOLERANCES["azimuth_l1"],
                                          "required": high_resolution and width == BIN_WIDTHS[-1],
                                          "within_tolerance": bool(radial_error[column] <= TOLERANCES["radial_l1"]
                                                                   and azimuth_error[column] <= TOLERANCES["azimuth_l1"])})
        sample_checks.append({"rays": count, **summary["errors"],
                              "passed": max(summary["errors"].values()) <= TOLERANCES["closure"]})

    convergence = []
    for width in BIN_WIDTHS:
        maxima = [max(r["radial_l1"] for r in spectrum_rows if r["rays"] == n and r["bin_width_deg"] == width)
                  for n in counts]
        convergence.append({"bin_width_deg": width, "max_radial_l1_by_count": maxima, "passed": maxima[-1] < maxima[0]})
    report = {"case": case, "m": m, "incidence_direction": list(direction), "reference": reference_report,
              "max_geometry_residual": geometry, "max_interface_sp_closure": event_closure,
              "sample_checks": sample_checks, "convergence": convergence,
              "tail_power_trace_sp": power_by_count[-1][-1].tolist(), "tail_power_reference_sp": reference_power[-1].tolist(),
              "passed": (reference_report["passed"] and all(r["passed"] for r in [*angle_rows, *sample_checks, *convergence])
                         and all(r["within_tolerance"] for r in [*power_rows, *spectrum_rows] if r["required"])
                         and geometry <= TOLERANCES["geometry"] and event_closure <= TOLERANCES["closure"])}
    data = {"traced_radial_sp": radial_by_count, "reference_radial_sp": reference_radial,
            "traced_azimuth_sp": phi_by_count, "traced_path_sp": power_by_count, "reference_path_sp": reference_power}
    metadata = {"sampling": summary["sampling"]["rule"], "azimuth_edges_deg": field["azimuth_edges_deg"]}
    return report, angle_rows, power_rows, spectrum_rows, data, metadata


def run(output):
    if output.exists():
        raise FileExistsError(f"输出目录已存在：{output}")
    edges = np.linspace(0., 180., round(180. / BIN_WIDTHS[-1]) + 1)
    reports, angles, powers, spectra, result = [], [], [], [], []
    for index, (m, direction) in enumerate(CASES, 1):
        report, angle_rows, power_rows, spectrum_rows, data, metadata = _case(index, m, direction, SAMPLE_COUNTS, edges)
        reports.append(report)
        angles.extend(angle_rows)
        powers.extend(power_rows)
        spectra.extend(spectrum_rows)
        result.append(data)
    summary = {"schema_version": 1, "passed": all(r["passed"] for r in reports),
               "max_order": VALIDATED_ORDER_LIMIT, "tail_internal_reflections": VALIDATED_ORDER_LIMIT + 1,
               "sample_counts": list(SAMPLE_COUNTS), "sampling": metadata["sampling"],
               "bin_widths_deg": list(BIN_WIDTHS), "tolerances": TOLERANCES, "cases": reports}
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "angles.csv", angles)
    write_csv(output / "power.csv", powers)
    write_csv(output / "convergence.csv", spectra)
    np.savez_compressed(output / "spectra.npz", rho_edges_deg=edges, azimuth_edges_deg=metadata["azimuth_edges_deg"],
                        channels=["S", "P"], sample_counts=SAMPLE_COUNTS, orders=np.arange(1, VALIDATED_ORDER_LIMIT+1),
                        paths=list(dict.fromkeys(r["path"] for r in powers)),
                        **{key: np.stack([row[key] for row in result]) for key in result[0]})
    write_summary(output, summary)
    return summary["passed"]
