"""在共同角度和绝对强度口径下比较几何主虹、Airy 与 Debye。"""

import argparse
import platform
from pathlib import Path

import numpy as np

from .. import wave
from ..observables import angular
from ..output import write_csv, write_json
from ..provenance import source_hashes, source_revision
from ..references import sphere


RADII_UM = (100., 500., 1000.)
WAVELENGTH_NM = 650.
INDEX = 1.333
PROJECT_ORDER = 1
POLARIZATION = ("S", "P")
THETA_RANGE_DEG = (135., 146.)
COARSE_SAMPLES_PER_SIGMA = 100.
FINE_SUBDIVISIONS = 2
EXTENDED_CUTOFF_FACTOR = 8.
EXTENDED_CUTOFF_OFFSET = 20.
PEAK_COUNT = 4
PEAK_SEARCH_MARGIN_DEG = .1
PEAK_THETA_REFERENCE = {
    100.: (138.921359, 141.119661, 142.649998, 143.947128),
    500.: (138.267173, 139.023685, 139.554718, 140.007185),
}
LIMITS = {
    "complex_truncation_relative": 1e-6,
    "mesh_peak_displacement_over_sigma": .002,
    "independent_debye_peak_displacement_deg": .001,
    "airy_s_peak_displacement_deg": (.15, .03, .015),
    "airy_s_main_height_relative": (.03, .015, .01),
}


def _first_peaks(angles, intensity, geometric_point):
    from scipy.signal import find_peaks

    indices = find_peaks(intensity)[0]
    indices = indices[angles[indices] >= geometric_point-PEAK_SEARCH_MARGIN_DEG][:PEAK_COUNT]
    if len(indices) != PEAK_COUNT:
        raise FloatingPointError("主虹波动窗口内局部峰值不足")
    # 在峰的相邻三点对 log 强度做抛物线插值。
    left, center, right = np.log(np.maximum(intensity[indices[:, None]+[-1, 0, 1]], np.finfo(float).tiny)).T
    curvature = left-2.*center+right
    offset = .5*(left-right)/curvature
    resolution = angles[1]-angles[0]
    peaks = angles[indices]+offset*resolution
    heights = np.exp(center-.25*(left-right)*offset)
    return peaks, heights


def _geometric(theta, radius):
    theta_edges = (theta[:-1]+theta[1:])/2.
    step = theta[1]-theta[0]
    theta_edges = np.r_[theta[0]-step/2., theta_edges, theta[-1]+step/2.]
    edges = np.r_[0., 180.-theta_edges[::-1], 180.]
    masses = sphere.sphere_angular_power(INDEX, PROJECT_ORDER, edges)[1:-1]
    density = masses/angular.annulus_solid_angle(edges)[1:-1, None]
    return density[::-1]*np.pi*(radius*1e-6)**2


def _case(radius, i):
    center, scale, *_ = wave.airy_parameters(radius, WAVELENGTH_NM, INDEX)
    center_theta, sigma_deg = 180.-np.rad2deg(center), np.rad2deg(scale)
    start, stop = THETA_RANGE_DEG
    intervals = int(np.ceil((stop-start)/(sigma_deg/COARSE_SAMPLES_PER_SIGMA)))
    theta = np.linspace(start, stop, FINE_SUBDIVISIONS*intervals+1)
    x = wave.size_parameter(radius, WAVELENGTH_NM)
    ordinary = wave.primary_coefficients(x, INDEX)
    extended = int(np.ceil(x+EXTENDED_CUTOFF_FACTOR*x**(1./3.)+EXTENDED_CUTOFF_OFFSET))
    padded = wave.primary_coefficients(x, INDEX, extra_terms=extended-len(ordinary))
    ordinary_amplitude = wave.scattering_amplitudes(ordinary, 180.-theta)
    extended_amplitude = wave.scattering_amplitudes(padded, 180.-theta)
    truncation = abs(ordinary_amplitude-extended_amplitude).max(axis=0)/abs(extended_amplitude).max(axis=0)
    inverse_k = WAVELENGTH_NM*1e-9/(2*np.pi)
    cross_section = abs(extended_amplitude*inverse_k)**2/2.
    airy = wave.airy_primary(180.-theta, radius, WAVELENGTH_NM, INDEX)
    geometric = _geometric(theta, radius)
    rows, channels = [], {}
    for j, channel in enumerate(POLARIZATION):
        fine, main_heights = _first_peaks(theta, cross_section[:, j], center_theta)
        coarse, _ = _first_peaks(theta[::FINE_SUBDIVISIONS], cross_section[::FINE_SUBDIVISIONS, j], center_theta)
        approx, approx_heights = _first_peaks(theta, airy[:, j], center_theta)
        for peak_no, (d, a, c, ds, ap) in enumerate(zip(fine, approx, coarse, main_heights, approx_heights), start=1):
            reference = PEAK_THETA_REFERENCE.get(radius, (None,)*PEAK_COUNT)[peak_no-1] if j == 0 else None
            rows.append({"radius_um": radius, "channel": channel, "peak_number": peak_no,
                         "theta_debye_deg": float(d), "theta_airy_deg": float(a), "theta_coarse_deg": float(c),
                         "theta_independent_deg": reference, "debye_cross_section_m2_sr": float(ds),
                         "airy_cross_section_m2_sr": float(ap)})
        channels[channel] = {
            "max_complex_cutoff_delta_over_peak": float(truncation[j]),
            "max_mesh_peak_delta_over_sigma": float(abs(fine-coarse).max()/sigma_deg),
            "max_airy_peak_offset_deg": float(abs(fine-approx).max()),
            "airy_to_debye_first_peak_height_ratio": float(approx_heights[0]/main_heights[0]),
            "spacing_debye_deg": np.diff(fine).tolist(), "spacing_airy_deg": np.diff(approx).tolist(),
        }
        if j == 0 and radius in PEAK_THETA_REFERENCE:
            channels[channel]["max_independent_debye_peak_delta_deg"] = float(abs(fine-PEAK_THETA_REFERENCE[radius]).max())
    s = channels["S"]
    passed = (truncation.max() <= LIMITS["complex_truncation_relative"]
              and max(v["max_mesh_peak_delta_over_sigma"] for v in channels.values())
              <= LIMITS["mesh_peak_displacement_over_sigma"]
              and s.get("max_independent_debye_peak_delta_deg", 0.) <= LIMITS["independent_debye_peak_displacement_deg"]
              and s["max_airy_peak_offset_deg"] <= LIMITS["airy_s_peak_displacement_deg"][i]
              and abs(s["airy_to_debye_first_peak_height_ratio"]-1.) <= LIMITS["airy_s_main_height_relative"][i])
    data = {"theta_deg": theta, "rho_deg": 180.-theta, "debye_amplitude": extended_amplitude,
            "ordinary_amplitude": ordinary_amplitude, "coefficients": padded, "ordinary_coefficients": ordinary,
            "geometric_m2_sr": geometric, "debye_m2_sr": cross_section, "airy_m2_sr": airy}
    metadata = {"radius_um": radius, "size_parameter": x, "geometric_theta_deg": float(center_theta),
                "airy_sigma_deg": float(sigma_deg), "ordinary_multipoles": len(ordinary), "padded_multipoles": len(padded),
                "extended_extra_multipoles": len(padded)-len(ordinary),
                "fine_theta_range_deg": theta[[0, -1]].tolist(), "fine_angle_nodes": len(theta),
                "coarse_angle_intervals": intervals, "fine_angle_step_deg": float(theta[1]-theta[0]),
                "channels": channels, "passed": bool(passed)}
    return data, rows, metadata


def _figure(output, series, metadata):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10., 9.), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(RADII_UM), 2)
    for i, (data, case) in enumerate(zip(series, metadata)):
        center_theta, scale = case["geometric_theta_deg"], case["airy_sigma_deg"]
        for j, ax in enumerate(axes[i]):
            theta = data["theta_deg"]
            ax.plot(theta, data["geometric_m2_sr"][:, j], label="Geometric bins", color="#778597", lw=1., alpha=.7)
            ax.plot(theta, data["debye_m2_sr"][:, j], label="Debye", color="#20395a", lw=1.55)
            ax.plot(theta, data["airy_m2_sr"][:, j], label="Airy", color="#bc684c", lw=1.15, ls="--")
            ax.axvline(center_theta, color="#777777", ls=":", lw=.8)
            ax.set(xlim=(max(theta[0], center_theta-2.*scale), min(theta[-1], center_theta+11.*scale)),
                   ylim=(0., 1.13*data["debye_m2_sr"][:, j].max()),
                   title=f"{case['radius_um']:g} µm · {'SP'[j]} polarization", ylabel="dσ/dΩ (m²/sr)")
            ax.grid(lw=.4, alpha=.22)
    for ax in axes[-1]:
        ax.set_xlabel("Scattering angle θ (deg)")
    axes[0, 0].legend(loc="upper right", frameon=False)
    figure.savefig(output, dpi=145)


def run(output):
    from scipy import __version__ as scipy_version

    if output.exists():
        raise FileExistsError(output)
    git = source_revision()
    series, peaks, metadata = [], [], []
    for i, radius in enumerate(RADII_UM):
        print(f"08 球滴一次内反射 {radius:g} μm", flush=True)
        data, rows, case = _case(radius, i)
        series.append(data)
        peaks.extend(rows)
        metadata.append(case)
    output.mkdir(parents=True, exist_ok=False)
    raw = {f"a{radius:g}_{key}": value for radius, data in zip(RADII_UM, series) for key, value in data.items()}
    np.savez_compressed(output/"wave_curves.npz", **raw)
    write_csv(output/"peaks.csv", peaks)
    _figure(output/"wave_comparison.png", series, metadata)
    passed = all(case["passed"] for case in metadata)
    write_json(output/"summary.json", {"schema_version": 1, "git_head_at_run": git, "passed": passed,
               "source_files_sha256": source_hashes(__file__, wave.__file__, sphere.__file__, angular.__file__),
               "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy_version},
               "inputs": {"relative_index": INDEX, "wavelength_nm": WAVELENGTH_NM, "external_index": 1.,
                          "project_order": PROJECT_ORDER, "debye_order": PROJECT_ORDER+1,
                          "polarization": list(POLARIZATION)},
               "validation_grid": {"theta_range_deg": list(THETA_RANGE_DEG),
                                   "coarse_intervals": "ceil((theta_max - theta_min) / (airy_sigma_deg / coarse_samples_per_sigma))",
                                   "coarse_samples_per_sigma": COARSE_SAMPLES_PER_SIGMA,
                                   "fine_nodes": "fine_subdivisions * coarse_intervals + 1",
                                   "fine_subdivisions": FINE_SUBDIVISIONS,
                                   "extended_multipoles": "ceil(x + factor * x**(1/3) + offset)",
                                   "factor": EXTENDED_CUTOFF_FACTOR, "offset": EXTENDED_CUTOFF_OFFSET,
                                   "peak_count": PEAK_COUNT, "peak_search_margin_deg": PEAK_SEARCH_MARGIN_DEG},
               "quantity": "Differential scattering cross section for unit total unpolarized irradiance (m²/sr), per S/P channel",
               "model_sources": {"debye": wave.DEBYE_SOURCE, "airy_and_peak_figures": wave.AIRY_SOURCE},
               "independent_peaks_theta_deg": PEAK_THETA_REFERENCE, "limits": LIMITS, "cases": metadata})
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    raise SystemExit(0 if run(parser.parse_args().out) else 1)


if __name__ == "__main__":
    main()
