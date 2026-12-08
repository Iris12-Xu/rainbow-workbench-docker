"""用对数半径分段积分独立复核宽带雨滴混合的细角谱。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

import numpy as np

from .. import dispersion, solar_spectrum, wave
from ..output import write_summary
from ..provenance import source_hashes, source_revision
from . import wave_mixtures as mixture


def _log_normal_rule(median, sigma, degree, limit):
    nodes, legendre_weights = np.polynomial.legendre.leggauss(degree)
    centers = np.arange(-limit, limit, dtype=float) + .5
    coordinates = (centers[:, None] + nodes / 2.).ravel()
    weights = np.tile(legendre_weights, len(centers)) * np.exp(-.5 * coordinates**2)
    return median * np.exp(np.log(sigma) * coordinates), weights / weights.sum()


def _wavelength(args):
    wavelength, index, radius_rules, angles, angular_weights = args
    return [mixture._weighted_cross_sections([wavelength], [index], radii, weights, angles, angular_weights)[0]
            for radii, weights in radius_rules]


def run(output, solar, hermite_run, workers):
    if output.exists():
        raise FileExistsError(output)
    if workers < 1:
        raise ValueError("工作进程数须至少为 1")
    start = perf_counter()
    name, median, sigma = next(model for model in mixture.MODELS if model[0] == "rain_lognormal")
    degrees, limits = (6, 10), (6, 7)
    rules = [_log_normal_rule(median, sigma, degree, limit) for degree, limit in zip(degrees, limits)]
    source_wave, source_values, solar_record = solar_spectrum.read_g173(solar)
    wavelengths = mixture.WAVELENGTH_NM
    weights, incident_power = solar_spectrum.irradiance_weights(wavelengths, source_wave, source_values)
    edges = mixture.RHO_EDGES_DEG
    angular_degree = mixture.ANGULAR_DEGREES[0]
    angles, angular_weights, omega = mixture._annular_quadrature(edges, angular_degree)
    tasks = [(wavelength, index, rules, angles, angular_weights)
             for wavelength, index in zip(wavelengths, dispersion.water_refractive_index(wavelengths))]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        spectra = np.asarray(list(executor.map(_wavelength, tasks))).swapaxes(0, 1)
    broadband = np.einsum("tlbp,l->tbp", spectra, weights * incident_power)

    with np.load(hermite_run, allow_pickle=False) as data:
        for key, array in (("rho_edges_deg", edges), ("wavelength_nm", wavelengths),
                           ("node_irradiance_w_m2", weights * incident_power)):
            np.testing.assert_array_equal(data[key], array)
        prefix = f"{name}_gh"
        suffix = "_broadband_sp_w_per_sr"
        key, = (key for key in data.files if key.startswith(prefix) and key.endswith(suffix))
        hermite_degree = int(key.removeprefix(prefix).removesuffix(suffix))
        hermite = data[key]

    comparisons = {}
    for group in mixture.ANGULAR_GROUPS:
        binned = [mixture._binned_average(values.T, omega, group).T for values in (*broadband, hermite)]
        solid_angle = omega.reshape(-1, group).sum(axis=1)
        label = str(float(edges[group] - edges[0]))
        comparisons[label] = {
            "legendre_refinement": mixture._compare(binned[0], binned[1], solid_angle),
            "hermite_to_refined_legendre": mixture._compare(binned[2], binned[1], solid_angle),
        }

    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "physical.npz", rho_edges_deg=edges, solid_angle_sr=omega,
                        wavelength_nm=wavelengths, node_irradiance_w_m2=weights * incident_power,
                        coarse_radii_um=rules[0][0], coarse_weights=rules[0][1],
                        fine_radii_um=rules[1][0], fine_weights=rules[1][1],
                        legendre_nodal_sp_m2_per_sr=spectra, legendre_broadband_sp_w_per_sr=broadband,
                        hermite_broadband_sp_w_per_sr=hermite)
    with hermite_run.open("rb") as handle:
        hermite_digest = file_digest(handle, "sha256").hexdigest()
    write_summary(output, {
        "data_type": "numerical_model", "source_revision": source_revision(),
        "source_files_sha256": source_hashes(__file__, mixture.__file__, wave.__file__,
                                              dispersion.__file__, solar_spectrum.__file__),
        "elapsed_seconds": perf_counter() - start, "workers": workers, "solar": solar_record,
        "model": name, "median_radius_um": median, "geometric_sigma": sigma,
        "angular_quadrature_degree": angular_degree, "standard_normal_segment_width": 1.,
        "standard_normal_limits": limits, "gauss_legendre_degrees": degrees,
        "gauss_hermite_comparison_degree": hermite_degree, "gauss_hermite_input_sha256": hermite_digest,
        "broadband_l1_budget": mixture.MIXTURE_BROADBAND_L1_BUDGET, "comparisons_by_bin_width_deg": comparisons,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solar", type=Path, required=True)
    parser.add_argument("--hermite", type=Path, required=True, help="Gauss–Hermite 跑次的 physical.npz")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.out, args.solar, args.hermite, args.workers)


if __name__ == "__main__":
    main()
