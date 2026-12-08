"""补齐线宽细扫，并独立复核接近判定边界的积分与搜索网格。"""

import argparse
from math import ceil, floor
from pathlib import Path

import numpy as np

from .. import inverse
from ..output import write_csv
from ..provenance import source_hashes, source_revision
from . import fit_mie_reference, laser_linewidth as spectral, laser_linewidth_transition as transition
from .fit_mie_reference import FWHM_DEG, TRUE_RADIUS_UM, _mie_templates
from .mie_artifacts import publish, read_arrays
from .inverse_radius import FIT_STEP, INDEX, RADIUS_KNOTS, THETA_DEG, WAVELENGTH_NM


def _resume_scan(data, logs, debye, mie, truth, samples):
    fitted = {}
    for index, width in enumerate(data["linewidth_fit_nm"]):
        estimates = data["estimates_um"][index]
        errors = estimates - TRUE_RADIUS_UM
        bootstrap_rmse = np.sqrt(np.mean(errors[:, samples, :]**2, axis=2))
        interval = np.quantile(bootstrap_rmse[:, :, 1] - bootstrap_rmse[:, :, 0], [.025, .975], axis=1).T
        fitted[width] = {"estimates": estimates, "rmse": np.sqrt(np.mean(errors**2, axis=1)), "interval": interval,
                         "clean_rss": data["global_rss"][index], "first_noisy_rss": data["first_noisy_rss"][index]}
    missing = np.setdiff1d(transition.WIDTHS_NM, data["linewidth_fit_nm"])
    for width in missing:
        print(f"补齐全半径搜索，线宽 {width:.3f} nm", flush=True)
        fitted[width] = transition._fit_width(width, data["radius_um"], logs, debye, mie, truth, data["noise"], samples)
    return fitted, missing


def run(partial_path, library_path, output):
    if output.exists():
        raise FileExistsError(output)
    data, input_digest = read_arrays(partial_path, ("linewidth_local_nm", "linewidth_fit_nm", "truth", "noise", "seed",
                                                    "snr", "local_radius_um", "mie_local_rss", "radius_um", "global_rss",
                                                    "first_noisy_rss", "estimates_um"))
    logs, mie, library_digest = spectral.load_library(library_path)

    physical_radii = np.exp(logs)
    knot_step = RADIUS_KNOTS[1] - RADIUS_KNOTS[0]
    knots = knot_step * np.arange(floor(physical_radii[0] / knot_step), ceil(physical_radii[-1] / knot_step) + 1)
    interpolation, _ = inverse.radius_template_interpolator(THETA_DEG, WAVELENGTH_NM, INDEX,
                                                             fwhm_values_deg=(FWHM_DEG,), knots_um=knots,
                                                             step_deg=FIT_STEP)
    debye = interpolation(physical_radii)[:, 0]
    widths = transition.WIDTHS_NM
    np.testing.assert_array_equal(widths, data["linewidth_local_nm"])
    truth = dict(zip(widths, data["truth"]))
    trials = data["seed"].shape[1]
    samples = np.random.default_rng(5418).integers(0, trials, size=(20_000, trials))
    fitted, missing = _resume_scan(data, logs, debye, mie, truth, samples)
    del debye

    print("将全局波长积分网格加密一倍", flush=True)
    fine_logs = np.linspace(logs[0], logs[-1], 2 * len(logs) - 1)
    np.testing.assert_allclose(fine_logs[::2], logs, rtol=0., atol=2e-15)
    fine_mie = np.empty((len(fine_logs), len(THETA_DEG)))
    fine_mie[::2] = mie
    del mie
    fine_mie[1::2] = _mie_templates(np.exp(fine_logs[1::2]), spectral.ANGLE_STEP_DEG, normalize=False)
    fine_debye = interpolation(np.exp(fine_logs))[:, 0]
    radii = data["radius_um"]
    fine_radii = np.linspace(radii[0], radii[-1], 2 * len(radii) - 1)
    audit_widths = (.175, .180, .185, .190, .285, .290, .295, .300, .355, .360, .400, .500)
    audit = {}
    for width in audit_widths:
        print(f"同时加密波长和半径网格，线宽 {width:.3f} nm", flush=True)
        audit[width] = transition._fit_width(width, fine_radii, fine_logs, fine_debye, fine_mie, truth,
                                            data["noise"], samples)
    local_audit_widths = np.array([.430, .435, .490, .495, .500])
    local_audit = transition._local_profiles(local_audit_widths, data["local_radius_um"], truth, divisor=8)

    output.mkdir(parents=True, exist_ok=False)
    prominence = np.array([transition._secondary_valleys(row)[0] for row in data["mie_local_rss"]])
    transition._draw(output, widths, data["local_radius_um"], data["mie_local_rss"], prominence, fitted, data["snr"])
    rows = []
    for width in widths:
        result, checked = fitted[width], audit.get(width)
        for index, snr in enumerate(data["snr"]):
            deb, full = result["rmse"][index]
            low, high = result["interval"][index]
            check_low, check_high = (None, None) if checked is None else checked["interval"][index]
            check_rmse = (None, None) if checked is None else checked["rmse"][index]
            rows.append({"linewidth_nm": width, "snr": int(snr), "debye_rmse_um": deb, "mie_rmse_um": full,
                         "mie_minus_debye_rmse_um": full - deb, "paired_ci_low_um": low, "paired_ci_high_um": high,
                         "fine_debye_rmse_um": check_rmse[0], "fine_mie_rmse_um": check_rmse[1],
                         "fine_spectral_and_radius_ci_low_um": check_low, "fine_spectral_and_radius_ci_high_um": check_high})
    write_csv(output / "paired_rmse.csv", rows)
    write_csv(output / "valley_refinement.csv", [
        {"linewidth_nm": width, "baseline_secondary_prominence": prominence[np.flatnonzero(widths == width).item()],
         "refined_secondary_prominence": transition._secondary_valleys(profile)[0]}
        for width, profile in zip(local_audit_widths, local_audit)
    ])
    np.savez_compressed(output / "full_scan_profiles.npz", linewidth_nm=widths,
                        local_radius_um=data["local_radius_um"], mie_local_rss=data["mie_local_rss"],
                        radius_um=radii, snr=data["snr"], seed=data["seed"], noise=data["noise"], truth=data["truth"],
                        global_rss=np.array([fitted[width]["clean_rss"] for width in widths]),
                        estimates_um=np.array([fitted[width]["estimates"] for width in widths]))
    states = np.array([transition._advantage(fitted[width]["interval"]) for width in widths])
    publish(output, "transition-audit", {"source_revision": source_revision(),
                           "source_files_sha256": source_hashes(__file__, transition.__file__, spectral.__file__,
                                                                fit_mie_reference.__file__, inverse.__file__),
                           "parent_scan_sha256": input_digest, "spectral_library_sha256": library_digest,
                           "paired_trials": int(trials), "filled_linewidths_nm": missing.tolist(),
                           "linewidth_check_nm": list(audit_widths), "fine_radius_step_um": .0025,
                           "fine_log_radius_quadrature_step": spectral.LOG_STEP / 2,
                           "advantage_state_transition_brackets_nm": {
                               str(snr): transition._brackets(widths, states[:, i]) for i, snr in enumerate(data["snr"])}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.input, args.library, args.out)


if __name__ == "__main__":
    main()
