"""Locate the data used by the visible archived plots."""

_SPHERE = "evidence/readme-results-9cd22e2/sphere/summary.json"
_MIXTURE = "evidence/wave-gh49-73/physical.npz"

# The archived file, its plot recipe, and the matching source artefacts. The run
# candidate supplies verified data in workspaces where the evidence ZIP omits it.
CATALOG_PLOTS = {
    "figures/primary-rainbow.png": ("primary", (_SPHERE,), None),
    "figures/secondary-rainbow.png": ("secondary", (_SPHERE,), None),
    "evidence/03-solar-evidence/comparison.png": ("solar", ("figure-data/solar-power.npz", "figure-data/solar-color.npz"), ("solar", "comparison.png")),
    "evidence/04-sampling-evidence/convergence.png": ("sampling", ("evidence/04-sampling-evidence/observables.csv",), None),
    "figures/cpu-cuda-benchmark.png": ("hpc", ("evidence/05-hpc-evidence/benchmarks.csv",), None),
    "figures/paper-benchmarks.png": ("paper-benchmark", ("evidence/05-hpc-evidence/benchmarks.csv", "evidence/06-surrogate-evidence/timings.csv"), None),
    "evidence/07-observer-scene-evidence/scene.png": ("scene-color", ("figure-data/scene-color.npz",), ("scene", "scene.png")),
    "evidence/07-observer-scene-evidence/power.png": ("scene-power", ("figure-data/scene-power.npz",), ("scene", "power.png")),
    "evidence/08-wave-evidence/wave_comparison.png": ("wave", ("figure-data/wave-curves.npz",), ("wave", "wave_comparison.png")),
    "evidence/08-wave-evidence/profiles.png": ("mixture", (_MIXTURE,), ("mixture", "profiles.png")),
    "evidence/08-wave-evidence/colors.png": ("mixture-color", ("figure-data/mixture-color.npz",), ("mixture", "colors.png")),
    "evidence/09-inverse-evidence/inversion.png": ("inverse", ("evidence/verification-legacy-inverse/profiles.npz",), None),
    "evidence/09-inverse-evidence/coverage.png": ("coverage", ("evidence/09-inverse-evidence/trials.csv",), None),
    "evidence/09-inverse-evidence/identifiability.png": ("joint", ("evidence/09-architecture-independent-review/joint/profiles.npz",), None),
    "evidence/mie-inverse-recheck/radius_residuals.png": ("mismatch", ("evidence/mie-inverse-recheck/angle_and_radius_profiles.npz", "evidence/mie-inverse-recheck/minimum_tracking.csv"), None),
    "evidence/mie-template-comparison-fine/template_residuals.png": ("templates", ("evidence/mie-template-comparison-fine/paired_fits.npz",), None),
    "evidence/mie-laser-linewidth-verified/linewidth_residuals.png": ("linewidth", ("evidence/mie-laser-linewidth-verified/linewidth_fits.npz", "evidence/mie-laser-linewidth-verified/noise_comparison.csv", "evidence/mie-laser-linewidth-verified/linewidth_diagnostics.csv"), None),
    "evidence/mie-linewidth-transition-verified/linewidth_transition.png": ("transition", ("evidence/mie-linewidth-transition-verified/full_scan_profiles.npz", "evidence/mie-linewidth-transition-verified/paired_rmse.csv"), None),
    "figures/workspace-single-drop.png": ("single-drop", (_SPHERE,), None),
}

CHINESE_ARCHIVED_IMAGES = {
    "figures/spheroid-ray-paths.png": "figures/spheroid-ray-paths-zh.png",
}

RUN_PLOTS = {
    ("solar", "comparison.png"): ("solar", ("power.npz", "color.npz")),
    ("sampling", "convergence.png"): ("sampling", ("observables.csv",)),
    ("hpc", "benchmarks.png"): ("hpc", ("benchmarks.csv",)),
    ("scene", "scene.png"): ("scene-color", ("display_rgb.npz",)),
    ("scene", "power.png"): ("scene-power", ("physical.npz",)),
    ("wave", "wave_comparison.png"): ("wave", ("wave_curves.npz",)),
    ("mixture", "profiles.png"): ("mixture", ("physical.npz",)),
    ("mixture", "colors.png"): ("mixture-color", ("display_rgb.npz",)),
    ("spheroid-shape", "rainbow_orders_3d.png"): ("spheroid", ("summary.json", "far_field.npz")),
    ("inverse", "inversion.png"): ("inverse", ("profiles.npz",)),
    ("inverse", "coverage.png"): ("coverage", ("trials.csv",)),
    ("joint", "identifiability.png"): ("joint", ("profiles.npz",)),
    ("calibration-bias", "calibration_bias.png"): ("calibration", ("calibration_metrics.csv", "profiles.npz")),
    ("radius-scan", "fit/inversion.png"): ("radius-scan", ("fit/fit.npz",)),
    ("radius-scan", "inversion.png"): ("radius-scan", ("fit.npz",)),
    ("scan-compare", "model_comparison.png"): ("scan-compare", ("profiles.npz",)),
    ("mie-inversion", "radius_residuals.png"): ("mismatch", ("angle_and_radius_profiles.npz", "minimum_tracking.csv")),
    ("mie-inversion", "template_residuals.png"): ("templates", ("paired_fits.npz",)),
    ("mie-inversion", "linewidth_residuals.png"): ("linewidth", ("linewidth_fits.npz", "noise_comparison.csv", "linewidth_diagnostics.csv")),
    ("mie-inversion", "linewidth_transition.png"): ("transition", ("full_scan_profiles.npz", "paired_rmse.csv")),
}


def resolve_run_plot(record, name, artifact):
    spec = RUN_PLOTS.get((record["kind"], name))
    if spec is None:
        return None
    key, names = spec
    paths = {item["path"] for item in record["files"]}
    if key == "transition" and names[0] not in paths:
        names = ("transition_profiles.npz", names[1])
    if not paths.issuperset(names):
        return None
    return key, tuple(artifact(record["id"], file) for file in names)
