import pytest

from ml.sim.run_detector_eval import CONFIG, dataset, operating_metrics

REGRESSION_SEEDS = range(20_000, 20_036)
# Held-out rates from ml/reports/detectors.json. Use a third seed range and allow
# eight percentage points for sampling variation in the smaller regression sample.
MARGIN = 0.08
HELD_OUT = {
    "mirroring": (89 / 96, {
        "organic_convergence": 8 / 96,
        "chameleon_register": 3 / 96,
        "stable_consistent": 4 / 96,
        "noisy_short": 0,
        "high_chroma_volatile": 1 / 96,
    }),
    "velocity": (1.0, {
        "popular_calm": 3 / 96,
        "one_intense_partner": 0,
        "slow_churn": 0,
    }),
}
# These scenarios are ineligible by construction, so their FPR allowance is zero.
INELIGIBLE = {"noisy_short", "one_intense_partner", "slow_churn"}


@pytest.mark.parametrize("detector", HELD_OUT)
def test_detector_sim_regression(detector):
    _, _, threshold = CONFIG[detector]
    measured_recall, measured_fpr = HELD_OUT[detector]
    metrics = operating_metrics(dataset(detector, REGRESSION_SEEDS), threshold)
    assert metrics["recall"] >= measured_recall - MARGIN
    assert metrics["fpr_by_family"].keys() == measured_fpr.keys()
    for family, rate in metrics["fpr_by_family"].items():
        margin = 0 if family in INELIGIBLE else MARGIN
        assert rate <= measured_fpr[family] + margin, family


def test_detector_eval_imports_without_ml_extra():
    # CI's backend job installs only requirements-dev.txt; this module must stay importable without scikit-learn.
    import subprocess
    import sys
    from pathlib import Path

    code = "import sys; sys.modules['sklearn'] = None; import ml.sim.run_detector_eval"
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], check=True)
