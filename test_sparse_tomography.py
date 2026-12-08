from pathlib import Path

import pytest
from matplotlib.axes import Axes

import sparse_tomography
from sparse_tomography import MethodMetrics, format_panel_title, run_benchmark


def test_physics_gate_catches_defect_erasure(tmp_path: Path) -> None:
    metrics = {m.name: m for m in run_benchmark(tmp_path)}
    learned = metrics["Learned prior (no gate)"]
    tv = metrics["TV inversion"]
    gated = metrics["Learned + physics gate"]

    # Learned prior misses the out-of-distribution micro-defect and fails measurement consistency
    assert not learned.physics_gate_passed
    assert learned.defect_recovery < tv.defect_recovery

    # Both physics-consistent solvers pass the measurement residual gate and recover the defect
    assert tv.physics_gate_passed
    assert gated.physics_gate_passed
    assert gated.defect_recovery > 0.75
    assert (tmp_path / "tomography_comparison.png").exists()


def test_format_panel_title_reflects_physics_gate_status() -> None:
    passed = MethodMetrics("TV inversion", 29.21, 0.939, 0.019, True)
    failed = MethodMetrics("TV inversion", 29.21, 0.939, 0.052, False)

    assert format_panel_title("TV inversion", passed) == "TV inversion\nPSNR 29.21 dB\nres 0.019 (PASS)"
    assert format_panel_title("TV inversion", failed) == "TV inversion\nPSNR 29.21 dB\nres 0.052 (FAIL)"
    assert format_panel_title("FBP", failed, include_gate=False) == "FBP\nPSNR 29.21 dB\nres 0.052"


def test_run_benchmark_panel_titles_follow_physics_gate_passed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_evaluate = sparse_tomography.evaluate_method
    original_set_title = Axes.set_title
    recorded_titles: list[str] = []

    def inverted_evaluate(*args: object, **kwargs: object) -> MethodMetrics:
        result = original_evaluate(*args, **kwargs)
        return MethodMetrics(
            name=result.name,
            psnr_db=result.psnr_db,
            defect_recovery=result.defect_recovery,
            measurement_residual_rel=result.measurement_residual_rel,
            physics_gate_passed=not result.physics_gate_passed,
        )

    def capture_set_title(self: Axes, label: str, *args: object, **kwargs: object) -> object:
        recorded_titles.append(label)
        return original_set_title(self, label, *args, **kwargs)

    monkeypatch.setattr(sparse_tomography, "evaluate_method", inverted_evaluate)
    monkeypatch.setattr(Axes, "set_title", capture_set_title)

    metrics = run_benchmark(tmp_path)
    assert metrics[1].physics_gate_passed is True
    assert metrics[2].physics_gate_passed is False
    assert metrics[3].physics_gate_passed is False

    assert len(recorded_titles) == 5
    assert recorded_titles[0] == "Ground truth\n(with micro-defect)"
    assert recorded_titles[1].startswith("FBP\n")
    assert "(PASS)" not in recorded_titles[1] and "(FAIL)" not in recorded_titles[1]
    assert recorded_titles[2].startswith("Learned prior\n") and recorded_titles[2].endswith("(PASS)")
    assert recorded_titles[3].startswith("TV inversion\n") and recorded_titles[3].endswith("(FAIL)")
    assert recorded_titles[4].startswith("Learned + gate\n") and recorded_titles[4].endswith("(FAIL)")
