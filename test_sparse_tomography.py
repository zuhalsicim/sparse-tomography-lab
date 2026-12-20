import json
from pathlib import Path

import numpy as np
import pytest
from matplotlib.axes import Axes

import consistency_audit
import sparse_tomography
from sparse_tomography import (
    MethodMetrics,
    build_radon_matrix,
    evaluate_method,
    format_panel_title,
    make_target_phantom_with_defect,
    run_benchmark,
)


def test_physics_gate_catches_defect_erasure(tmp_path: Path) -> None:
    metrics = {m.name: m for m in run_benchmark(tmp_path)}
    learned = metrics["Learned prior (no gate)"]
    tv = metrics["TV inversion"]
    gated = metrics["Learned + physics gate"]

    # Learned prior misses the out-of-distribution micro-defect and fails measurement consistency
    assert not learned.physics_gate_passed
    assert learned.defect_recovery < tv.defect_recovery

    # Both physics-consistent solvers pass the measurement residual gate and recover contrast
    assert tv.physics_gate_passed
    assert gated.physics_gate_passed
    assert gated.defect_recovery > learned.defect_recovery
    assert tv.defect_recovery > learned.defect_recovery + 0.2
    assert (tmp_path / "tomography_comparison.png").exists()


def test_defect_recovery_subtracts_surrounding_ring() -> None:
    """A bright ring changes the number; defect mean over true defect mean would not."""
    n = 11
    defect = np.zeros((n, n), dtype=bool)
    defect[4:7, 4:7] = True
    x_true = np.zeros((n, n))
    x_true[defect] = 4.0
    x_hat = x_true.copy()
    ring = sparse_tomography.surrounding_ring(defect)
    assert ring.any()
    assert not np.any(ring & defect)
    assert int(ring.sum()) < n * n - int(defect.sum())
    x_hat[ring] = 1.0

    metrics = evaluate_method(
        "known phantom",
        x_hat,
        x_true,
        defect,
        np.eye(n * n),
        x_true.ravel(),
        1.0,
    )
    without_ring = float(x_hat[defect].mean()) / float(x_true[defect].mean())
    with_ring = (float(x_hat[defect].mean()) - float(x_hat[ring].mean())) / float(x_true[defect].mean())
    assert without_ring == pytest.approx(1.0)
    assert with_ring == pytest.approx(0.75)
    assert metrics.defect_recovery == pytest.approx(round(with_ring, 3))
    assert metrics.defect_recovery != pytest.approx(without_ring)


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


def test_audit_exact_zero_residual_ground_truth_passes() -> None:
    A = build_radon_matrix(n=32, n_angles=12)
    x_true, _ = make_target_phantom_with_defect(n=32)
    y_clean = A @ x_true.ravel()

    result = consistency_audit.audit_reconstruction(
        "ground_truth",
        x_true,
        y_clean,
        A,
        max_sinogram_residual=1e-12,
        x_ref=x_true,
    )
    assert result.sinogram_residual_l2 == pytest.approx(0.0, abs=1e-14)
    assert result.sinogram_residual_rel == pytest.approx(0.0, abs=1e-14)
    assert result.sinogram_residual_max == pytest.approx(0.0, abs=1e-14)
    assert not result.data_consistency_violation
    assert not result.image_metrics_hide_violation
    assert result.psnr_db == pytest.approx(120.0)
    assert result.ssim == pytest.approx(1.0)
    assert result.rmse == pytest.approx(0.0)
    assert result.status == "PASS"
    assert result.null_space is not None
    assert result.null_space.delta_image_l2 == pytest.approx(0.0)
    assert not result.null_space.null_space_hallucination


def test_oversmoothed_reconstruction_flagged_and_cli_exits_nonzero(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = consistency_audit.main(
        ["--demo", "--case", "oversmoothed", "--max-sinogram-residual", "0.025", "--json"]
    )
    assert exit_code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert len(payload["results"]) == 1
    rec = payload["results"][0]
    assert rec["name"] == "oversmoothed"
    assert rec["psnr_db"] >= 22.0
    assert rec["sinogram_residual_rel"] > 0.025
    assert rec["data_consistency_violation"] is True
    assert rec["image_metrics_hide_violation"] is True
    assert rec["status"] == "FAIL_DATA_CONSISTENCY"

    gt_code = consistency_audit.main(
        [
            "--demo",
            "--case",
            "ground_truth",
            "--noise-std",
            "0.0",
            "--max-sinogram-residual",
            "1e-6",
            "--json",
        ]
    )
    assert gt_code == 0
    gt_payload = json.loads(capsys.readouterr().out)
    assert gt_payload["passed"] is True
    assert gt_payload["results"][0]["sinogram_residual_rel"] == pytest.approx(0.0, abs=1e-14)
    assert gt_payload["results"][0]["status"] == "PASS"


def test_null_space_diagnostic_separates_range_and_null_space_energy() -> None:
    n = 24
    A = build_radon_matrix(n=n, n_angles=8)
    subspace = consistency_audit.build_operator_subspace(A)
    x_true, _ = make_target_phantom_with_defect(n=n)
    y_clean = A @ x_true.ravel()
    assert subspace.null_dim > 0

    # Pure null-space artifact: zero sinogram residual change, 100% energy in ker(A)
    x_null = consistency_audit.make_null_space_hallucination(x_true, subspace, relative_l2=0.25)
    null_res = consistency_audit.audit_reconstruction(
        "pure_null",
        x_null,
        y_clean,
        A,
        max_sinogram_residual=1e-6,
        x_ref=x_true,
        subspace=subspace,
    )
    assert not null_res.data_consistency_violation
    assert null_res.sinogram_residual_rel < 1e-12
    assert null_res.status == "WARN_NULL_SPACE_HALLUCINATION"
    assert null_res.null_space is not None
    assert null_res.null_space.null_space_hallucination is True
    assert null_res.null_space.measured_energy_fraction == pytest.approx(0.0, abs=1e-12)
    assert null_res.null_space.null_space_energy_fraction == pytest.approx(1.0, abs=1e-12)
    assert null_res.null_space.projection_visibility < 1e-12

    # Pure measured-space perturbation along top right singular vector: 100% energy in row(A)
    unit_meas = subspace.row_basis[:, 0]
    scale = 0.25 * float(np.linalg.norm(x_true))
    x_meas = x_true + (scale * unit_meas).reshape(n, n)
    meas_res = consistency_audit.audit_reconstruction(
        "pure_measured",
        x_meas,
        y_clean,
        A,
        max_sinogram_residual=1e-3,
        x_ref=x_true,
        subspace=subspace,
    )
    assert meas_res.data_consistency_violation is True
    assert meas_res.status == "FAIL_DATA_CONSISTENCY"
    assert meas_res.null_space is not None
    assert meas_res.null_space.null_space_hallucination is False
    assert meas_res.null_space.measured_energy_fraction == pytest.approx(1.0, abs=1e-12)
    assert meas_res.null_space.null_space_energy_fraction == pytest.approx(0.0, abs=1e-12)
    assert meas_res.null_space.projection_visibility == pytest.approx(1.0, abs=1e-12)

    # Exact orthogonal 36% measured / 64% null-space mixture
    raw_null = (x_null - x_true).ravel()
    unit_null = raw_null / float(np.linalg.norm(raw_null))
    x_mix = x_true + (scale * (0.6 * unit_meas + 0.8 * unit_null)).reshape(n, n)
    mix_res = consistency_audit.audit_reconstruction(
        "mixed",
        x_mix,
        y_clean,
        A,
        max_sinogram_residual=1e-3,
        x_ref=x_true,
        subspace=subspace,
    )
    assert mix_res.null_space is not None
    assert mix_res.null_space.measured_energy_fraction == pytest.approx(0.36, abs=1e-12)
    assert mix_res.null_space.null_space_energy_fraction == pytest.approx(0.64, abs=1e-12)
    assert (
        mix_res.null_space.measured_energy_fraction + mix_res.null_space.null_space_energy_fraction
        == pytest.approx(1.0, abs=1e-12)
    )


def test_cli_json_file_audit_and_threshold_validation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    n = 16
    n_angles = 6
    A = build_radon_matrix(n=n, n_angles=n_angles)
    x_true, _ = make_target_phantom_with_defect(n=n)
    y_clean = A @ x_true.ravel()

    x_path = tmp_path / "recon.npy"
    y_path = tmp_path / "sino.npy"
    ref_path = tmp_path / "ref.npy"
    np.save(x_path, x_true)
    np.save(y_path, y_clean)
    np.save(ref_path, x_true)

    code_ok = consistency_audit.main(
        [
            "--reconstruction",
            str(x_path),
            "--sinogram",
            str(y_path),
            "--reference",
            str(ref_path),
            "--max-sinogram-residual",
            "0.01",
            "--json",
        ]
    )
    assert code_ok == 0
    file_report = json.loads(capsys.readouterr().out)
    assert file_report["grid"] == "16x16"
    assert file_report["angles"] == 6
    assert file_report["passed"] is True
    assert file_report["results"][0]["sinogram_residual_rel"] == pytest.approx(0.0, abs=1e-14)

    # Hallucination flag fails CLI only when --fail-on-hallucination is enabled
    code_warn = consistency_audit.main(
        [
            "--demo",
            "--case",
            "null_space_hallucination",
            "--n",
            "16",
            "--angles",
            "6",
            "--noise-std",
            "0.0",
            "--max-sinogram-residual",
            "1e-6",
            "--json",
        ]
    )
    assert code_warn == 0
    _ = capsys.readouterr()

    code_fail_halluc = consistency_audit.main(
        [
            "--demo",
            "--case",
            "null_space_hallucination",
            "--n",
            "16",
            "--angles",
            "6",
            "--noise-std",
            "0.0",
            "--max-sinogram-residual",
            "1e-6",
            "--fail-on-hallucination",
            "--json",
        ]
    )
    assert code_fail_halluc == 1
    _ = capsys.readouterr()

    # Threshold and input validation
    with pytest.raises(ValueError, match="max_sinogram_residual"):
        consistency_audit.audit_reconstruction("bad", x_true, y_clean, A, max_sinogram_residual=-0.1)
    with pytest.raises(ValueError, match="max_sinogram_residual"):
        consistency_audit.audit_reconstruction("bad", x_true, y_clean, A, max_sinogram_residual=float("nan"))
    with pytest.raises(ValueError, match="non-zero"):
        consistency_audit.audit_reconstruction("bad", x_true, np.zeros_like(y_clean), A)

    with pytest.raises(SystemExit) as exc_neg:
        consistency_audit.main(["--demo", "--max-sinogram-residual", "-0.05"])
    assert exc_neg.value.code == 2

    with pytest.raises(SystemExit) as exc_missing:
        consistency_audit.main(["--reconstruction", str(x_path)])
    assert exc_missing.value.code == 2


def test_audit_without_reference_only_checks_forward_model() -> None:
    A = build_radon_matrix(n=16, n_angles=6)
    x_true, _ = make_target_phantom_with_defect(n=16)
    y_clean = A @ x_true.ravel()
    perturbed = x_true * 0.8

    result = consistency_audit.audit_reconstruction(
        "no_ref",
        perturbed,
        y_clean,
        A,
        max_sinogram_residual=0.05,
        x_ref=None,
    )
    assert result.psnr_db is None
    assert result.ssim is None
    assert result.rmse is None
    assert result.null_space is None
    assert result.image_metrics_hide_violation is False
    assert result.sinogram_residual_rel == pytest.approx(0.2, abs=1e-12)
    assert result.data_consistency_violation is True
    assert result.status == "FAIL_DATA_CONSISTENCY"


def test_audit_rejects_non_finite_inputs_and_cli_fails(tmp_path: Path) -> None:
    A = build_radon_matrix(n=16, n_angles=6)
    x_true, _ = make_target_phantom_with_defect(n=16)
    y_clean = A @ x_true.ravel()

    x_nan = x_true.copy()
    x_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        consistency_audit.audit_reconstruction("nan_x", x_nan, y_clean, A, max_sinogram_residual=0.05)

    y_inf = y_clean.copy()
    y_inf[0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        consistency_audit.audit_reconstruction("inf_y", x_true, y_inf, A, max_sinogram_residual=0.05)

    x_path = tmp_path / "nan_recon.npy"
    y_path = tmp_path / "clean_sino.npy"
    np.save(x_path, x_nan)
    np.save(y_path, y_clean)
    with pytest.raises(SystemExit) as exc_nan:
        consistency_audit.main(
            ["--reconstruction", str(x_path), "--sinogram", str(y_path), "--max-sinogram-residual", "0.05", "--json"]
        )
    assert exc_nan.value.code == 2


def test_blank_reference_small_grid_and_flat_file_ssim(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Blank (all-zero) reference distinguishes zero error from null-space artifact
    n = 16
    A = build_radon_matrix(n=n, n_angles=6)
    subspace = consistency_audit.build_operator_subspace(A)
    x_zero = np.zeros((n, n), dtype=np.float64)
    y_nonzero = np.ones(A.shape[0], dtype=np.float64) * 0.1

    zero_diag = consistency_audit.compute_null_space_diagnostic(x_zero, x_zero, y_nonzero, subspace)
    assert zero_diag.delta_image_rel == 0.0
    assert zero_diag.null_space_hallucination is False

    seed = np.zeros((n, n), dtype=np.float64)
    seed[n // 2, n // 2] = 1.0
    null_vec = consistency_audit.project_onto_null_space(seed, subspace)
    null_vec = (0.5 / float(np.linalg.norm(null_vec))) * null_vec
    blank_artifact = consistency_audit.compute_null_space_diagnostic(null_vec, x_zero, y_nonzero, subspace)
    assert blank_artifact.delta_image_rel is None
    assert blank_artifact.null_space_energy_fraction == pytest.approx(1.0, abs=1e-12)
    assert blank_artifact.null_space_hallucination is True

    # 2. Small-grid null-space demo (n=8, angles=6) always finds sampled pixels
    small_code = consistency_audit.main(
        [
            "--demo",
            "--case",
            "null_space_hallucination",
            "--n",
            "8",
            "--angles",
            "6",
            "--noise-std",
            "0.0",
            "--max-sinogram-residual",
            "1e-6",
            "--json",
        ]
    )
    assert small_code == 0
    small_report = json.loads(capsys.readouterr().out)
    assert small_report["results"][0]["null_space"]["null_space_hallucination"] is True
    assert small_report["results"][0]["null_space"]["null_space_energy_fraction"] == pytest.approx(1.0, abs=1e-12)

    # 3. Flat 1D .npy reconstruction uses 2D spatial SSIM matching 2D input
    x_ref = np.zeros((n, n), dtype=np.float64)
    x_ref[:, : n // 2] = 1.0
    x_shifted = x_ref + 0.2
    y_ref = A @ x_ref.ravel()

    flat_path = tmp_path / "flat_recon.npy"
    sino_path = tmp_path / "ref_sino.npy"
    ref_path = tmp_path / "ref_2d.npy"
    np.save(flat_path, x_shifted.ravel())
    np.save(sino_path, y_ref)
    np.save(ref_path, x_ref)

    consistency_audit.main(
        [
            "--reconstruction",
            str(flat_path),
            "--sinogram",
            str(sino_path),
            "--reference",
            str(ref_path),
            "--max-sinogram-residual",
            "1.0",
            "--json",
        ]
    )
    flat_payload = json.loads(capsys.readouterr().out)
    expected_ssim = consistency_audit.compute_ssim(x_shifted, x_ref)
    assert flat_payload["results"][0]["ssim"] == pytest.approx(expected_ssim, abs=1e-12)


def test_evaluate_method_handles_nan_and_zero_sinogram_fail_closed() -> None:
    n = 8
    A = build_radon_matrix(n=n, n_angles=4)
    x_true, defect = make_target_phantom_with_defect(n=n)
    y = A @ x_true.ravel()

    x_nan = x_true.copy()
    x_nan[0, 0] = np.nan
    nan_metrics = evaluate_method("nan_recon", x_nan, x_true, defect, A, y, 0.05)
    assert nan_metrics.physics_gate_passed is False

    zero_sino_bad = evaluate_method("zero_sino", x_true, x_true, defect, A, np.zeros_like(y), 0.05)
    assert zero_sino_bad.physics_gate_passed is False
    assert np.isinf(zero_sino_bad.measurement_residual_rel)
