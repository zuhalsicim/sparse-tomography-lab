"""Forward-model sinogram data-consistency and null-space hallucination audit.

Reuses the exact discrete parallel-beam Radon forward operator A from
``sparse_tomography.py`` to separate two failure modes in sparse-angle
tomography reconstructions:

1. Data-consistency violations: reconstructions whose image metrics (PSNR/SSIM)
   look clean while the projected sinogram ``A x_hat`` disagrees with the
   measured sinogram ``y`` beyond the allowed threshold.
2. Null-space hallucinations: image discrepancies ``delta = x_hat - x_ref`` that
   sit largely inside ``ker(A)``, changing the reconstructed image without
   producing a proportional change in the sparse projections ``A delta``.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from sparse_tomography import (
    build_radon_matrix,
    fit_in_distribution_learned_reconstructor,
    huber_tv_reconstruct,
    learned_reconstruct,
    make_target_phantom_with_defect,
)

DEMO_CASES = (
    "all",
    "ground_truth",
    "oversmoothed",
    "learned_prior",
    "null_space_hallucination",
    "tv_physics_gated",
)


@dataclass(frozen=True)
class OperatorSubspace:
    """Thin-SVD orthogonal decomposition of the discrete Radon forward matrix A."""

    A: np.ndarray
    row_basis: np.ndarray
    spectral_norm: float
    rank: int
    null_dim: int


@dataclass(frozen=True)
class NullSpaceDiagnostic:
    """Orthogonal decomposition of ``delta = x_hat - x_ref`` into row(A) and ker(A)."""

    delta_image_l2: float
    delta_image_rel: float | None
    delta_sinogram_l2: float
    delta_sinogram_rel: float
    measured_component_l2: float
    null_space_component_l2: float
    measured_energy_fraction: float
    null_space_energy_fraction: float
    projection_visibility: float
    null_space_hallucination: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize diagnostic metrics to a JSON-compatible dictionary."""
        return {
            "delta_image_l2": self.delta_image_l2,
            "delta_image_rel": self.delta_image_rel,
            "delta_sinogram_l2": self.delta_sinogram_l2,
            "delta_sinogram_rel": self.delta_sinogram_rel,
            "measured_component_l2": self.measured_component_l2,
            "null_space_component_l2": self.null_space_component_l2,
            "measured_energy_fraction": self.measured_energy_fraction,
            "null_space_energy_fraction": self.null_space_energy_fraction,
            "projection_visibility": self.projection_visibility,
            "null_space_hallucination": self.null_space_hallucination,
        }


@dataclass(frozen=True)
class AuditResult:
    """Forward-model sinogram residual and reference-based audit for one reconstruction."""

    name: str
    sinogram_residual_l2: float
    sinogram_residual_rel: float
    sinogram_residual_max: float
    max_sinogram_residual: float
    data_consistency_violation: bool
    psnr_db: float | None
    ssim: float | None
    rmse: float | None
    image_metrics_hide_violation: bool
    null_space: NullSpaceDiagnostic | None
    status: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize audit metrics to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "sinogram_residual_l2": self.sinogram_residual_l2,
            "sinogram_residual_rel": self.sinogram_residual_rel,
            "sinogram_residual_max": self.sinogram_residual_max,
            "max_sinogram_residual": self.max_sinogram_residual,
            "data_consistency_violation": self.data_consistency_violation,
            "psnr_db": self.psnr_db,
            "ssim": self.ssim,
            "rmse": self.rmse,
            "image_metrics_hide_violation": self.image_metrics_hide_violation,
            "null_space": None if self.null_space is None else self.null_space.to_dict(),
            "status": self.status,
        }


def _require_finite(arr: np.ndarray, label: str) -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} must contain only finite values.")


def build_operator_subspace(A: np.ndarray, rcond: float = 1e-10) -> OperatorSubspace:
    """Compute an orthonormal basis for the measured row space ``row(A) = ker(A)^perp``."""
    matrix = np.asarray(A, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("Forward operator A must be a non-empty 2D array.")
    _require_finite(matrix, "Forward operator A")
    if not math.isfinite(rcond) or rcond < 0.0:
        raise ValueError("rcond must be a finite non-negative float.")

    _u, singular_values, vt = np.linalg.svd(matrix, full_matrices=False)
    spectral_norm = float(singular_values[0]) if singular_values.size > 0 else 0.0
    if spectral_norm > 0.0:
        rank = int(np.sum(singular_values > rcond * spectral_norm))
    else:
        rank = 0
    row_basis = vt[:rank].T.copy()
    return OperatorSubspace(
        A=matrix,
        row_basis=row_basis,
        spectral_norm=spectral_norm,
        rank=rank,
        null_dim=int(matrix.shape[1] - rank),
    )


def project_onto_null_space(image: np.ndarray, subspace: OperatorSubspace) -> np.ndarray:
    """Project an image or flat vector orthogonally onto ``ker(A)``."""
    arr = np.asarray(image, dtype=np.float64)
    flat = arr.ravel()
    if flat.size != subspace.A.shape[1]:
        raise ValueError(
            f"Input size {flat.size} does not match operator column count {subspace.A.shape[1]}."
        )
    measured = subspace.row_basis @ (subspace.row_basis.T @ flat)
    return (flat - measured).reshape(arr.shape)


def compute_ssim(x_hat: np.ndarray, x_ref: np.ndarray, data_range: float = 1.0) -> float:
    """Compute structural similarity (SSIM) using Gaussian local statistics."""
    if not math.isfinite(data_range) or data_range <= 0.0:
        raise ValueError("data_range must be a finite positive float.")
    img1 = np.asarray(x_hat, dtype=np.float64)
    img2 = np.asarray(x_ref, dtype=np.float64)
    _require_finite(img1, "Reconstruction x_hat")
    _require_finite(img2, "Reference x_ref")
    if img1.shape != img2.shape:
        raise ValueError(f"Shape mismatch for SSIM: {img1.shape} vs {img2.shape}.")

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    if img1.ndim == 1:
        mu1 = float(np.mean(img1))
        mu2 = float(np.mean(img2))
        var1 = float(np.var(img1))
        var2 = float(np.var(img2))
        cov12 = float(np.mean((img1 - mu1) * (img2 - mu2)))
        num = (2.0 * mu1 * mu2 + c1) * (2.0 * cov12 + c2)
        den = (mu1 * mu1 + mu2 * mu2 + c1) * (var1 + var2 + c2)
        return float(num / den)

    mu1 = gaussian_filter(img1, sigma=1.5)
    mu2 = gaussian_filter(img2, sigma=1.5)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = np.maximum(gaussian_filter(img1 * img1, sigma=1.5) - mu1_sq, 0.0)
    sigma2_sq = np.maximum(gaussian_filter(img2 * img2, sigma=1.5) - mu2_sq, 0.0)
    sigma12 = gaussian_filter(img1 * img2, sigma=1.5) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return float(np.mean(num / den))


def compute_null_space_diagnostic(
    x_hat: np.ndarray,
    x_ref: np.ndarray,
    y: np.ndarray,
    subspace: OperatorSubspace,
    *,
    null_space_fraction_threshold: float = 0.85,
    min_hallucination_image_rel: float = 0.10,
) -> NullSpaceDiagnostic:
    """Measure how much of ``delta = x_hat - x_ref`` sits in ``row(A)`` vs ``ker(A)``."""
    x_hat_flat = np.asarray(x_hat, dtype=np.float64).ravel()
    x_ref_flat = np.asarray(x_ref, dtype=np.float64).ravel()
    y_flat = np.asarray(y, dtype=np.float64).ravel()
    _require_finite(x_hat_flat, "Reconstruction x_hat")
    _require_finite(x_ref_flat, "Reference x_ref")
    _require_finite(y_flat, "Measured sinogram y")

    y_l2 = float(np.linalg.norm(y_flat))
    if not math.isfinite(y_l2) or y_l2 <= 0.0:
        raise ValueError("Measured sinogram y must have finite non-zero L2 norm.")

    delta = x_hat_flat - x_ref_flat
    delta_l2 = float(np.linalg.norm(delta))
    ref_l2 = float(np.linalg.norm(x_ref_flat))
    if delta_l2 == 0.0:
        delta_image_rel: float | None = 0.0
    elif ref_l2 > 0.0:
        delta_image_rel = delta_l2 / ref_l2
    else:
        delta_image_rel = None

    delta_sino = subspace.A @ delta
    delta_sinogram_l2 = float(np.linalg.norm(delta_sino))
    delta_sinogram_rel = delta_sinogram_l2 / y_l2

    measured_vec = subspace.row_basis @ (subspace.row_basis.T @ delta)
    null_vec = delta - measured_vec
    measured_l2 = float(np.linalg.norm(measured_vec))
    null_l2 = float(np.linalg.norm(null_vec))

    if delta_l2 > 0.0:
        delta_sq = float(delta @ delta)
        measured_frac = float((measured_vec @ measured_vec) / delta_sq)
        null_frac = float((null_vec @ null_vec) / delta_sq)
        visibility = (
            delta_sinogram_l2 / (subspace.spectral_norm * delta_l2)
            if subspace.spectral_norm > 0.0
            else 0.0
        )
    else:
        measured_frac = 0.0
        null_frac = 0.0
        visibility = 0.0

    error_scale = delta_image_rel if delta_image_rel is not None else delta_l2
    hallucination_flag = bool(
        error_scale >= min_hallucination_image_rel and null_frac >= null_space_fraction_threshold
    )
    return NullSpaceDiagnostic(
        delta_image_l2=delta_l2,
        delta_image_rel=delta_image_rel,
        delta_sinogram_l2=delta_sinogram_l2,
        delta_sinogram_rel=delta_sinogram_rel,
        measured_component_l2=measured_l2,
        null_space_component_l2=null_l2,
        measured_energy_fraction=measured_frac,
        null_space_energy_fraction=null_frac,
        projection_visibility=visibility,
        null_space_hallucination=hallucination_flag,
    )


def audit_reconstruction(
    name: str,
    x_hat: np.ndarray,
    y: np.ndarray,
    A: np.ndarray,
    *,
    max_sinogram_residual: float = 0.03,
    x_ref: np.ndarray | None = None,
    subspace: OperatorSubspace | None = None,
    clean_psnr_db: float = 22.0,
    clean_ssim: float = 0.85,
    null_space_fraction_threshold: float = 0.85,
    min_hallucination_image_rel: float = 0.10,
) -> AuditResult:
    """Audit a reconstruction against the forward Radon operator ``A`` and optional reference."""
    if not math.isfinite(max_sinogram_residual) or max_sinogram_residual < 0.0:
        raise ValueError("max_sinogram_residual must be a finite non-negative float.")

    matrix = np.asarray(A, dtype=np.float64)
    x_hat_arr = np.asarray(x_hat, dtype=np.float64)
    y_flat = np.asarray(y, dtype=np.float64).ravel()

    if matrix.ndim != 2:
        raise ValueError("Forward operator A must be 2D.")
    _require_finite(matrix, "Forward operator A")
    _require_finite(x_hat_arr, "Reconstruction x_hat")
    _require_finite(y_flat, "Measured sinogram y")
    if x_hat_arr.size != matrix.shape[1]:
        raise ValueError(
            f"Reconstruction size {x_hat_arr.size} does not match A columns {matrix.shape[1]}."
        )
    if y_flat.size != matrix.shape[0]:
        raise ValueError(f"Sinogram size {y_flat.size} does not match A rows {matrix.shape[0]}.")

    y_l2 = float(np.linalg.norm(y_flat))
    if not math.isfinite(y_l2) or y_l2 <= 0.0:
        raise ValueError("Measured sinogram y must have finite non-zero L2 norm.")

    residual = matrix @ x_hat_arr.ravel() - y_flat
    res_l2 = float(np.linalg.norm(residual))
    res_rel = res_l2 / y_l2
    res_max = float(np.max(np.abs(residual)))
    if not (math.isfinite(res_l2) and math.isfinite(res_rel) and math.isfinite(res_max)):
        raise ValueError("Computed sinogram residual must be finite.")
    violation = bool(res_rel > max_sinogram_residual)

    psnr_db: float | None = None
    ssim: float | None = None
    rmse: float | None = None
    hides_violation = False
    null_diag: NullSpaceDiagnostic | None = None

    if x_ref is not None:
        x_ref_arr = np.asarray(x_ref, dtype=np.float64)
        _require_finite(x_ref_arr, "Reference x_ref")
        if x_ref_arr.shape != x_hat_arr.shape:
            if x_ref_arr.size != x_hat_arr.size:
                raise ValueError(
                    f"Reference size {x_ref_arr.size} does not match reconstruction size {x_hat_arr.size}."
                )
            x_ref_arr = x_ref_arr.reshape(x_hat_arr.shape)

        mse = float(np.mean((x_hat_arr - x_ref_arr) ** 2))
        rmse = float(np.sqrt(mse))
        psnr_db = float(10.0 * np.log10(1.0 / max(mse, 1e-12)))
        ssim = compute_ssim(x_hat_arr, x_ref_arr)
        hides_violation = bool(violation and (psnr_db >= clean_psnr_db or ssim >= clean_ssim))

        op_subspace = subspace if subspace is not None else build_operator_subspace(matrix)
        if op_subspace.A.shape != matrix.shape:
            raise ValueError("Precomputed subspace shape does not match operator A.")
        null_diag = compute_null_space_diagnostic(
            x_hat_arr,
            x_ref_arr,
            y_flat,
            op_subspace,
            null_space_fraction_threshold=null_space_fraction_threshold,
            min_hallucination_image_rel=min_hallucination_image_rel,
        )

    hallucinated = null_diag is not None and null_diag.null_space_hallucination
    if violation and hallucinated:
        status = "FAIL_CONSISTENCY_AND_HALLUCINATION"
    elif violation:
        status = "FAIL_DATA_CONSISTENCY"
    elif hallucinated:
        status = "WARN_NULL_SPACE_HALLUCINATION"
    else:
        status = "PASS"

    return AuditResult(
        name=name,
        sinogram_residual_l2=res_l2,
        sinogram_residual_rel=res_rel,
        sinogram_residual_max=res_max,
        max_sinogram_residual=float(max_sinogram_residual),
        data_consistency_violation=violation,
        psnr_db=psnr_db,
        ssim=ssim,
        rmse=rmse,
        image_metrics_hide_violation=hides_violation,
        null_space=null_diag,
        status=status,
    )


def make_null_space_hallucination(
    x_ref: np.ndarray,
    subspace: OperatorSubspace,
    *,
    relative_l2: float = 0.20,
) -> np.ndarray:
    """Inject a localized synthetic artifact projected strictly into ``ker(A)``."""
    if subspace.null_dim <= 0:
        raise ValueError("Forward operator has trivial null space for the selected grid.")

    n = x_ref.shape[0]
    yy, xx = np.mgrid[-1:1:complex(n), -1:1:complex(n)]
    radius = max(0.16, 1.5 * (2.0 / max(n - 1, 1)))
    localized_blob = (((xx + 0.24) ** 2 + (yy - 0.30) ** 2) <= (radius**2)).astype(np.float64)
    null_perturbation = project_onto_null_space(localized_blob, subspace)
    pert_norm = float(np.linalg.norm(null_perturbation))
    if pert_norm <= 1e-12:
        for idx in range(x_ref.size):
            seed = np.zeros(x_ref.size, dtype=np.float64)
            seed[idx] = 1.0
            candidate = project_onto_null_space(seed.reshape(x_ref.shape), subspace)
            cand_norm = float(np.linalg.norm(candidate))
            if cand_norm > 1e-12:
                null_perturbation = candidate
                pert_norm = cand_norm
                break
    if pert_norm <= 1e-12:
        raise ValueError("Could not construct a non-zero null-space perturbation for the selected grid.")
    target_norm = relative_l2 * float(np.linalg.norm(x_ref))
    return x_ref + (target_norm / pert_norm) * null_perturbation


def run_audit_demo(
    *,
    n: int = 32,
    n_angles: int = 12,
    noise_std: float = 0.01,
    max_sinogram_residual: float | None = None,
    case: str = "all",
    clean_psnr_db: float = 22.0,
    fail_on_hallucination: bool = False,
) -> dict[str, Any]:
    """Run the reproducible sparse-angle sinogram consistency and null-space audit demo."""
    if case not in DEMO_CASES:
        raise ValueError(f"Unknown demo case '{case}'. Expected one of {DEMO_CASES}.")
    if n <= 1 or n_angles <= 0:
        raise ValueError("Grid size n must be > 1 and n_angles must be > 0.")
    if not math.isfinite(noise_std) or noise_std < 0.0:
        raise ValueError("noise_std must be a finite non-negative float.")

    A = build_radon_matrix(n=n, n_angles=n_angles)
    subspace = build_operator_subspace(A)
    x_true, _defect_mask = make_target_phantom_with_defect(n=n)

    y_clean = A @ x_true.ravel()
    if noise_std > 0.0:
        rng = np.random.default_rng(123)
        noise = rng.normal(0.0, noise_std, size=y_clean.shape)
        y = y_clean + noise
        noise_floor_rel = float(np.linalg.norm(noise) / np.linalg.norm(y))
    else:
        y = y_clean
        noise_floor_rel = 0.0

    threshold = (
        float(max_sinogram_residual)
        if max_sinogram_residual is not None
        else (max(noise_floor_rel * 1.50, 1e-3) if noise_std > 0.0 else 0.025)
    )
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError("max_sinogram_residual must be a finite non-negative float.")

    selected = (
        ("ground_truth", "oversmoothed", "learned_prior", "null_space_hallucination", "tv_physics_gated")
        if case == "all"
        else (case,)
    )

    candidates: list[tuple[str, np.ndarray]] = []
    for item in selected:
        if item == "ground_truth":
            candidates.append(("ground_truth", x_true))
        elif item == "oversmoothed":
            candidates.append(("oversmoothed", gaussian_filter(x_true, sigma=1.0)))
        elif item == "learned_prior":
            x_mean, y_mean, w_full = fit_in_distribution_learned_reconstructor(
                A, n, noise_std=max(noise_std, 0.01)
            )
            candidates.append(("learned_prior", learned_reconstruct(y, x_mean, y_mean, w_full, n)))
        elif item == "null_space_hallucination":
            candidates.append(("null_space_hallucination", make_null_space_hallucination(x_true, subspace)))
        elif item == "tv_physics_gated":
            candidates.append(("tv_physics_gated", huber_tv_reconstruct(A, y, n, lam=0.004)))

    results = [
        audit_reconstruction(
            label,
            x_hat,
            y,
            A,
            max_sinogram_residual=threshold,
            x_ref=x_true,
            subspace=subspace,
            clean_psnr_db=clean_psnr_db,
        )
        for label, x_hat in candidates
    ]

    return _build_audit_report(
        n=n,
        n_angles=n_angles,
        subspace=subspace,
        results=results,
        threshold=threshold,
        fail_on_hallucination=fail_on_hallucination,
        noise_std=noise_std,
        noise_floor_rel=noise_floor_rel,
    )


def _build_audit_report(
    *,
    n: int,
    n_angles: int,
    subspace: OperatorSubspace,
    results: list[AuditResult],
    threshold: float,
    fail_on_hallucination: bool,
    noise_std: float | None,
    noise_floor_rel: float | None,
) -> dict[str, Any]:
    passed = all(
        not r.data_consistency_violation
        and (not fail_on_hallucination or r.null_space is None or not r.null_space.null_space_hallucination)
        for r in results
    )
    return {
        "grid": f"{n}x{n}",
        "angles": n_angles,
        "measurements": int(subspace.A.shape[0]),
        "unknowns": int(subspace.A.shape[1]),
        "operator_rank": subspace.rank,
        "null_space_dim": subspace.null_dim,
        "noise_std": noise_std,
        "noise_floor_rel": noise_floor_rel,
        "max_sinogram_residual": threshold,
        "passed": passed,
        "results": [r.to_dict() for r in results],
    }


def _format_report_table(report: dict[str, Any]) -> str:
    header = (
        f"Sparse Radon audit ({report['grid']}, {report['angles']} angles, "
        f"rank {report['operator_rank']}/{report['unknowns']}, "
        f"null dim {report['null_space_dim']}, gate <= {report['max_sinogram_residual']:.4f})"
    )
    lines = [
        header,
        f"{'Case':24s} | {'RelRes':>8s} | {'MaxErr':>8s} | {'PSNR':>7s} | {'SSIM':>6s} | {'Null%':>6s} | Status",
        "-" * 96,
    ]
    for item in report["results"]:
        psnr_str = f"{item['psnr_db']:7.2f}" if item["psnr_db"] is not None else "    n/a"
        ssim_str = f"{item['ssim']:6.3f}" if item["ssim"] is not None else "   n/a"
        ns = item["null_space"]
        null_str = f"{ns['null_space_energy_fraction'] * 100:5.1f}%" if ns is not None else "   n/a"
        suffix = " [clean metrics hide violation]" if item["image_metrics_hide_violation"] else ""
        lines.append(
            f"{item['name']:24s} | {item['sinogram_residual_rel']:8.4f} | "
            f"{item['sinogram_residual_max']:8.4f} | {psnr_str} | {ssim_str} | {null_str} | "
            f"{item['status']}{suffix}"
        )
    return "\n".join(lines)


def _audit_from_files(args: argparse.Namespace) -> dict[str, Any]:
    x_hat = np.load(args.reconstruction)
    y = np.load(args.sinogram).ravel()
    x_ref = np.load(args.reference) if args.reference is not None else None

    if args.n is not None:
        n = args.n
    elif x_hat.ndim == 2 and x_hat.shape[0] == x_hat.shape[1]:
        n = int(x_hat.shape[0])
    else:
        side = int(round(math.sqrt(x_hat.size)))
        if side * side != x_hat.size:
            raise ValueError("Could not infer square grid size n from reconstruction array.")
        n = side

    if x_hat.size != n * n:
        raise ValueError(f"Reconstruction size {x_hat.size} does not match grid {n}x{n}.")
    if x_hat.shape != (n, n):
        x_hat = x_hat.reshape(n, n)

    if args.angles is not None:
        n_angles = args.angles
    elif y.size % n == 0:
        n_angles = int(y.size // n)
    else:
        raise ValueError("Could not infer projection angles from sinogram length and grid size.")

    A = build_radon_matrix(n=n, n_angles=n_angles)
    subspace = build_operator_subspace(A)
    threshold = 0.03 if args.max_sinogram_residual is None else float(args.max_sinogram_residual)

    result = audit_reconstruction(
        Path(args.reconstruction).stem,
        x_hat,
        y,
        A,
        max_sinogram_residual=threshold,
        x_ref=x_ref,
        subspace=subspace,
        clean_psnr_db=args.clean_psnr_db,
    )
    return _build_audit_report(
        n=n,
        n_angles=n_angles,
        subspace=subspace,
        results=[result],
        threshold=threshold,
        fail_on_hallucination=args.fail_on_hallucination,
        noise_std=None,
        noise_floor_rel=None,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for forward-model consistency audits."""
    parser = argparse.ArgumentParser(
        description="Forward-model sinogram data-consistency and null-space hallucination audit."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the reproducible sparse-angle tomography audit demo.",
    )
    parser.add_argument(
        "--case",
        choices=DEMO_CASES,
        default="all",
        help="Demo case to evaluate (default: all).",
    )
    parser.add_argument(
        "--reconstruction",
        type=Path,
        default=None,
        help="Path to a .npy reconstruction image to audit directly.",
    )
    parser.add_argument(
        "--sinogram",
        type=Path,
        default=None,
        help="Path to a .npy measured sinogram array (required with --reconstruction).",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="Optional path to a .npy reference image for PSNR/SSIM and null-space analysis.",
    )
    parser.add_argument("--n", type=int, default=None, help="Grid side length n (default: 32 for demo).")
    parser.add_argument("--angles", type=int, default=None, help="Number of projection angles (default: 12 for demo).")
    parser.add_argument("--noise-std", type=float, default=0.01, help="Sensor noise std for --demo.")
    parser.add_argument(
        "--max-sinogram-residual",
        type=float,
        default=None,
        help="Maximum allowed relative sinogram residual ||A x_hat - y||_2 / ||y||_2.",
    )
    parser.add_argument(
        "--clean-psnr-db",
        type=float,
        default=22.0,
        help="PSNR threshold (dB) above which a residual violation is marked as hidden by image metrics.",
    )
    parser.add_argument(
        "--fail-on-hallucination",
        action="store_true",
        help="Return exit code 1 when a reference-based null-space hallucination flag is raised.",
    )
    parser.add_argument("--json", action="store_true", help="Print the structured audit report as JSON.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning 0 on pass and 1 on gate violation."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.max_sinogram_residual is not None and (
        not math.isfinite(args.max_sinogram_residual) or args.max_sinogram_residual < 0.0
    ):
        parser.error("--max-sinogram-residual must be a finite non-negative float.")
    if not math.isfinite(args.noise_std) or args.noise_std < 0.0:
        parser.error("--noise-std must be a finite non-negative float.")
    if args.n is not None and args.n <= 1:
        parser.error("--n must be greater than 1.")
    if args.angles is not None and args.angles <= 0:
        parser.error("--angles must be positive.")

    if args.reconstruction is not None:
        if args.sinogram is None:
            parser.error("--sinogram is required when --reconstruction is provided.")
        try:
            report = _audit_from_files(args)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        try:
            report = run_audit_demo(
                n=32 if args.n is None else args.n,
                n_angles=12 if args.angles is None else args.angles,
                noise_std=args.noise_std,
                max_sinogram_residual=args.max_sinogram_residual,
                case=args.case,
                clean_psnr_db=args.clean_psnr_db,
                fail_on_hallucination=args.fail_on_hallucination,
            )
        except ValueError as exc:
            parser.error(str(exc))

    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(_format_report_table(report))

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
