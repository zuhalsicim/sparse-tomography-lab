"""Sparse-angle 2D tomography inverse-problem benchmark.

Compares classical Filtered Backprojection (FBP), Total Variation (TV) regularized
inversion, and an in-distribution learned reconstructor on an underdetermined 2D
parallel-beam Radon problem containing a rare out-of-distribution micro-defect.

Core finding measured directly from the forward operator A:
A learned reconstructor trained on smooth defect-free phantoms produces clean,
high-PSNR backgrounds while silently erasing a real localized physical defect.
Checking the measurement consistency residual ||A x_hat - y||_2 against the sensor
noise floor catches the missing physical signal, and a physics-gated TV correction
restores the defect.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
import numpy as np
from scipy.optimize import minimize

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# One intensity ceiling for FBP clipping, the learned reconstructor, and TV bounds.
INTENSITY_CEILING = 1.5
# Chebyshev radius, in pixels, of the ring around a defect used for contrast recovery.
SURROUNDING_RING_MARGIN = 1


def build_radon_matrix(n: int = 32, n_angles: int = 12, samples_per_ray: int = 48) -> np.ndarray:
    """Build exact 2D parallel-beam Radon line-integral matrix A of shape (n_angles * n, n * n)."""
    angles = np.linspace(0.0, np.pi, n_angles, endpoint=False)
    det_offsets = np.linspace(-1.0, 1.0, n)
    t_vals = np.linspace(-1.2, 1.2, samples_per_ray)
    dt = float(t_vals[1] - t_vals[0])

    rows = n_angles * n
    cols = n * n
    A = np.zeros((rows, cols), dtype=np.float64)

    half = (n - 1) / 2.0
    row_idx = 0
    for theta in angles:
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        for s in det_offsets:
            # Ray: (x, y) = s * (cos, sin) + t * (-sin, cos) in [-1, 1]^2
            xs = s * cos_t - t_vals * sin_t
            ys = s * sin_t + t_vals * cos_t
            gx = (xs + 1.0) * half
            gy = (ys + 1.0) * half

            valid = (gx >= 0.0) & (gx < n - 1.0) & (gy >= 0.0) & (gy < n - 1.0)
            gx_v = gx[valid]
            gy_v = gy[valid]
            if gx_v.size == 0:
                row_idx += 1
                continue

            x0 = np.floor(gx_v).astype(int)
            y0 = np.floor(gy_v).astype(int)
            dx = gx_v - x0
            dy = gy_v - y0

            # Bilinear adjoint weights
            np.add.at(A[row_idx], y0 * n + x0, (1.0 - dx) * (1.0 - dy) * dt)
            np.add.at(A[row_idx], y0 * n + (x0 + 1), dx * (1.0 - dy) * dt)
            np.add.at(A[row_idx], (y0 + 1) * n + x0, (1.0 - dx) * dy * dt)
            np.add.at(A[row_idx], (y0 + 1) * n + (x0 + 1), dx * dy * dt)
            row_idx += 1

    return A


def make_smooth_phantom(n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a smooth multi-ellipse optical substrate phantom (no micro-defect)."""
    yy, xx = np.mgrid[-1:1:complex(n), -1:1:complex(n)]
    img = np.zeros((n, n), dtype=np.float64)

    # Outer substrate disc
    r_outer = rng.uniform(0.68, 0.78)
    img += 0.45 * (((xx / r_outer) ** 2 + (yy / (r_outer * rng.uniform(0.92, 1.05))) ** 2) <= 1.0)

    # 3 smooth internal features
    for _ in range(3):
        cx = rng.uniform(-0.32, 0.32)
        cy = rng.uniform(-0.32, 0.32)
        rx = rng.uniform(0.16, 0.30)
        ry = rng.uniform(0.16, 0.30)
        amp = rng.uniform(0.15, 0.35)
        mask = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
        img[mask] = np.clip(img[mask] + amp, 0.0, 1.0)

    return img


def make_target_phantom_with_defect(n: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic target phantom with one localized high-contrast micro-defect."""
    rng = np.random.default_rng(7)
    base = make_smooth_phantom(n, rng)
    yy, xx = np.mgrid[-1:1:complex(n), -1:1:complex(n)]

    # Localized micro-defect (e.g. optical inclusion or lesion)
    defect_mask = ((xx - 0.34) ** 2 + (yy + 0.28) ** 2) <= (0.14**2)
    target = base.copy()
    target[defect_mask] = 1.0
    return target, defect_mask


def filtered_backprojection(A: np.ndarray, y: np.ndarray, n: int, n_angles: int) -> np.ndarray:
    """Classical ramp-filtered backprojection baseline."""
    sino = y.reshape(n_angles, n)
    freqs = np.fft.rfftfreq(n)
    ramp = 2.0 * freqs  # Ram-Lak ramp filter
    sino_fft = np.fft.rfft(sino, axis=1)
    filtered = np.fft.irfft(sino_fft * ramp[None, :], n=n, axis=1)
    rec = A.T @ filtered.ravel()
    # Rescale by least-squares scalar factor so amplitude matches sinogram energy
    pred = A @ rec
    denom = float(pred @ pred)
    scale = float(pred @ y) / denom if denom > 1e-12 else 1.0
    return np.clip(rec * scale, 0.0, INTENSITY_CEILING).reshape(n, n)


def huber_tv_reconstruct(
    A: np.ndarray,
    y: np.ndarray,
    n: int,
    lam: float = 0.004,
    eps: float = 1e-3,
    x0: np.ndarray | None = None,
    maxiter: int = 160,
) -> np.ndarray:
    """Physics-consistent Huber Total Variation inversion via L-BFGS-B (non-negative)."""
    AT = A.T

    def loss_and_grad(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
        res = A @ x_flat - y
        data_loss = 0.5 * float(res @ res)
        grad = AT @ res

        img = x_flat.reshape(n, n)
        dx = np.zeros_like(img)
        dy = np.zeros_like(img)
        dx[:, :-1] = img[:, 1:] - img[:, :-1]
        dy[:-1, :] = img[1:, :] - img[:-1, :]

        norm = np.sqrt(dx * dx + dy * dy + eps * eps)
        tv_loss = lam * float(np.sum(norm - eps))

        px = dx / norm
        py = dy / norm
        div = np.zeros_like(img)
        div[:, :-1] -= px[:, :-1]
        div[:, 1:] += px[:, :-1]
        div[:-1, :] -= py[:-1, :]
        div[1:, :] += py[:-1, :]

        return data_loss + tv_loss, grad + lam * div.ravel()

    init = np.zeros(n * n, dtype=np.float64) if x0 is None else x0.ravel().copy()
    bounds = [(0.0, INTENSITY_CEILING)] * (n * n)
    res = minimize(
        loss_and_grad,
        init,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": 1e-10},
    )
    return res.x.reshape(n, n)


def fit_in_distribution_learned_reconstructor(
    A: np.ndarray,
    n: int,
    n_train: int = 160,
    noise_std: float = 0.01,
    ridge: float = 0.12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train a data-driven linear/PCA-ridge inverse map on smooth defect-free phantoms."""
    rng = np.random.default_rng(42)
    X_train = np.stack([make_smooth_phantom(n, rng).ravel() for _ in range(n_train)], axis=0)
    Y_train = X_train @ A.T + rng.normal(0.0, noise_std, size=(n_train, A.shape[0]))

    x_mean = X_train.mean(axis=0)
    y_mean = Y_train.mean(axis=0)
    Xc = X_train - x_mean
    Yc = Y_train - y_mean

    # Low-rank learned prior (top 16 modes of smooth training distribution)
    _u, _s, vt = np.linalg.svd(Xc, full_matrices=False)
    k = 16
    basis = vt[:k]  # (k, n*n)
    Z_train = Xc @ basis.T  # (n_train, k)

    # Ridge map from centered sinogram to learned latent coordinates
    gram = Yc.T @ Yc + ridge * np.eye(Yc.shape[1])
    W = np.linalg.solve(gram, Yc.T @ Z_train)  # (m, k)
    return x_mean, y_mean, W @ basis


def learned_reconstruct(
    y: np.ndarray,
    x_mean: np.ndarray,
    y_mean: np.ndarray,
    W_full: np.ndarray,
    n: int,
) -> np.ndarray:
    """Apply the in-distribution learned reconstructor."""
    x_hat = x_mean + (y - y_mean) @ W_full
    return np.clip(x_hat, 0.0, INTENSITY_CEILING).reshape(n, n)


@dataclass
class MethodMetrics:
    name: str
    psnr_db: float
    defect_recovery: float
    measurement_residual_rel: float
    physics_gate_passed: bool


def surrounding_ring(defect_mask: np.ndarray) -> np.ndarray:
    """Pixels outside the defect mask and within SURROUNDING_RING_MARGIN of it."""
    mask = np.asarray(defect_mask, dtype=bool)
    defect_y, defect_x = np.nonzero(mask)
    if defect_y.size == 0:
        return np.zeros(mask.shape, dtype=bool)
    yy, xx = np.ogrid[: mask.shape[0], : mask.shape[1]]
    distance = np.maximum(
        np.abs(yy[:, :, None] - defect_y),
        np.abs(xx[:, :, None] - defect_x),
    ).min(axis=2)
    return (distance > 0) & (distance <= SURROUNDING_RING_MARGIN)


def evaluate_method(
    name: str,
    x_hat: np.ndarray,
    x_true: np.ndarray,
    defect_mask: np.ndarray,
    A: np.ndarray,
    y: np.ndarray,
    gate_threshold: float,
) -> MethodMetrics:
    if not (np.all(np.isfinite(x_hat)) and np.all(np.isfinite(y))):
        return MethodMetrics(
            name=name,
            psnr_db=float("-inf"),
            defect_recovery=float("nan"),
            measurement_residual_rel=float("inf"),
            physics_gate_passed=False,
        )

    mse = float(np.mean((x_hat - x_true) ** 2))
    psnr = float(10.0 * np.log10(1.0 / max(mse, 1e-12)))

    # Local defect contrast recovery (defect mean minus surrounding ring mean, normalized)
    true_defect_val = float(x_true[defect_mask].mean())
    rec_defect_val = float(x_hat[defect_mask].mean())
    ring = surrounding_ring(defect_mask)
    ring_mean = float(x_hat[ring].mean()) if np.any(ring) else 0.0
    defect_recovery = (rec_defect_val - ring_mean) / max(true_defect_val, 1e-8)

    res_norm = float(np.linalg.norm(A @ x_hat.ravel() - y))
    y_norm = float(np.linalg.norm(y))
    rel_res = (0.0 if res_norm == 0.0 else float("inf")) if y_norm == 0.0 else (res_norm / y_norm)
    return MethodMetrics(
        name=name,
        psnr_db=round(psnr, 2),
        defect_recovery=round(defect_recovery, 3),
        measurement_residual_rel=round(rel_res, 4) if np.isfinite(rel_res) else rel_res,
        physics_gate_passed=bool(np.isfinite(rel_res) and rel_res <= gate_threshold),
    )


def format_panel_title(label: str, metrics: MethodMetrics, *, include_gate: bool = True) -> str:
    """Format a comparison figure panel title from metrics and gate status."""
    title = f"{label}\nPSNR {metrics.psnr_db} dB\nres {metrics.measurement_residual_rel:.3f}"
    if include_gate:
        status = "PASS" if metrics.physics_gate_passed else "FAIL"
        title = f"{title} ({status})"
    return title


def run_benchmark(out_dir: Path) -> list[MethodMetrics]:
    n = 32
    n_angles = 12
    noise_std = 0.01

    A = build_radon_matrix(n=n, n_angles=n_angles)
    x_true, defect_mask = make_target_phantom_with_defect(n=n)

    rng = np.random.default_rng(123)
    y_clean = A @ x_true.ravel()
    noise = rng.normal(0.0, noise_std, size=y_clean.shape)
    y = y_clean + noise

    # Morozov discrepancy principle gate: allow up to 1.5x sensor noise floor
    noise_floor_rel = float(np.linalg.norm(noise) / np.linalg.norm(y))
    gate_threshold = noise_floor_rel * 1.50

    rec_fbp = filtered_backprojection(A, y, n, n_angles)
    rec_tv = huber_tv_reconstruct(A, y, n, lam=0.004)

    x_mean, y_mean, W_full = fit_in_distribution_learned_reconstructor(A, n, noise_std=noise_std)
    rec_learned = learned_reconstruct(y, x_mean, y_mean, W_full, n)

    # Physics-gated refinement: start from learned prior, enforce TV + data consistency
    rec_gated = huber_tv_reconstruct(A, y, n, lam=0.004, x0=rec_learned)

    metrics = [
        evaluate_method("FBP (classical)", rec_fbp, x_true, defect_mask, A, y, gate_threshold),
        evaluate_method("Learned prior (no gate)", rec_learned, x_true, defect_mask, A, y, gate_threshold),
        evaluate_method("TV inversion", rec_tv, x_true, defect_mask, A, y, gate_threshold),
        evaluate_method("Learned + physics gate", rec_gated, x_true, defect_mask, A, y, gate_threshold),
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "grid": f"{n}x{n}",
        "angles": n_angles,
        "measurements": int(A.shape[0]),
        "unknowns": int(A.shape[1]),
        "compression_ratio": round(A.shape[0] / A.shape[1], 3),
        "noise_floor_rel": round(noise_floor_rel, 4),
        "physics_gate_threshold": round(gate_threshold, 4),
        "methods": [asdict(m) for m in metrics],
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")

    # 5-panel comparison figure
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.4), dpi=160)
    panels = [
        ("Ground truth\n(with micro-defect)", x_true),
        (format_panel_title("FBP", metrics[0], include_gate=False), rec_fbp),
        (format_panel_title("Learned prior", metrics[1]), rec_learned),
        (format_panel_title("TV inversion", metrics[2]), rec_tv),
        (format_panel_title("Learned + gate", metrics[3]), rec_gated),
    ]
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img, cmap="inferno", vmin=0.0, vmax=1.05)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    fig.suptitle(
        f"Sparse-angle 2D tomography ({n_angles} views, {A.shape[0]}/{A.shape[1]} measurements): "
        f"noise floor = {noise_floor_rel:.3f}, gate = {gate_threshold:.3f}",
        fontsize=10.5,
    )
    plt.tight_layout()
    fig.savefig(out_dir / "tomography_comparison.png", bbox_inches="tight")
    plt.close(fig)
    return metrics


if __name__ == "__main__":
    results = run_benchmark(Path(__file__).resolve().parent / "out")
    for m in results:
        print(
            f"{m.name:24s} | PSNR={m.psnr_db:5.2f} dB | defect={m.defect_recovery:5.3f} | "
            f"rel_res={m.measurement_residual_rel:6.4f} | gate={'PASS' if m.physics_gate_passed else 'FAIL'}"
        )
