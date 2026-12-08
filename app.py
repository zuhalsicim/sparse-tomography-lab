"""Interactive Hugging Face Space (Gradio) for sparse-tomography-lab.

Lets engineers vary projection angles, defect contrast, and sensor noise live
to watch an in-distribution learned reconstructor attenuate a rare localized
defect while the Morozov measurement-consistency gate catches the failure.
"""

from __future__ import annotations

import io

import gradio as gr
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from consistency_audit import audit_reconstruction, build_operator_subspace
from sparse_tomography import (
    build_radon_matrix,
    evaluate_method,
    filtered_backprojection,
    fit_in_distribution_learned_reconstructor,
    huber_tv_reconstruct,
    learned_reconstruct,
    make_smooth_phantom,
)


def run_interactive(n_angles: int, defect_contrast: float, noise_std: float) -> tuple[Image.Image, str]:
    n = 32
    A = build_radon_matrix(n=n, n_angles=int(n_angles))

    rng_p = np.random.default_rng(7)
    base = make_smooth_phantom(n, rng_p)
    yy, xx = np.mgrid[-1:1:complex(n), -1:1:complex(n)]
    defect_mask = ((xx - 0.34) ** 2 + (yy + 0.28) ** 2) <= (0.14**2)
    x_true = base.copy()
    x_true[defect_mask] = float(defect_contrast)

    rng = np.random.default_rng(123)
    y_clean = A @ x_true.ravel()
    noise = rng.normal(0.0, float(noise_std), size=y_clean.shape)
    y = y_clean + noise

    noise_floor_rel = float(np.linalg.norm(noise) / np.linalg.norm(y))
    gate_threshold = noise_floor_rel * 1.50

    rec_fbp = filtered_backprojection(A, y, n, int(n_angles))
    rec_tv = huber_tv_reconstruct(A, y, n, lam=0.004)
    x_mean, y_mean, W_full = fit_in_distribution_learned_reconstructor(
        A, n, n_train=120, noise_std=float(noise_std)
    )
    rec_learned = learned_reconstruct(y, x_mean, y_mean, W_full, n)
    rec_gated = huber_tv_reconstruct(A, y, n, lam=0.004, x0=rec_learned)

    metrics = [
        evaluate_method("FBP (classical)", rec_fbp, x_true, defect_mask, A, y, gate_threshold),
        evaluate_method("Learned prior (no gate)", rec_learned, x_true, defect_mask, A, y, gate_threshold),
        evaluate_method("TV inversion", rec_tv, x_true, defect_mask, A, y, gate_threshold),
        evaluate_method("Learned + physics gate", rec_gated, x_true, defect_mask, A, y, gate_threshold),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(15.5, 3.3), dpi=140)
    panels = [
        ("Ground truth\n(with micro-defect)", x_true),
        (f"FBP\nPSNR {metrics[0].psnr_db} dB\nres {metrics[0].measurement_residual_rel:.3f}", rec_fbp),
        (
            f"Learned prior\nPSNR {metrics[1].psnr_db} dB\nres {metrics[1].measurement_residual_rel:.3f} "
            f"({'PASS' if metrics[1].physics_gate_passed else 'FAIL'})",
            rec_learned,
        ),
        (
            f"TV inversion\nPSNR {metrics[2].psnr_db} dB\nres {metrics[2].measurement_residual_rel:.3f} "
            f"({'PASS' if metrics[2].physics_gate_passed else 'FAIL'})",
            rec_tv,
        ),
        (
            f"Learned + gate\nPSNR {metrics[3].psnr_db} dB\nres {metrics[3].measurement_residual_rel:.3f} "
            f"({'PASS' if metrics[3].physics_gate_passed else 'FAIL'})",
            rec_gated,
        ),
    ]
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img, cmap="inferno", vmin=0.0, vmax=1.05)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    fig.suptitle(
        f"{n_angles} projection views ({A.shape[0]}/{A.shape[1]} measurements) · "
        f"noise floor = {noise_floor_rel:.3f} · physics gate = {gate_threshold:.3f}",
        fontsize=10.5,
    )
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    image = Image.open(buf).copy()

    subspace = build_operator_subspace(A)
    reconstructions = [rec_fbp, rec_learned, rec_tv, rec_gated]
    audits = [
        audit_reconstruction(
            m.name,
            rec,
            y,
            A,
            max_sinogram_residual=gate_threshold,
            x_ref=x_true,
            subspace=subspace,
        )
        for m, rec in zip(metrics, reconstructions)
    ]

    lines = [
        "| Method | PSNR (dB) | Defect recovery | Rel sinogram residual | Max sinogram err | Null-space share | Physics gate |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for m, audit in zip(metrics, audits):
        null_share = (
            f"{audit.null_space.null_space_energy_fraction * 100:.1f}%"
            if audit.null_space is not None
            else "n/a"
        )
        lines.append(
            f"| {m.name} | {m.psnr_db:.2f} | {m.defect_recovery * 100:.1f}% | "
            f"{m.measurement_residual_rel:.4f} | {audit.sinogram_residual_max:.4f} | "
            f"{null_share} | **{'PASS' if m.physics_gate_passed else 'FAIL'}** |"
        )
    return image, "\n".join(lines)


demo = gr.Interface(
    fn=run_interactive,
    inputs=[
        gr.Slider(6, 24, value=12, step=2, label="Projection angles (32x32 grid = 1,024 unknowns)"),
        gr.Slider(0.4, 1.0, value=1.0, step=0.1, label="Micro-defect contrast"),
        gr.Slider(0.005, 0.025, value=0.01, step=0.005, label="Sensor noise std"),
    ],
    outputs=[
        gr.Image(type="pil", label="Reconstruction comparison"),
        gr.Markdown(label="Quantitative physics gate check"),
    ],
    title="Sparse-Angle Tomography & Measurement Consistency Gate",
    description=(
        "An in-distribution learned reconstructor trained on smooth phantoms produces clean backgrounds "
        "while silently attenuating an out-of-distribution physical micro-defect. Checking the forward-operator "
        "residual ||A x_hat - y||_2 / ||y||_2 against the sensor noise floor catches the missing signal."
    ),
)

if __name__ == "__main__":
    demo.launch()
