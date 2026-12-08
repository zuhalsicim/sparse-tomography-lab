---

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24948707.svg)](https://doi.org/10.5281/zenodo.24948707)
title: Sparse Tomography & Physics Gate
emoji: 🔬
colorFrom: green
colorTo: red
sdk: gradio
sdk_version: 5.29.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: Sparse 2D tomography with a physics measurement gate
---

# sparse-tomography-lab

Reproducible 2D sparse-angle tomography inverse-problem lab comparing Filtered Backprojection (FBP), Total Variation (TV) regularized inversion, an in-distribution learned reconstructor, and a physics-gated refinement.

## Mechanism tested

When a learned reconstructor is trained on smooth defect-free phantoms, it produces clean backgrounds on underdetermined sinograms (12 projection angles, 384 measurements for 1,024 unknowns) while silently attenuating a rare localized physical defect (`6.1%` contrast recovery vs `37.5%` for TV, defect mean minus the surrounding-ring mean, divided by the true defect mean). Checking the forward-operator residual `||A x_hat - y||_2 / ||y||_2` against the sensor noise floor (`0.0462` vs `0.0190`) catches the missing physical signal even when visual smoothness looks clean.

## Forward-Model Residual Audit

`consistency_audit.py` reuses the exact discrete Radon matrix `A` from `sparse_tomography.py` to check two failure modes that standard image metrics miss:

- **Sinogram consistency violations:** computes relative sinogram residual `||A x_hat - y||_2 / ||y||_2` and max absolute sinogram error `max|A x_hat - y|` alongside `PSNR`, `SSIM`, and `RMSE`. When a reconstruction keeps high `PSNR` (for example an over-smoothed or defect-erasing learned output) while breaking the sinogram residual threshold, the audit flags `data_consistency_violation` and marks `image_metrics_hide_violation`.
- **Null-space hallucinations:** uses the thin SVD of `A` to split any discrepancy `delta = x_hat - x_ref` into orthogonal components in the measured row space `row(A)` and the unmeasured null space `ker(A)`. An artifact sitting inside `ker(A)` leaves `A x_hat` unchanged while distorting the image, so the diagnostic reports measured vs null-space energy shares and projection visibility `||A delta||_2 / (||A||_2 ||delta||_2)`.

Run the audit demo or gate a specific case in CI (exits `0` on pass, `1` on violation):

```bash
uv run --with numpy --with scipy --with matplotlib python consistency_audit.py --demo
uv run --with numpy --with scipy --with matplotlib python consistency_audit.py --demo --case tv_physics_gated --max-sinogram-residual 0.03 --json
uv run --with numpy --with scipy --with matplotlib python consistency_audit.py --reconstruction x_hat.npy --sinogram y.npy --reference x_ref.npy --max-sinogram-residual 0.03
```

## Run locally

```bash
uv run --with numpy --with scipy --with matplotlib python sparse_tomography.py
uv run --with numpy --with scipy --with matplotlib --with pytest pytest -q
```
