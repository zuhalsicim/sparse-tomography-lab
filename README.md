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

## Run locally

```bash
uv run --with numpy --with scipy --with matplotlib python sparse_tomography.py
uv run --with numpy --with scipy --with matplotlib --with pytest pytest -q
```
