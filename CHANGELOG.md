# Changelog

## 0.1.0 - 2026-08-22

Initial public release candidate.

- GPU-resident CUDA Lanczos estimator for large symmetric operators.
- Native `f64` resident recurrence with `f32` basis storage.
- Deterministic radix-16 `f64` scalar reductions and tile-2 mixed Gram kernels.
- One-pass CGS reorthogonalization with device-side breakdown/non-finite latch.
- Generic `ResidentF64Operator` interface for matrix-free application operators.
- Built-in CSR and PDSM32 sparse integration.
- Optional free-DOF masking for constrained systems.
- Explicit `prepare()` / `estimate_prepared()` execution contract.
- Multi-seed ensemble diagnostics.
- Stable normalization and free-DOF projection for caller-provided starts.
- Scale-relative breakdown detection and scaled tridiagonal eigenvalue extraction.
- Hardened CSR and symmetry-policy validation.
- Optional CUDA runtime regression tests and a Japanese usage guide.
- MIT license.
