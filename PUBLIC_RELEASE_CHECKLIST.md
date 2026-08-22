# KrylovScope 0.1.0 public release checklist

1. Confirm `krylovscope` is still available on crates.io immediately before publication.
2. Add the canonical `repository` (and optionally `homepage`) URL to `Cargo.toml` when the public repository exists.
3. Run `./verify_publish.ps1` on the target Windows/CUDA machine.
4. Commit any `cargo fmt` changes made by the verification script.
5. Re-run the E.38E HBAE integration gate against this exact crate revision.
6. Review `cargo package --list` and confirm only intended release files are packaged.
7. Run `cargo publish --dry-run` successfully.
8. Commit the exact release contents and tag `v0.1.0`.
9. Run `cargo publish` from the tagged revision.

Do not publish if any numerical or resident-synchronization gate fails.
