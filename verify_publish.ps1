$ErrorActionPreference = "Stop"
if ($PSVersionTable.PSVersion.Major -ge 7) {
    $PSNativeCommandUseErrorActionPreference = $true
}

cargo fmt
cargo fmt --check
cargo test --release
cargo check --release --all-targets
try {
    $env:KRYLOVSCOPE_RUN_CUDA_TESTS = "1"
    cargo test --release --features cuda
}
finally {
    Remove-Item Env:KRYLOVSCOPE_RUN_CUDA_TESTS -ErrorAction SilentlyContinue
}
cargo check --release --all-targets --features cuda
cargo doc --release --no-deps --features cuda
cargo package --list
cargo publish --dry-run

Write-Host "=== KRYLOVSCOPE 0.1.0 RELEASE GATE PASS ==="
