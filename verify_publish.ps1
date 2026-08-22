$ErrorActionPreference = "Stop"
if ($PSVersionTable.PSVersion.Major -ge 7) {
    $PSNativeCommandUseErrorActionPreference = $true
}

cargo fmt
cargo fmt --check
cargo test --release
cargo check --release --all-targets
cargo test --release --features cuda
cargo check --release --all-targets --features cuda
cargo doc --release --no-deps --features cuda
cargo package --list
cargo publish --dry-run

Write-Host "=== KRYLOVSCOPE 0.1.0 RELEASE GATE PASS ==="
