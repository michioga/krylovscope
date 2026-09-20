$ErrorActionPreference = "Stop"
if ($PSVersionTable.PSVersion.Major -ge 7) {
    $PSNativeCommandUseErrorActionPreference = $true
}

function Get-NvccRelease {
    param([Parameter(Mandatory = $true)][string]$Nvcc)

    try {
        $output = & $Nvcc --version 2>&1
    }
    catch {
        return $null
    }
    if ($LASTEXITCODE -ne 0) {
        return $null
    }

    $match = [regex]::Match(($output -join "`n"), 'release\s+(\d+\.\d+)')
    if (-not $match.Success) {
        return $null
    }
    return $match.Groups[1].Value
}

function Use-CudarcCompatibleToolkit {
    # cudarc 0.19.9 (via cubecl 0.10.0) recognizes exactly these releases.
    $supported = @(
        "13.3", "13.2", "13.1", "13.0",
        "12.9", "12.8", "12.6", "12.5", "12.4", "12.3", "12.2", "12.1", "12.0",
        "11.8", "11.7", "11.6", "11.5", "11.4"
    )

    $current = Get-NvccRelease -Nvcc "nvcc"
    if ($null -eq $current) {
        throw "nvcc was not found or its CUDA release could not be determined."
    }
    if ($supported -contains $current) {
        return $current
    }

    $nvccName = if ($env:OS -eq "Windows_NT") { "nvcc.exe" } else { "nvcc" }
    foreach ($release in $supported) {
        $roots = [System.Collections.Generic.List[string]]::new()
        $versionVariable = "CUDA_PATH_V$($release.Replace('.', '_'))"
        $versionRoot = [Environment]::GetEnvironmentVariable(
            $versionVariable,
            [EnvironmentVariableTarget]::Process
        )
        if ($versionRoot) {
            $roots.Add($versionRoot)
        }
        if ($env:ProgramFiles) {
            $roots.Add((Join-Path $env:ProgramFiles "NVIDIA GPU Computing Toolkit\CUDA\v$release"))
        }
        if ($env:OS -ne "Windows_NT") {
            $roots.Add("/usr/local/cuda-$release")
        }

        foreach ($root in ($roots | Select-Object -Unique)) {
            $candidate = Join-Path (Join-Path $root "bin") $nvccName
            if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) {
                continue
            }
            if ((Get-NvccRelease -Nvcc $candidate) -ne $release) {
                continue
            }

            $env:CUDA_PATH = $root
            $env:PATH = (Split-Path -Parent $candidate) + [IO.Path]::PathSeparator + $env:PATH
            Write-Warning "CUDA $current is not recognized by cudarc 0.19.9; using installed CUDA $release for verification."
            return $release
        }
    }

    throw "CUDA $current is not supported by cudarc 0.19.9 and no compatible toolkit was found. Install CUDA 13.3 (or another supported release) alongside it."
}

cargo fmt
cargo fmt --check
cargo test --release
cargo check --release --all-targets

$originalCudaPath = $env:CUDA_PATH
$originalPath = $env:PATH
$originalRunCudaTests = $env:KRYLOVSCOPE_RUN_CUDA_TESTS
try {
    $cudaRelease = Use-CudarcCompatibleToolkit
    Write-Host "Using CUDA Toolkit $cudaRelease for CUDA release checks."
    $env:KRYLOVSCOPE_RUN_CUDA_TESTS = "1"
    cargo test --release --features cuda
    cargo check --release --all-targets --features cuda
    cargo doc --release --no-deps --features cuda
}
finally {
    if ($null -eq $originalRunCudaTests) {
        Remove-Item Env:KRYLOVSCOPE_RUN_CUDA_TESTS -ErrorAction SilentlyContinue
    }
    else {
        $env:KRYLOVSCOPE_RUN_CUDA_TESTS = $originalRunCudaTests
    }
    if ($null -eq $originalCudaPath) {
        Remove-Item Env:CUDA_PATH -ErrorAction SilentlyContinue
    }
    else {
        $env:CUDA_PATH = $originalCudaPath
    }
    $env:PATH = $originalPath
}

cargo package --list
cargo publish --dry-run

Write-Host "=== KRYLOVSCOPE 0.1.0 RELEASE GATE PASS ==="
