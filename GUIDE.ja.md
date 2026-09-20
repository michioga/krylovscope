# KrylovScope 利用ガイド

## 1. 何をするライブラリか

KrylovScope は、大規模な対称線形作用素に対して有限次元Lanczos過程を実行し、最小・最大Ritz値を推定するCUDAライブラリです。線形方程式を解くソルバーそのものではありません。反復ソルバーの設定、前処理の診断、条件数の概算、領域分割や多項式法のパラメータ決定に使います。

返される `lambda_min` と `lambda_max` は有限Krylov射影の固有値です。元の作用素のスペクトルを必ず包含する数学的な上下界ではありません。安定性に直結する用途では、安全率または別の包絡法を併用してください。

## 2. 必要条件

- Rust 1.87以降
- CUDA対応NVIDIA GPUと正常なドライバー
- Cargo feature `cuda`
- 作用素の次元は1以上、`u32` のインデックス空間内
- 作用素は対称であること

```toml
[dependencies]
krylovscope = { version = "0.1", features = ["cuda"] }
```

## 3. 実行の流れ

```mermaid
flowchart LR
    S[開始ベクトル生成] --> M[free-DOF射影と正規化]
    M --> A[GPU上で y = A x]
    A --> L[f64 Lanczos recurrence]
    L --> G[f32 basisによる再直交化]
    G --> C{breakdownまたは規定step?}
    C -->|継続| A
    C -->|終了| R[alpha/betaを1回だけreadback]
    R --> T[正規化した三重対角行列のSturm二分法]
    T --> E[Ritz端点と診断値]
```

反復中の `q / q_prev / q_next / z` と縮約は `f64`、保存basisは `f32` です。反復中にscalar readbackは行わず、最後に係数列をまとめて1回だけ読み戻します。

## 4. CSR行列を使う

```rust,no_run
use krylovscope::cubecl::cuda::{CudaDevice, CudaRuntime};
use krylovscope::{SparseSession, SparseSessionConfig, SparseView};

# fn run(row_ptr: &[usize], col_idx: &[usize], values: &[f64]) -> Result<(), String> {
let device = CudaDevice::default();
let mut session = SparseSession::<CudaRuntime>::new(
    &device,
    SparseView::CsrF64Usize {
        row_ptr,
        col_idx,
        values,
    },
    SparseSessionConfig::default(),
)?;

let setup = session.report();
println!("n={}, nnz={}", setup.n, setup.nnz);

session.prepare(0x1234)?;
let estimate = session.estimate_prepared(0x5678)?;
let bounds = estimate.require_bounds()?;
println!("lambda ~= [{}, {}]", bounds.lambda_min, bounds.lambda_max);
# Ok(()) }
```

`CsrF64Usize` はindexを `u32`、値を `f32` に変換してGPUへ送ります。変換誤差は `SparseSessionReport::max_value_quant_abs` と `max_value_quant_rel` で確認できます。

標準の検証は、行範囲、列範囲、有限値、列の厳密な昇順、対角成分、対称性を確認します。`symmetry_tol` は対応する成分対に対する相対許容値で、有限かつ非負でなければなりません。

低水準の `CsrF32Operator::new` もGPUメモリアクセスに必要なCSR不変条件を検証しますが、ソート、対角の完全性、対称性は検証しません。通常は `SparseSession` を使ってください。

## 5. matrix-free作用素を使う

アプリケーション側で `ResidentF64Operator<R>` を実装し、`SpectralEstimator<R, O>` に渡します。

```rust,ignore
impl ResidentF64Operator<CudaRuntime> for MyOperator {
    fn len(&self) -> usize {
        self.n
    }

    fn apply(&mut self, client: &ComputeClient<CudaRuntime>, x: &Handle, y: &Handle) {
        // 同じclient上でCUDA kernelをenqueueし、yの全要素をA*xで上書きする。
        // yがゼロ初期化されている、または前回値を保持しているとは仮定しない。
    }

    fn dispatches_per_apply(&self) -> usize {
        self.dispatch_count
    }

    fn name(&self) -> &'static str {
        "my-matrix-free-operator"
    }
}
```

重要な契約は、`apply` が `y` の全要素を上書きすることです。入力と出力は長さ `len()` のresident `f64` bufferです。反復中のhost readbackを避けると、KrylovScopeのresident execution contractを維持できます。

## 6. 拘束自由度を除外する

`SpectralEstimator::new_masked` または `SparseSession::new_masked` に `Vec<u32>` のmaskを渡します。非ゼロが自由DOF、ゼロが拘束DOFです。

開始ベクトルと各作用素出力はmaskで射影されます。低水準の `run_from_start` に任意スケールのベクトルを渡した場合も、mask適用後に安定な方法で単位長へ正規化されます。自由部分がすべてゼロならエラーになります。

## 7. prepareと反復利用

CubeCL/CUDAの初回実行にはkernelコンパイルと初期化が含まれます。時間計測や本番利用では次の順序にします。

1. estimator/sessionを構築する
2. `prepare(seed)` を1回呼ぶ
3. `estimate_prepared(seed)` を必要な回数だけ呼ぶ

`prepare()` は冪等です。二回目以降はGPU計算を実行せず、`PreparationReport::executed` が `false` になります。

## 8. 結果の読み方

- `bounds`: 有効なRitz端点。非有限値検出時は `None`
- `steps`: 実際に完了したLanczos step数
- `event = None`: 指定step数を完了
- `event = Some(EVENT_BREAKDOWN)`: 相対breakdown閾値以下で終了
- `event = Some(EVENT_NONFINITE_ALPHA)`: 非有限alphaを検出
- `event = Some(EVENT_NONFINITE_BETA)`: 非有限betaを検出
- `tail_beta`: 最終Ritz対の残差評価に使える末尾beta
- `resident_sync_ok()`: scalar readbackが0回、係数一括readbackが1回かを確認

breakdown閾値は作用素のスケールに相対的です。作用素全体を定数倍しても、固定の絶対閾値だけを理由に早期終了しない設計です。三重対角固有値計算も内部でスケーリングしてから解くため、小さい値・大きい値の双方で絶対スケールへの依存を抑えています。

## 9. 複数seedによる診断

最小端点は最大端点より収束が遅く、開始seedにも依存しやすい傾向があります。難しいスペクトルでは複数seedを使います。

```rust,no_run
# use krylovscope::cubecl::cuda::{CudaDevice, CudaRuntime};
# use krylovscope::{SparseSession, SparseSessionConfig, SparseView};
# fn run(row_ptr: &[usize], col_idx: &[usize], values: &[f64]) -> Result<(), String> {
# let device = CudaDevice::default();
# let mut session = SparseSession::<CudaRuntime>::new(&device, SparseView::CsrF64Usize { row_ptr, col_idx, values }, SparseSessionConfig::default())?;
session.prepare(0x1000)?;
let ensemble = session.estimate_ensemble_prepared(&[
    0x2001,
    0x2002,
    0x2003,
    0x2004,
])?;
println!("min spread={}", ensemble.min_relative_spread);
println!("max spread={}", ensemble.max_relative_spread);
# Ok(()) }
```

spreadが大きい、`tail_beta` が大きい、または `steps` が想定より少ない場合は、seed数、step数、作用素の対称性、mask、スケーリングを再確認してください。

## 10. 数値上の限界

- basisはメモリ帯域と容量のため `f32` で保存します。
- 再直交化はone-pass CGSです。
- 最大step数は32です。
- 極端な固有値クラスタや強い悪条件では直交性損失が残る可能性があります。
- `RitzBounds` は保証付き包絡ではありません。

安全性が重要な用途では複数seed、`tail_beta`、独立な残差検査、安全率を併用してください。

## 11. テスト

CPU参照とhost側検証:

```powershell
cargo test --release
cargo test --release --features cuda
```

CUDA実機回帰テストも実行する場合:

```powershell
$env:KRYLOVSCOPE_RUN_CUDA_TESTS = "1"
cargo test --release --features cuda
Remove-Item Env:KRYLOVSCOPE_RUN_CUDA_TESTS
```

`verify_publish.ps1` は公開前検証としてCUDA実機テストを有効にします。

CubeCL 0.10.0が利用するcudarc 0.19.9は、CUDA Toolkit 11.4から13.3までの所定のリリースを認識します。`nvcc` の既定版が13.4以降の場合、`verify_publish.ps1` は同居している対応版（新しいものを優先）を検証中だけ自動選択し、終了時に `CUDA_PATH` と `PATH` を元へ戻します。対応版が見つからない場合は、CUDA 13.3などを追加インストールするか、シェルで対応版の `CUDA_PATH` と `PATH` を設定してからCargoコマンドを実行してください。

## 12. よくある問題

- `estimator is not prepared`: `estimate_prepared` の前に `prepare` を呼びます。
- `symmetry mismatch`: CSR/PDSMの転置位置に同じ値があるか確認します。
- `free-mask contains no active DOF`: maskに非ゼロ要素が必要です。
- `no Ritz bounds`: `event` を確認し、作用素出力にNaN/Infがないか調べます。
- 結果がseed依存: ensembleを使い、step数と `tail_beta` を確認します。
- `Unsupported cuda toolkit version`: 上記の対応範囲を確認し、`verify_publish.ps1` を使うか、対応版Toolkitを明示的に選択します。

