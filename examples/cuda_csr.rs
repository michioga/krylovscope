#[cfg(feature = "cuda")]
fn main() -> Result<(), String> {
    use krylovscope::cubecl::cuda::{CudaDevice, CudaRuntime};
    use krylovscope::{SparseSession, SparseSessionConfig, SparseView};
    let row_ptr = [0usize, 2, 5, 7];
    let col_idx = [0usize, 1, 0, 1, 2, 1, 2];
    let values = [2.0f64, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0];
    let device = CudaDevice::default();
    let mut s = SparseSession::<CudaRuntime>::new(
        &device,
        SparseView::CsrF64Usize {
            row_ptr: &row_ptr,
            col_idx: &col_idx,
            values: &values,
        },
        SparseSessionConfig::default(),
    )?;
    s.prepare(0x1234)?;
    let r = s.estimate_prepared(0x5678)?.require_bounds()?;
    println!("lambda_min={} lambda_max={}", r.lambda_min, r.lambda_max);
    Ok(())
}
#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("run with --features cuda");
}
