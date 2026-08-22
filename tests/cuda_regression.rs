#![cfg(feature = "cuda")]

use krylovscope::cubecl::{
    cuda::{CudaDevice, CudaRuntime},
    Runtime,
};
use krylovscope::cuda::{DiagonalF32Operator, RobustRunner};

fn cuda_regressions_enabled() -> bool {
    std::env::var("KRYLOVSCOPE_RUN_CUDA_TESTS").as_deref() == Ok("1")
}

fn assert_close(actual: f64, expected: f64, relative_tol: f64) {
    let scale = actual.abs().max(expected.abs()).max(f64::MIN_POSITIVE);
    assert!(
        (actual - expected).abs() <= relative_tol * scale,
        "actual={actual:.17e}, expected={expected:.17e}, relative_tol={relative_tol:.3e}"
    );
}

#[test]
fn cuda_numerical_regressions() -> Result<(), String> {
    if !cuda_regressions_enabled() {
        eprintln!("set KRYLOVSCOPE_RUN_CUDA_TESTS=1 to execute CUDA runtime regressions");
        return Ok(());
    }

    let device = CudaDevice::default();
    let client = CudaRuntime::client(&device);

    // Public low-level starts are normalized before the first recurrence.
    let operator = DiagonalF32Operator::<CudaRuntime>::new(&client, &[1.0, 2.0]);
    let mut runner = RobustRunner::try_new(&device, operator, 2)?;
    let pass = runner.run_from_start(1, &[2.0, 0.0])?;
    let bounds = pass
        .ritz
        .ok_or("normalized-start regression produced no Ritz value")?;
    assert_close(bounds.lambda_min, 1.0, 1.0e-12);
    assert_close(bounds.lambda_max, 1.0, 1.0e-12);

    // Breakdown detection must be invariant under scaling of the operator.
    let exact = [1.0e-8_f32, 2.0e-8_f32];
    let operator = DiagonalF32Operator::<CudaRuntime>::new(&client, &exact);
    let mut runner = RobustRunner::try_new(&device, operator, 2)?;
    let pass = runner.run(2, 0x9876)?;
    let bounds = pass
        .ritz
        .ok_or("tiny-scale regression produced no Ritz value")?;
    assert_eq!(pass.steps, 2);
    assert_close(bounds.lambda_min, exact[0] as f64, 2.0e-6);
    assert_close(bounds.lambda_max, exact[1] as f64, 2.0e-6);

    // run_from_start applies the installed free-DOF projection before normalizing.
    let operator = DiagonalF32Operator::<CudaRuntime>::new(&client, &[2.0, 3.0]);
    let mut runner = RobustRunner::try_new(&device, operator, 2)?;
    runner.set_free_mask(&[0, 1])?;
    let pass = runner.run_from_start(2, &[1.0, 1.0])?;
    let bounds = pass
        .ritz
        .ok_or("masked-start regression produced no Ritz value")?;
    assert_eq!(pass.steps, 1);
    assert_close(bounds.lambda_min, 3.0, 1.0e-12);
    assert_close(bounds.lambda_max, 3.0, 1.0e-12);

    Ok(())
}
