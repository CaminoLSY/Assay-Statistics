//! PyO3 bindings for the `adaptive_bandit_inference._core` extension module.
//!
//! Compiled only with the `python` feature (enabled by maturin). All
//! numerical work lives in the safe-Rust core; this layer validates Python
//! arguments, copies the contiguous `(R, T, 2)` uniform array into an owned
//! buffer, releases the GIL, and returns owned NumPy arrays.

use numpy::ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::bandit::Policy;
use crate::cs::{MAX_PEEKS, Z_975};
use crate::sim::{
    resolve_threads, run_replications as run_batch, validate_peeks, SimParams, MAX_THREADS,
    MIN_HORIZON, N_ESTIMATORS, N_SE,
};

fn value_error(message: impl Into<String>) -> PyErr {
    PyValueError::new_err(message.into())
}

/// Run a batch of adaptive-experiment replications on pre-drawn uniforms.
///
/// `uniforms` is a C-contiguous float64 array of shape `(n_replications,
/// horizon, 2)` holding `(u_select, u_reward)` pairs. Returns a dict of NumPy
/// arrays:
///
/// * `final_estimates`: `(R, 3)` final-T `[naive, ipw, aipw]`;
/// * `final_se`: `(R, 3)` final-T Wald standard errors `[naive, ipw, aipw]`;
/// * `naive_mask_lo`, `naive_mask_hi`, `aipw_mask_lo`, `aipw_mask_hi`,
///   `cs_mask_lo`, `cs_mask_hi`: `(R,)` uint64 peek bitmasks (bit `k` is set
///   iff the interval covers `delta = p1 - p0` at `peek_times[k]`);
/// * `ever_miss_wald_all_t`, `ever_miss_cs_all_t`: `(R,)` bool flags for any
///   violation over all steps `t = 2..=T` (Wald) or `t = 1..=T` (CS).
#[pyfunction]
#[pyo3(signature = (
    uniforms, p0, p1, policy, eta, eps_explore, alpha, t_scale, prior_strength,
    peek_times, threads=None
))]
#[allow(clippy::too_many_arguments)]
fn run_replications<'py>(
    py: Python<'py>,
    uniforms: PyReadonlyArray3<'py, f64>,
    p0: f64,
    p1: f64,
    policy: &str,
    eta: f64,
    eps_explore: f64,
    alpha: f64,
    t_scale: f64,
    prior_strength: f64,
    peek_times: Vec<usize>,
    threads: Option<isize>,
) -> PyResult<Bound<'py, PyDict>> {
    let shape = uniforms.shape();
    let (n_rep, horizon, n_cols) = (shape[0], shape[1], shape[2]);
    if n_cols != 2 {
        return Err(value_error(format!(
            "uniforms last dimension must be 2 (u_select, u_reward), got {n_cols}"
        )));
    }
    if n_rep == 0 {
        return Err(value_error("at least one replication is required"));
    }
    let parsed_policy = Policy::parse(policy).map_err(value_error)?;
    let threads_usize = match threads {
        None => None,
        Some(value) if value <= 0 || value as usize > MAX_THREADS => {
            return Err(value_error(format!(
                "threads must be between 1 and {MAX_THREADS}"
            )));
        }
        Some(value) => Some(value as usize),
    };
    let params = SimParams {
        horizon,
        p0,
        p1,
        policy: parsed_policy,
        eta,
        eps_explore,
        alpha,
        t_scale,
        prior_strength,
    };
    params.validate().map_err(value_error)?;
    validate_peeks(&peek_times, horizon).map_err(value_error)?;
    resolve_threads(threads_usize).map_err(value_error)?;

    let slice = uniforms
        .as_slice()
        .map_err(|_| value_error("uniforms must be a C-contiguous float64 array"))?;
    let owned: Vec<f64> = slice.to_vec();
    let peeks_for_run = peek_times;
    let result = py
        .detach(move || run_batch(&owned, n_rep, &params, &peeks_for_run, threads_usize))
        .map_err(value_error)?;

    let mut est_flat = Vec::with_capacity(n_rep * N_ESTIMATORS);
    let mut se_flat = Vec::with_capacity(n_rep * N_SE);
    let mut naive_lo = Vec::with_capacity(n_rep);
    let mut naive_hi = Vec::with_capacity(n_rep);
    let mut aipw_lo = Vec::with_capacity(n_rep);
    let mut aipw_hi = Vec::with_capacity(n_rep);
    let mut cs_lo = Vec::with_capacity(n_rep);
    let mut cs_hi = Vec::with_capacity(n_rep);
    for rep in 0..n_rep {
        est_flat.extend_from_slice(&result.final_estimates[rep]);
        se_flat.extend_from_slice(&result.final_se[rep]);
        naive_lo.push(result.naive_mask[rep].lo);
        naive_hi.push(result.naive_mask[rep].hi);
        aipw_lo.push(result.aipw_mask[rep].lo);
        aipw_hi.push(result.aipw_mask[rep].hi);
        cs_lo.push(result.cs_mask[rep].lo);
        cs_hi.push(result.cs_mask[rep].hi);
    }

    let out = PyDict::new(py);
    let est_array = Array2::from_shape_vec((n_rep, N_ESTIMATORS), est_flat)
        .map_err(|err| value_error(format!("failed to shape estimate output: {err}")))?;
    let se_array = Array2::from_shape_vec((n_rep, N_SE), se_flat)
        .map_err(|err| value_error(format!("failed to shape standard error output: {err}")))?;
    out.set_item("final_estimates", est_array.into_pyarray(py))?;
    out.set_item("final_se", se_array.into_pyarray(py))?;
    out.set_item("naive_mask_lo", Array1::from_vec(naive_lo).into_pyarray(py))?;
    out.set_item("naive_mask_hi", Array1::from_vec(naive_hi).into_pyarray(py))?;
    out.set_item("aipw_mask_lo", Array1::from_vec(aipw_lo).into_pyarray(py))?;
    out.set_item("aipw_mask_hi", Array1::from_vec(aipw_hi).into_pyarray(py))?;
    out.set_item("cs_mask_lo", Array1::from_vec(cs_lo).into_pyarray(py))?;
    out.set_item("cs_mask_hi", Array1::from_vec(cs_hi).into_pyarray(py))?;
    out.set_item(
        "ever_miss_wald_all_t",
        Array1::from_vec(result.ever_miss_wald_all_t).into_pyarray(py),
    )?;
    out.set_item(
        "ever_miss_cs_all_t",
        Array1::from_vec(result.ever_miss_cs_all_t).into_pyarray(py),
    )?;
    Ok(out)
}

/// Static engine metadata for manifests and diagnostics.
#[pyfunction]
fn engine_info(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let info = PyDict::new(py);
    info.set_item("version", env!("CARGO_PKG_VERSION"))?;
    info.set_item("max_threads", MAX_THREADS)?;
    info.set_item("min_horizon", MIN_HORIZON)?;
    info.set_item("max_peeks", MAX_PEEKS)?;
    info.set_item("z_975", Z_975)?;
    info.set_item("estimators", vec!["naive", "ipw", "aipw"])?;
    info.set_item(
        "available_parallelism",
        std::thread::available_parallelism()
            .map(|value| value.get())
            .unwrap_or(1),
    )?;
    Ok(info)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("Z_975", Z_975)?;
    m.add("MAX_PEEKS", MAX_PEEKS)?;
    m.add("MAX_THREADS", MAX_THREADS)?;
    m.add_function(wrap_pyfunction!(run_replications, m)?)?;
    m.add_function(wrap_pyfunction!(engine_info, m)?)?;
    Ok(())
}
