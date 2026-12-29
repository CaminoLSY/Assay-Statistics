//! PyO3 bindings for the `assay_delayed_rust` extension module.
//!
//! This file is compiled only with the `python` feature (enabled by maturin).
//! All numerical work lives in the safe-Rust core; the binding layer validates
//! Python arguments, copies borrowed NumPy views into owned buffers or returns
//! freshly allocated arrays, runs the core without holding the GIL, and builds
//! Python summary dictionaries.

use numpy::ndarray::{Array2, Array3};
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::dgp::{DgpParams, MIN_POPULATION};
use crate::{
    resolve_threads, run_batch, run_e2e_delay, sha256_hex_bytes, summarize_outputs, DelaySummary,
    EstimatorParams, RepOutput, MAX_THREADS, METHODS,
};

const SUMMARY_SCHEMA: &str = "assay-native-mc-summary/v1";

fn value_error(message: impl Into<String>) -> PyErr {
    PyValueError::new_err(message.into())
}

type PyArrayPair<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>);

/// Run the estimator kernel on pre-drawn replication arrays.
///
/// `z`, `channel`, `selected`, `observed_time`, `observed_event` are 2D arrays
/// of shape `(n_replications, population)`; `threads=None` uses the available
/// parallelism. Returns `(estimates, standard_errors)`, each `(n_replications, 4)`
/// in `METHODS` order (`naive`, `ipw`, `dr`, `calibrated`).
#[pyfunction]
#[pyo3(signature = (z, channel, selected, observed_time, observed_event, horizon, n_bins, threads=None))]
#[allow(clippy::too_many_arguments)]
fn run_replications<'py>(
    py: Python<'py>,
    z: PyReadonlyArray2<'py, f64>,
    channel: PyReadonlyArray2<'py, i64>,
    selected: PyReadonlyArray2<'py, bool>,
    observed_time: PyReadonlyArray2<'py, f64>,
    observed_event: PyReadonlyArray2<'py, bool>,
    horizon: f64,
    n_bins: isize,
    threads: Option<isize>,
) -> PyResult<PyArrayPair<'py>> {
    let shape = z.shape();
    let (n_rep, n) = (shape[0], shape[1]);
    let expected = [n_rep, n];
    if channel.shape() != expected {
        return Err(value_error(format!(
            "channel has shape {:?}, expected {:?}",
            channel.shape(),
            expected
        )));
    }
    if selected.shape() != expected {
        return Err(value_error(format!(
            "selected has shape {:?}, expected {:?}",
            selected.shape(),
            expected
        )));
    }
    if observed_time.shape() != expected {
        return Err(value_error(format!(
            "observed_time has shape {:?}, expected {:?}",
            observed_time.shape(),
            expected
        )));
    }
    if observed_event.shape() != expected {
        return Err(value_error(format!(
            "observed_event has shape {:?}, expected {:?}",
            observed_event.shape(),
            expected
        )));
    }
    if n_rep == 0 {
        return Err(value_error("at least one replication is required"));
    }
    if n == 0 {
        return Err(value_error("population per replication must be at least 1"));
    }
    if n_bins <= 0 {
        return Err(value_error("n_bins must be at least 1"));
    }
    if !horizon.is_finite() {
        return Err(value_error("horizon must be finite"));
    }
    let threads_usize = match threads {
        None => None,
        Some(value) if value <= 0 || value as usize > MAX_THREADS => {
            return Err(value_error(format!(
                "threads must be between 1 and {MAX_THREADS}"
            )));
        }
        Some(value) => Some(value as usize),
    };
    // Validate through the core resolver before copying any data.
    resolve_threads(threads_usize).map_err(value_error)?;

    let z_owned: Vec<f64> = z.as_array().iter().copied().collect();
    let channel_owned: Vec<f64> = channel
        .as_array()
        .iter()
        .map(|&value| value as f64)
        .collect();
    let selected_owned: Vec<bool> = selected.as_array().iter().copied().collect();
    let time_owned: Vec<f64> = observed_time.as_array().iter().copied().collect();
    let event_owned: Vec<bool> = observed_event.as_array().iter().copied().collect();
    let params = EstimatorParams {
        horizon,
        n_bins: n_bins as usize,
    };
    let results = py
        .detach(move || {
            run_batch(
                &z_owned,
                &channel_owned,
                &selected_owned,
                &time_owned,
                &event_owned,
                n_rep,
                n,
                params,
                threads_usize,
            )
        })
        .map_err(value_error)?;

    let n_methods = METHODS.len();
    let mut est_flat = Vec::with_capacity(n_rep * n_methods);
    let mut se_flat = Vec::with_capacity(n_rep * n_methods);
    for row in &results {
        est_flat.extend_from_slice(&row.estimates);
        se_flat.extend_from_slice(&row.standard_errors);
    }
    let est_array = Array2::from_shape_vec((n_rep, n_methods), est_flat)
        .map_err(|err| value_error(format!("failed to shape estimate output: {err}")))?;
    let se_array = Array2::from_shape_vec((n_rep, n_methods), se_flat)
        .map_err(|err| value_error(format!("failed to shape standard error output: {err}")))?;
    Ok((est_array.into_pyarray(py), se_array.into_pyarray(py)))
}

/// Fused native draw + estimate over one or more delay levels.
///
/// Draws each replication with the pure-Rust Philox4x32-10 counter stream and
/// evaluates all four estimators and their standard errors in one Rayon pass
/// with reusable per-worker scratch buffers. Returns a dict:
///
/// * `"methods"`: `["naive", "ipw", "dr", "calibrated"]`;
/// * `"delays"`: list of delay values, length `D`;
/// * `"estimates"`: float64 array of shape `(D, n_replications, 4)`;
/// * `"standard_errors"`: float64 array of shape `(D, n_replications, 4)`.
///
/// `threads=None` uses available parallelism; valid range `1..=256`.
#[pyfunction]
#[pyo3(signature = (
    seed, population, n_replications, delays,
    horizon, n_bins,
    share0, share1, base_rate0, base_rate1,
    select_intercept0, select_intercept1,
    select_slope0, select_slope1, risk_slope,
    threads=None
))]
#[allow(clippy::too_many_arguments)]
fn run_native_e2e<'py>(
    py: Python<'py>,
    seed: u64,
    population: isize,
    n_replications: isize,
    delays: Vec<f64>,
    horizon: f64,
    n_bins: isize,
    share0: f64,
    share1: f64,
    base_rate0: f64,
    base_rate1: f64,
    select_intercept0: f64,
    select_intercept1: f64,
    select_slope0: f64,
    select_slope1: f64,
    risk_slope: f64,
    threads: Option<isize>,
) -> PyResult<Bound<'py, PyDict>> {
    if delays.is_empty() {
        return Err(value_error("at least one delay level is required"));
    }
    for &delay in &delays {
        if !delay.is_finite() || !(0.0..1.0).contains(&delay) {
            return Err(value_error("delay must be finite and in [0, 1)"));
        }
    }
    if population < MIN_POPULATION as isize {
        return Err(value_error(format!(
            "population must be at least {MIN_POPULATION} (got {population})"
        )));
    }
    if n_replications < 1 {
        return Err(value_error("n_replications must be at least 1"));
    }
    if n_bins < 1 {
        return Err(value_error("n_bins must be at least 1"));
    }
    let threads_usize = match threads {
        None => None,
        Some(value) if value <= 0 || value as usize > MAX_THREADS => {
            return Err(value_error(format!(
                "threads must be between 1 and {MAX_THREADS}"
            )));
        }
        Some(value) => Some(value as usize),
    };
    let workers = resolve_threads(threads_usize).map_err(value_error)?;
    let base = DgpParams {
        population: population as usize,
        horizon,
        n_bins: n_bins as usize,
        share0,
        share1,
        base_rate0,
        base_rate1,
        select_intercept0,
        select_intercept1,
        select_slope0,
        select_slope1,
        risk_slope,
        delay: 0.0,
    };
    base.validate().map_err(value_error)?;
    let n_rep = n_replications as usize;
    let n_delays = delays.len();
    let delays_for_run = delays.clone();

    let results = py
        .detach(move || -> Result<Vec<Vec<RepOutput>>, String> {
            let mut all = Vec::with_capacity(delays_for_run.len());
            for &delay in &delays_for_run {
                let params = DgpParams { delay, ..base };
                all.push(run_e2e_delay(&params, n_rep, seed, Some(workers))?);
            }
            Ok(all)
        })
        .map_err(value_error)?;

    let n_methods = METHODS.len();
    let mut est_flat = Vec::with_capacity(n_delays * n_rep * n_methods);
    let mut se_flat = Vec::with_capacity(n_delays * n_rep * n_methods);
    for level in &results {
        for row in level {
            est_flat.extend_from_slice(&row.estimates);
            se_flat.extend_from_slice(&row.standard_errors);
        }
    }
    let est_array = Array3::from_shape_vec((n_delays, n_rep, n_methods), est_flat)
        .map_err(|err| value_error(format!("failed to shape estimate output: {err}")))?;
    let se_array = Array3::from_shape_vec((n_delays, n_rep, n_methods), se_flat)
        .map_err(|err| value_error(format!("failed to shape standard error output: {err}")))?;

    let out = PyDict::new(py);
    out.set_item("methods", METHODS.to_vec())?;
    out.set_item("delays", delays)?;
    out.set_item("estimates", est_array.into_pyarray(py))?;
    out.set_item("standard_errors", se_array.into_pyarray(py))?;
    Ok(out)
}

fn summary_to_py_dict<'py>(
    py: Python<'py>,
    summary: &DelaySummary,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("schema", SUMMARY_SCHEMA)?;
    dict.set_item("delay", summary.delay)?;
    dict.set_item("replications", summary.replications)?;
    dict.set_item("theta_true", summary.theta_true)?;
    let methods = PyDict::new(py);
    for (m, name) in METHODS.iter().enumerate() {
        let item = &summary.methods[m];
        let method_dict = PyDict::new(py);
        method_dict.set_item("bias", item.bias)?;
        method_dict.set_item("rmse", item.rmse)?;
        method_dict.set_item("mean_estimate", item.mean_estimate)?;
        method_dict.set_item("mean_se", item.mean_se)?;
        method_dict.set_item("coverage", item.coverage)?;
        methods.set_item(*name, method_dict)?;
    }
    dict.set_item("methods", methods)?;
    dict.set_item("horizon", summary.horizon)?;
    dict.set_item("n_bins", summary.n_bins)?;
    Ok(dict)
}

/// Summarize native e2e output arrays and return a SHA-256 run receipt.
///
/// `estimates` and `standard_errors` have shape `(D, R, 4)` in `METHODS`
/// order; `delays` has length `D`. Returns a dict with the same schema as
/// `native_bridge.build_run_summary` per delay plus `receipt_json` and
/// `receipt_sha256` over `{"schema", "theta_true", "delays"}`. Canonical JSON
/// uses Python's `json.dumps(..., sort_keys=True, separators=(",", ":"),
/// allow_nan=False)` so the receipt formula matches the Python bridge.
#[pyfunction]
#[pyo3(signature = (estimates, standard_errors, delays, theta_true, horizon, n_bins))]
fn summarize_native_e2e<'py>(
    py: Python<'py>,
    estimates: PyReadonlyArray3<'py, f64>,
    standard_errors: PyReadonlyArray3<'py, f64>,
    delays: Vec<f64>,
    theta_true: f64,
    horizon: f64,
    n_bins: isize,
) -> PyResult<Bound<'py, PyDict>> {
    let shape = estimates.shape();
    if shape.len() != 3 {
        return Err(value_error("estimates must be a 3D array (D, R, 4)"));
    }
    if standard_errors.shape() != shape {
        return Err(value_error(format!(
            "standard_errors has shape {:?}, expected {:?}",
            standard_errors.shape(),
            shape
        )));
    }
    let (n_delays, n_rep, n_methods) = (shape[0], shape[1], shape[2]);
    if n_methods != METHODS.len() {
        return Err(value_error(format!(
            "last dimension must be {}, got {n_methods}",
            METHODS.len()
        )));
    }
    if n_delays == 0 || n_delays != delays.len() {
        return Err(value_error(
            "delays length must match the first dimension (at least 1)",
        ));
    }
    if n_rep == 0 {
        return Err(value_error("at least one replication is required"));
    }
    if n_bins <= 0 {
        return Err(value_error("n_bins must be at least 1"));
    }
    if !theta_true.is_finite() {
        return Err(value_error("theta_true must be finite"));
    }
    if !horizon.is_finite() || horizon <= 0.0 {
        return Err(value_error("horizon must be finite and positive"));
    }
    for &delay in &delays {
        if !delay.is_finite() {
            return Err(value_error("delay must be finite"));
        }
    }

    let est_view = estimates.as_array();
    let se_view = standard_errors.as_array();
    let mut summaries: Vec<DelaySummary> = Vec::with_capacity(n_delays);
    for (k, &delay) in delays.iter().enumerate() {
        let mut outputs = Vec::with_capacity(n_rep);
        for rep in 0..n_rep {
            let mut est = [0.0_f64; 4];
            let mut se = [0.0_f64; 4];
            for (m, slot) in est.iter_mut().enumerate() {
                *slot = est_view[[k, rep, m]];
            }
            for (m, slot) in se.iter_mut().enumerate() {
                *slot = se_view[[k, rep, m]];
            }
            outputs.push(RepOutput {
                estimates: est,
                standard_errors: se,
            });
        }
        summaries.push(
            summarize_outputs(&outputs, theta_true, delay, horizon, n_bins as usize)
                .map_err(value_error)?,
        );
    }

    let payload = PyDict::new(py);
    payload.set_item("schema", SUMMARY_SCHEMA)?;
    payload.set_item("theta_true", theta_true)?;
    let delay_dicts = PyList::empty(py);
    for summary in &summaries {
        delay_dicts.append(summary_to_py_dict(py, summary)?)?;
    }
    payload.set_item("delays", delay_dicts.clone())?;

    let json = py.import("json")?;
    let dumps = json.getattr("dumps")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("sort_keys", true)?;
    kwargs.set_item("separators", PyTuple::new(py, [",", ":"])?)?;
    kwargs.set_item("allow_nan", false)?;
    let canonical: String = dumps
        .call((&payload,), Some(&kwargs))?
        .extract()
        .map_err(|err| value_error(format!("failed to serialize summary JSON: {err}")))?;
    let digest = sha256_hex_bytes(canonical.as_bytes());

    let out = PyDict::new(py);
    out.set_item("schema", SUMMARY_SCHEMA)?;
    out.set_item("theta_true", theta_true)?;
    out.set_item("delays", delay_dicts)?;
    out.set_item("receipt_json", canonical)?;
    out.set_item("receipt_sha256", digest)?;
    Ok(out)
}

/// SHA-256 digest of a `str` (UTF-8) or `bytes`-like object, as lowercase hex.
#[pyfunction]
fn sha256_hex(data: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(text) = data.extract::<String>() {
        return Ok(sha256_hex_bytes(text.as_bytes()));
    }
    if let Ok(bytes) = data.extract::<Vec<u8>>() {
        return Ok(sha256_hex_bytes(&bytes));
    }
    Err(value_error("sha256_hex expects str or bytes"))
}

/// Static engine metadata for manifests and diagnostics.
#[pyfunction]
fn engine_info(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let info = PyDict::new(py);
    info.set_item("version", env!("CARGO_PKG_VERSION"))?;
    info.set_item("max_threads", MAX_THREADS)?;
    info.set_item("methods", METHODS.to_vec())?;
    info.set_item("rng", "philox4x32-10")?;
    info.set_item(
        "available_parallelism",
        std::thread::available_parallelism()
            .map(|value| value.get())
            .unwrap_or(1),
    )?;
    Ok(info)
}

#[pymodule]
fn assay_delayed_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(run_replications, m)?)?;
    m.add_function(wrap_pyfunction!(run_native_e2e, m)?)?;
    m.add_function(wrap_pyfunction!(summarize_native_e2e, m)?)?;
    m.add_function(wrap_pyfunction!(sha256_hex, m)?)?;
    m.add_function(wrap_pyfunction!(engine_info, m)?)?;
    Ok(())
}
