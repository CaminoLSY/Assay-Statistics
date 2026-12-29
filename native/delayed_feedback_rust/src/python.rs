//! PyO3 bindings for the `assay_delayed_rust` extension module.
//!
//! This file is compiled only with the `python` feature (enabled by maturin).
//! All numerical work lives in the safe-Rust core; the binding layer validates
//! Python arguments, copies the borrowed NumPy views into owned buffers, runs
//! the core without holding the GIL, and returns contiguous float64 arrays.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::{resolve_threads, run_batch, sha256_hex_bytes, EstimatorParams, MAX_THREADS, METHODS};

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
    m.add_function(wrap_pyfunction!(sha256_hex, m)?)?;
    m.add_function(wrap_pyfunction!(engine_info, m)?)?;
    Ok(())
}
