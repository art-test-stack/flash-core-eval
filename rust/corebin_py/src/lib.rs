//! PyO3 bindings for the corebin v1 Rust reader.
//!
//! Exposes `corebin_py.read(path) -> dict` (flat records converted to Python
//! objects inside Rust, so conversion time is measurable from Python) and
//! `corebin_py.digest(path) -> str`.  Strict mode lives on the Python side:
//! `flash_core_eval.data.read_prepared_rust(strict=True)` raises instead of falling
//! back when this module is not importable.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::path::Path;

/// Read + strictly validate a corebin v1 file; returns a dict of flat lists:
/// token_ids, row_offsets, qid_idx, task_idx, score_start, score_end, gold,
/// cropped, strings, question_ids, tasks, options, n_rows, n_strings,
/// total_tokens, content_digest, file_sha256.
#[pyfunction]
fn read(path: &str, py: Python<'_>) -> PyResult<PyObject> {
    let raw = std::fs::read(Path::new(path))
        .map_err(|e| PyValueError::new_err(format!("io error: {}", e)))?;
    let p = corebin::Prepared::from_bytes(&raw)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let d = PyDict::new(py);
    d.set_item("n_rows", p.n_rows)?;
    d.set_item("n_strings", p.n_strings)?;
    d.set_item("total_tokens", p.total_tokens)?;
    d.set_item("token_ids", PyList::new(py, p.token_ids.iter())?)?;
    d.set_item("row_offsets", PyList::new(py, p.row_offsets.iter())?)?;
    d.set_item("qid_idx", PyList::new(py, p.qid_idx.iter())?)?;
    d.set_item("task_idx", PyList::new(py, p.task_idx.iter())?)?;
    d.set_item("score_start", PyList::new(py, p.score_start.iter())?)?;
    d.set_item("score_end", PyList::new(py, p.score_end.iter())?)?;
    d.set_item("gold", PyList::new(py, p.gold.iter())?)?;
    d.set_item("cropped", PyList::new(py, p.cropped.iter())?)?;
    d.set_item("strings", PyList::new(py, p.strings.iter())?)?;
    d.set_item("question_ids", PyList::new(py, p.question_ids.iter())?)?;
    d.set_item("tasks", PyList::new(py, p.tasks.iter())?)?;
    d.set_item("options", PyList::new(py, p.options.iter())?)?;
    d.set_item("content_digest", p.content_digest())?;
    d.set_item("file_sha256", corebin::sha256::hex(&raw))?;
    Ok(d.into_any().unbind().into())
}

/// sha256 over the canonical decoded records of a corebin v1 file.
#[pyfunction]
fn digest(path: &str) -> PyResult<String> {
    let p = corebin::Prepared::from_file(Path::new(path))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(p.content_digest())
}

/// sha256 of the raw file bytes.
#[pyfunction]
fn file_digest(path: &str) -> PyResult<String> {
    let raw = std::fs::read(Path::new(path))
        .map_err(|e| PyValueError::new_err(format!("io error: {}", e)))?;
    Ok(corebin::sha256::hex(&raw))
}

#[pymodule]
fn corebin_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read, m)?)?;
    m.add_function(wrap_pyfunction!(digest, m)?)?;
    m.add_function(wrap_pyfunction!(file_digest, m)?)?;
    Ok(())
}
