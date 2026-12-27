use ferrec::{item, Ranking};
use pyo3::{buffer::PyBuffer, exceptions::PyValueError, prelude::*};

fn invalid() -> PyErr {
    PyValueError::new_err("invalid EASE input")
}

fn square(w: &PyBuffer<f64>) -> PyResult<usize> {
    match w.shape() {
        &[n, m] if n == m && n > 0 => Ok(n),
        _ => Err(invalid()),
    }
}

#[pyfunction]
pub fn ease_gram(
    py: Python<'_>,
    ptr: PyBuffer<i32>,
    ids: PyBuffer<i32>,
    out: PyBuffer<f64>,
) -> PyResult<()> {
    item::gram(
        &ptr.to_vec(py)?,
        &ids.to_vec(py)?,
        square(&out)?,
        out.as_mut_slice(py).ok_or_else(invalid)?,
        None,
    )
    .map_err(super::invalid)
}

#[pyfunction]
pub fn rp3_gram(
    py: Python<'_>,
    ptr: PyBuffer<i32>,
    ids: PyBuffer<i32>,
    out: PyBuffer<f64>,
    penalty: PyBuffer<f64>,
) -> PyResult<()> {
    item::gram(
        &ptr.to_vec(py)?,
        &ids.to_vec(py)?,
        square(&out)?,
        out.as_mut_slice(py).ok_or_else(invalid)?,
        Some(&penalty.to_vec(py)?),
    )
    .map_err(super::invalid)
}

#[pyfunction]
pub fn normalize_inverse(py: Python<'_>, weights: PyBuffer<f64>) -> PyResult<()> {
    item::normalize_inverse(
        weights.as_mut_slice(py).ok_or_else(invalid)?,
        square(&weights)?,
    )
    .map_err(super::invalid)
}

#[pyfunction]
pub fn ease_batch(
    py: Python<'_>,
    ptr: PyBuffer<i32>,
    ids: PyBuffer<i32>,
    weights: PyBuffer<f64>,
    k: usize,
) -> PyResult<Vec<Ranking>> {
    let n = square(&weights)?;

    item::rank(
        &ptr.to_vec(py)?,
        &ids.to_vec(py)?,
        n,
        weights.as_slice(py).ok_or_else(invalid)?,
        k,
        |v| v.get(),
    )
    .map_err(super::invalid)
}
