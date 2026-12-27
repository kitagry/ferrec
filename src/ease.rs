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

#[pyfunction]
pub(super) fn ease_one(
    py: Python<'_>,
    ids: super::NativeBuffer<i32>,
    data: super::Values,
    weights: super::NativeBuffer<f64>,
    k: usize,
) -> PyResult<Ranking> {
    let n = square(&weights.0)?;
    match data {
        super::Values::Single(values) => positive(py, &ids, values)?,
        super::Values::Double(values) => positive(py, &ids, values)?,
    }
    let ids = ids.0.to_vec(py)?;
    let w = weights.0.as_slice(py).ok_or_else(invalid)?;
    let len = i32::try_from(ids.len()).map_err(|_| invalid())?;
    item::rank(&[0, len], &ids, n, w, k, |v| v.get())
        .map_err(super::invalid)?
        .pop()
        .ok_or_else(invalid)
}

fn positive<T: pyo3::buffer::Element + Into<f64>>(
    py: Python<'_>,
    ids: &super::NativeBuffer<i32>,
    data: super::NativeBuffer<T>,
) -> PyResult<()> {
    if ids.0.dimensions() != 1
        || data.0.dimensions() != 1
        || ids.0.item_count() != data.0.item_count()
    {
        return Err(invalid());
    }
    if data.0.as_slice(py).ok_or_else(invalid)?.iter().any(|v| {
        let x: f64 = v.get().into();
        !x.is_finite() || x <= 0.
    }) {
        return Err(PyValueError::new_err(
            "expected positive finite interactions",
        ));
    }
    Ok(())
}
