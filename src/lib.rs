mod ease;
use pyo3::{buffer::PyBuffer, exceptions::PyValueError, prelude::*};

use ferrec::{train_als, BprTrainer, Csr, FactorModel, Ranking, Rows};
fn invalid(error: ferrec::Error) -> PyErr {
    PyValueError::new_err(error.to_string())
}

#[pyclass]
struct Pool(rayon::ThreadPool);

#[pymethods]
impl Pool {
    #[new]
    fn new(threads: usize) -> PyResult<Self> {
        if threads == 0 || threads > rayon::max_num_threads() {
            return Err(PyValueError::new_err("invalid thread count"));
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map(Self)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    }

    #[getter]
    fn threads(&self) -> usize {
        self.0.current_num_threads()
    }
}

struct NativeBuffer<T: pyo3::buffer::Element>(PyBuffer<T>);

impl<T: pyo3::buffer::Element> FromPyObject<'_> for NativeBuffer<T> {
    fn extract_bound(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let buffer = PyBuffer::<T>::get(obj)?;
        // PyO3 can accept a swapped buffer whose bytes would be read in native order.
        let swapped = match buffer.format().to_bytes().first() {
            Some(b'>' | b'!') => cfg!(target_endian = "little"),
            Some(b'<') => cfg!(target_endian = "big"),
            _ => false,
        };
        if swapped {
            return Err(PyValueError::new_err("expected native byte order"));
        }
        Ok(Self(buffer))
    }
}

#[derive(FromPyObject)]
enum Indices {
    Int32(NativeBuffer<i32>),
    Other(Vec<usize>),
}

impl Indices {
    fn into_vec(self, py: Python<'_>) -> PyResult<Vec<usize>> {
        match self {
            Self::Int32(NativeBuffer(b)) if b.dimensions() == 1 => {
                if let Some(slice) = b.as_slice(py) {
                    Ok(slice.iter().map(|v| v.get() as usize).collect())
                } else {
                    Ok(b.to_vec(py)?.into_iter().map(|v| v as usize).collect())
                }
            }
            Self::Int32(_) => Err(PyValueError::new_err("expected one-dimensional indices")),
            Self::Other(v) => Ok(v),
        }
    }
}

#[derive(FromPyObject)]
enum Values {
    Double(NativeBuffer<f64>),
    Single(NativeBuffer<f32>),
}

#[derive(FromPyObject)]
enum Confidence {
    Double(NativeBuffer<f64>),
    Other(Vec<f64>),
}

#[pyclass]
struct Ranker(FactorModel);

#[pymethods]
impl Ranker {
    #[new]
    fn new(users: Rows, items: Rows) -> PyResult<Self> {
        FactorModel::new(users, items).map(Self).map_err(invalid)
    }

    #[getter]
    fn users<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyList>> {
        pyo3::types::PyList::new(py, self.0.users())
    }
    #[getter]
    fn items(&self) -> Rows {
        self.0.items()
    }

    fn top(&self, user: usize, known: Vec<usize>, k: usize) -> PyResult<Ranking> {
        self.0.recommend(user, &known, k).map_err(invalid)
    }
    fn batch(
        &self,
        py: Python<'_>,
        users: Vec<usize>,
        ptr: Indices,
        ids: Indices,
        k: usize,
        pool: Option<&Pool>,
    ) -> PyResult<Vec<Ranking>> {
        let ptr = ptr.into_vec(py)?;
        let ids = ids.into_vec(py)?;
        py.allow_threads(|| self.0.batch(&users, &ptr, &ids, k, pool.map(|p| &p.0)))
            .map_err(invalid)
    }
    fn top_csr(
        &self,
        py: Python<'_>,
        user: usize,
        ids: PyBuffer<i32>,
        data: Values,
        k: usize,
    ) -> PyResult<Option<Ranking>> {
        match data {
            Values::Double(NativeBuffer(b)) => self.top_buffer(py, user, ids, b, k),
            Values::Single(NativeBuffer(b)) => self.top_buffer(py, user, ids, b, k),
        }
    }
}

impl Ranker {
    fn top_buffer<T: pyo3::buffer::Element + Into<f64>>(
        &self,
        py: Python<'_>,
        user: usize,
        ids: PyBuffer<i32>,
        data: PyBuffer<T>,
        k: usize,
    ) -> PyResult<Option<Ranking>> {
        let (Some(ids), Some(data)) = (ids.as_slice(py), data.as_slice(py)) else {
            return Ok(None);
        };
        if ids.len() != data.len() {
            return Err(PyValueError::new_err("invalid CSR lengths"));
        }
        let mut excluded = vec![false; self.0.item_count()];
        for (i, v) in ids.iter().zip(data) {
            let slot = excluded
                .get_mut(i.get() as usize)
                .ok_or_else(|| PyValueError::new_err("invalid item"))?;
            if *slot {
                return Ok(None);
            }
            let value = v.get().into();
            if !value.is_finite() {
                return Err(PyValueError::new_err("nonfinite interactions"));
            }
            *slot = value != 0.;
        }
        self.0.rank(user, &excluded, k).map(Some).map_err(invalid)
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ease::ease_gram, m)?)?;
    m.add_function(wrap_pyfunction!(ease::normalize_inverse, m)?)?;
    m.add_function(wrap_pyfunction!(ease::rp3_gram, m)?)?;
    m.add_function(wrap_pyfunction!(ease::ease_batch, m)?)?;
    m.add_function(wrap_pyfunction!(ease::ease_one, m)?)?;
    m.add_function(wrap_pyfunction!(train, m)?)?;
    m.add_function(wrap_pyfunction!(train_bpr, m)?)?;
    m.add_class::<Pool>()?;
    m.add_class::<Ranker>()
}

use nalgebra::DMatrix;

#[derive(FromPyObject)]
enum Initial {
    Buffer(PyBuffer<f64>),
    Lists(Rows),
}

impl Initial {
    fn into_matrix(self, py: Python<'_>) -> PyResult<DMatrix<f64>> {
        let invalid = || PyValueError::new_err("invalid initial factors");
        let (width, count, data) = match self {
            Self::Buffer(b) => {
                let &[count, width] = b.shape() else {
                    return Err(invalid());
                };
                (width, count, b.to_vec(py)?)
            }
            Self::Lists(rows) => {
                let width = rows.first().ok_or_else(invalid)?.len();
                if rows.iter().any(|r| r.len() != width) {
                    return Err(invalid());
                }
                (width, rows.len(), rows.into_iter().flatten().collect())
            }
        };
        if width == 0
            || count == 0
            || width.checked_mul(count) != Some(data.len())
            || data.iter().any(|v| !v.is_finite())
        {
            return Err(invalid());
        }
        Ok(DMatrix::from_vec(width, count, data))
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Preserve positional arguments at the Python boundary"
)]
#[pyfunction(signature=(ptr,ids,data,items,reg,iterations,*,pool=None,cg=None))]
fn train(
    py: Python<'_>,
    ptr: Indices,
    ids: Indices,
    data: Confidence,
    items: Initial,
    reg: f64,
    iterations: usize,
    pool: Option<&Pool>,
    cg: Option<(Initial, usize)>,
) -> PyResult<Ranker> {
    let ptr = ptr.into_vec(py)?;
    let ids = ids.into_vec(py)?;
    let data = match data {
        Confidence::Double(NativeBuffer(b)) if b.dimensions() == 1 => b.to_vec(py)?,
        Confidence::Double(_) => {
            return Err(PyValueError::new_err("expected one-dimensional values"))
        }
        Confidence::Other(v) => v,
    };
    let items = items.into_matrix(py)?;
    let cg = cg
        .map(|(x, steps)| x.into_matrix(py).map(|x| (x, steps)))
        .transpose()?;
    py.allow_threads(move || {
        let x = Csr::from_confidence(items.ncols(), ptr, ids, data)?;
        train_als(&x, items, reg, iterations, pool.map(|p| &p.0), cg)
    })
    .map(Ranker)
    .map_err(invalid)
}
#[pyfunction]
fn train_bpr(
    py: Python<'_>,
    ptr: Vec<usize>,
    ids: Vec<usize>,
    users: Initial,
    items: Initial,
    samples: &Bound<'_, PyAny>,
    options: (f64, f64, bool),
) -> PyResult<Ranker> {
    let (rate, reg, verify) = options;
    let mut trainer = BprTrainer::new(
        ptr.into(),
        ids.into(),
        users.into_matrix(py)?,
        items.into_matrix(py)?,
        rate,
        reg,
        verify,
    )
    .map_err(invalid)?;
    for batch in samples.try_iter()? {
        let pairs = batch?.extract::<PyBuffer<i64>>()?.to_vec(py)?;
        py.allow_threads(|| trainer.step(&pairs)).map_err(invalid)?;
    }
    py.allow_threads(move || trainer.finish())
        .map(Ranker)
        .map_err(invalid)
}
