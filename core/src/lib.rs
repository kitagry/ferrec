mod als;
mod bpr;
mod cholesky;
mod factor;
pub mod item;
pub use als::{fit_als, train_als, AlsOptions};
pub use bpr::{fit_bpr, BprOptions, BprTrainer};
pub use factor::FactorModel;
pub use item::{fit_ease, fit_rp3beta, ItemModel};
use nalgebra::DMatrix;
use std::sync::Arc;

pub type Rows = Vec<Vec<f64>>;
pub type Ranking = (Vec<usize>, Vec<f64>);
pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error(&'static str);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for Error {}

#[derive(Clone)]
pub struct Csr {
    ptr: Arc<Vec<usize>>,
    ids: Arc<Vec<usize>>,
    data: Vec<f64>,
    items: usize,
}

fn validate_indices(items: usize, ptr: &[usize], ids: &[usize]) -> Result<()> {
    if ptr.len() < 2
        || items == 0
        || ptr.first() != Some(&0)
        || ptr.last() != Some(&ids.len())
        || ptr.windows(2).any(|w| w[0] > w[1])
        || ids.iter().any(|&i| i >= items)
        || ptr
            .windows(2)
            .any(|w| ids[w[0]..w[1]].windows(2).any(|a| a[0] >= a[1]))
    {
        return Err(Error("expected sorted unique CSR indices"));
    }
    Ok(())
}

impl Csr {
    pub fn new(items: usize, ptr: Vec<usize>, ids: Vec<usize>, data: Vec<f64>) -> Result<Self> {
        if data.contains(&0.) {
            return Err(Error("expected nonzero CSR entries"));
        }
        Self::from_confidence(items, ptr, ids, data)
    }

    pub fn from_confidence(
        items: usize,
        ptr: Vec<usize>,
        ids: Vec<usize>,
        data: Vec<f64>,
    ) -> Result<Self> {
        validate_indices(items, &ptr, &ids)?;
        if data.len() != ids.len() || data.iter().any(|x| !x.is_finite()) {
            return Err(Error("expected finite CSR entries"));
        }
        Ok(Self {
            items,
            ptr: ptr.into(),
            ids: ids.into(),
            data,
        })
    }
    pub fn users(&self) -> usize {
        self.ptr.len() - 1
    }
    pub fn items(&self) -> usize {
        self.items
    }
    fn positive(&self) -> Result<()> {
        if self.data.iter().any(|&x| x <= 0.) {
            return Err(Error("expected positive interactions"));
        }
        Ok(())
    }
}

fn check_shape(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .filter(|&n| n > 0 && n <= isize::MAX as usize / size_of::<f64>())
        .ok_or(Error("invalid matrix size"))
}

struct SplitMix64(u64);
impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn sample(&mut self, n: u64) -> i64 {
        let threshold = n.wrapping_neg() % n;
        loop {
            let x = self.next();
            if x >= threshold {
                return (x % n) as i64;
            }
        }
    }
}

fn trained_ranker(users: DMatrix<f64>, items: DMatrix<f64>) -> Result<FactorModel> {
    let user_rows = users.column_iter().map(|c| c.as_slice().to_vec()).collect();
    drop(users);
    FactorModel::pack(
        user_rows,
        items.nrows(),
        items.as_slice().chunks_exact(items.nrows()),
    )
}
