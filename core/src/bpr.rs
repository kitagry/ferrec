use crate::{
    check_shape, trained_ranker, validate_indices, Csr, Error, FactorModel, Result, SplitMix64,
};
use nalgebra::DMatrix;
use std::sync::Arc;

#[derive(Clone, Copy)]
pub struct BprOptions {
    pub factors: usize,
    pub iterations: usize,
    pub learning_rate: f64,
    pub regularization: f64,
    pub seed: u64,
    pub verify_negative_samples: bool,
}

impl Default for BprOptions {
    fn default() -> Self {
        Self {
            factors: 64,
            iterations: 10,
            learning_rate: 0.01,
            regularization: 0.01,
            seed: 0,
            verify_negative_samples: true,
        }
    }
}

pub fn fit_bpr(x: &Csr, opts: BprOptions) -> Result<FactorModel> {
    x.positive()?;
    let nnz = x.ids.len();
    if nnz == 0 || opts.factors == 0 || opts.iterations == 0 {
        return Err(Error("invalid BPR parameters"));
    }
    let width = opts.factors.checked_add(1).ok_or(Error("invalid width"))?;
    check_shape(width, x.users())?;
    check_shape(width, x.items())?;
    let mut rng = SplitMix64(opts.seed);
    let mut random =
        |n| DMatrix::from_fn(width, n, |_, _| (rng.unit() - 0.5) / opts.factors as f64);
    let mut users = random(x.users());
    let mut items = random(x.items());
    for (u, w) in x.ptr.windows(2).enumerate() {
        if w[0] == w[1] {
            users.column_mut(u).fill(0.);
        }
        users[(width - 1, u)] = 1.;
    }
    let mut seen = vec![false; x.items()];
    for &i in x.ids.iter() {
        seen[i] = true;
    }
    for (i, active) in seen.into_iter().enumerate() {
        if !active {
            items.column_mut(i).fill(0.);
        }
    }
    let mut trainer = BprTrainer::new(
        x.ptr.clone(),
        x.ids.clone(),
        users,
        items,
        opts.learning_rate,
        opts.regularization,
        opts.verify_negative_samples,
    )?;
    let mut pairs = Vec::with_capacity(nnz.min(32768) * 2);
    for _ in 0..opts.iterations {
        for start in (0..nnz).step_by(32768) {
            pairs.clear();
            pairs.extend((0..2 * (nnz - start).min(32768)).map(|_| rng.sample(nnz as u64)));
            trainer.step(&pairs)?;
        }
    }
    trainer.finish()
}

pub struct BprTrainer {
    ptr: Arc<Vec<usize>>,
    ids: Arc<Vec<usize>>,
    owners: Vec<usize>,
    known: Option<(usize, Vec<u64>)>,
    users: DMatrix<f64>,
    items: DMatrix<f64>,
    rate: f64,
    reg: f64,
    verify: bool,
}

impl BprTrainer {
    pub fn new(
        ptr: Arc<Vec<usize>>,
        ids: Arc<Vec<usize>>,
        users: DMatrix<f64>,
        items: DMatrix<f64>,
        rate: f64,
        reg: f64,
        verify: bool,
    ) -> Result<Self> {
        validate_indices(items.ncols(), &ptr, &ids)?;
        if ids.is_empty()
            || users.nrows() < 2
            || users.nrows() != items.nrows()
            || users.ncols() != ptr.len() - 1
            || users.row(users.nrows() - 1).iter().any(|&b| b != 1.)
            || !rate.is_finite()
            || rate <= 0.
            || !reg.is_finite()
            || reg < 0.
            || users.iter().chain(items.iter()).any(|x| !x.is_finite())
        {
            return Err(Error("invalid BPR input"));
        }
        let mut owners = vec![0; ids.len()];
        for (u, w) in ptr.windows(2).enumerate() {
            owners[w[0]..w[1]].fill(u);
        }
        let known = if verify {
            bit_words(users.ncols(), items.ncols(), ids.len()).map(|stride| {
                let mut bits = vec![0u64; users.ncols() * stride];
                for (&u, &i) in owners.iter().zip(ids.iter()) {
                    bits[u * stride + i / 64] |= 1 << (i % 64);
                }
                (stride, bits)
            })
        } else {
            None
        };
        Ok(Self {
            ptr,
            ids,
            owners,
            known,
            users,
            items,
            rate,
            reg,
            verify,
        })
    }
    pub fn step(&mut self, pairs: &[i64]) -> Result<()> {
        if !pairs.len().is_multiple_of(2) {
            return Err(Error("expected BPR sample pairs"));
        }
        let Self {
            owners,
            ids,
            ptr,
            known,
            verify,
            users,
            items,
            rate,
            reg,
        } = self;
        let mut valid = Vec::with_capacity(512);
        for chunk in pairs.as_chunks::<2>().0.chunks(512) {
            valid.clear();
            for pair in chunk {
                let (p, q) = (pair[0] as usize, pair[1] as usize);
                if p >= ids.len() || q >= ids.len() {
                    return Err(Error("invalid BPR sample"));
                }
                let (u, i, j) = (owners[p], ids[p], ids[q]);
                if i == j
                    || match known.as_ref() {
                        Some((stride, bits)) => bits[u * stride + j / 64] & (1 << (j % 64)) != 0,
                        None => *verify && ids[ptr[u]..ptr[u + 1]].binary_search(&j).is_ok(),
                    }
                {
                    continue;
                }
                valid.push((u, i, j));
            }
            update_batch(&valid, users, items, *rate, *reg);
        }
        Ok(())
    }
    pub fn finish(self) -> Result<FactorModel> {
        let Self {
            users,
            items,
            owners,
            ptr,
            ids,
            known,
            ..
        } = self;
        drop((owners, ptr, ids, known));
        trained_ranker(users, items)
    }
}
fn bit_words(rows: usize, cols: usize, nnz: usize) -> Option<usize> {
    let stride = cols.div_ceil(64);
    let words = rows.checked_mul(stride)?;
    (words <= nnz && words <= (32 << 20) / size_of::<u64>()).then_some(stride)
}

fn update_batch(
    valid: &[(usize, usize, usize)],
    users: &mut DMatrix<f64>,
    items: &mut DMatrix<f64>,
    rate: f64,
    reg: f64,
) {
    let width = users.nrows();
    #[cfg(target_arch = "x86_64")]
    let avx = width == 65 && is_x86_feature_detected!("avx2");

    for (_index, &(u, i, j)) in valid.iter().enumerate() {
        #[cfg(target_arch = "x86_64")]
        if avx {
            if let Some(&(a, b, c)) = valid.get(_index + 5) {
                prefetch(&users.as_slice()[a * 65..][..65]);
                prefetch(&items.as_slice()[b * 65..][..65]);
                prefetch(&items.as_slice()[c * 65..][..65]);
            }
        }
        let user = &mut users.as_mut_slice()[u * width..(u + 1) * width];
        let (left, right) = items.as_mut_slice().split_at_mut(i.max(j) * width);
        let first = &mut left[i.min(j) * width..][..width];
        let second = &mut right[..width];
        let (pos, neg) = if i < j {
            (first, second)
        } else {
            (second, first)
        };
        #[cfg(target_arch = "x86_64")]
        if avx {
            unsafe { update_64(user, pos, neg, rate, reg) };
            continue;
        }
        update_bpr(user, pos, neg, rate, reg);
    }
}

#[cfg(target_arch = "x86_64")]
fn prefetch(row: &[f64]) {
    use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
    for k in (0..65).step_by(8) {
        unsafe {
            _mm_prefetch((&row[k] as *const f64).cast(), _MM_HINT_T0);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn update_64(user: &mut [f64], pos: &mut [f64], neg: &mut [f64], rate: f64, reg: f64) {
    update_bpr(&mut user[..65], &mut pos[..65], &mut neg[..65], rate, reg);
}

#[inline(always)]
fn update_bpr(user: &mut [f64], pos: &mut [f64], neg: &mut [f64], rate: f64, reg: f64) {
    let width = user.len();
    let score = user
        .iter()
        .zip(pos.iter().zip(neg.iter()))
        .map(|(x, (a, b))| x * (a - b))
        .sum::<f64>();
    let grad = 1. / (1. + score.exp());
    for k in 0..width - 1 {
        let x = user[k];
        user[k] += rate * (grad * (pos[k] - neg[k]) - reg * x);
        pos[k] += rate * (grad * x - reg * pos[k]);
        neg[k] += rate * (-grad * x - reg * neg[k]);
    }
    let b = width - 1;
    pos[b] += rate * (grad - reg * pos[b]);
    neg[b] += rate * (-grad - reg * neg[b]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_membership() {
        assert_eq!(bit_words(5400, 3500, 472500), Some(55));
        assert_eq!(bit_words(100_000, 100_000, 100_000), None);
        assert_eq!(bit_words(100_000, 100_000, usize::MAX), None);
        assert_eq!(bit_words(usize::MAX, usize::MAX, usize::MAX), None);
    }
}
