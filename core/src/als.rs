use crate::{check_shape, trained_ranker, Csr, Error, FactorModel, Result, SplitMix64};
use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;
impl Csr {
    fn transpose(&self, count: usize) -> Self {
        let mut ptr = vec![0; count + 1];
        for &j in self.ids.iter() {
            ptr[j + 1] += 1;
        }
        for j in 0..count {
            ptr[j + 1] += ptr[j];
        }
        let mut next = ptr[..count].to_vec();
        let mut ids = vec![0; self.ids.len()];
        let mut data = vec![0.; self.data.len()];
        for (i, w) in self.ptr.windows(2).enumerate() {
            for p in w[0]..w[1] {
                let j = self.ids[p];
                ids[next[j]] = i;
                data[next[j]] = self.data[p];
                next[j] += 1;
            }
        }
        Self {
            ptr: ptr.into(),
            ids: ids.into(),
            data,
            items: self.users(),
        }
    }

    fn row(&self, i: usize) -> Row<'_> {
        let range = self.ptr[i]..self.ptr[i + 1];
        Row {
            ids: &self.ids[range.clone()],
            values: &self.data[range],
        }
    }
}

#[derive(Clone, Copy)]
struct Row<'a> {
    ids: &'a [usize],
    values: &'a [f64],
}

impl<'a> IntoIterator for Row<'a> {
    type Item = (&'a usize, &'a f64);
    type IntoIter = std::iter::Zip<std::slice::Iter<'a, usize>, std::slice::Iter<'a, f64>>;
    fn into_iter(self) -> Self::IntoIter {
        self.ids.iter().zip(self.values)
    }
}

struct System<'a> {
    y: &'a DMatrix<f64>,
    gram: DMatrix<f64>,
}

impl System<'_> {
    fn direct(&self, row: Row<'_>) -> Result<DVector<f64>> {
        let mut a = self.gram.clone();
        let mut b = DVector::zeros(a.nrows());
        for (&j, &v) in row {
            let col = self.y.column(j);
            a.ger(v.abs() - 1., &col, &col, 1.);
            if v > 0. {
                b.axpy(v, &col, 1.);
            }
        }
        Ok(a.cholesky().ok_or(Error("singular system"))?.solve(&b))
    }

    fn apply(&self, row: Row<'_>, input: &DVector<f64>, out: &mut DVector<f64>, residual: bool) {
        let sign = if residual { -1. } else { 1. };
        #[cfg(target_arch = "x86_64")]
        if matches!(input.len(), 64 | 128) && is_x86_feature_detected!("avx2") {
            unsafe {
                let args = (input.as_slice(), out.as_mut_slice());
                if input.len() == 64 && is_x86_feature_detected!("avx512f") {
                    self.apply_avx512(row, args, residual)
                } else if input.len() == 64 {
                    self.apply_avx::<64>(row, args, residual)
                } else {
                    self.apply_avx::<128>(row, args, residual)
                }
            }
            return;
        }
        out.gemv(sign, &self.gram, input, 0.);
        for (&j, &v) in row {
            let y = self.y.column(j);
            let dot = (v.abs() - 1.) * y.dot(input);
            out.axpy(if residual { v.max(0.) - dot } else { dot }, &y, 1.);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn apply_avx<const N: usize>(
        &self,
        row: Row<'_>,
        (input, out): (&[f64], &mut [f64]),
        residual: bool,
    ) {
        let x: &[f64; N] = input.try_into().unwrap();
        let result: &mut [f64; N] = out.try_into().unwrap();
        result.fill(0.);
        for (col, &a) in self.gram.as_slice().as_chunks::<N>().0.iter().zip(x) {
            let scale = if residual { -a } else { a };
            for k in 0..N {
                result[k] += scale * col[k];
            }
        }
        let columns = self.y.as_slice().as_chunks::<N>().0;
        for (&j, &v) in row {
            if !residual && v.abs() == 1. {
                continue;
            }
            let col = &columns[j];
            let mut sums = [0.; 8];
            for (a, b) in col.as_chunks::<8>().0.iter().zip(x.as_chunks::<8>().0) {
                for k in 0..8 {
                    sums[k] += a[k] * b[k];
                }
            }
            let [a, b, c, d, e, f, g, h] = sums;
            let dot = (v.abs() - 1.) * (((a + e) + (c + g)) + ((b + f) + (d + h)));
            let scale = if residual { v.max(0.) - dot } else { dot };
            for k in 0..N {
                result[k] += scale * col[k];
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    fn apply_avx512(&self, row: Row<'_>, (input, out): (&[f64], &mut [f64]), residual: bool) {
        use std::arch::x86_64::*;
        let x: &[f64; 64] = input.try_into().unwrap();
        let lanes =
            |col: &[f64; 64]| unsafe { std::mem::transmute::<[f64; 64], [__m512d; 8]>(*col) };
        let inputs = lanes(x);
        let mut result = [_mm512_setzero_pd(); 8];
        for (col, &a) in self.gram.as_slice().as_chunks::<64>().0.iter().zip(x) {
            let scale = _mm512_set1_pd(if residual { -a } else { a });
            let values = lanes(col);
            for k in 0..8 {
                result[k] = _mm512_add_pd(result[k], _mm512_mul_pd(scale, values[k]));
            }
        }
        let columns = self.y.as_slice().as_chunks::<64>().0;
        for (&j, &v) in row {
            if !residual && v.abs() == 1. {
                continue;
            }
            let values = lanes(&columns[j]);
            let mut sums = _mm512_setzero_pd();
            for k in 0..8 {
                sums = _mm512_add_pd(sums, _mm512_mul_pd(values[k], inputs[k]));
            }
            // Match the AVX2 reduction tree even if the compiler changes its SIMD reduction order.
            let [a, b, c, d, e, f, g, h] =
                unsafe { std::mem::transmute::<__m512d, [f64; 8]>(sums) };
            let dot = (v.abs() - 1.) * (((a + e) + (c + g)) + ((b + f) + (d + h)));
            let scale = _mm512_set1_pd(if residual { v.max(0.) - dot } else { dot });
            for k in 0..8 {
                result[k] = _mm512_add_pd(result[k], _mm512_mul_pd(scale, values[k]));
            }
        }
        let output: &mut [f64; 64] = out.try_into().unwrap();
        *output = unsafe { std::mem::transmute::<[__m512d; 8], [f64; 64]>(result) };
    }

    fn cg(&self, row: Row<'_>, start: &[f64], steps: usize) -> Result<DVector<f64>> {
        let mut x = DVector::from_column_slice(start);
        let mut r = DVector::zeros(start.len());
        self.apply(row, &x, &mut r, true);
        let mut p = r.clone();
        let mut ap = DVector::zeros(p.len());
        let mut norm = r.norm_squared();
        if !norm.is_finite() {
            return Err(Error("nonfinite CG residual"));
        }
        let tolerance = norm * 1e-24;
        for _ in 0..steps {
            if norm <= tolerance {
                break;
            }
            self.apply(row, &p, &mut ap, false);
            let denom = p.dot(&ap);
            if !denom.is_finite() || denom <= 0. {
                return Err(Error("invalid CG step"));
            }
            let scale = norm / denom;
            x.axpy(scale, &p, 1.);
            r.axpy(-scale, &ap, 1.);
            let next = r.norm_squared();
            if !next.is_finite() {
                return Err(Error("nonfinite CG residual"));
            }
            p.axpy(1., &r, next / norm);
            norm = next;
        }
        Ok(x)
    }
}

fn update(
    rows: &Csr,
    fixed: &DMatrix<f64>,
    reg: f64,
    target: &mut DMatrix<f64>,
    steps: usize,
    pool: Option<&rayon::ThreadPool>,
) -> Result<()> {
    let width = fixed.nrows();
    let gram = fixed * fixed.transpose() + DMatrix::identity(width, width) * reg;
    let system = System { y: fixed, gram };
    let solve = |(i, out): (usize, &mut [f64])| {
        let row = rows.row(i);
        if row.ids.is_empty() {
            out.fill(0.);
            return Ok(());
        }
        let x = if steps == 0 {
            system.direct(row)?
        } else {
            system.cg(row, out, steps)?
        };
        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error("nonfinite solution"));
        }
        out.copy_from_slice(x.as_slice());
        Ok(())
    };
    let output = target.as_mut_slice();
    match pool {
        Some(pool) => pool.install(|| output.par_chunks_mut(width).enumerate().try_for_each(solve)),
        None => output.chunks_mut(width).enumerate().try_for_each(solve),
    }
}

pub fn train_als(
    rows: &Csr,
    mut items: DMatrix<f64>,
    reg: f64,
    iterations: usize,
    pool: Option<&rayon::ThreadPool>,
    cg: Option<(DMatrix<f64>, usize)>,
) -> Result<FactorModel> {
    let width = items.nrows();
    check_shape(width, width)?;
    check_shape(width, rows.users())?;
    if rows.items() != items.ncols()
        || !reg.is_finite()
        || reg <= 0.
        || iterations == 0
        || items.iter().any(|x| !x.is_finite())
    {
        return Err(Error("invalid ALS input"));
    }
    let (mut users, steps) = match cg {
        Some((users, steps))
            if steps > 0
                && users.shape() == (width, rows.users())
                && users.iter().all(|v| v.is_finite()) =>
        {
            (users, steps)
        }
        None => (DMatrix::zeros(width, rows.users()), 0),
        _ => return Err(Error("invalid CG initialization")),
    };
    let cols = rows.transpose(items.ncols());
    for _ in 0..iterations {
        update(rows, &items, reg, &mut users, steps, pool)?;
        update(&cols, &users, reg, &mut items, steps, pool)?;
    }
    drop(cols);
    trained_ranker(users, items)
}

#[derive(Clone, Copy)]
pub struct AlsOptions {
    pub factors: usize,
    pub iterations: usize,
    pub regularization: f64,
    pub alpha: f64,
    pub cg_steps: Option<usize>,
    pub seed: u64,
}

impl Default for AlsOptions {
    fn default() -> Self {
        Self {
            factors: 16,
            iterations: 5,
            regularization: 0.1,
            alpha: 1.,
            cg_steps: None,
            seed: 0,
        }
    }
}

pub fn fit_als(x: &Csr, options: AlsOptions) -> Result<FactorModel> {
    let AlsOptions {
        factors,
        iterations,
        regularization,
        alpha,
        cg_steps,
        seed,
    } = options;
    check_shape(factors, factors)?;
    check_shape(factors, x.users())?;
    check_shape(factors, x.items())?;
    if !alpha.is_finite()
        || alpha <= 0.
        || !regularization.is_finite()
        || regularization <= 0.
        || iterations == 0
        || cg_steps == Some(0)
    {
        return Err(Error("invalid ALS parameters"));
    }
    let mut rng = SplitMix64(seed);
    let mut random = |n| DMatrix::from_fn(factors, n, |_, _| rng.unit() * 0.01);
    let cg = cg_steps.map(|s| (random(x.users()), s));
    let items = random(x.items());
    let mut scaled;
    let rows = if alpha == 1. {
        x
    } else {
        scaled = x.clone();
        for v in &mut scaled.data {
            *v *= alpha;
            if !v.is_finite() {
                return Err(Error("confidence overflow"));
            }
        }
        &scaled
    };
    train_als(rows, items, regularization, iterations, None, cg)
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn avx512_preserves_avx2_accumulation_order() {
        if !is_x86_feature_detected!("avx512f") || !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rng = SplitMix64(42);
        let mut number = || rng.unit() * 2. - 1.;
        let y = DMatrix::from_fn(64, 503, |_, _| number());
        let gram = DMatrix::from_fn(64, 64, |_, _| number());
        let input: Vec<_> = (0..64).map(|_| number()).collect();
        let ids: Vec<_> = (0..503).step_by(2).collect();
        let values: Vec<_> = (0..ids.len())
            .map(|i| [10., -1., 1., 0., -2.5, 0.125][i % 6])
            .collect();
        let system = System { y: &y, gram };
        for n in [0, 1, 2, 3, 4, 7, 8, 9, 31, 64, 127, ids.len()] {
            let row = Row {
                ids: &ids[..n],
                values: &values[..n],
            };
            for residual in [false, true] {
                let mut expected = [0.; 64];
                let mut actual = [0.; 64];
                unsafe {
                    system.apply_avx::<64>(row, (&input, &mut expected), residual);
                    system.apply_avx512(row, (&input, &mut actual), residual);
                }
                assert_eq!(expected.map(f64::to_bits), actual.map(f64::to_bits));
            }
        }
    }
}
