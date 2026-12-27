use crate::{check_shape, Csr, Error, Ranking, Result};
use nalgebra::DMatrix;
use std::cell::Cell;

fn check(ptr: &[i32], ids: &[i32], n: usize) -> Result<()> {
    if ptr.first() != Some(&0)
        || ptr.last().copied().map(|v| v as usize) != Some(ids.len())
        || ptr.windows(2).any(|w| w[0] > w[1])
        || ids.iter().any(|&i| i as usize >= n)
    {
        return Err(Error("invalid history CSR"));
    }
    Ok(())
}

pub fn gram(
    ptr: &[i32],
    ids: &[i32],
    n: usize,
    out: &[Cell<f64>],
    penalty: Option<&[f64]>,
) -> Result<()> {
    check(ptr, ids, n)?;
    if check_shape(n, n)? != out.len()
        || penalty.is_some_and(|p| p.len() != n || p.iter().any(|v| !v.is_finite() || *v < 0.))
    {
        return Err(Error("invalid gram dimensions or penalty"));
    }
    let mut sources = vec![Vec::new(); n];
    for w in ptr.windows(2) {
        let row = &ids[w[0] as usize..w[1] as usize];
        if row.windows(2).any(|v| v[0] >= v[1]) {
            return Err(Error("expected canonical CSR"));
        }
        for (pos, &i) in row.iter().enumerate() {
            let end = if penalty.is_some() {
                w[1]
            } else {
                w[0] + pos as i32 + 1
            };
            sources[i as usize].push(w[0]..end);
        }
    }
    for (column, rows) in out.chunks_exact(n).zip(sources) {
        let degree = rows.len();
        if degree == 0 {
            continue;
        }
        for range in rows {
            let value = if penalty.is_some() {
                1. / (range.end - range.start) as f64
            } else {
                1.
            };
            for &j in &ids[range.start as usize..range.end as usize] {
                let cell = &column[j as usize];
                cell.set(cell.get() + value);
            }
        }
        if let Some(scale) = penalty {
            let inv = 1. / degree as f64;
            for (v, &p) in column.iter().zip(scale) {
                v.set(v.get() * inv * p);
            }
        }
    }
    Ok(())
}

pub fn normalize_inverse(weights: &[Cell<f64>], n: usize) -> Result<()> {
    if weights.len() != check_shape(n, n)? {
        return Err(Error("invalid inverse dimensions"));
    }
    let diag: Vec<_> = weights.iter().step_by(n + 1).map(|x| -x.get()).collect();
    if diag.iter().any(|&d| d >= 0. || !d.is_finite()) {
        return Err(Error("invalid inverse diagonal"));
    }
    for i in 0..n {
        for j in 0..i {
            let v = weights[i * n + j].get();
            let lower = v / diag[j];
            let upper = v / diag[i];
            if !lower.is_finite() || !upper.is_finite() {
                return Err(Error("nonfinite inverse or normalized weight"));
            }
            weights[i * n + j].set(lower);
            weights[j * n + i].set(upper);
        }
        weights[i * n + i].set(0.);
    }
    Ok(())
}

fn narrow(values: &[usize]) -> Result<Vec<i32>> {
    values
        .iter()
        .map(|&i| i32::try_from(i).map_err(|_| Error("item index exceeds i32")))
        .collect()
}

fn build(x: &Csr, penalty: Option<&[f64]>) -> Result<Vec<f64>> {
    x.positive()?;
    let size = check_shape(x.items, x.items)?;
    let mut data = vec![0.; size];
    gram(
        &narrow(&x.ptr)?,
        &narrow(&x.ids)?,
        x.items,
        Cell::from_mut(data.as_mut_slice()).as_slice_of_cells(),
        penalty,
    )?;
    Ok(data)
}

pub fn fit_ease(x: &Csr, regularization: f64) -> Result<ItemModel> {
    if x.ids.is_empty() || !regularization.is_finite() || regularization <= 0. {
        return Err(Error("invalid EASE input"));
    }
    let n = x.items;
    let mut a = DMatrix::from_vec(n, n, build(x, None)?);
    a.transpose_mut();
    for j in 0..n {
        a[(j, j)] += regularization;
    }
    let mut inverse = a;
    crate::cholesky::inverse_upper(&mut inverse)?;
    normalize_inverse(
        Cell::from_mut(inverse.as_mut_slice()).as_slice_of_cells(),
        n,
    )?;
    ItemModel::new(n, inverse.data.into())
}

pub fn fit_rp3beta(x: &Csr, beta: f64) -> Result<ItemModel> {
    if !beta.is_finite() || beta < 0. {
        return Err(Error("invalid beta"));
    }
    check_shape(x.items, x.items)?;
    let mut scale = vec![0.0_f64; x.items];
    for &i in x.ids.iter() {
        scale[i] += 1.;
    }
    for d in &mut scale {
        if *d > 0. {
            *d = d.powf(-beta);
        }
    }
    ItemModel::new(x.items, build(x, Some(&scale))?)
}

pub struct ItemModel {
    n: usize,
    weights: Vec<f64>,
}

impl ItemModel {
    pub fn new(n: usize, weights: Vec<f64>) -> Result<Self> {
        if check_shape(n, n)? != weights.len() || weights.iter().any(|x| !x.is_finite()) {
            return Err(Error("invalid item weights"));
        }
        Ok(Self { n, weights })
    }
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
    pub fn recommend(&self, history: &[usize], k: usize) -> Result<Ranking> {
        self.recommend_batch(&[0, history.len()], history, k)?
            .pop()
            .ok_or(Error("missing prediction"))
    }
    pub fn recommend_batch(&self, ptr: &[usize], ids: &[usize], k: usize) -> Result<Vec<Ranking>> {
        rank(
            &narrow(ptr)?,
            &narrow(ids)?,
            self.n,
            &self.weights,
            k,
            |x| *x,
        )
    }
}
#[inline(always)]
fn add<T>(
    scores: &mut [f64],
    weights: &[T],
    rows: &[&[i32]],
    n: usize,
    read: impl Fn(&T) -> f64 + Copy,
) {
    if rows.len() < 8 || rows.iter().map(|row| row.len()).sum::<usize>() < n {
        for (scores, row) in scores.chunks_exact_mut(n).zip(rows) {
            let (full, rest) = row.as_chunks::<8>();
            let column = |i: i32| &weights[i as usize * n..][..n];
            for group in full {
                let [a, b, c, d, e, f, g, h] = group.map(column);
                for z in 0..n {
                    scores[z] = scores[z]
                        + read(&a[z])
                        + read(&b[z])
                        + read(&c[z])
                        + read(&d[z])
                        + read(&e[z])
                        + read(&f[z])
                        + read(&g[z])
                        + read(&h[z]);
                }
            }
            let (fours, rest) = rest.as_chunks::<4>();
            for group in fours {
                let [a, b, c, d] = group.map(column);
                for k in 0..n {
                    scores[k] = scores[k] + read(&a[k]) + read(&b[k]) + read(&c[k]) + read(&d[k]);
                }
            }
            for &i in rest {
                let start = i as usize * n;
                for (s, w) in scores.iter_mut().zip(&weights[start..start + n]) {
                    *s += read(w);
                }
            }
        }
        return;
    }
    add_tiled(scores, weights, rows, n, read);
}

#[inline(always)]
fn add_tiled<T>(
    scores: &mut [f64],
    weights: &[T],
    rows: &[&[i32]],
    n: usize,
    read: impl Fn(&T) -> f64 + Copy,
) {
    const WIDTH: usize = 64;
    const PANEL: usize = 128;
    let mut remaining = rows.to_vec();
    // Visit source IDs in ascending order to preserve the sum for each user.
    for first in (0..n).step_by(PANEL) {
        let end = n.min(first + PANEL);
        for (out, history) in scores.chunks_exact_mut(n).zip(&mut remaining) {
            // Defer short panels to avoid rewriting every score for just a few additions.
            if end < n && history.get(7).is_none_or(|&i| i as usize >= end) {
                continue;
            }
            let split = history.partition_point(|&i| (i as usize) < end);
            let (panel, left) = history.split_at(split);
            *history = left;
            if panel.is_empty() {
                continue;
            }
            let (full, tail) = out.as_chunks_mut::<WIDTH>();
            for (j, sum) in full.iter_mut().enumerate() {
                let mut values = *sum;
                for &i in panel {
                    let w = &weights[i as usize * n + j * WIDTH..][..WIDTH];
                    for a in 0..WIDTH {
                        values[a] += read(&w[a]);
                    }
                }
                *sum = values;
            }
            for &i in panel {
                let end = (i as usize + 1) * n;
                let w = &weights[end - tail.len()..end];
                for (a, b) in tail.iter_mut().zip(w) {
                    *a += read(b);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn add_wide<T>(
    scores: &mut [f64],
    weights: &[T],
    rows: &[&[i32]],
    n: usize,
    read: impl Fn(&T) -> f64 + Copy,
) {
    add(scores, weights, rows, n, read)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn add_avx<T>(
    scores: &mut [f64],
    weights: &[T],
    rows: &[&[i32]],
    n: usize,
    read: impl Fn(&T) -> f64 + Copy,
) {
    add(scores, weights, rows, n, read)
}

fn top(scores: &mut [f64], row: &[i32], k: usize) -> Result<Ranking> {
    let count = k.min(scores.len() - row.len());
    if count == 0 {
        return Ok((vec![], vec![]));
    }
    if !scores.iter().fold(true, |ok, s| ok & s.is_finite()) {
        return Err(Error("nonfinite EASE scores"));
    }
    for &i in row {
        scores[i as usize] = f64::NEG_INFINITY;
    }
    if count > 32 {
        let mut all: Vec<_> = scores
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, s)| s.is_finite())
            .collect();
        all.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        all.truncate(count);
        return Ok(all.into_iter().unzip());
    }
    let mut best = Vec::with_capacity(count + 1);
    let mut threshold = f64::NEG_INFINITY;
    for (i, &s) in scores.iter().enumerate() {
        if s > threshold {
            let pos = best.partition_point(|&(_, v)| v >= s);
            best.insert(pos, (i, s));
            best.truncate(count);
            if best.len() == count {
                threshold = best[count - 1].1;
            }
        }
    }
    Ok(best.into_iter().unzip())
}

pub fn rank<T>(
    ptr: &[i32],
    ids: &[i32],
    n: usize,
    weights: &[T],
    k: usize,
    read: impl Fn(&T) -> f64 + Copy,
) -> Result<Vec<Ranking>> {
    check(ptr, ids, n)?;
    if check_shape(n, n)? != weights.len() {
        return Err(Error("invalid weights"));
    }
    let mut result = Vec::with_capacity(ptr.len() - 1);
    for start in (0..ptr.len() - 1).step_by(256) {
        let block = &ptr[start..(start + 257).min(ptr.len())];
        let mut rows = Vec::with_capacity(block.len() - 1);
        for w in block.windows(2) {
            let row = &ids[w[0] as usize..w[1] as usize];
            if row.windows(2).any(|a| a[0] >= a[1]) {
                let mut sorted = row.to_vec();
                sorted.sort_unstable();
                sorted.dedup();
                rows.push(std::borrow::Cow::Owned(sorted));
            } else {
                rows.push(std::borrow::Cow::Borrowed(row));
            }
        }
        let rows = rows.iter().map(|r| r.as_ref()).collect::<Vec<_>>();
        let mut scores = vec![0.; rows.len() * n];
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx512f") {
            unsafe {
                add_wide(&mut scores, weights, &rows, n, read);
            }
        } else if is_x86_feature_detected!("avx2") {
            unsafe {
                add_avx(&mut scores, weights, &rows, n, read);
            }
        } else {
            add(&mut scores, weights, &rows, n, read);
        }
        #[cfg(not(target_arch = "x86_64"))]
        add(&mut scores, weights, &rows, n, read);
        for (score, row) in scores.chunks_exact_mut(n).zip(rows) {
            result.push(top(score, row, k)?);
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiled_sums_keep_history_order() {
        for n in [31, 64, 127, 128, 129, 257, 517] {
            let weights: Vec<_> = (0..n * n)
                .map(|i| [1e16, 1., -1e16, 0.25, 3.][i % 5])
                .collect();
            let histories: Vec<Vec<i32>> = (0..256)
                .map(|u| (0..n as i32).filter(|i| (u + i) % 5 < 2).collect())
                .collect();
            let rows: Vec<_> = histories.iter().map(Vec::as_slice).collect();
            let mut scores = vec![0.; n * rows.len()];
            add_tiled(&mut scores, &weights, &rows, n, |v| *v);
            for (row, result) in rows.iter().zip(scores.chunks_exact(n)) {
                for (j, score) in result.iter().enumerate() {
                    let expected = row.iter().fold(0., |s, &i| s + weights[i as usize * n + j]);
                    assert_eq!(*score, expected);
                }
            }
        }
    }

    #[test]
    fn deferred_history_reaches_last_panel() {
        let n = 521;
        let weights: Vec<_> = (0..n * n)
            .map(|i| [1e16, 1., -1e16, 0.25, 3.][i % 5])
            .collect();
        let histories: Vec<Vec<i32>> = (0..=32)
            .map(|len| (0..len).map(|i| i * 13).collect())
            .collect();
        let rows: Vec<_> = histories.iter().map(Vec::as_slice).collect();
        let mut out = vec![0.; n * rows.len()];
        add_tiled(&mut out, &weights, &rows, n, |x| *x);
        for (row, result) in rows.iter().zip(out.chunks_exact(n)) {
            for (j, &v) in result.iter().enumerate() {
                assert_eq!(
                    v,
                    row.iter().fold(0., |s, &i| s + weights[i as usize * n + j])
                );
            }
        }
    }
}
