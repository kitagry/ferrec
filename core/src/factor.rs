use crate::{Error, Ranking, Result, Rows};
use rayon::prelude::*;
const LANES: usize = 16;
#[cfg(target_arch = "x86_64")]
const TILE: usize = 8;

pub struct FactorModel {
    users: Rows,
    count: usize,
    blocks: Vec<[f64; LANES]>,
}

impl FactorModel {
    pub fn new(users: Rows, items: Rows) -> Result<Self> {
        let width = items.first().map_or(0, Vec::len);
        Self::pack(users, width, items.iter().map(Vec::as_slice))
    }

    pub(crate) fn pack<'a>(
        users: Rows,
        width: usize,
        items: impl ExactSizeIterator<Item = &'a [f64]>,
    ) -> Result<Self> {
        let count = items.len();
        if width == 0
            || count == 0
            || users.is_empty()
            || users
                .iter()
                .any(|r| r.len() != width || r.iter().any(|v| !v.is_finite()))
        {
            return Err(Error("invalid user factors"));
        }
        let blocks_len = crate::check_shape(count.div_ceil(LANES), width)?;
        crate::check_shape(blocks_len, LANES)?;
        let mut blocks = vec![[0.; LANES]; blocks_len];
        for (i, row) in items.enumerate() {
            if row.len() != width || row.iter().any(|v| !v.is_finite()) {
                return Err(Error("invalid item factors"));
            }
            for (j, &v) in row.iter().enumerate() {
                blocks[i / LANES * width + j][i % LANES] = v;
            }
        }
        Ok(Self {
            users,
            count,
            blocks,
        })
    }

    pub fn users(&self) -> &[Vec<f64>] {
        &self.users
    }
    pub fn item_count(&self) -> usize {
        self.count
    }
    pub fn items(&self) -> Rows {
        let width = self.blocks.len() / self.count.div_ceil(LANES);
        (0..self.count)
            .map(|i| {
                let start = i / LANES * width;
                self.blocks[start..start + width]
                    .iter()
                    .map(|v| v[i % LANES])
                    .collect()
            })
            .collect()
    }

    pub fn recommend(&self, user: usize, known: &[usize], k: usize) -> Result<Ranking> {
        let mut excluded = vec![false; self.count];
        for &i in known {
            *excluded.get_mut(i).ok_or(Error("invalid item"))? = true;
        }
        self.rank(user, &excluded, k)
    }

    pub fn recommend_batch(
        &self,
        users: &[usize],
        ptr: &[usize],
        ids: &[usize],
        k: usize,
    ) -> Result<Vec<Ranking>> {
        self.batch(users, ptr, ids, k, None)
    }
    pub fn batch(
        &self,
        users: &[usize],
        ptr: &[usize],
        ids: &[usize],
        k: usize,
        pool: Option<&rayon::ThreadPool>,
    ) -> Result<Vec<Ranking>> {
        if ptr.len() != users.len() + 1
            || ptr.first() != Some(&0)
            || ptr.last() != Some(&ids.len())
            || ptr.windows(2).any(|w| w[0] > w[1])
            || ids.iter().any(|&id| id >= self.count)
        {
            return Err(Error("invalid batch CSR"));
        }

        let compute = |i: usize| {
            let mut excluded = vec![false; self.count];
            for &id in &ids[ptr[i]..ptr[i + 1]] {
                excluded[id] = true;
            }
            self.rank(users[i], &excluded, k)
        };
        #[cfg(target_arch = "x86_64")]
        if pool.is_none()
            && users.len() >= TILE
            && (1..=32).contains(&k)
            && is_x86_feature_detected!("avx512f")
        {
            let mut output = Vec::with_capacity(users.len());
            let (tiles, tail) = users.as_chunks::<TILE>();
            for (t, tile) in tiles.iter().enumerate() {
                let offsets = &ptr[t * TILE..=t * TILE + TILE];
                output.extend(unsafe { self.rank_tile(tile, offsets, ids, k)? });
            }
            for i in users.len() - tail.len()..users.len() {
                output.push(compute(i)?);
            }
            return Ok(output);
        }
        let rows = 0..users.len();
        match pool {
            Some(pool) => pool.install(|| rows.into_par_iter().map(compute).collect()),
            None => rows.map(compute).collect(),
        }
    }
}
impl FactorModel {
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    fn rank_tile(
        &self,
        users: &[usize; TILE],
        ptr: &[usize],
        ids: &[usize],
        k: usize,
    ) -> Result<[Ranking; TILE]> {
        use std::arch::x86_64::*;
        let width = self.users[0].len();
        let mut weights = vec![[0.; TILE]; width];
        let mut masks = vec![[0u16; TILE]; self.count.div_ceil(LANES)];
        for (i, &user) in users.iter().enumerate() {
            let x = self.users.get(user).ok_or(Error("invalid user"))?;
            for (w, &a) in weights.iter_mut().zip(x) {
                w[i] = a;
            }
            for &id in &ids[ptr[i]..ptr[i + 1]] {
                masks[id / LANES][i] |= 1 << (id % LANES);
            }
        }
        if !self.count.is_multiple_of(LANES) {
            masks
                .last_mut()
                .unwrap()
                .iter_mut()
                .for_each(|v| *v |= u16::MAX << (self.count % LANES));
        }
        let mut best = [(); TILE].map(|_| Vec::with_capacity(k + 1));
        let mut cutoff = [f64::NEG_INFINITY; TILE];
        for (index, (block, mask)) in self.blocks.chunks_exact(width).zip(masks).enumerate() {
            let mut sums = [[_mm512_setzero_pd(); 2]; TILE];
            for (w, col) in weights.iter().zip(block) {
                let [lo, hi]: [__m512d; 2] = unsafe { std::mem::transmute(*col) };
                for i in 0..TILE {
                    let a = _mm512_set1_pd(w[i]);
                    sums[i][0] = _mm512_add_pd(sums[i][0], _mm512_mul_pd(a, lo));
                    sums[i][1] = _mm512_add_pd(sums[i][1], _mm512_mul_pd(a, hi));
                }
            }
            for i in 0..TILE {
                let scores: [f64; LANES] = unsafe { std::mem::transmute(sums[i]) };
                for (lane, &score) in scores.iter().enumerate() {
                    if mask[i] & (1 << lane) != 0 {
                        continue;
                    }
                    if !score.is_finite() {
                        return Err(Error("score overflow"));
                    }
                    if score > cutoff[i] {
                        let pos = best[i].partition_point(|&(_, s)| s >= score);
                        best[i].insert(pos, (index * LANES + lane, score));
                        best[i].truncate(k);
                        if best[i].len() == k {
                            cutoff[i] = best[i][k - 1].1;
                        }
                    }
                }
            }
        }
        Ok(best.map(|v| v.into_iter().unzip()))
    }

    pub fn rank(&self, user: usize, excluded: &[bool], k: usize) -> Result<Ranking> {
        if excluded.len() != self.count {
            return Err(Error("invalid mask"));
        }
        let x = self.users.get(user).ok_or(Error("invalid user"))?;
        let order =
            |a: &(usize, f64), b: &(usize, f64)| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0));
        let small = k <= 32;
        let mut best = Vec::with_capacity(if small { k + 1 } else { self.count });
        let mut cutoff = f64::NEG_INFINITY;
        for (index, (block, mask)) in self
            .blocks
            .chunks_exact(x.len())
            .zip(excluded.chunks(LANES))
            .enumerate()
        {
            let mut sums = [0.; LANES];
            for (&weight, column) in x.iter().zip(block) {
                for lane in 0..LANES {
                    sums[lane] += weight * column[lane];
                }
            }
            for (lane, (&score, &skip)) in sums.iter().zip(mask).enumerate() {
                if skip {
                    continue;
                }
                if !score.is_finite() {
                    return Err(Error("score overflow"));
                }
                let entry = (index * LANES + lane, score);
                if !small {
                    best.push(entry);
                } else if score > cutoff && k > 0 {
                    let pos = best.partition_point(|&(_, s)| s >= score);
                    best.insert(pos, entry);
                    best.truncate(k);
                    if best.len() == k {
                        cutoff = best[k - 1].1;
                    }
                }
            }
        }
        if !small {
            if k < best.len() {
                best.select_nth_unstable_by(k, order);
                best.truncate(k);
            }
            best.sort_unstable_by(order);
        }
        Ok(best.into_iter().unzip())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiled_ranking_matches_single_calls() {
        for width in [1, 7, 64, 65, 128] {
            let row = |i: usize| {
                (0..width)
                    .map(|j| ((i * 23 + j * 7) % 31) as f64 / 13. - 1.)
                    .collect()
            };
            let model =
                FactorModel::new((0..11).map(row).collect(), (0..67).map(row).collect()).unwrap();
            let users = [8, 2, 0, 3, 0, 4, 7, 10, 9, 5, 1, 3, 2, 0, 8, 5, 10];
            let ptr: Vec<_> = (0..=users.len()).map(|i| 3 * i).collect();
            let ids: Vec<_> = users.iter().flat_map(|&i| [66, i, i]).collect();
            for k in [0, 1, 10, 32, 33, 70] {
                let batch = model.recommend_batch(&users, &ptr, &ids, k).unwrap();
                for (i, &u) in users.iter().enumerate() {
                    assert_eq!(batch[i], model.recommend(u, &[66, u], k).unwrap());
                }
            }
        }
    }

    #[test]
    fn tiled_ranking_rejects_only_visible_overflow() {
        let model = FactorModel::new(vec![vec![f64::MAX]], vec![vec![-2.]; 17]).unwrap();
        let ids: Vec<_> = (0..8).flat_map(|_| 0..17).collect();
        let ptr: Vec<_> = (0..=8).map(|i| 17 * i).collect();
        let empty = model.recommend_batch(&[0; 8], &ptr, &ids, 10).unwrap();
        assert!(empty.iter().all(|r| r.0.is_empty()));
        assert!(model.recommend_batch(&[0; 8], &[0; 9], &[], 10).is_err());
        assert!(model.recommend_batch(&[1; 8], &[0; 9], &[], 10).is_err());
    }
}
