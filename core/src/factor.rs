use crate::{Error, Ranking, Result, Rows};
use rayon::prelude::*;
const LANES: usize = 16;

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
        let rows = 0..users.len();
        match pool {
            Some(pool) => pool.install(|| rows.into_par_iter().map(compute).collect()),
            None => rows.map(compute).collect(),
        }
    }
}
impl FactorModel {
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
