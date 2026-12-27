use crate::{Error, Result};
use nalgebra::DMatrix;

const BLOCK: usize = 96;

pub(super) fn inverse_upper(a: &mut DMatrix<f64>) -> Result<()> {
    let n = a.nrows();
    for k in (0..n).step_by(BLOCK) {
        let b = BLOCK.min(n - k);
        let end = k + b;
        let l = a
            .view((k, k), (b, b))
            .into_owned()
            .cholesky()
            .ok_or(Error("singular EASE matrix"))?
            .l();
        if end < n {
            let mut panel_t = a.view((end, k), (n - end, b)).transpose();
            if !l.solve_lower_triangular_mut(&mut panel_t) {
                return Err(Error("invalid Cholesky panel"));
            }
            let panel = panel_t.transpose();
            for j in (end..n).step_by(BLOCK) {
                let w = BLOCK.min(n - j);
                a.view_mut((j, j), (n - j, w)).gemm(
                    -1.,
                    &panel.rows(j - end, n - j),
                    &panel_t.columns(j - end, w),
                    1.,
                );
            }
            a.view_mut((end, k), (n - end, b)).copy_from(&panel);
        }
        // Multiply before overwriting the lower block because the leading block is already inverted.
        if k > 0 {
            let mut left = DMatrix::zeros(b, k);
            for j in (0..k).step_by(BLOCK) {
                left.columns_mut(j, BLOCK).gemm(
                    -1.,
                    &a.view((k, j), (b, k - j)),
                    &a.view((j, j), (k - j, BLOCK)),
                    0.,
                );
            }
            if !l.solve_lower_triangular_mut(&mut left) {
                return Err(Error("invalid triangular inverse"));
            }
            a.view_mut((k, 0), (b, k)).copy_from(&left);
        }
        let mut diag = DMatrix::identity(b, b);
        if !l.solve_lower_triangular_mut(&mut diag) {
            return Err(Error("invalid Cholesky diagonal"));
        }
        a.view_mut((k, k), (b, b)).copy_from(&diag);
    }
    // Column-major upper entries become the row-major lower triangle used by normalization.
    for k in (0..n).step_by(BLOCK) {
        let b = BLOCK.min(n - k);
        let panel_t = a.view((k, k), (n - k, b)).transpose();
        for j in (k..n).step_by(BLOCK) {
            let w = BLOCK.min(n - j);
            let product = panel_t.columns(j - k, n - j) * a.view((j, j), (n - j, w));
            a.view_mut((k, j), (b, w)).copy_from(&product);
        }
    }
    Ok(())
}
