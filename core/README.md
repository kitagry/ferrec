# ferrec

CPU recommendation in double precision. The crate requires neither Python nor an external BLAS.

Run `cargo run --release --example recommend -p ferrec` for [all four models](examples/recommend.rs). To use the crate from a neighboring Rust project, add `ferrec = { path = "../ferrec/core" }` under `[dependencies]`, adjusting the relative path to the crate root.

```rust
use ferrec::{fit_ease, Csr, Result};

fn main() -> Result<()> {
    let x = Csr::new(3, vec![0, 2, 4], vec![0, 1, 0, 2], vec![1.; 4])?;
    let model = fit_ease(&x, 1.)?;
    let (ids, scores) = model.recommend(&[0, 1], 10)?;
    assert_eq!(ids, [2]);
    assert_eq!(scores.len(), 1);
    Ok(())
}
```

## Training

`Csr::new(item_count, row_ptr, item_ids, values)` takes ownership of a user-by-item matrix. Both dimensions must be positive. Offsets increase monotonically from zero to the entry count. Empty rows are valid. Each row has strictly increasing zero-based IDs and finite nonzero values. For scaled ALS inputs, `Csr::from_confidence` also accepts zeros from underflow.

- ALS treats negative values as dislikes. Confidence is alpha times the magnitude. Use positive alpha and regularization. The direct solver is the default. Set `cg_steps: Some(3)` for conjugate gradients.
- BPR samples by stored frequency and skips known negative candidates by default. Use a positive learning rate and nonnegative regularization. Both factor models require positive factors and iterations, and CG steps must be positive when set.
- EASE requires positive regularization. RP3β uses alpha 1, nonnegative beta and no pruning. BPR, EASE and RP3β treat positive entries as binary interactions. BPR and EASE require at least one interaction.

## Ranking and limits

Supply known item IDs in any order, with duplicates allowed. Pass row offsets and IDs for a batch. ALS and BPR also need a trained user ID per row. EASE and RP3β take the current history, with offsets and IDs fitting i32. Results contain at most k unseen items, sorted by descending score then ascending ID.

Invalid shapes, CSR, parameters, IDs, nonfinite inputs and failed factorizations return errors. Allocation failure can abort the process. EASE and RP3β store row-major weights from input item to target item, requiring 8 bytes per pair. EASE training is cubic in item count. `users()` and `weights()` borrow storage. `items()` copies blocked factors into rows.

Rust uses SplitMix64 for repeatable ALS and BPR runs with the same input, seed, options and environment. Python uses NumPy default_rng. Rust uses blocked Cholesky and powf for EASE and RP3β. Python uses SciPy LAPACK and NumPy powers. Expect different random sequences and possible rounding differences.

Low-level `train_als` and `BprTrainer` take one user or item per column. BPR uses the last component for bias, with user bias fixed at one. Pass alternating positive and negative candidate CSR positions to `step`. Discard failed training runs. Give `item::gram` a zeroed square matrix. EASE writes its row-major lower triangle. `normalize_inverse` expects the inverse in that layout.

## License

[MIT](LICENSE) for ferrec. Dependencies retain their own licenses.
