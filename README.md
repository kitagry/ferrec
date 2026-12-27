# ferrec

ferrec (Ferrous + Rec) trains CPU recommenders on implicit feedback and ranks unseen items. The Rust crate works on its own. The Python API accepts SciPy CSR matrices.

## Try the four models

From the source root with a stable Rust toolchain, run the Rust example or build the Python extension. The examples use two users and four items and check that single and batch recommendations agree.

### Rust

```sh
cargo test --locked -p ferrec
cargo run --release --locked -p ferrec --example recommend
```

See [the Rust example](core/examples/recommend.rs) and [the core API guide](core/README.md).

### Python

Use a virtual environment with CPython 3.12, pip and a C linker. Building from source also requires Rust.

```sh
python -m pip install .
python examples/recommend.py
```

The [Python example](examples/recommend.py) trains all four models. Each recommendation returns item IDs and scores in descending score order. Ties favor smaller IDs. Pass the known items for each user to exclude them.

| Model | Python training call | Inputs for ranking |
| --- | --- | --- |
| ALS | `fit` | Trained user ID and known items |
| BPR | `fit_bpr` | Trained user ID and known items |
| EASE | `fit_ease` | Current history |
| RP3β | `fit_rp3beta` | Current history |

Use a user-by-item CSR matrix with sorted, unique item IDs per row and finite nonzero entries. ALS accepts negative observations. The other models use positive entries as binary events. EASE and RP3β each store a dense matrix of 8 bytes per item pair. EASE training takes cubic time in the item count.

For reproducible ALS and BPR runs, keep the seed, settings, input and environment fixed. Python uses NumPy random streams and Rust uses SplitMix64. Their factors can differ. Python uses SciPy LAPACK for EASE and NumPy powers for RP3β, so rounding may also differ.

## License

[MIT](LICENSE) for ferrec. Dependencies retain their own licenses.
