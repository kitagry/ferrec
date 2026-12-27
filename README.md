# ferrec

ferrec (Ferrous + Rec) trains CPU recommenders on implicit feedback and ranks unseen items. The Rust crate works on its own. The Python API accepts SciPy CSR matrices.

## Comparison with implicit

Both libraries train ALS and BPR from Python. Choose ferrec for a standalone Rust API or for EASE and RP3β, which can rank items from an updated history without retraining. Choose [implicit](https://github.com/benfred/implicit/tree/v0.7.3) if you need CUDA training for ALS or BPR, logistic matrix factorization or item-to-item nearest neighbors.

### MovieLens 1M · Python · one CPU thread

On MovieLens 1M, this build of ferrec trained ALS in 48% less time and BPR in 41% less time than implicit. It also had lower single-user p95 latency and higher batch throughput for both models. **implicit used less peak memory.**

| Model | Library | Fit (s) | Single p95 (µs) | Batch (users/s) | Peak RSS (MiB) | Recall@10 | NDCG@10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ALS | ferrec (source) | 0.262 | 35.1 | 60,482 | 100.9 | 0.046714 | 0.158905 |
| ALS | implicit 0.7.3 | 0.506 | 52.4 | 38,874 | 87.5 | 0.046714 | 0.158905 |
| BPR | ferrec (source) | 0.448 | 32.8 | 65,783 | 90.3 | 0.044630 | 0.190770 |
| BPR | implicit 0.7.3 | 0.761 | 54.4 | 42,271 | 88.2 | 0.045050 | 0.191241 |

ALS returned the same ordered top ten for all 1,119 users at each seed. BPR rankings differed, with slightly higher mean Recall and NDCG for implicit. These results are for the source build with AVX-512F enabled at runtime. On x86-64, ferrec uses this path for 64-factor conjugate gradient ALS with AVX2 and for single-threaded ranking in groups of eight users with 1 ≤ k ≤ 32. Other CPUs use fallback paths. Timings depend on hardware and workload.

<details>
<summary>Reproduce the CPU benchmark</summary>

Build the source in this checkout on Linux in a fresh CPython 3.12 environment. Download [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) from GroupLens under its [terms](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt), extract it and run these commands from the repository root with Rust installed. The [script](benchmarks/compare_ml1m.py) prints four summary records at the end.

```sh
python -m pip install . implicit==0.7.3 numpy==2.5.5 scipy==1.18.1 threadpoolctl==3.8.0
python benchmarks/compare_ml1m.py ml-1m/ratings.dat
```

- **Split.** Use the global 80th percentile timestamp of all ratings as the cutoff. Train on earlier ratings of at least four stars as binary events (463,017 interactions, 5,396 users, 3,469 movies). Rank all training movies except each user's training positives. Evaluate 1,119 users with at least one eligible positive at or after the cutoff. Average Recall@10 and NDCG@10 across users.
- **Training.** Use one CPU thread, 64 factors and float64 CSR input and factors. implicit converts ALS confidence values to float32 internally. ALS runs five iterations with three conjugate gradient steps, α = 10 and regularization 0.125. BPR runs ten iterations with learning rate and regularization 0.01 and negative sample verification enabled.
- **Timing.** Run each seed (42, 43, 44) twice in fresh processes, reversing library order. Report median timings, throughput and peak process RSS across six runs and mean quality. After warmup, time one call per user with a prepared CSR row, then one batch of all users. RSS includes the Python runtime, training and inference.

See [Harper and Konstan (2015)](https://doi.org/10.1145/2827872) for the history of the MovieLens datasets.

</details>

<details>
<summary>Move an ALS call to ferrec</summary>

Both APIs take a user-by-item CSR matrix. Set the solver and precision explicitly to compare them. ferrec defaults to a direct solver and uses double precision. implicit defaults to conjugate gradients and single precision on CPU.

```python
import ferrec
import numpy as np
from implicit.cpu.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix

x = csr_matrix([[1, 1, 0, 0], [1, 0, 1, 0]], dtype=np.float64)
opts = dict(factors=64, iterations=5, alpha=10, regularization=0.125,
            use_cg=True, num_threads=1)

als = AlternatingLeastSquares(**opts, dtype=np.float64, random_state=42)
als.fit(x, show_progress=False)
ids, scores = als.recommend(0, x[0], N=2)

model = ferrec.fit(x, **opts, seed=42)
ids, scores = model.recommend(0, x[0], k=2)
```

Both calls exclude the items in `x[0]`. To score several users, pass their IDs and matching CSR rows to `model.recommend_batch`. For BPR, use `ferrec.fit_bpr`. Matching seeds do not guarantee the same negative samples or rankings.

</details>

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
