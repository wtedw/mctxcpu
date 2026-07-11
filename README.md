# mctxcpu

Host/CPU Monte Carlo Tree Search that mirrors **`mctx.gumbel_muzero_policy`**
exactly, for AlphaZero evaluation matches (e.g. vs Stockfish).

The idea: run the tree bookkeeping — `simulate` (select), `expand`, `backward` —
on the host in numpy or Cython, and let the user-supplied `recurrent_fn` /
`root_fn` be the only device work. Put the env step + `observe` on the CPU
backend and `model.apply` on the TPU inside those callables, so only the
observation crosses to the accelerator. Games are batched; simulations within a
game are strictly sequential (no virtual loss).

With `gumbel_scale=0` the output is numerically identical to the JAX
`mctx.gumbel_muzero_policy` path — that parity is the test anchor.

## Why mctxcpu?

At chess-scale action counts and real evaluation sim budgets (16k–32k simulations):

- **mctxcpu's per-sim cost is nearly flat** (~31–33 µs/sim), driven by O(depth) in-place tree updates on the host
- **mctx's per-sim cost grows ~linearly** (5k → 56k µs/sim), driven by O(N) functional tree copies on-device per simulation
- **Crossover ≈6k sims; at 8192 mctxcpu is 1.70× faster and widening**. Real evals run much deeper.
- **Network choice barely matters** — it's ~20% of per-sim cost at these depths. The bottleneck is tree bookkeeping, not model compute.
- **Memory is a hard wall for mctx** — ~56 GB RSS at 16k sims on chess. mctxcpu's in-place numpy tree avoids this.

The design keeps the tree on the CPU (O(depth) per sim via in-place mutations) while only the observation crosses to the accelerator for the network eval. Games are batched; simulations within a game are strictly sequential (no virtual loss).

## Install (uv)

```sh
git clone <repo-url>
cd mctxcpu
uv sync            # builds the Cython extension into the editable install
```

`mctx` and `pgx` are consumed as git dependencies (see `[tool.uv.sources]` in `pyproject.toml`); `jax` comes from the index.

Verify the Cython hot loops are active (they fall back to numpy silently if not
built):

```sh
uv run python -c "import mctxcpu; print('cython:', mctxcpu.cython_available())"
```

If that prints `False`, `use_cython=True` runs numpy. Rebuild the extension in
the target environment (the compiled `.so` is Python-version- and
OS/arch-specific — a macOS build will not load on a Linux TPU VM):

```sh
uv run cythonize -i -3 mctxcpu/_search_cy.pyx
# or just: uv sync --reinstall-package mctxcpu
```

## Use

```python
import mctxcpu

out = mctxcpu.gumbel_muzero_policy(
    params, rng_key, root, recurrent_fn,
    num_simulations=256,
    invalid_actions=legal_mask,        # numpy [B, A], 1 = invalid
    max_num_considered_actions=16,
    gumbel_scale=1.0,                  # 0.0 for exact parity with mctx
    use_cython=True,
    qtransform_config=None,            # must match your qtransform params
)
out.action           # numpy [B]
out.action_weights   # numpy [B, A]
out.search_tree      # CpuTree
```

`root` is an `mctx._src.base.RootFnOutput` and `recurrent_fn` an
`mctx._src.base.RecurrentFn`, exactly as in mctx — but here the `embedding` is
the host env_state (kept on CPU), and `recurrent_fn` returns numpy/host arrays.

## Tests

```sh
uv run pytest -q                 # parity + benchmark
uv run pytest -q -s              # -s to see the benchmark print
```

## Benchmark Runs

The root `Justfile` wraps the long chess Cython-only benchmark command used for
TPU timing runs. List the available recipes with:

```sh
just
```

Run the full chess sweep from the TPU notes:

```sh
just test
# same as:
just bench-chess-cython
```

That runs `scripts/bench_vs_mctx.py` twice:

```sh
uv run python -u scripts/bench_vs_mctx.py \
  --env chess \
  --batch 256 \
  --conv-model bn \
  --conv-width 384 \
  --conv-depth 32 \
  --opt \
  --opt-k 64 \
  --no-opt-backward \
  --repeats 1 \
  --cython-only \
  --sims 64 128 256 512 1024 2048 4096

uv run python -u scripts/bench_vs_mctx.py \
  --env chess \
  --batch 256 \
  --conv-model bn \
  --conv-width 384 \
  --conv-depth 32 \
  --opt \
  --opt-k 64 \
  --no-opt-backward \
  --repeats 1 \
  --cython-only \
  --sims 8192 16384
```

Run only a custom simulation list:

```sh
just bench-chess-cython-sims "8192 16384"
```

The benchmark uses the `chess` PGX env, batch size 256, the batchnorm conv
network (`conv-width=384`, `conv-depth=32`), the top-k optimized search path
with `opt-k=64`, and `--cython-only` to time only the mctxcpu host/Cython path
after mctx numbers are already known. `-u` keeps Python output unbuffered, which
is useful for long TPU runs.

## Implementation notes

**Parity with mctx:** With `gumbel_scale=0`, mctxcpu's action selections match mctx bitwise. Visit counts are exact. Action weights agree to ~1e-4 (JAX XLA vs host float reduction order). Cython is decision-exact, not bitwise — libm `exp/pow/log` differ in the last ULP, but `backward` is bitwise (only `+,*,/`).

**Performance optimizations applied:**
1. **Batch device transfers** — one `jax.device_get()` on the whole pytree beats N separate per-leaf calls; dispatch overhead dominates over data volume (~130 µs/leaf).
2. **Cache pytree structure** — when leaf objects are mutated in place (as mctxcpu's tree is), flatten once before the sim loop and reuse; re-deriving structure per sim adds overhead.
3. **DP-shard the network** — ensure the recurrent_fn is compiled with proper data-parallel sharding constraints so the batch uses all available devices, not just one.

**Scope & limitations:**
- Only the base `gumbel_muzero_policy` path and the k-indexed `num_k_actions` opt path are implemented.
- No `muzero_policy` / stochastic variants.
- All tree ops are JAX-independent except the RNG (`jax.random.split` / `jax.random.gumbel`) and `jax.tree.map` over embeddings.

See `docs/CPU.md` for the full design notes, the mctx correspondence table, and Cython fidelity details.
