# CLAUDE.md

Guidance for Claude Code when working in the `mctxcpu` repository.

## What this is

`mctxcpu` is a **host/CPU Monte Carlo Tree Search that mirrors `mctx.gumbel_muzero_policy`
exactly**, built for AlphaZero evaluation (e.g. matches vs Stockfish). The idea: run the
tree bookkeeping — `simulate` (select), `expand`, `backward` — on the host in numpy or
Cython, and let the user-supplied `recurrent_fn` / `root_fn` be the only device work. The
env state is the tree embedding and stays on the CPU; only the observation crosses to the
accelerator for the network. Games are batched; simulations within a game are strictly
sequential (no virtual loss).

The parity anchor: with `gumbel_scale=0`, `mctxcpu.gumbel_muzero_policy` produces the same
selections as `mctx.gumbel_muzero_policy`. This is enforced by tests.

**Why it exists.** On a TPU, `mctx` runs its whole search loop on-device, and each
simulation's functional update to the fixed `[B, N+1, A]` tree buffers costs ~O(N) memory
traffic — so per-sim cost grows with the sim budget. `mctxcpu` mutates a numpy tree in place
(O(depth) per sim), so its per-sim cost is nearly flat. At the high sim counts real evals
use (chess runs 16k–32k sims), `mctxcpu` wins. See "Performance" below.

## Layout

```
mctxcpu/
├── __init__.py          # public API re-exports
├── search.py            # numpy port of mctx: CpuTree, qtransform, selection,
│                        #   simulate/expand/backward, search(), gumbel_muzero_policy()
└── _search_cy.pyx       # Cython hot loops: simulate_batch + backward_batch
tests/
├── test_parity.py       # toy-MDP parity (JAX vs numpy vs Cython) + numpy-vs-Cython
│                        #   benchmark + non-contiguous-input regression
└── test_pgx_parity.py   # parity on the real hexnoswap_4x4 PGX env (AlphaZero recipe)
scripts/
└── bench_vs_mctx.py     # mctx (JAX/TPU) vs mctxcpu (Cython host) sweep; device-split,
                         #   network-width/depth, DP sharding, --profile
docs/CPU.md              # deeper design notes / mctx correspondence table
```

`mctxcpu` is consumed as a git dependency (see `[tool.uv.sources]` in `pyproject.toml`).

## Public API (`import mctxcpu`)

- `mctxcpu.gumbel_muzero_policy(params, rng_key, root, recurrent_fn, num_simulations,
  invalid_actions=None, max_depth=None, *, qtransform=..., max_num_considered_actions=16,
  gumbel_scale=1.0, use_cython=False, qtransform_config=None)` → `base.PolicyOutput`
  (`.action` numpy `[B]`, `.action_weights` numpy `[B, A]`, `.search_tree` a `CpuTree`).
- `mctxcpu.CpuTree` — numpy tree storage (see below).
- `mctxcpu.cython_available()` — `True` iff the compiled `.so` is importable. **Check this**:
  if `False`, `use_cython=True` silently falls back to numpy.
- `mctxcpu.qtransform_completed_by_mix_value` — numpy port of the mctx qtransform.
- Sentinels: `ROOT_INDEX=0`, `NO_PARENT=-1`, `UNVISITED=-1`.
- The low-level driver is `mctxcpu.search.search(...)` (not re-exported at top level, so
  `from mctxcpu import search` gives the *module*).

`root` is an `mctx._src.base.RootFnOutput` and `recurrent_fn` an
`mctx._src.base.RecurrentFn` — same types as mctx. Here `embedding` is the host env state,
and `recurrent_fn` may return numpy/host arrays.

`qtransform` is a callable `(tree, b, node_index) -> [A]`. When using the Cython path, pass
`qtransform_config` (a dict) that matches the qtransform's params — it feeds the inlined
Cython math. Config keys + defaults: `value_scale=0.1, maxvisit_init=50.0,
rescale_values=False, use_mixed_value=True, epsilon=1e-8, visit_exponent=1.0,
visit_aggregator="max"`.

## CpuTree data model

Numpy mirror of `mctx._src.tree.Tree`. Shapes: `[B, N]` per-node, `[B, N, A]` per-action,
`N = num_simulations + 1`. Fields: `node_visits, raw_values, node_values, node_depths,
parents, action_from_parent, children_index, children_prior_logits, children_visits,
children_rewards, children_discounts, children_values`, plus `embeddings` (a host pytree
with leaves `[B, N, ...]` — the env state per node), `root_invalid_actions [B, A]`, and
`root_gumbel [B, A]`.

All arrays are allocated C-contiguous and only mutated in place, so they stay contiguous.
**Exception / gotcha:** `root_invalid_actions` and `root_gumbel` come straight from
caller/device arrays; `np.asarray(<tpu array>)` can be non-contiguous (device tiling), which
the Cython memoryviews (`float[:, ::1]`) reject with `ValueError: ndarray is not
C-contiguous`. `instantiate_tree_from_root` guards this with `np.ascontiguousarray`. This
only manifested at certain batch sizes on TPU (e.g. B=32); there's a regression test.

## Parity semantics

- **numpy vs mctx** (gumbel_scale=0): visit counts **bit-exact** (`assert_array_equal`),
  action **exact**, `action_weights` match to ~1e-4 (XLA-jit vs host float reduction order).
- **Cython vs mctx**: same selections (visit counts + action **exact**), weights ~1e-4.
  Cython is **decision-exact, not bitwise** — the selection math uses libm `exp/pow/log`
  which differs in the last ULP. `backward` *is* bitwise (only `+,*,/`, and it replicates
  numpy's `float32*int32 → float64` promotion).
- Tests pin `gumbel_scale=0` as the anchor.

## Scope / limitations

- The base `gumbel_muzero_policy` path is ported, plus a k-indexed (`opt`) path
  (`num_k_actions=K`, mirroring `mctx.gumbel_muzero_policy_opt`) that keeps only the
  top-K child actions per node instead of the full action width. **At chess-scale action
  counts (4672) the base path's `[B, N, num_actions]` children arrays make it
  memory-unviable past a few thousand simulations — always pass `num_k_actions` for
  wide-action-space envs.** `instantiate_tree_from_root`/`_opt` raise `MemoryError` up
  front (before allocating) if the children arrays would exceed ~90% of available host
  RAM, rather than letting the OS OOM-kill the process with no traceback.
- No `muzero_policy` / stochastic variants.
- All ops in `search.py` are JAX-independent except the RNG (`jax.random.split` /
  `jax.random.gumbel`) and `jax.tree.map` over embeddings.

## Dependencies & environments

- **mctx**: pinned rev `6cf1a39`, consumed via git (see `[tool.uv.sources]`).
  To move the pin, edit `[tool.uv.sources]` and `uv sync`.
- **pgx**: fork at `https://github.com/wtedw/pgx` branch `2026go` (adds `hexnoswap_*`,
  `hexswap_*`, sized `hex_*`/`go_*`, `chess0/8`, etc.). Envs materialize observations via
  `env.observe(state, state.current_player)` — the fork does **not** store the observation
  in `env_state` (an optimization). `env.observation_shape` can be wrong for these envs;
  derive obs size from an actual `observe(...)` output.
- **jax/numpy** from the index. TPU runtime is the `tpu` extra: `jax[tpu]==0.8.1`
  (requires Python ≥3.11; gated with a marker so a 3.10 box ignores it).

## Commands

Everything runs under `uv`.

```sh
uv sync                       # build venv + compile the Cython .so
uv sync --extra tpu           # + TPU runtime (on a Cloud TPU VM, Python >= 3.11)
uv run pytest -q              # parity + pgx-parity + regression
uv run pytest -q -s           # -s to see benchmark prints
uv run python scripts/bench_vs_mctx.py --batch 256 --device-split --repeats 3
uv run python -c "import mctxcpu; print(mctxcpu.cython_available())"   # verify Cython active
```

**This Mac only:** the system Xcode path is broken, so building the Cython extension needs
`DEVELOPER_DIR=/Library/Developer/CommandLineTools` prefixed on any command that triggers a
build (`uv sync`, or the first `uv run` after editing `.pyx`/`pyproject.toml`). On Linux/TPU
there's no such prefix — just `gcc`/`build-essential`.

**CPU-only local runs:** prefix `JAX_PLATFORMS=cpu`. To exercise the multi-device sharding
path locally, add `XLA_FLAGS=--xla_force_host_platform_device_count=4`.

### Cython build notes

- Source of truth is `mctxcpu/_search_cy.pyx`; the generated `_search_cy.c` and the
  `*.so` are **gitignored** and **must be rebuilt per environment** (the `.so` is
  Python-version × OS × arch specific — a macOS build will not load on a Linux TPU VM).
- `setup.py` cythonizes the `.pyx` as an ext_module and **degrades gracefully**: if Cython
  or a compiler is missing, the build skips the extension and the package runs pure-numpy
  (`cython_available()` returns `False`).


## Benchmark script (`scripts/bench_vs_mctx.py`)

Compares JAX `mctx` vs the mctxcpu Cython host path on `hexnoswap_4x4` (16 actions, 2-player
zero-sum) using the AlphaZero recipe with a fixed untrained network. Both paths call the
same `recurrent_fn`; the script **asserts root visit counts agree** so the timing is
apples-to-apples (prints `[!! visit-count mismatch]` otherwise).

Key flags:
- `--batch`, `--sims 64 128 ...`, `--considered`, `--plies`, `--repeats`, `--seed`.
- `--network-width W --network-depth D`: replace the toy linear map with an MLP (FLOPs
  ~ D·W² per sample). `W=0` = linear.
- `--device-split`: host path runs `env.step`+`observe` on **CPU** and only the **network**
  on the accelerator (obs in, logits/value out) — the mctxcpu design. `mctx` always runs
  everything on the accelerator (its fused loop).
- `--profile`: per-sim phase breakdown of the device-split step (step+observe / obs→acc /
  net / preds→CPU).
- `--include-numpy`: also time the pure-numpy host path.

**Sharding (always on, matches the production Stockfish eval):**
```python
DATA_PARALLEL = NamedSharding(Mesh(jax.devices(), "x"), PartitionSpec("x"))  # batch
REPLICATED    = NamedSharding(Mesh(jax.devices(), "x"), PartitionSpec())     # params
```
Model params are placed `REPLICATED`; `env_state`/root batch and (in `--device-split`) the
network obs are placed `DATA_PARALLEL`. A 1-device mesh makes this a no-op. Batch must be
divisible by the device count when >1. For a **real** model, init params directly onto
`REPLICATED` via `jax.eval_shape` + `out_shardings` (OOM-safe) rather than `device_put`.

Correctness caveats learned the hard way:
- The eval fn **must be compiled** (jit/AOT). Eager `recurrent_fn` re-traces pgx `env.step`
  every simulation (~100× slowdown) — that's a measurement bug, not a real cost.
- AOT (`jax.jit(fn).lower(*args).compile()`) and warmed `jax.jit` have identical
  steady-state; jit already caches after warmup.

## Performance (what we found)

On a v4 TPU (4 cores), `hexnoswap_4x4`, B=256, `--device-split`, both paths DP-sharded:

| sims | mctx ms | mctxcpu ms | speedup | mctx us/sim | mctxcpu us/sim |
|-----:|--------:|--------:|--------:|------------:|------------:|
|  512 |    1802 |    2499 |   0.72× |        3520 |        4882 |
| 1023 |    5310 |    5633 |   0.94× |        5190 |        5506 |
| 2047 |   15410 |   12141 |   1.27× |        7528 |        5931 |
| 4095 |   47399 |   26217 |   1.81× |       11575 |        6402 |

The pattern that matters: **mctx `us/sim` grows ~linearly with the sim budget; mctxcpu's is
nearly flat.** Crossover is ~1000 sims; beyond it mctxcpu pulls ahead and keeps widening. Real
evals run 16k–32k sims, deep in mctxcpu's regime. Root cause: mctx does functional
(copy-the-buffer) updates to the `[B, N+1, A]` tree on TPU each sim (~O(N)); mctxcpu mutates
numpy in place (~O(depth)).

Secondary findings:
- `--device-split` cut mctxcpu per-sim ~27% vs shipping the whole `State` (only the obs
  crosses).
- Proper DP sharding **helped mctx** (was single-core before) but **hurt mctxcpu at small
  nets**: DP-sharding a tiny per-sim network adds a scatter/gather collective *per
  simulation* (mctx amortizes it once over the whole fused search). Sharding the host net
  pays off only when the network compute is large (a real ConvNet), not a toy MLP.
- The host path's floor is per-sim host↔accelerator round-trip + host-side tree bookkeeping,
  not net compute at toy sizes. Use `--profile` to locate it before optimizing.

## Conventions (inherited from mctx)

- Batch dim `B` is the leading axis; nodes `0..N-1`, `ROOT_INDEX=0`, `UNVISITED=-1`,
  `NO_PARENT=-1`.
- `search.py` is a line-for-line numpy port of `mctx/_src/{search,action_selection,
  qtransforms}.py` + the `gumbel_muzero_policy` wrapper. When changing it, preserve exact
  correspondence and keep the parity tests green.
- Two-player zero-sum recipe in the pgx tests: `discount = -1` (negamax), `0` at terminals;
  interior nodes mask illegal moves into the prior (there's no invalid-action arg for
  interior selection); the root uses `invalid_actions`.
