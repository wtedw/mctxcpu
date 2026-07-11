# CPU.md — Host-side MCTS (`search_cpu`)

A CPU/numpy implementation of Gumbel MuZero search that mirrors
`mctx.gumbel_muzero_policy` **exactly**, with the neural-network evaluation kept
on the TPU. The tree bookkeeping (`simulate`/`expand`/`backward`) runs on the
host; only the user-supplied `recurrent_fn`/`root_fn` touch the device. The hot
loops (`simulate`, `backward`) have a Cython implementation with a numpy
fallback.

Intended use: **eval matches** (e.g. vs Stockfish) where you want flexible,
branchy tree control flow on the CPU and batched network evals on the TPU —
the classic AlphaZero engine layout — rather than the fully on-device vectorized
`while_loop` search that mctx uses for training throughput.

---

## 1. Why this exists

The stock mctx `search()` runs the **entire** search — selection, expansion
bookkeeping, and backprop — inside one vectorized `jax.lax.while_loop` on the
TPU. That is ideal for training throughput, but:

- For a large discrete action space (chess: `A = 4672`) every node's selection
  is a masked, padded vectorized op over all `A` actions; lots of wasted FLOPs.
- Irregular / deep tree control flow is awkward to express and costs the TPU.

The CPU path flips it: the tree lives in host numpy, selection/backup are plain
loops (cheap branches on CPU), and the TPU is called only for the network. This
is the right shape for **evaluation**, where you run a handful to a few dozen
games in parallel and care about per-move flexibility more than raw device
throughput.

### When to prefer which

| | mctx `gumbel_muzero_policy` (on-device) | `search_cpu` (this) |
|---|---|---|
| Search loop | one fused XLA `while_loop` on TPU | Python/Cython loop on host |
| NN eval | inside the loop, on TPU | batched per-sim call to TPU |
| Host↔device transfer | none | per sim: obs up, logits/value down |
| Best for | training, huge batch throughput | eval matches, flexible control flow |
| Cost | wasted FLOPs on padded `A`-wide ops | per-sim dispatch + transfer latency |

---

## 2. Architecture & the CPU↔TPU boundary

`search_cpu` mirrors `mctx.search`'s contract: you pass the **same**
`root: RootFnOutput` and `recurrent_fn`. It treats `recurrent_fn` as a black box
returning `(RecurrentFnOutput, embedding)` and calls it **once per simulation**
on the batched leaves (one leaf per game, batch dim `B`).

```
per simulation i, for a batch of B independent games:

  simulate  (HOST/numpy or Cython)   walk each tree to a leaf -> (parent[B], action[B])
  next_node_index                    children_index[...] or i+1 if new
  expand    (HOST + 1 device call)   gather parent embeddings (host),
                                     recurrent_fn(params, key, action, emb) -> step, child_emb
                                     write priors/reward/discount/value, store child_emb (host)
  backward  (HOST/numpy or Cython)   propagate value to root, update visits/values
```

### The "env on CPU, only the observation crosses to the TPU" split

This is the **AlphaZero decomposition** and is a property of **how you write
`recurrent_fn`**, not of `search_cpu` itself:

- Put `wenv.autostep` (env step), `wenv.observe`, the legal-mask unpack, and the
  reward/discount/value post-processing on the **CPU backend** (PGX is JAX, so
  run those ops on the CPU device).
- Put only `model.apply(obs, legal)` on the **TPU**.

Then the embedding stored in the tree is the PGX `env_state`, it never leaves
the host, and the only thing that crosses to the TPU each simulation is the
observation (small) — and `prior_logits[B,A] + value[B]` come back. `simulate`
never steps the env (it only reads stored stats), so the env step happens just
once per sim, inside `expand`.

`search_cpu` does **not** decompose `recurrent_fn` for you; it just keeps the
returned `embedding` host-side. The split above is a wiring choice in your
`make_mcts`.

---

## 3. Files

| File | Contents |
|---|---|
| `mctx/_src/search_cpu.py` | `CpuTree`, `instantiate_tree_from_root`, numpy ports of the scoring math and selection, `simulate`/`expand`/`backward`, the `search()` driver, and the `gumbel_muzero_policy()` wrapper. |
| `mctx/_src/search_cpu_cy.pyx` | Cython `simulate_batch` and `backward_batch` (typed, `nogil`). Inlines the Gumbel root/interior selection and `qtransform_completed_by_mix_value`. |
| `mctx/_src/search_cpu_cy.c`, `*.so` | **Build artifacts** from cythonizing the `.pyx`. Regenerated; do not edit. Consider `.gitignore`-ing them and committing only the `.pyx`. |
| `mctx/_src/tests/search_cpu_test.py` | Parity harness vs `mctx.gumbel_muzero_policy` (numpy and Cython paths). |

Nothing is exported from `mctx/__init__.py` yet — import via
`from mctx._src import search_cpu`.

---

## 4. Data model — `CpuTree`

A `@dataclasses.dataclass` mirroring `mctx._src.tree.Tree`, but with numpy
arrays and **host-side embeddings**. Shapes: `[B, N]` per node,
`[B, N, A]` per action, where `N = num_simulations + 1`.

- Per node: `node_visits` (i32), `raw_values`, `node_values`, `node_depths`
  (i32), `parents` (i32), `action_from_parent` (i32).
- Per action: `children_index` (i32), `children_prior_logits`,
  `children_visits` (i32), `children_rewards`, `children_discounts`,
  `children_values`.
- `embeddings`: a pytree whose leaves are `[B, N, ...]` numpy arrays (the PGX
  `env_state`). Gather is `leaf[batch_range, node_index]`; scatter is the
  inverse. No device transfer for embeddings.
- `root_invalid_actions` `[B, A]` (1 = invalid), `root_gumbel` `[B, A]`.

Sentinels match `Tree`: `ROOT_INDEX = 0`, `NO_PARENT = UNVISITED = -1`. Float
dtype follows `root.value.dtype` (use `float32`).

---

## 5. Public API

```python
from mctx._src import search_cpu

out = search_cpu.gumbel_muzero_policy(
    params, rng_key, root, recurrent_fn,
    num_simulations,
    invalid_actions=None,          # [B, A], 1 = invalid (chess: ~legal mask)
    max_depth=None,
    *,
    qtransform=search_cpu.qtransform_completed_by_mix_value,  # used for final
                                                              # action + numpy path
    max_num_considered_actions=16,
    gumbel_scale=1.0,              # use 0.0 for deterministic eval
    use_cython=False,             # True => Cython simulate/backward
    qtransform_config=None,       # dict mirroring `qtransform` (Cython path)
)
# out: base.PolicyOutput(action=[B], action_weights=[B, A], search_tree=CpuTree)
```

- `root` is the usual `RootFnOutput(prior_logits, value, embedding)`; the
  embedding is the PGX `env_state`.
- `qtransform` here is a callable `(tree, b, node_index) -> [A]` of completed
  Q-values (note the `(tree, b, node_index)` signature — per batch element —
  unlike the JAX `(tree, node_index)`).
- The returned `search_tree` is a `CpuTree`, not an mctx `Tree`.

There is also a lower-level `search_cpu.search(...)` returning the `CpuTree`,
mirroring `mctx.search`.

### Mapping from your `run_mcts`

The base `else`-branch call in `make_mcts` becomes:

```python
out = search_cpu.gumbel_muzero_policy(
    params=params, rng_key=key2, root=root, recurrent_fn=recurrent_fn,
    num_simulations=num_simulations,
    invalid_actions=np.asarray(invalid_actions),
    max_num_considered_actions=config["mcts_max_m"],
    gumbel_scale=gumbel_scale,
    qtransform=functools.partial(  # same params as your JAX qtransform_fn
        search_cpu.qtransform_completed_by_mix_value,
        value_scale=config["mcts_value_scale"],
        maxvisit_init=config["mcts_maxvisit_init"],
        rescale_values=config["mcts_rescale_values"],
        use_mixed_value=config["mcts_use_mixed_value"],
        visit_exponent=config["mcts_visit_exponent"],
        visit_aggregator=config["mcts_visit_aggregator"]),
    use_cython=True,
    qtransform_config=dict(
        value_scale=config["mcts_value_scale"],
        maxvisit_init=config["mcts_maxvisit_init"],
        rescale_values=config["mcts_rescale_values"],
        use_mixed_value=config["mcts_use_mixed_value"],
        visit_exponent=config["mcts_visit_exponent"],
        visit_aggregator=config["mcts_visit_aggregator"]),
)
```

`qtransform_config` **must** match `qtransform`: the Cython kernels use the
config for the inlined per-sim qtransform, while the final action selection and
the numpy fallback use the `qtransform` callable.

---

## 6. Exact correspondence to mctx (what was ported)

`search_cpu` is a line-for-line numpy port. Key correspondences:

| mctx (JAX) | search_cpu (numpy) |
|---|---|
| `search.simulate` (`while_loop`) | `_simulate_one` (per `b`) |
| `search.expand` / `update_tree_node` | `expand` / `_update_tree_node` |
| `search.backward` | `_backward_one` (per `b`) |
| `instantiate_tree_from_root` | same name |
| `gumbel_muzero_root_action_selection` | `_root_action_selection` |
| `gumbel_muzero_interior_action_selection` (no advantage norm) | `_interior_action_selection` |
| `qtransform_completed_by_mix_value` (+ `_compute_mixed_value`, `_complete_qvalues`, `_rescale_qvalues`) | same names |
| `seq_halving.score_considered` / `get_table_of_considered_visits` | `score_considered` / reused from `seq_halving` |
| `policies._mask_invalid_actions` | `mask_invalid_actions` |
| `action_selection.masked_argmax` | `masked_argmax` |
| `gumbel_muzero_policy` wrapper | `gumbel_muzero_policy` |

### Semantics that matter for parity

- **Root visit count is 1 after init** (`update_tree_node` increments), separate
  from `children_visits` (which start at 0). The root `simulation_index` is
  `sum(children_visits[root])`, i.e. the number of completed root visits so far.
- **New node index** for simulation `i` (0-based) is `i+1`; if `max_depth` is hit
  on an already-visited leaf, that node is re-expanded (visits increment again).
- **`children_values[parent, action] = node_values[child]`** (the child's
  current node value), **not** the discounted `leaf_value`. `qvalues =
  children_rewards + children_discounts * children_values`.
- **Backward running mean** is `(node_values[parent]*count + leaf_value) /
  (count+1)`, with `leaf_value = reward + discount*leaf_value` accumulated up the
  path.
- **Determinism**: Gumbel root/interior selection use **no RNG** (the PUCT-style
  tie-break noise is commented out in `action_selection.py`), so with
  `gumbel_scale=0` the search is fully deterministic and parity is *exact*, not
  statistical. The only RNG consumer is `recurrent_fn` via `expand`.

### Not (yet) ported

- Only `qtransform_completed_by_mix_value` is implemented (the one the Gumbel
  policy uses). Other qtransforms are not.
- `interior_action_selection`'s `normalize_advantages=True` branch.
- The `opt`/`bnk`/`sh2`/`bfs3` variants and their top-k action reduction.
- Subtree reuse (`get_subtree`).

---

## 7. Cython hot loops

`search_cpu_cy.pyx` provides `simulate_batch` and `backward_batch` over the full
batch, looping `b` internally inside `with nogil`. They take the `CpuTree`'s
numpy arrays as typed, C-contiguous memoryviews. The Gumbel selection and the
`qtransform_completed_by_mix_value` math are inlined; the visit aggregator is
passed as an int code (`max=0, sum=1, mean=2, log_sum=3`) and the rest as scalar
flags.

Toggle with `use_cython=True`. If the extension isn't importable, `search_cpu`
silently falls back to the numpy reference (`_cy is None`).

### Numerical fidelity

- **`backward_batch` is bitwise-exact** vs the numpy reference: it uses only
  `+,*,/` and reproduces numpy's `float32 * int32 -> float64` promotion in the
  running mean (compute in `double`, store as `float`).
- **`simulate_batch` is decision-exact, not bitwise-exact**: selection uses
  `exp`/`pow`/`log`, and libm differs from numpy in the last ULP. This never
  flips a well-separated argmax, so integer visit counts and chosen actions
  match; `action_weights` match to ~`1e-4`. (True bitwise parity across two
  float implementations is not achievable through transcendentals.)

---

## 8. Building the Cython extension

Requires Cython (3.1.3 known good) and a working C toolchain.

```sh
cythonize -i -3 mctx/_src/search_cpu_cy.pyx
```

**macOS gotcha on this machine:** `xcode-select` points at a broken Xcode, so
`clang` can't find `xcodebuild`. Use the CommandLineTools toolchain via
`DEVELOPER_DIR` (no sudo):

```sh
DEVELOPER_DIR=/Library/Developer/CommandLineTools \
  cythonize -i -3 mctx/_src/search_cpu_cy.pyx
```

Or fix it globally: `sudo xcode-select -s /Library/Developer/CommandLineTools`.

The build uses typed memoryviews only (no numpy C-API), so no numpy headers are
needed, and plain `nogil` (no OpenMP). Rebuild after editing the `.pyx`. To wire
this into `setup.py`/`test.sh`, add a `cythonize` step (and gate it on Cython
being installed).

---

## 9. Tests

```sh
JAX_PLATFORMS=cpu python -m pytest mctx/_src/tests/search_cpu_test.py -q
```

`search_cpu_test.py` builds a deterministic toy tree-MDP and asserts, for both
unmasked and masked-action cases, that `search_cpu` (numpy **and** Cython)
matches `mctx.gumbel_muzero_policy` with `gumbel_scale=0`:

- root `children_visits` **bit-equal**,
- `action` equal,
- `action_weights` within `atol=rtol=1e-4`.

The Cython case is skipped if the extension isn't built.

**Note:** the JAX reference call is wrapped in `jax.jit`. Called eagerly,
`mctx.search`'s buffer donation (`donate_argnums`) deletes `root.prior_logits`
(it aliases into the donated tree), which the policy then re-reads. Wrapping in
`jit` keeps donation internal — this matches how `run_mcts` is used in practice.

---

## 10. Performance

Microbenchmark (`B=8, A=256, num_simulations=256`, toy `recurrent_fn`, CPU):

| path | ms/search |
|---|---|
| numpy `simulate`+`backward` | ~803 |
| Cython `simulate`+`backward` | ~327 |

~2.5× end-to-end. The ~475 ms of numpy select/backup is essentially eliminated;
the remaining ~327 ms is the **256 sequential `recurrent_fn` dispatches** plus
`expand` — inherent to the architecture.

### Scaling notes

- **Batch only across games.** Simulations within one game are strictly
  sequential (sim `t` needs sim `t-1`'s result), so the only batch dimension is
  `B`. Run many games at once (`B` = 32–64) to amortize per-sim TPU dispatch.
- **The CPU bottleneck at large `A`.** Selection computes a softmax + completed-Q
  over all `A` actions at every node, every descent step, every sim
  (`~A * depth * B * num_sims`). At chess `A = 4672` this dominates. The big
  lever is the **top-k (`opt`) action reduction** (select over `k ≈ 32` instead
  of 4672) — not yet ported.
- **Per-sim dispatch.** Unlike mctx's single fused `while_loop`, this pays a
  Python+JAX dispatch per simulation. Fine for eval; it's the price of host-side
  control flow.

---

## 11. Limitations & next steps

- Wire the **real PGX `recurrent_fn`** (env on CPU backend, `model.apply` on TPU)
  and validate one chess position end-to-end before optimizing.
- Port the **top-k (`opt`) variant** so CPU selection is over `k` actions, not
  `A = 4672` — the main speed lever for chess.
- Optionally `prange` the `b` loop in Cython (needs OpenMP build flags) for
  multi-core batches.
- `gumbel_scale > 0` is supported but only meaningful if you also reproduce the
  exact root Gumbel; for eval use `gumbel_scale=0`.
- Output `PolicyOutput` currently fills `action`, `action_weights`,
  `search_tree`; the extra debug fields used by some JAX variants are not
  populated.
