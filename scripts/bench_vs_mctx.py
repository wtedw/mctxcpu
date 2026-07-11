"""Benchmark: JAX `mctx.gumbel_muzero_policy` vs the mctxcpu host (Cython) path.

Sweeps a set of simulation budgets on a 2-player zero-sum PGX env (default
`hexnoswap_4x4`, 16 actions; pick another with --env) using the AlphaZero recipe
with a fixed untrained network, and prints a wall-clock table. The k-indexed
opt path (--opt) only pays off when the action space is large, so `--env chess`
(4672 actions) with `--opt-k` a few dozen is where it shines.

Usage:
    uv run python scripts/bench_vs_mctx.py
    uv run python scripts/bench_vs_mctx.py --batch 64 --sims 64 128 256 512 \
        --network-width 1024 --network-depth 4 --device-split --repeats 5
    uv run python scripts/bench_vs_mctx.py --env chess --batch 256 \
        --device-split --opt --opt-k 32 --sims 512 1024 --repeats 3

Two knobs to make the comparison reflect a real AlphaZero eval:
- --network-width / --network-depth: replace the toy single-matmul "network"
  with an MLP of tunable FLOPs. mctxcpu only wins once the TPU network compute is
  large relative to the per-sim host<->device round-trip.
- --device-split: for the mctxcpu host path, run env.step + observe on the CPU and
  ONLY the network on the accelerator, so just the observation crosses to the
  TPU (obs in, logits/value out) instead of the whole game state. mctx always
  runs everything on the accelerator (that's how its fused loop works), so this
  flag is the architectural apples-to-apples for the two designs.

Notes:
- mctx and mctxcpu produce identical selections; we assert root visit counts agree.
- On a CPU-only machine the "accelerator" is just the CPU, so --device-split is
  a no-op split (still correct, just no transfer to measure).
- --opt runs the k-indexed recipe on BOTH sides: the mctx side becomes
  `mctx.gumbel_muzero_policy_opt` and the host side becomes mctxcpu's k-indexed
  path (`num_k_actions=--opt-k`). Under --device-split the accelerator also does
  the `top_k` (masking + selection fused with the network), so only [B, K]
  logits + [B, K] indices cross back instead of [B, A] -- the chess-scale
  transfer win. Base mctx is skipped in this mode. Timing only; decision parity
  is covered by tests/test_parity.py::OptParityTest. --opt-k defaults to the
  full action count.
"""

import argparse
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pgx

import mctx
from mctx._src import base
from mctxcpu import search

DEFAULT_ENV_ID = "hexnoswap_4x4"


def make_legal_fn(env, uses_bitmask):
  """Return `legal(state) -> [B, A] bool`, unpacking chess's packed bitmask.

  The custom pgx `chess` env exposes legality as a packed uint32
  `legal_action_bitmask` (146 words for 4672 actions) and leaves
  `legal_action_mask` as None; every other env here has a plain bool
  `legal_action_mask`. `uses_bitmask` is decided once from a sample state so the
  branch is static under jit.
  """
  if not uses_bitmask:
    return lambda state: state.legal_action_mask
  num_actions = env.num_actions
  powers = jnp.left_shift(jnp.uint32(1), jnp.arange(32, dtype=jnp.uint32))

  def unpack(bitset):  # [num_words] uint32 -> [A] bool
    bits = ((bitset[:, None] & powers[None, :]) > 0).reshape(-1)
    return bits[:num_actions]

  unpack_vmap = jax.vmap(unpack)
  return lambda state: unpack_vmap(state.legal_action_bitmask)


def make_network(num_actions, obs_size, seed=0, width=0, depth=2,
                 param_sharding=None):
  """(obs -> logits, value). width=0 is the trivial linear map; width>0 stacks
  `depth` tanh layers of size `width` (FLOPs ~ depth * width^2 per sample).

  If `param_sharding` is given (e.g. a replicated NamedSharding), the params are
  placed on it -- the data-parallel convention: params replicated, batch sharded.
  """
  put = ((lambda x: jax.device_put(x, param_sharding))
         if param_sharding is not None else (lambda x: x))
  key = jax.random.PRNGKey(seed)
  keys = list(jax.random.split(key, depth + 2))
  layers = []
  d = obs_size
  if width > 0:
    for i in range(depth):
      w = jax.random.normal(keys[i], (d, width)) / jnp.sqrt(d)
      b = jnp.zeros((width,), jnp.float32)
      layers.append((put(w), put(b)))
      d = width
  w_logits = put(jax.random.normal(keys[depth], (d, num_actions)) * 0.5)
  w_value = put(jax.random.normal(keys[depth + 1], (d,)) * 0.5)

  def network(observation):
    x = observation.reshape(observation.shape[0], -1).astype(jnp.float32)
    for w, b in layers:
      x = jnp.tanh(x @ w + b)
    return x @ w_logits, jnp.tanh(x @ w_value)

  return network


def make_fns(env, network, legal_fn, data_parallel=None, num_k_actions=None):
  """Non-split recurrent_fn (everything on the default device). Used by mctx,
  and by the host path unless --device-split is set.

  `data_parallel`: an optional DP `NamedSharding`. When set, we re-assert it on
  `action`/`obs`/`legal` inside the fns with `jax.lax.with_sharding_constraint`
  -- mirroring the production `make_mcts`. Relying on root `device_put` alone
  lets XLA lose the batch split as it flows through mctx's `[B, N+1, ...]` tree
  buffers + `env.step`, which can collapse the per-sim network onto one core."""
  min_logit = np.finfo(np.float32).min
  observe = jax.vmap(env.observe)
  wsc = (jax.lax.with_sharding_constraint if data_parallel is not None
         else (lambda x, s: x))

  if num_k_actions is not None:
    @jax.jit
    def net_topk(obs, legal):  # runs on the accelerator (obs/legal placed there)
      logits, value = network(obs)
      logits = jnp.where(legal, logits, min_logit)  # mask BEFORE top_k
      k_logits, k_indices = jax.lax.top_k(logits, num_k_actions)
      return k_logits, k_indices, value

    # k_logits path
    def recurrent_fn(params, rng_key, action, state):
      del params, rng_key
      action = jnp.asarray(action, dtype=jnp.int32)  # mctx opt feeds int16 labels
      action = wsc(action, data_parallel)
      current_player = state.current_player
      state = jax.vmap(env.step)(state, action)
      obs = wsc(observe(state, state.current_player), data_parallel)
      legal = wsc(legal_fn(state), data_parallel)
      k_logits, k_indices, value = net_topk(obs, legal)

      batch = jnp.arange(state.rewards.shape[0])
      reward = state.rewards[batch, current_player]
      value = jnp.where(state.terminated, 0.0, value)
      discount = jnp.where(state.terminated, 0.0, -1.0).astype(jnp.float32)

      # [todo] Do we need this? reward.astype(jnp.float32),
      # or this value=value.astype(jnp.float32)
      out = search.RecurrentFnOutputTopK(
          reward=reward.astype(jnp.float32), discount=discount, prior_logits=k_logits, value=value.astype(jnp.float32),
          k_indices=k_indices)
      return out, state
  else:
    def recurrent_fn(params, rng_key, action, state):
      del params, rng_key
      action = jnp.asarray(action, dtype=jnp.int32)  # mctx opt feeds int16 labels
      action = wsc(action, data_parallel)
      current_player = state.current_player
      state = jax.vmap(env.step)(state, action)
      obs = wsc(observe(state, state.current_player), data_parallel)
      legal = wsc(legal_fn(state), data_parallel)
      logits, value = network(obs)
      logits = jnp.where(legal, logits, min_logit)
      batch = jnp.arange(state.rewards.shape[0])
      reward = state.rewards[batch, current_player]
      value = jnp.where(state.terminated, 0.0, value)
      discount = jnp.where(state.terminated, 0.0, -1.0).astype(jnp.float32)
      out = base.RecurrentFnOutput(
          reward=reward.astype(jnp.float32), discount=discount,
          prior_logits=logits, value=value.astype(jnp.float32))
      return out, state

  def root_fn(state):
    obs = wsc(observe(state, state.current_player), data_parallel)
    logits, value = network(obs)
    return base.RootFnOutput(
        prior_logits=logits, value=value.astype(jnp.float32), embedding=state)

  return root_fn, recurrent_fn


def make_split_recurrent_fn(env, network, cpu_dev, acc_target, legal_fn,
                            num_k_actions=None):
  """Host recurrent_fn with a CPU/accelerator split (the mctxcpu design):
  env.step + observe run on the CPU; only the observation crosses to the
  accelerator for the network.

  `acc_target` is where the obs is placed for the network: a single Device, or a
  (data-parallel) Sharding to spread the batch across all accelerator cores. The
  network jit follows its input placement -- no `backend=` needed.

  `num_k_actions`: if None, illegal-move masking runs on the CPU and the full
  `[B, A]` logits come back (the mctxcpu base design). If set to K, the mask is
  shipped to the accelerator, masking + `jax.lax.top_k` run there fused with the
  network, and only `[B, K]` logits + `[B, K]` real action indices come back
  (a `search.RecurrentFnOutputTopK`) -- so the accelerator->host transfer shrinks
  from A floats to K floats + K ints, the chess-scale win.
  """
  min_logit = np.finfo(np.float32).min
  observe = jax.vmap(env.observe)
  vstep = jax.vmap(env.step)

  @partial(jax.jit, backend=cpu_dev.platform)
  def step_observe(action, state):
    action = jnp.asarray(action, dtype=jnp.int32)  # mctxcpu k-indices may be int16
    current_player = state.current_player
    state = vstep(state, action)
    obs = observe(state, state.current_player)
    return (state, obs, legal_fn(state), state.rewards,
            state.terminated, current_player)

  if num_k_actions is not None:
    @jax.jit
    def net_topk(obs, legal):  # runs on the accelerator (obs/legal placed there)
      logits, value = network(obs)
      logits = jnp.where(legal, logits, min_logit)  # mask BEFORE top_k
      k_logits, k_indices = jax.lax.top_k(logits, num_k_actions)
      return k_logits, k_indices, value

    @partial(jax.jit, backend=cpu_dev.platform)
    def assemble_scalars(value, rewards, terminated, current_player):
      batch = jnp.arange(rewards.shape[0])
      reward = rewards[batch, current_player].astype(jnp.float32)
      value = jnp.where(terminated, 0.0, value).astype(jnp.float32)
      discount = jnp.where(terminated, 0.0, -1.0).astype(jnp.float32)
      return reward, discount, value

    def recurrent_fn(params, rng_key, action, state):
      del params, rng_key
      state, obs, legal, rewards, terminated, cp = step_observe(action, state)
      obs = jax.device_put(obs, acc_target)     # CPU -> accelerator
      legal = jax.device_put(legal, acc_target)  # [B, A] mask -> accelerator
      k_logits, k_indices, value = net_topk(obs, legal)
      k_logits = jax.device_put(k_logits, cpu_dev)    # [B, K] back
      k_indices = jax.device_put(k_indices, cpu_dev)  # [B, K] back
      value = jax.device_put(value, cpu_dev)
      reward, discount, value = assemble_scalars(value, rewards, terminated, cp)
      out = search.RecurrentFnOutputTopK(
          reward=reward, discount=discount, prior_logits=k_logits, value=value,
          k_indices=k_indices)
      return out, state

    return recurrent_fn

  net = jax.jit(network)  # runs where its (sharded) obs lives

  @partial(jax.jit, backend=cpu_dev.platform)
  def assemble(logits, value, legal, rewards, terminated, current_player):
    logits = jnp.where(legal, logits, min_logit)
    batch = jnp.arange(rewards.shape[0])
    reward = rewards[batch, current_player].astype(jnp.float32)
    value = jnp.where(terminated, 0.0, value).astype(jnp.float32)
    discount = jnp.where(terminated, 0.0, -1.0).astype(jnp.float32)
    return reward, discount, logits, value

  def recurrent_fn(params, rng_key, action, state):
    del params, rng_key
    state, obs, legal, rewards, terminated, cp = step_observe(action, state)
    obs = jax.device_put(obs, acc_target)       # CPU -> accelerator (obs only)
    logits, value = net(obs)
    logits = jax.device_put(logits, cpu_dev)    # accelerator -> CPU
    value = jax.device_put(value, cpu_dev)
    reward, discount, logits, value = assemble(
        logits, value, legal, rewards, terminated, cp)
    out = base.RecurrentFnOutput(
        reward=reward, discount=discount, prior_logits=logits, value=value)
    return out, state

  return recurrent_fn


def make_positions(env, batch_size, seed, n_plies, legal_fn):
  key = jax.random.PRNGKey(seed)
  state = jax.vmap(env.init)(jax.random.split(key, batch_size))
  for _ in range(n_plies):
    key, sk = jax.random.split(key)
    legal = legal_fn(state)
    noise = jax.random.gumbel(sk, legal.shape)
    scored = jnp.where(legal, noise, -jnp.inf)
    action = jnp.argmax(scored, axis=-1).astype(jnp.int32)
    state = jax.vmap(env.step)(state, action)
  return state


def timeit(fn, repeats):
  """Returns mean seconds/call over `repeats` (one untimed warmup first)."""
  fn()
  t0 = time.perf_counter()
  for _ in range(repeats):
    out = fn()
  return (time.perf_counter() - t0) / repeats, out


def profile_split(env, network, cpu_dev, acc_target, state, reps=30):
  """Break down one device-split recurrent step into its phases, so we know
  where the per-sim host<->accelerator time goes."""
  observe = jax.vmap(env.observe)
  vstep = jax.vmap(env.step)
  B = int(state.current_player.shape[0])
  action = np.zeros(B, np.int32)

  @partial(jax.jit, backend=cpu_dev.platform)
  def step_observe(action, state):
    s = vstep(state, action)
    return s, observe(s, s.current_player)
  net = jax.jit(network)

  def _mean(fn):
    fn()  # warmup
    t0 = time.perf_counter()
    for _ in range(reps):
      out = fn()
    return (time.perf_counter() - t0) / reps * 1e3, out

  s, obs = jax.block_until_ready(step_observe(action, state))
  t_step, _ = _mean(lambda: jax.block_until_ready(step_observe(action, state)))
  t_to, _ = _mean(lambda: jax.block_until_ready(jax.device_put(obs, acc_target)))
  obs_acc = jax.device_put(obs, acc_target)
  t_net, lv = _mean(lambda: jax.block_until_ready(net(obs_acc)))
  logits, value = lv
  t_from, _ = _mean(lambda: jax.block_until_ready(
      (jax.device_put(logits, cpu_dev), jax.device_put(value, cpu_dev))))
  print(f"[profile] per-sim phases (B={B}, ms):  "
        f"step+observe(CPU)={t_step:.2f}  obs->acc={t_to:.2f}  "
        f"net(acc)={t_net:.2f}  preds->CPU={t_from:.2f}  "
        f"sum={t_step+t_to+t_net+t_from:.2f}")


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--batch", type=int, default=8)
  p.add_argument("--sims", type=int, nargs="+", default=[64, 128, 256, 512])
  p.add_argument("--considered", type=int, default=16)
  p.add_argument("--plies", type=int, default=2)
  p.add_argument("--repeats", type=int, default=5)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--network-width", type=int, default=0,
                 help="MLP hidden width for the fake network (0 = linear map)")
  p.add_argument("--network-depth", type=int, default=2,
                 help="number of hidden layers when --network-width > 0")
  p.add_argument("--conv-model", choices=["rezero", "bn"], default=None,
                 help="use a real flax conv ResNet as the network instead of the "
                      "toy MLP: 'rezero' (ConvModelReZero) or 'bn' "
                      "(ConvModelNestedBottleneck). Needs a conv-shaped obs "
                      "(e.g. chess 8x8x119).")
  p.add_argument("--conv-width", type=int, default=384,
                 help="conv_width for --conv-model")
  p.add_argument("--conv-depth", type=int, default=32,
                 help="conv_depth for --conv-model")
  p.add_argument("--conv-bf16", action="store_true",
                 help="run --conv-model params/obs in bfloat16 (eval dtype)")
  p.add_argument("--device-split", action="store_true",
                 help="host path: env.step/observe on CPU, only network on the "
                      "accelerator (the mctxcpu design)")
  p.add_argument("--include-numpy", action="store_true",
                 help="also time the pure-numpy host path (slow at high sims)")
  p.add_argument("--profile", action="store_true",
                 help="print a per-sim phase breakdown of the device-split step")
  p.add_argument("--opt", action="store_true",
                 help="benchmark mctx.gumbel_muzero_policy_opt vs cython "
                      "instead of base mctx vs cython (matches the eval "
                      "recipe -- base mctx is skipped entirely)")
  p.add_argument("--opt-k", type=int, default=None,
                 help="num_k_actions for --opt (default: env.num_actions, "
                      "i.e. no reduction -- lower this to see the opt win)")
  p.add_argument("--no-opt-backward", action="store_true",
                 help="pass use_opt_backward=False to gumbel_muzero_policy_opt "
                      "(default is the fork's default, True -- the "
                      "delta/matmul-scatter backward)")
  p.add_argument("--env", default=DEFAULT_ENV_ID,
                 help="pgx env id (e.g. hexnoswap_4x4, chess, go_9x9). Must be "
                      "2-player zero-sum for the negamax recipe.")
  p.add_argument("--cython-only", action="store_true",
                 help="time only the mctxcpu host (cython) path; skip the mctx "
                      "side entirely (and its AOT compile). Useful when the "
                      "mctx numbers are already known.")
  p.add_argument("--cython-env", default=None,
                 help="run the mctxcpu host (cython) path on a DIFFERENT env than "
                      "the mctx side (--env). e.g. --env chess --cython-env "
                      "chess0: mctx-opt on the TPU-tuned step, cython on the "
                      "CPU-friendly step. Must match --env in action count and "
                      "obs size (shared network). Disables the visit-count "
                      "cross-check since the trees are different games.")
  args = p.parse_args()

  cpu_dev = jax.devices("cpu")[0]
  # Data-parallel sharding, exactly as the stockfish eval: batch sharded across
  # all devices ("x"), params replicated. A 1-device mesh makes this a no-op, so
  # it's always on -- env_state stays DP, model stays replicated.
  DATA_PARALLEL = jax.sharding.NamedSharding(
      jax.sharding.Mesh(jax.devices(), "x"), jax.sharding.PartitionSpec("x"))
  REPLICATED = jax.sharding.NamedSharding(
      jax.sharding.Mesh(jax.devices(), "x"), jax.sharding.PartitionSpec())

  print(f"jax backend: {jax.default_backend()}  devices: {jax.devices()}")
  print(f"cython available: {search.cython_available()}")
  if not search.cython_available():
    print("WARNING: Cython not built; 'cython' column will be the numpy path.")

  def build_side(env_id, network, data_parallel=None, num_k_actions=None):
    """Build (env, legal_fn, positions, root, recurrent_fn, invalid mask) for
    one env. `network` may be None on the first call (then no root/recurrent).
    `data_parallel`: DP sharding to re-assert inside root/recurrent (mctx side
    only; the host/CPU side must stay unconstrained)."""
    env = pgx.make(env_id)
    # chess exposes legality as a packed uint32 bitmask (legal_action_mask=None);
    # decide once which reader to use, then unpack transparently everywhere.
    sample = env.init(jax.random.PRNGKey(0))
    uses_bitmask = getattr(sample, "legal_action_mask", None) is None
    legal_fn = make_legal_fn(env, uses_bitmask)
    state = make_positions(env, args.batch, args.seed, args.plies, legal_fn)
    obs_size = int(np.prod(jax.vmap(env.observe)(
        state, state.current_player).shape[1:]))
    side = dict(env=env, legal_fn=legal_fn, state=state, obs_size=obs_size)
    if network is not None:
      root_fn, recurrent_fn = make_fns(env, network, legal_fn, data_parallel, num_k_actions)
      side["recurrent_fn"] = recurrent_fn
      side["root"] = root_fn(state)
      side["invalid_np"] = ~np.asarray(legal_fn(state))
    return side

  # mctx side (the --env). Build positions first to size the shared network.
  m = build_side(args.env, None)
  if args.conv_model:
    import conv_models
    obs_ex = jax.vmap(m["env"].observe)(m["state"], m["state"].current_player)
    if obs_ex.ndim < 4:
      raise SystemExit(f"--conv-model needs a conv-shaped obs [B,H,W,C]; "
                       f"--env {args.env} gives obs {tuple(obs_ex.shape)}.")
    network = conv_models.make_conv_network(
        args.conv_model, m["env"].num_actions, obs_ex,
        conv_width=args.conv_width, conv_depth=args.conv_depth, seed=args.seed,
        param_sharding=REPLICATED,
        dtype=jnp.bfloat16 if args.conv_bf16 else jnp.float32)
  else:
    network = make_network(m["env"].num_actions, m["obs_size"], seed=args.seed,
                           width=args.network_width, depth=args.network_depth,
                           param_sharding=REPLICATED)
  m = build_side(args.env, network, data_parallel=DATA_PARALLEL)
  env, legal_fn, recurrent_fn = m["env"], m["legal_fn"], m["recurrent_fn"]
  root, invalid_np = m["root"], m["invalid_np"]
  invalid_jax = jnp.asarray(invalid_np)
  key = jax.random.PRNGKey(args.seed + 7)

  # mctx runs entirely on the accelerator; keep its batch (root + invalid mask)
  # in DP sharding, exactly like the production eval keeps env_state in DP.
  root = root.replace(
      prior_logits=jax.device_put(root.prior_logits, DATA_PARALLEL),
      value=jax.device_put(root.value, DATA_PARALLEL),
      embedding=jax.device_put(root.embedding, DATA_PARALLEL))
  invalid_jax = jax.device_put(invalid_jax, DATA_PARALLEL)

  opt_k = args.opt_k or env.num_actions

  # cython/host side: same env unless --cython-env overrides it (e.g. chess0).
  # Under --device-split, env.step/observe run on the CPU backend, where a
  # TPU-mesh sharding constraint is invalid, so this stays data_parallel=None.
  # Non-split, the WHOLE recurrent_fn (env.step+net) runs on the accelerator,
  # same as the mctx side -- so it needs the same DP sharding, or the batch
  # runs unsharded on a single chip (measured ~1.5x slower at B=256, chess).
  cy_env_id = args.cython_env or args.env
  cy_data_parallel = None if args.device_split else DATA_PARALLEL

  # Determine if we should force device Top-K for the host path
  cy_num_k = opt_k if args.opt else None

  if cy_env_id == args.env:
    cy = build_side(args.env, network, data_parallel=cy_data_parallel,
                    num_k_actions=cy_num_k)
  else:
    cy = build_side(cy_env_id, network, data_parallel=cy_data_parallel,
                    num_k_actions=cy_num_k)
    if (cy["obs_size"] != m["obs_size"]
        or cy["env"].num_actions != env.num_actions):
      raise SystemExit(
          f"--cython-env {cy_env_id} (obs={cy['obs_size']}, "
          f"A={cy['env'].num_actions}) must match --env {args.env} "
          f"(obs={m['obs_size']}, A={env.num_actions}) to share the network.")
  cy_env, cy_legal_fn, cy_state = cy["env"], cy["legal_fn"], cy["state"]
  cy_root, cy_invalid_np = cy["root"], cy["invalid_np"]

  if args.profile:
    profile_split(cy_env, network, cpu_dev, DATA_PARALLEL, cy_state)

  # Host-path eval fn (runs on the cython-side env).
  if args.device_split:
    # env on CPU, network on the accelerator (batch DP-sharded across all cores);
    # sub-fns are jitted per device and compile on the timeit warmup. In --opt
    # mode the accelerator also does the top_k, so only [B, K] crosses back.
    host_recurrent = make_split_recurrent_fn(
        cy_env, network, cpu_dev, DATA_PARALLEL, cy_legal_fn,
        num_k_actions=opt_k if args.opt else None)
  else:
    # AOT-compile the whole eval fn (env.step + observe + network) once -- shapes
    # are fixed across sim budgets. Host-path analog of the learn_fn AOT compile:
    # `jax.jit(fn).lower(*args).compile()`, called directly each simulation.
    # mctx keeps the *un*-AOT `recurrent_fn` because it is traced inside mctx's
    # own jitted loop (you cannot call a compiled executable inside a trace).
    ex_action = np.zeros(args.batch, np.int32)
    ex_state = jax.tree.map(np.asarray, cy_root.embedding)  # host numpy leaves
    if not args.device_split:
      # Pre-place the AOT .lower() example args on DP sharding so the compiled
      # executable's in_shardings are DP: subsequent calls with plain host
      # numpy (from the search loop's tree gather) then get H2D-transferred
      # split across chips directly, instead of landing on one chip and
      # needing an internal reshard (measured ~1.25x vs ~1.54x speedup).
      ex_action = jax.device_put(ex_action, DATA_PARALLEL)
      ex_state = jax.device_put(ex_state, DATA_PARALLEL)
    _, ex_key = jax.random.split(key)
    host_recurrent = jax.jit(cy["recurrent_fn"]).lower(
        (), ex_key, ex_action, ex_state).compile()

  # --opt compares your eval recipe (opt vs cython) instead of base mctx vs
  # cython -- base mctx isn't part of that recipe, so timing it would just be
  # wasted AOT-compile time and a column nobody reads.
  jax_label = "opt" if args.opt else "mctx"
  if args.cython_only:
    cols = ["sims", "cython (ms)", "cy us/sim"]
    numpy_col_at = 1  # before "cython (ms)"
  else:
    cols = ["sims", f"{jax_label} (ms)", "cython (ms)", "speedup",
            f"{jax_label} us/sim", "cy us/sim"]
    numpy_col_at = 3  # after "cython (ms)"
  if args.include_numpy:
    cols[numpy_col_at:numpy_col_at] = ["numpy (ms)"]
  if args.conv_model:
    net_desc = (f"conv:{args.conv_model} w{args.conv_width} d{args.conv_depth}"
                f"{' bf16' if args.conv_bf16 else ''} "
                f"({getattr(network, 'num_params', 0)/1e6:.0f}M)")
  else:
    net_desc = (f"linear" if args.network_width == 0
                else f"mlp w{args.network_width}x d{args.network_depth}")
  env_desc = (f"env={args.env}" if cy_env_id == args.env
              else f"env(mctx)={args.env} env(cython)={cy_env_id}")
  print(f"\n{env_desc}  B={args.batch}  considered={args.considered}  "
        f"plies={args.plies}  repeats={args.repeats}  net={net_desc}  "
        f"device_split={args.device_split}  devices={len(jax.devices())}"
        + (f"  opt_k={opt_k}" if args.opt else ""))
  print("  ".join(f"{c:>12}" for c in cols))

  for sims in args.sims:
    common = dict(num_simulations=sims,
                  max_num_considered_actions=args.considered, gumbel_scale=0.0)

    # In --opt mode the host path is also k-indexed (num_k_actions=opt_k) and,
    # under --device-split, receives its top-K straight from the accelerator.
    host_extra = dict(num_k_actions=opt_k) if args.opt else {}

    def cython_call():
      return search.gumbel_muzero_policy(
          params=(), rng_key=key, root=cy_root, recurrent_fn=host_recurrent,
          invalid_actions=cy_invalid_np.astype(np.float32), use_cython=True,
          **common, **host_extra)

    cy_s, out_cy = timeit(cython_call, args.repeats)

    if args.cython_only:
      # Host-path timing only; no mctx compile/run.
      row = [f"{sims}", f"{cy_s*1e3:.1f}", f"{cy_s/sims*1e6:.1f}"]
      if args.include_numpy:
        def numpy_call():
          return search.gumbel_muzero_policy(
              params=(), rng_key=key, root=cy_root, recurrent_fn=host_recurrent,
              invalid_actions=cy_invalid_np.astype(np.float32), use_cython=False,
              **common, **host_extra)
        np_s, _ = timeit(numpy_call, max(1, args.repeats // 2))
        row.insert(1, f"{np_s*1e3:.1f}")
      print("  ".join(f"{v:>12}" for v in row))
      continue

    def make_run_jax(sims):
      if args.opt:
        def run_jax(rng_key, root):
          return mctx.gumbel_muzero_policy_opt(
              params=(), rng_key=rng_key, root=root, recurrent_fn=recurrent_fn,
              num_k_actions=opt_k, num_simulations=sims,
              invalid_actions=invalid_jax,
              max_num_considered_actions=args.considered, gumbel_scale=0.0,
              use_opt_backward=not args.no_opt_backward)
      else:
        def run_jax(rng_key, root):
          return mctx.gumbel_muzero_policy(
              params=(), rng_key=rng_key, root=root, recurrent_fn=recurrent_fn,
              invalid_actions=invalid_jax, num_simulations=sims,
              max_num_considered_actions=args.considered, gumbel_scale=0.0)
      # AOT-compile the whole mctx search for this sim budget.
      return jax.jit(run_jax).lower(key, root).compile()

    run_jax = make_run_jax(sims)

    def mctx_call():
      return jax.block_until_ready(run_jax(key, root))

    mctx_s, out_jax = timeit(mctx_call, args.repeats)

    row = [f"{sims}", f"{mctx_s*1e3:.1f}", f"{cy_s*1e3:.1f}",
           f"{mctx_s/cy_s:.2f}x", f"{mctx_s/sims*1e6:.1f}",
           f"{cy_s/sims*1e6:.1f}"]
    if args.include_numpy:
      def numpy_call():
        return search.gumbel_muzero_policy(
            params=(), rng_key=key, root=cy_root, recurrent_fn=host_recurrent,
            invalid_actions=cy_invalid_np.astype(np.float32), use_cython=False,
            **common, **host_extra)
      np_s, _ = timeit(numpy_call, max(1, args.repeats // 2))
      row.insert(3, f"{np_s*1e3:.1f}")

    # The visit-count cross-check only makes sense when both sides run the same
    # env and the base (non-opt) recipe. --opt trees are k-indexed (parity is in
    # OptParityTest) and --cython-env runs different games, so skip it there.
    if args.opt or cy_env_id != args.env:
      print("  ".join(f"{v:>12}" for v in row))
    else:
      # Sanity: equivalent work -> identical root visit counts.
      jax_visits = np.asarray(
          out_jax.search_tree.children_visits[:, mctx.Tree.ROOT_INDEX])
      cy_visits = out_cy.search_tree.children_visits[:, search.ROOT_INDEX]
      agree = np.array_equal(jax_visits, cy_visits)
      print("  ".join(f"{v:>12}" for v in row)
            + ("" if agree else "   [!! visit-count mismatch]"))


if __name__ == "__main__":
  main()
