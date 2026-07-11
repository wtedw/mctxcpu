"""Instrument the REAL search_opt loop in-place (no reconstruction from
isolated micro-benchmarks -- those left an unexplained ~5ms/sim gap). Same
config as the user's repro: chess, B=128, conv:bn w384 d32, opt_k=64,
non-device-split, use_cython=True. Runs the actual host_recurrent (real TPU
env.step+net+mask) inside the real Cython simulate_batch/backward_batch loop,
with perf_counter() bracketing each phase.
"""
import sys, time
import numpy as np
import jax, jax.numpy as jnp
import pgx

sys.path.insert(0, "scripts")
import bench_vs_mctx as B
import conv_models
from mctx._src import base, seq_halving
from mctxcpu import search

BATCH, SEED, PLIES, OPT_K, SIMS = 128, 0, 2, 64, 512
CW, CD = 384, 32
CONSIDERED = 16

REPL = jax.sharding.NamedSharding(jax.sharding.Mesh(jax.devices(), "x"),
                                  jax.sharding.PartitionSpec())

env = pgx.make("chess")
sample = env.init(jax.random.PRNGKey(0))
uses_bitmask = getattr(sample, "legal_action_mask", None) is None
legal_fn = B.make_legal_fn(env, uses_bitmask)
state = B.make_positions(env, BATCH, SEED, PLIES, legal_fn)
obs0 = jax.vmap(env.observe)(state, state.current_player)
network = conv_models.make_conv_network(
    "bn", env.num_actions, obs0, conv_width=CW, conv_depth=CD, seed=SEED,
    param_sharding=REPL, dtype=jnp.float32)
print(f"chess B={BATCH} A={env.num_actions} net=bn w{CW} d{CD} "
      f"({network.num_params/1e6:.0f}M) sims={SIMS} opt_k={OPT_K}")

root_fn, recurrent_fn = B.make_fns(env, network, legal_fn, data_parallel=None)
root = root_fn(state)
invalid_np = (~np.asarray(legal_fn(state))).astype(np.float32)

ex_action = np.zeros(BATCH, np.int32)
ex_state = jax.tree.map(np.asarray, root.embedding)
key = jax.random.PRNGKey(SEED + 7)
_, ex_key = jax.random.split(key)
host_recurrent = jax.jit(recurrent_fn).lower(
    (), ex_key, ex_action, ex_state).compile()

cy_root = base.RootFnOutput(
    prior_logits=np.asarray(root.prior_logits), value=np.asarray(root.value),
    embedding=ex_state)

# ---- replicate gumbel_muzero_policy's setup for num_k_actions path ----
prior_logits = np.asarray(cy_root.prior_logits)
value0 = np.asarray(cy_root.value)
batch_size, num_actions = prior_logits.shape
rng_key = key
rng_key, gumbel_rng = jax.random.split(rng_key)
gumbel = 0.0 * np.asarray(jax.random.gumbel(
    gumbel_rng, shape=prior_logits.shape, dtype=prior_logits.dtype))

tree = search.instantiate_tree_from_root_opt(
    cy_root, SIMS, invalid_np, gumbel, OPT_K)
considered_table = np.asarray(
    seq_halving.get_table_of_considered_visits(CONSIDERED, SIMS))
considered_table_i32 = np.ascontiguousarray(considered_table, np.int32)
batch_range = np.arange(batch_size)
bidx = batch_range[:, None]

cfg = dict(value_scale=0.1, maxvisit_init=50.0, rescale_values=False,
           use_mixed_value=True, epsilon=1e-8, visit_exponent=1.0,
           visit_aggregator="max")
parent_index = np.empty(batch_size, dtype=np.int32)
k_action = np.empty(batch_size, dtype=np.int32)

timers = dict(select=0.0, nextidx=0.0, gather_emb=0.0, recurrent_call=0.0,
              materialize_logits=0.0, topk=0.0, gather_klogits=0.0,
              scatter_update=0.0, glue=0.0, backward=0.0)

t_start = time.perf_counter()
for i in range(SIMS):
  rng_key, expand_key = jax.random.split(rng_key)

  t0 = time.perf_counter()
  search._cy.simulate_batch(
      tree.children_index, tree.children_prior_logits, tree.children_rewards,
      tree.children_discounts, tree.children_values, tree.children_visits,
      tree.node_visits, tree.raw_values, tree.root_invalid_actions,
      tree.root_gumbel, considered_table_i32, parent_index, k_action, SIMS,
      SIMS, CONSIDERED, cfg["value_scale"], cfg["maxvisit_init"],
      cfg["rescale_values"], cfg["use_mixed_value"], cfg["epsilon"],
      cfg["visit_exponent"], search._VISIT_AGG_CODE[cfg["visit_aggregator"]])
  t1 = time.perf_counter(); timers["select"] += t1 - t0

  next_node_index = tree.children_index[batch_range, parent_index, k_action]
  next_node_index = np.ascontiguousarray(
      np.where(next_node_index == search.UNVISITED, i + 1, next_node_index),
      dtype=np.int32)
  t2 = time.perf_counter(); timers["nextidx"] += t2 - t1

  # ---- inlined expand_opt ----
  parent_emb = jax.tree.map(
      lambda buf: buf[batch_range, parent_index], tree.embeddings)
  real_action = tree.children_k_indices[batch_range, parent_index, k_action]
  t3 = time.perf_counter(); timers["gather_emb"] += t3 - t2

  step, embedding = host_recurrent((), expand_key, real_action, parent_emb)
  reward = np.asarray(step.reward)
  discount = np.asarray(step.discount)
  value = np.asarray(step.value)
  t4 = time.perf_counter(); timers["recurrent_call"] += t4 - t3

  prior_logits_full = np.asarray(step.prior_logits)  # [B, A] D2H
  t5 = time.perf_counter(); timers["materialize_logits"] += t5 - t4

  k_indices = search._top_k_indices(prior_logits_full, OPT_K)
  t6 = time.perf_counter(); timers["topk"] += t6 - t5

  k_logits = prior_logits_full[bidx, k_indices]
  t7 = time.perf_counter(); timers["gather_klogits"] += t7 - t6

  search._update_tree_node_opt(
      tree, next_node_index, k_logits, k_indices, value, embedding)
  t8 = time.perf_counter(); timers["scatter_update"] += t8 - t7

  new_depths = tree.node_depths[batch_range, parent_index] + 1
  tree.children_index[batch_range, parent_index, k_action] = next_node_index
  tree.children_rewards[batch_range, parent_index, k_action] = reward
  tree.children_discounts[batch_range, parent_index, k_action] = discount
  tree.parents[batch_range, next_node_index] = parent_index
  tree.action_from_parent[batch_range, next_node_index] = k_action
  tree.node_depths[batch_range, next_node_index] = new_depths
  t9 = time.perf_counter(); timers["glue"] += t9 - t8

  search._cy.backward_batch(
      next_node_index, tree.parents, tree.node_visits, tree.node_values,
      tree.action_from_parent, tree.children_rewards, tree.children_discounts,
      tree.children_values, tree.children_visits)
  t10 = time.perf_counter(); timers["backward"] += t10 - t9

t_total = time.perf_counter() - t_start

print(f"\n[Instrumented real search_opt loop, {SIMS} sims, B={BATCH}]")
print(f"  total wall time: {t_total*1e3:.1f} ms  ({t_total/SIMS*1e6:.1f} us/sim)")
print(f"\n  {'phase':>20} {'total ms':>10} {'us/sim':>10} {'% of total':>10}")
for name, t in timers.items():
  print(f"  {name:>20} {t*1e3:>10.1f} {t/SIMS*1e6:>10.1f} {100*t/t_total:>9.1f}%")
accounted = sum(timers.values())
print(f"  {'[sum of phases]':>20} {accounted*1e3:>10.1f} "
      f"{accounted/SIMS*1e6:>10.1f} {100*accounted/t_total:>9.1f}%")
print(f"  {'[unaccounted]':>20} {(t_total-accounted)*1e3:>10.1f} "
      f"{(t_total-accounted)/SIMS*1e6:>10.1f} {100*(t_total-accounted)/t_total:>9.1f}%")
