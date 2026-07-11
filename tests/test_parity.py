"""Numerical parity: mctxcpu vs mctx.gumbel_muzero_policy (gumbel_scale=0)."""

import time

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np

import mctx
from mctx._src import base
from mctxcpu import search


def _make_root(seed, state_prior, state_value, S, A, B, mask):
  """Builds a batched RootFnOutput and invalid-action mask for the toy MDP."""
  rng = np.random.default_rng(seed + 100)
  root_states = jnp.asarray(rng.integers(0, S, size=(B,)).astype(np.int32))
  root = base.RootFnOutput(
      prior_logits=state_prior[root_states],
      value=state_value[root_states],
      embedding=root_states,
  )
  if mask:
    inv = rng.random((B, A)) < 0.4
    inv[np.arange(B), rng.integers(0, A, size=B)] = False
    invalid_actions = inv.astype(np.float32)
  else:
    invalid_actions = np.zeros((B, A), dtype=np.float32)
  return root, invalid_actions


def _make_toy_mdp(seed, num_states, num_actions):
  """A deterministic batched tree-MDP usable by both search paths."""
  rng = np.random.default_rng(seed)
  transition = rng.integers(0, num_states, size=(num_states, num_actions))
  rewards = rng.normal(size=(num_states, num_actions)).astype(np.float32)
  state_value = rng.normal(size=(num_states,)).astype(np.float32)
  state_prior = rng.normal(size=(num_states, num_actions)).astype(np.float32)

  transition = jnp.asarray(transition)
  rewards = jnp.asarray(rewards)
  state_value = jnp.asarray(state_value)
  state_prior = jnp.asarray(state_prior)

  def recurrent_fn(params, rng_key, action, embedding):
    del params, rng_key
    embedding = jnp.asarray(embedding, dtype=jnp.int32)
    action = jnp.asarray(action, dtype=jnp.int32)
    next_state = transition[embedding, action]
    reward = rewards[embedding, action]
    discount = jnp.ones_like(reward)
    out = base.RecurrentFnOutput(
        reward=reward,
        discount=discount,
        prior_logits=state_prior[next_state],
        value=state_value[next_state])
    return out, next_state

  return recurrent_fn, state_prior, state_value


def _scatter_actions(visits_k, k_indices, num_actions):
  """Scatter `[B, K]` per-slot visit counts back to `[B, A]` real-action space.

  The k-indexed tree stores K child slots per node; to compare visit counts
  against a different search's slot ordering we map each slot back to its real
  action via `k_indices` (the survivors at a node are distinct, so no
  collisions). Slots that were never filled hold 0 visits, so they scatter
  harmlessly.
  """
  visits_k = np.asarray(visits_k)
  k_indices = np.asarray(k_indices).astype(np.int64)
  batch = visits_k.shape[0]
  out = np.zeros((batch, num_actions), dtype=np.int64)
  rows = np.arange(batch)[:, None]
  out[rows, k_indices] = visits_k
  return out


class ParityTest(parameterized.TestCase):

  @parameterized.parameters(
      dict(seed=0, B=2, S=24, A=8, sims=16, m=4, mask=False),
      dict(seed=1, B=3, S=40, A=12, sims=32, m=8, mask=False),
      dict(seed=2, B=1, S=16, A=6, sims=24, m=16, mask=False),
      dict(seed=3, B=3, S=40, A=12, sims=48, m=8, mask=True),
      dict(seed=4, B=2, S=30, A=10, sims=32, m=16, mask=True),
  )
  def test_parity(self, seed, B, S, A, sims, m, mask):
    recurrent_fn, state_prior, state_value = _make_toy_mdp(seed, S, A)

    root, invalid_actions = _make_root(
        seed, state_prior, state_value, S, A, B, mask)
    key = jax.random.PRNGKey(seed)

    common = dict(
        num_simulations=sims,
        max_num_considered_actions=m,
        gumbel_scale=0.0,
    )

    # Wrap in jit so buffer donation inside search stays internal (matches how
    # run_mcts is used in practice; eager calls delete the donated root buffer).
    @jax.jit
    def run_jax(rng_key, root):
      return mctx.gumbel_muzero_policy(
          params=(), rng_key=rng_key, root=root, recurrent_fn=recurrent_fn,
          invalid_actions=invalid_actions, **common)

    out_jax = run_jax(key, root)

    out_cpu = search.gumbel_muzero_policy(
        params=(), rng_key=key, root=root, recurrent_fn=recurrent_fn,
        invalid_actions=np.asarray(invalid_actions), **common)

    # Visit counts at the root must match exactly (every selection identical).
    jax_visits = np.asarray(
        out_jax.search_tree.children_visits[:, mctx.Tree.ROOT_INDEX])
    cpu_visits = out_cpu.search_tree.children_visits[:, search.ROOT_INDEX]
    np.testing.assert_array_equal(cpu_visits, jax_visits)

    np.testing.assert_array_equal(
        np.asarray(out_cpu.action), np.asarray(out_jax.action))
    np.testing.assert_allclose(
        np.asarray(out_cpu.action_weights),
        np.asarray(out_jax.action_weights), atol=1e-4, rtol=1e-4)

    # Cython path: same selections (visit counts + action), weights close.
    if not search.cython_available():
      self.skipTest("Cython extension not built")
    out_cy = search.gumbel_muzero_policy(
        params=(), rng_key=key, root=root, recurrent_fn=recurrent_fn,
        invalid_actions=np.asarray(invalid_actions), use_cython=True, **common)
    cy_visits = out_cy.search_tree.children_visits[:, search.ROOT_INDEX]
    np.testing.assert_array_equal(cy_visits, jax_visits)
    np.testing.assert_array_equal(
        np.asarray(out_cy.action), np.asarray(out_jax.action))
    np.testing.assert_allclose(
        np.asarray(out_cy.action_weights),
        np.asarray(out_jax.action_weights), atol=1e-4, rtol=1e-4)


class OptParityTest(parameterized.TestCase):
  """k-indexed opt path (num_k_actions) vs mctx.gumbel_muzero_policy_opt.

  Decision anchor: with gumbel_scale=0 the K-slot search must make the same
  selections as mctx's opt search. We compare root visit counts scattered back
  to real-action space (slot orderings can differ, real actions can't) and the
  final action. `action_weights` on mctxcpu's opt path is the survivor policy, not
  mctx's advantage-weighted target, so it's only cross-checked numpy-vs-cython.
  """

  @parameterized.parameters(
      dict(seed=0, B=2, S=24, A=8, sims=16, m=4, K=4, mask=False,
           device_topk=False),
      dict(seed=1, B=3, S=40, A=12, sims=32, m=8, K=6, mask=False,
           device_topk=False),
      dict(seed=2, B=4, S=60, A=16, sims=64, m=16, K=8, mask=False,
           device_topk=False),
      dict(seed=3, B=3, S=40, A=12, sims=48, m=8, K=6, mask=True,
           device_topk=False),
      dict(seed=4, B=2, S=30, A=10, sims=32, m=16, K=5, mask=True,
           device_topk=False),
      # Same recipe, but recurrent_fn returns the top-K on "device"
      # (RecurrentFnOutputTopK) -- exercises expand's auto-detect / no host top-K.
      dict(seed=1, B=3, S=40, A=12, sims=32, m=8, K=6, mask=False,
           device_topk=True),
      dict(seed=3, B=3, S=40, A=12, sims=48, m=8, K=6, mask=True,
           device_topk=True),
  )
  def test_opt_parity(self, seed, B, S, A, sims, m, K, mask, device_topk):
    if not hasattr(mctx, "gumbel_muzero_policy_opt"):
      self.skipTest("mctx fork without gumbel_muzero_policy_opt")
    recurrent_fn, state_prior, state_value = _make_toy_mdp(seed, S, A)
    root, invalid_actions = _make_root(
        seed, state_prior, state_value, S, A, B, mask)
    key = jax.random.PRNGKey(seed)

    # The host path can take the full [B, A] recurrent output (host top-K) or a
    # pre-top-K'd RecurrentFnOutputTopK (device top-K). mctx always tops the full
    # logits with jax.lax.top_k, so wrapping with the same top_k must agree.
    host_recurrent_fn = recurrent_fn
    if device_topk:
      def host_recurrent_fn(params, rng_key, action, embedding):
        out, next_state = recurrent_fn(params, rng_key, action, embedding)
        k_logits, k_indices = jax.lax.top_k(out.prior_logits, K)
        topk = search.RecurrentFnOutputTopK(
            reward=out.reward, discount=out.discount, prior_logits=k_logits,
            value=out.value, k_indices=k_indices)
        return topk, next_state
    common = dict(num_simulations=sims, max_num_considered_actions=m,
                  gumbel_scale=0.0)

    @jax.jit
    def run_jax(rng_key, root):
      return mctx.gumbel_muzero_policy_opt(
          params=(), rng_key=rng_key, root=root, recurrent_fn=recurrent_fn,
          num_k_actions=K, invalid_actions=invalid_actions,
          return_search_tree=True, **common)

    out_jax = run_jax(key, root)
    jax_tree = out_jax.search_tree
    jax_vis = _scatter_actions(
        jax_tree.children_visits[:, mctx.Tree.ROOT_INDEX],
        jax_tree.children_k_indices[:, mctx.Tree.ROOT_INDEX], A)

    # numpy opt path.
    out_np = search.gumbel_muzero_policy(
        params=(), rng_key=key, root=root, recurrent_fn=host_recurrent_fn,
        invalid_actions=np.asarray(invalid_actions), num_k_actions=K, **common)
    np_vis = _scatter_actions(
        out_np.search_tree.children_visits[:, search.ROOT_INDEX],
        out_np.search_tree.children_k_indices[:, search.ROOT_INDEX], A)
    np.testing.assert_array_equal(np_vis, jax_vis)
    np.testing.assert_array_equal(
        np.asarray(out_np.action), np.asarray(out_jax.action))

    # Cython opt path: reuses simulate_batch/backward_batch with K-wide arrays.
    if not search.cython_available():
      self.skipTest("Cython extension not built")
    out_cy = search.gumbel_muzero_policy(
        params=(), rng_key=key, root=root, recurrent_fn=host_recurrent_fn,
        invalid_actions=np.asarray(invalid_actions), num_k_actions=K,
        use_cython=True, **common)
    cy_vis = _scatter_actions(
        out_cy.search_tree.children_visits[:, search.ROOT_INDEX],
        out_cy.search_tree.children_k_indices[:, search.ROOT_INDEX], A)
    np.testing.assert_array_equal(cy_vis, jax_vis)
    np.testing.assert_array_equal(
        np.asarray(out_cy.action), np.asarray(out_jax.action))
    # numpy and Cython opt paths must agree on the survivor policy too.
    np.testing.assert_allclose(
        np.asarray(out_cy.action_weights),
        np.asarray(out_np.action_weights), atol=1e-4, rtol=1e-4)


class BenchmarkTest(parameterized.TestCase):
  """numpy vs Cython at a chess-ish scale: timing + decision parity."""

  def test_numpy_vs_cython(self):
    if not search.cython_available():
      self.skipTest("Cython extension not built")

    # Chess-ish scale: large action space, deep budget, several games.
    S, A, B, sims, m = 2000, 256, 8, 256, 16
    recurrent_fn, state_prior, state_value = _make_toy_mdp(0, S, A)
    root, invalid_actions = _make_root(0, state_prior, state_value, S, A, B,
                                       mask=False)
    key = jax.random.PRNGKey(0)
    kw = dict(num_simulations=sims, max_num_considered_actions=m,
              gumbel_scale=0.0)

    def run(use_cython):
      return search.gumbel_muzero_policy(
          params=(), rng_key=key, root=root, recurrent_fn=recurrent_fn,
          invalid_actions=invalid_actions, use_cython=use_cython, **kw)

    def timed(use_cython, repeats=3):
      run(use_cython)  # warmup
      t0 = time.perf_counter()
      out = None
      for _ in range(repeats):
        out = run(use_cython)
      return (time.perf_counter() - t0) / repeats, out

    numpy_ms, out_np = timed(False)
    cython_ms, out_cy = timed(True)

    print(f"\n[mctxcpu bench] B={B} A={A} sims={sims}  "
          f"numpy={numpy_ms * 1e3:7.1f} ms  "
          f"cython={cython_ms * 1e3:7.1f} ms  "
          f"speedup={numpy_ms / cython_ms:4.2f}x")

    # The two host paths must agree exactly on every selection.
    np.testing.assert_array_equal(
        out_cy.search_tree.children_visits,
        out_np.search_tree.children_visits)
    np.testing.assert_array_equal(
        np.asarray(out_cy.action), np.asarray(out_np.action))
    np.testing.assert_allclose(
        np.asarray(out_cy.action_weights),
        np.asarray(out_np.action_weights), atol=1e-4, rtol=1e-4)

    # Cython should not be slower than numpy for the select/backward work.
    self.assertLess(cython_ms, numpy_ms)


class NonContiguousInputTest(parameterized.TestCase):
  """A non-C-contiguous invalid mask (as TPU host arrays can be) must work.

  Regression: `np.asarray(<tpu array>)` may be non-contiguous, which the Cython
  memoryviews reject; the tree must copy it C-contiguous at allocation.
  """

  def test_strided_invalid_actions(self):
    if not search.cython_available():
      self.skipTest("Cython extension not built")
    seed, B, S, A, sims = 0, 6, 40, 12, 32
    recurrent_fn, state_prior, state_value = _make_toy_mdp(seed, S, A)
    root, _ = _make_root(seed, state_prior, state_value, S, A, B, mask=False)

    # A strided view -> not C-contiguous.
    inv = np.zeros((B, 2 * A), np.float32)[:, ::2]
    self.assertFalse(inv.flags["C_CONTIGUOUS"])

    out = search.gumbel_muzero_policy(
        params=(), rng_key=jax.random.PRNGKey(seed), root=root,
        recurrent_fn=recurrent_fn, num_simulations=sims, invalid_actions=inv,
        max_num_considered_actions=16, gumbel_scale=0.0, use_cython=True)
    # Every simulation expanded exactly one node per game.
    self.assertEqual(int(out.search_tree.children_visits[:, search.ROOT_INDEX]
                         .sum()), B * sims)


if __name__ == "__main__":
  absltest.main()
