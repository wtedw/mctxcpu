"""Parity on a real PGX env: mctxcpu vs mctx.gumbel_muzero_policy.

Uses `hexnoswap_4x4` from the pgx fork (2026go branch): a 4x4 Hex, 16 actions,
2-player zero-sum. A fixed (untrained) deterministic "network" gives priors and
values from the observation, so the JAX (`mctx`) and host (`mctxcpu`) paths consume
byte-identical `recurrent_fn` outputs and must agree. This is the AlphaZero
recipe: the env_state is the tree embedding (kept on host in mctxcpu), and the only
device work is the shared `recurrent_fn`.

At `gumbel_scale=0` the two paths make identical selections, so root visit
counts and the chosen action match exactly; `action_weights` match to ~1e-4
(XLA-jit vs eager float reduction order).
"""

import functools

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
import pgx

import mctx
from mctx._src import base
from mctxcpu import search

ENV_ID = "hexnoswap_4x4"


def _make_network(num_actions, obs_size, seed=0):
  """A fixed, untrained (obs -> logits, value) map, pure JAX, shared by both paths."""
  key = jax.random.PRNGKey(seed)
  k_w, k_v = jax.random.split(key)
  w_logits = jax.random.normal(k_w, (obs_size, num_actions)) * 0.5
  w_value = jax.random.normal(k_v, (obs_size,)) * 0.5

  def network(observation):
    x = observation.reshape(observation.shape[0], -1).astype(jnp.float32)
    logits = x @ w_logits
    value = jnp.tanh(x @ w_value)
    return logits, value

  return network


def _make_fns(env, network):
  """Builds the AlphaZero root_fn / recurrent_fn for a two-player zero-sum env.

  This fork does not store the observation in env_state (an optimization); the
  observation is materialized on demand via `env.observe(state, player)`. That
  `observe` is exactly the host->TPU boundary: in mctxcpu the env_state stays on the
  host as the tree embedding, and only its `observe()` output would cross to the
  accelerator for `network`.
  """
  min_logit = np.finfo(np.float32).min
  observe = jax.vmap(env.observe)

  def recurrent_fn(params, rng_key, action, state):
    del params, rng_key
    current_player = state.current_player
    state = jax.vmap(env.step)(state, action)
    obs = observe(state, state.current_player)
    logits, value = network(obs)
    # Interior nodes have no invalid-action arg, so mask illegal moves here.
    logits = jnp.where(state.legal_action_mask, logits, min_logit)
    batch = jnp.arange(state.rewards.shape[0])
    reward = state.rewards[batch, current_player]
    value = jnp.where(state.terminated, 0.0, value)
    # Two-player zero-sum: negate value each ply; stop bootstrapping at terminals.
    discount = jnp.where(state.terminated, 0.0, -1.0).astype(jnp.float32)
    out = base.RecurrentFnOutput(
        reward=reward.astype(jnp.float32),
        discount=discount,
        prior_logits=logits,
        value=value.astype(jnp.float32))
    return out, state

  def root_fn(state):
    obs = observe(state, state.current_player)
    logits, value = network(obs)
    return base.RootFnOutput(
        prior_logits=logits,
        value=value.astype(jnp.float32),
        embedding=state)

  return root_fn, recurrent_fn


def _make_positions(env, batch_size, seed, n_plies):
  """Init `batch_size` games and advance each by `n_plies` random legal moves."""
  key = jax.random.PRNGKey(seed)
  state = jax.vmap(env.init)(jax.random.split(key, batch_size))
  for _ in range(n_plies):
    key, sk = jax.random.split(key)
    noise = jax.random.gumbel(sk, state.legal_action_mask.shape)
    scored = jnp.where(state.legal_action_mask, noise, -jnp.inf)
    action = jnp.argmax(scored, axis=-1).astype(jnp.int32)
    state = jax.vmap(env.step)(state, action)
  return state


class PgxParityTest(parameterized.TestCase):

  @parameterized.parameters(
      dict(seed=0, B=4, sims=32, m=8, plies=0),
      dict(seed=1, B=3, sims=48, m=16, plies=2),
      dict(seed=2, B=5, sims=64, m=8, plies=4),
  )
  def test_parity(self, seed, B, sims, m, plies):
    env = pgx.make(ENV_ID)
    state = _make_positions(env, B, seed, plies)
    sample_obs = jax.vmap(env.observe)(state, state.current_player)
    obs_size = int(np.prod(sample_obs.shape[1:]))
    network = _make_network(env.num_actions, obs_size, seed=seed)
    root_fn, recurrent_fn = _make_fns(env, network)

    root = root_fn(state)
    invalid_actions = ~np.asarray(state.legal_action_mask)  # 1 == illegal

    key = jax.random.PRNGKey(seed + 7)
    common = dict(num_simulations=sims, max_num_considered_actions=m,
                  gumbel_scale=0.0)

    @jax.jit
    def run_jax(rng_key, root):
      return mctx.gumbel_muzero_policy(
          params=(), rng_key=rng_key, root=root, recurrent_fn=recurrent_fn,
          invalid_actions=jnp.asarray(invalid_actions), **common)

    out_jax = run_jax(key, root)

    out_cpu = search.gumbel_muzero_policy(
        params=(), rng_key=key, root=root, recurrent_fn=recurrent_fn,
        invalid_actions=invalid_actions.astype(np.float32), **common)

    jax_visits = np.asarray(
        out_jax.search_tree.children_visits[:, mctx.Tree.ROOT_INDEX])
    cpu_visits = out_cpu.search_tree.children_visits[:, search.ROOT_INDEX]

    np.testing.assert_array_equal(cpu_visits, jax_visits)
    np.testing.assert_array_equal(
        np.asarray(out_cpu.action), np.asarray(out_jax.action))
    np.testing.assert_allclose(
        np.asarray(out_cpu.action_weights),
        np.asarray(out_jax.action_weights), atol=1e-4, rtol=1e-4)

    # Cython path: identical selections, weights close.
    if not search.cython_available():
      self.skipTest("Cython extension not built")
    out_cy = search.gumbel_muzero_policy(
        params=(), rng_key=key, root=root, recurrent_fn=recurrent_fn,
        invalid_actions=invalid_actions.astype(np.float32), use_cython=True,
        **common)
    cy_visits = out_cy.search_tree.children_visits[:, search.ROOT_INDEX]
    np.testing.assert_array_equal(cy_visits, jax_visits)
    np.testing.assert_array_equal(
        np.asarray(out_cy.action), np.asarray(out_jax.action))
    np.testing.assert_allclose(
        np.asarray(out_cy.action_weights),
        np.asarray(out_jax.action_weights), atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
  absltest.main()
