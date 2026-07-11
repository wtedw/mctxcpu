"""Real flax conv nets for bench_vs_mctx (chess-scale eval).

`make_conv_network(kind, ...)` returns the same `network(obs) -> (logits, value)`
closure the benchmark expects from `make_network`, but backed by the user's
production AlphaZero ResNets instead of a toy MLP:

  kind="rezero" -> ConvModelReZero            (plain 3x3 ReZero blocks)
  kind="bn"     -> ConvModelNestedBottleneck  (bottleneck + inner blocks + gpool)

Logits are returned UNMASKED (the benchmark applies the legal-move mask itself),
so the model is called with an all-valid mask. Params are placed on
`param_sharding` (replicated), matching the data-parallel eval convention.
"""
import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn
from jax.scipy.special import erf


class DerfNorm(nn.Module):
  features: int
  init_alpha: float = 0.5
  init_shift: float = 0.0

  @nn.compact
  def __call__(self, x):
    alpha = self.param("alpha", lambda r, s: self.init_alpha * jnp.ones(s), (1,))
    shift = self.param("shift", lambda r, s: self.init_shift * jnp.ones(s), (1,))
    gamma = self.param("gamma", lambda r, s: jnp.ones(s), (self.features,))
    beta = self.param("beta", lambda r, s: jnp.zeros(s), (self.features,))
    return gamma * erf(alpha * x + shift) + beta


class KataValueHeadGPool(nn.Module):
  @nn.compact
  def __call__(self, x):
    layer_mean = jnp.mean(x, axis=(1, 2), keepdims=True)
    off = jnp.sqrt(x.shape[1] * x.shape[2]) - 14.0
    o1 = layer_mean
    o2 = layer_mean * (off / 10.0)
    o3 = layer_mean * ((off ** 2) / 100.0 - 0.1)
    return jnp.concatenate((o1, o2, o3), axis=-1)


class ReZeroBlock(nn.Module):
  features: int

  @nn.compact
  def __call__(self, x):
    identity = x
    y = nn.relu(x)
    y = nn.Conv(self.features, (3, 3), padding="SAME", use_bias=False)(y)
    y = nn.relu(y)
    y = nn.Conv(self.features, (3, 3), padding="SAME", use_bias=False)(y)
    alpha = self.param("alpha", nn.initializers.zeros, ())
    return identity + alpha * y


class InnerBlock(nn.Module):
  features: int

  @nn.compact
  def __call__(self, x):
    identity = x
    y = nn.relu(x)
    y = nn.Conv(self.features, (3, 3), padding="SAME", use_bias=False)(y)
    y = nn.relu(y)
    y = nn.Conv(self.features, (3, 3), padding="SAME", use_bias=False)(y)
    return identity + y


class NestedBottleneckReZeroBlock(nn.Module):
  features: int
  bottleneck_ratio: int = 2
  num_inner_blocks: int = 2

  @nn.compact
  def __call__(self, x):
    identity = x
    inner = self.features // self.bottleneck_ratio
    y = nn.relu(x)
    y = nn.Conv(inner, (1, 1), padding="SAME", use_bias=False)(y)
    for _ in range(self.num_inner_blocks):
      y = InnerBlock(inner)(y)
    y = nn.relu(y)
    y = nn.Conv(self.features, (1, 1), padding="SAME", use_bias=False)(y)
    alpha = self.param("alpha", nn.initializers.zeros, ())
    return identity + alpha * y


def _policy_value_heads(x, action_space, conv_width, use_kata_gpool, valid):
  p = nn.Conv(2, (1, 1), use_bias=False)(x)
  p = nn.relu(DerfNorm(2)(p)).reshape(x.shape[0], -1)
  logits = nn.Dense(action_space, name="policy_out")(p)
  logits = jnp.where(valid, logits, jnp.finfo(logits.dtype).min)
  if use_kata_gpool:
    v = nn.Conv(16, (1, 1), use_bias=False)(x)
    v = nn.relu(DerfNorm(16)(v))
    v = KataValueHeadGPool()(v).reshape(x.shape[0], -1)
  else:
    v = nn.Conv(1, (1, 1), use_bias=False)(x)
    v = nn.relu(DerfNorm(1)(v)).reshape(x.shape[0], -1)
  v = nn.relu(nn.Dense(conv_width, name="value_dense")(v))
  value = jnp.tanh(nn.Dense(1, name="value_out")(v).squeeze(-1))
  return logits, value


class ConvModelReZero(nn.Module):
  action_space: int
  conv_width: int = 256
  conv_depth: int = 32
  use_kata_gpool: bool = False

  @nn.compact
  def __call__(self, obs, valid):
    x = nn.Conv(self.conv_width, (3, 3), padding="SAME", use_bias=True,
                name="input_conv")(obs)
    for _ in range(self.conv_depth):
      x = ReZeroBlock(self.conv_width)(x)
    return _policy_value_heads(x, self.action_space, self.conv_width,
                               self.use_kata_gpool, valid)


class ConvModelNestedBottleneck(nn.Module):
  action_space: int
  conv_width: int = 256
  conv_depth: int = 32
  bottleneck_ratio: int = 2
  num_inner_blocks: int = 2
  use_kata_gpool: bool = True

  @nn.compact
  def __call__(self, obs, valid):
    x = nn.Conv(self.conv_width, (3, 3), padding="SAME", use_bias=True,
                name="input_conv")(obs)
    x = nn.relu(x)
    for _ in range(self.conv_depth):
      x = NestedBottleneckReZeroBlock(
          features=self.conv_width, bottleneck_ratio=self.bottleneck_ratio,
          num_inner_blocks=self.num_inner_blocks)(x)
    return _policy_value_heads(x, self.action_space, self.conv_width,
                               self.use_kata_gpool, valid)


def make_conv_network(kind, num_actions, obs_ex, conv_width=384, conv_depth=32,
                      seed=0, param_sharding=None, dtype=jnp.float32):
  """Build a `network(obs)->(logits, value)` closure backed by a real conv net.

  `obs_ex`: an example observation batch `[B, H, W, C]` used to init params.
  `dtype`: cast params + obs to this (bf16 for the production eval dtype).
  """
  if kind == "rezero":
    model = ConvModelReZero(action_space=num_actions, conv_width=conv_width,
                            conv_depth=conv_depth, use_kata_gpool=False)
  elif kind == "bn":
    model = ConvModelNestedBottleneck(
        action_space=num_actions, conv_width=conv_width, conv_depth=conv_depth,
        bottleneck_ratio=2, num_inner_blocks=2, use_kata_gpool=True)
  else:
    raise ValueError(f"unknown conv model kind: {kind!r}")

  obs_ex = jnp.asarray(obs_ex).astype(dtype)
  valid_ex = jnp.ones((obs_ex.shape[0], num_actions), bool)
  variables = jax.jit(model.init)(jax.random.PRNGKey(seed), obs_ex, valid_ex)
  put = ((lambda a: jax.device_put(a.astype(dtype), param_sharding))
         if param_sharding is not None else (lambda a: a.astype(dtype)))
  variables = jax.tree.map(put, variables)
  n_params = sum(int(np.prod(a.shape)) for a in jax.tree.leaves(variables))

  def network(observation):
    valid = jnp.ones((observation.shape[0], num_actions), bool)  # mask done later
    return model.apply(variables, observation.astype(dtype), valid)

  network.num_params = n_params
  return network
