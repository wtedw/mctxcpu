"""CPU/numpy MCTS that mirrors ``mctx.gumbel_muzero_policy`` exactly.

The tree bookkeeping -- ``simulate`` (select), ``expand``, and ``backward`` --
runs in plain numpy on the host. The only device work is the user-supplied
``recurrent_fn`` / ``root_fn`` (a black box returning ``(RecurrentFnOutput,
embedding)``); place the env step + ``observe`` on the CPU backend and
``model.apply`` on the TPU inside those callables if you want "env stays on
host, only the observation crosses to the TPU".

This is a faithful, line-for-line numpy port of the JAX code in
``mctx/_src/search.py``, ``action_selection.py``, ``qtransforms.py``, and the
``gumbel_muzero_policy`` wrapper in ``policies.py``. With ``gumbel_scale=0`` it
is numerically identical to the JAX path (used as the parity anchor); see
``tests/test_parity.py``.

The per-batch ``_simulate_one`` / ``_backward_one`` loops have Cython
equivalents in ``mctxcpu/_search_cy.pyx``; pass ``use_cython=True`` to use them
(and ``qtransform_config`` to match the qtransform params). If the extension is
not built, ``use_cython=True`` silently falls back to numpy -- check
``cython_available()`` to be sure it is active.
"""

import dataclasses
import os
from typing import Any, Callable, NamedTuple, Optional, Tuple

import jax
import numpy as np

from mctx._src import base
from mctx._src import seq_halving

try:
  from mctxcpu import _search_cy as _cy
except ImportError:  # Cython extension not built; numpy fallback is used.
  _cy = None

_VISIT_AGG_CODE = {"max": 0, "sum": 1, "mean": 2, "log_sum": 3}

# Sentinels mirror tree.Tree.
ROOT_INDEX = 0
NO_PARENT = -1
UNVISITED = -1


class RecurrentFnOutputTopK(NamedTuple):
  """Recurrent output for the k-indexed path with the top-K done on-device.

  Same fields as ``base.RecurrentFnOutput`` except ``prior_logits`` is already
  the ``[B, K]`` top-K logits and ``k_indices`` ``[B, K]`` are the real action
  indices those slots map to. Returning this from ``recurrent_fn`` (instead of a
  full ``[B, A]`` ``base.RecurrentFnOutput``) moves the ``top_k`` onto the
  accelerator, fused with the network, and shrinks the accelerator->host
  transfer from ``[B, A]`` logits to ``[B, K]`` logits + ``[B, K]`` indices --
  the win at chess-scale action counts. The k-indexed ``expand`` auto-detects
  this by the presence of a non-None ``k_indices`` attribute, so no extra flag
  is needed; the illegal-action masking must be applied before the on-device
  ``top_k`` (as mctx's opt does) so survivors are always legal.
  """
  reward: Any
  discount: Any
  prior_logits: Any   # [B, K] top-K logits (already masked + selected)
  value: Any
  k_indices: Any      # [B, K] real action indices for the K slots


def cython_available() -> bool:
  """True iff the compiled Cython hot loops are importable in this env."""
  return _cy is not None


# =============================================================================
# Host-side tree storage (numpy mirror of mctx._src.tree.Tree).
# =============================================================================
@dataclasses.dataclass
class CpuTree:
  """Numpy-backed MCTS tree for a batch of `B` independent searches.

  Array fields mirror `tree.Tree`; `embeddings` is a host pytree with leaves of
  shape `[B, N, ...]` (the env_state for each node). `extra_data` carries the
  per-batch root Gumbel like `GumbelMuZeroExtraData`.
  """
  node_visits: np.ndarray          # [B, N] int32
  raw_values: np.ndarray           # [B, N] float32
  node_values: np.ndarray          # [B, N] float32
  node_depths: np.ndarray          # [B, N] int32
  parents: np.ndarray              # [B, N] int32
  action_from_parent: np.ndarray   # [B, N] int32
  children_index: np.ndarray       # [B, N, A] int32
  children_prior_logits: np.ndarray  # [B, N, A] float32
  children_visits: np.ndarray      # [B, N, A] int32
  children_rewards: np.ndarray     # [B, N, A] float32
  children_discounts: np.ndarray   # [B, N, A] float32
  children_values: np.ndarray      # [B, N, A] float32
  embeddings: Any                  # pytree, leaves [B, N, ...]
  root_invalid_actions: np.ndarray  # [B, A] {0,1}
  root_gumbel: np.ndarray          # [B, A] float32
  # Only set on the k-indexed (opt) path: maps each per-node child slot back to
  # a real action index, shape [B, N, K]. None means the tree is full-width
  # (children slots ARE the real actions, the base gumbel_muzero_policy path).
  children_k_indices: Optional[np.ndarray] = None

  @property
  def batch_size(self) -> int:
    return self.node_visits.shape[0]

  @property
  def num_nodes(self) -> int:
    return self.node_visits.shape[1]

  @property
  def num_actions(self) -> int:
    return self.children_index.shape[2]

  def qvalues(self, b: int, node_index: int) -> np.ndarray:
    """Raw Q-values for one node: reward + discount * children_values."""
    return (self.children_rewards[b, node_index]
            + self.children_discounts[b, node_index]
            * self.children_values[b, node_index])


def _zeros_like_node(x: np.ndarray, batch_node: Tuple[int, int]) -> np.ndarray:
  return np.zeros(batch_node + x.shape[1:], dtype=x.dtype)


def _available_memory_bytes() -> Optional[int]:
  """Best-effort free-host-memory estimate; None if unavailable (e.g. macOS)."""
  try:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")
  except (ValueError, OSError, AttributeError):
    return None


def _check_children_memory_budget(
    batch_size: int, num_nodes: int, width: int, num_arrays: int,
    *, path: str, suggestion: str, safety_margin: float = 0.9) -> None:
  """Raise a clear error before an OOM-killer would, instead of after.

  The `[B, N, width]` children arrays dominate host memory for wide action
  spaces (e.g. chess, width=4672) at high sim budgets -- `num_arrays` of them,
  4 bytes/elem. `search()`'s per-sim cost is O(depth), but this allocation is
  O(B*N*width), done once up front; on the base (non-`num_k_actions`) path
  `width == num_actions`, which can exceed host RAM long before the search
  loop even starts, and the kernel OOM-killer gives no Python traceback.
  """
  needed = batch_size * num_nodes * width * num_arrays * 4
  avail = _available_memory_bytes()
  if avail is not None and needed > safety_margin * avail:
    raise MemoryError(
        f"mctxcpu: the {path} path would allocate ~{needed / 1e9:.1f} GB for "
        f"[{batch_size}, {num_nodes}, {width}] children arrays ({num_arrays} "
        f"of them), but only ~{avail / 1e9:.1f} GB is available -- this would "
        f"very likely be OOM-killed by the kernel with no traceback. "
        f"num_nodes = num_simulations + 1. {suggestion}")


def instantiate_tree_from_root(
    root: base.RootFnOutput,
    num_simulations: int,
    root_invalid_actions: np.ndarray,
    root_gumbel: np.ndarray,
) -> CpuTree:
  """Allocates host storage and writes the root node (port of search.py)."""
  prior_logits = np.asarray(root.prior_logits)
  value = np.asarray(root.value)
  assert prior_logits.ndim == 2, "root.prior_logits must be [B, A]"
  batch_size, num_actions = prior_logits.shape
  num_nodes = num_simulations + 1
  data_dtype = value.dtype
  bn = (batch_size, num_nodes)
  bna = (batch_size, num_nodes, num_actions)

  _check_children_memory_budget(
      batch_size, num_nodes, num_actions, num_arrays=6,
      path="base (non-num_k_actions)",
      suggestion=(
          "width here is num_actions (the full action space). Pass "
          "num_k_actions=<K> (K << num_actions) to use the k-indexed path "
          "instead, which allocates O(B*N*K) instead of O(B*N*num_actions) "
          "-- see CLAUDE.md's k-indexed (opt) search path."))

  # Embeddings: allocate [B, N, ...] zeros per leaf, then write root at slot 0.
  embeddings = jax.tree.map(
      lambda x: _zeros_like_node(np.asarray(x), bn), root.embedding)

  tree = CpuTree(
      node_visits=np.zeros(bn, dtype=np.int32),
      raw_values=np.zeros(bn, dtype=data_dtype),
      node_values=np.zeros(bn, dtype=data_dtype),
      node_depths=np.zeros(bn, dtype=np.int32),
      parents=np.full(bn, NO_PARENT, dtype=np.int32),
      action_from_parent=np.full(bn, NO_PARENT, dtype=np.int32),
      children_index=np.full(bna, UNVISITED, dtype=np.int32),
      children_prior_logits=np.zeros(bna, dtype=prior_logits.dtype),
      children_visits=np.zeros(bna, dtype=np.int32),
      children_rewards=np.zeros(bna, dtype=data_dtype),
      children_discounts=np.zeros(bna, dtype=data_dtype),
      children_values=np.zeros(bna, dtype=data_dtype),
      embeddings=embeddings,
      # Force C-contiguity: these come straight from caller/device arrays, and
      # np.asarray(<tpu array>) can be non-contiguous (device tiling), which the
      # Cython memoryviews (float[:, ::1]) reject. The other tree arrays are
      # allocated contiguous here and only assigned in-place, so they stay so.
      root_invalid_actions=np.ascontiguousarray(
          root_invalid_actions, dtype=data_dtype),
      root_gumbel=np.ascontiguousarray(
          root_gumbel, dtype=prior_logits.dtype),
  )
  root_idx = np.full([batch_size], ROOT_INDEX, dtype=np.int32)
  _update_tree_node(tree, root_idx, prior_logits, value, root.embedding)
  return tree


# =============================================================================
# Numpy ports of the scoring math.
# =============================================================================
def _softmax(logits: np.ndarray) -> np.ndarray:
  z = logits - np.max(logits, axis=-1, keepdims=True)
  e = np.exp(z)
  return e / np.sum(e, axis=-1, keepdims=True)


def mask_invalid_actions(logits: np.ndarray,
                         invalid_actions: Optional[np.ndarray]) -> np.ndarray:
  """Port of policies._mask_invalid_actions (finite min for invalid)."""
  if invalid_actions is None:
    return logits
  logits = logits - np.max(logits, axis=-1, keepdims=True)
  min_logit = np.finfo(logits.dtype).min
  return np.where(invalid_actions.astype(bool), min_logit, logits)


def masked_argmax(to_argmax: np.ndarray,
                  invalid_actions: Optional[np.ndarray]) -> int:
  """Port of action_selection.masked_argmax (1-D)."""
  if invalid_actions is not None:
    to_argmax = np.where(invalid_actions.astype(bool), -np.inf, to_argmax)
  return int(np.argmax(to_argmax, axis=-1))


def score_considered(considered_visit, gumbel, logits, normalized_qvalues,
                     visit_counts) -> np.ndarray:
  """Port of seq_halving.score_considered (1-D)."""
  low_logit = -1e9
  logits = logits - np.max(logits, keepdims=True, axis=-1)
  penalty = np.where(visit_counts == considered_visit, 0.0, -np.inf)
  return np.maximum(
      low_logit, gumbel + logits + normalized_qvalues) + penalty


def _compute_mixed_value(raw_value, qvalues, visit_counts, prior_probs):
  """Port of qtransforms._compute_mixed_value (1-D)."""
  sum_visit_counts = np.sum(visit_counts, axis=-1)
  prior_probs = np.maximum(np.finfo(prior_probs.dtype).tiny, prior_probs)
  visited = visit_counts > 0
  sum_probs = np.sum(np.where(visited, prior_probs, 0.0), axis=-1)
  weighted_q = np.sum(
      np.where(visited,
               prior_probs * qvalues / np.where(visited, sum_probs, 1.0),
               0.0),
      axis=-1)
  return (raw_value + sum_visit_counts * weighted_q) / (sum_visit_counts + 1)


def _complete_qvalues(qvalues, visit_counts, value):
  return np.where(visit_counts > 0, qvalues, value)


def _rescale_qvalues(qvalues, epsilon):
  lo = np.min(qvalues, axis=-1, keepdims=True)
  hi = np.max(qvalues, axis=-1, keepdims=True)
  return (qvalues - lo) / np.maximum(hi - lo, epsilon)


def qtransform_completed_by_mix_value(
    tree: CpuTree,
    b: int,
    node_index: int,
    *,
    value_scale: float = 0.1,
    maxvisit_init: float = 50.0,
    rescale_values: bool = False,
    use_mixed_value: bool = True,
    epsilon: float = 1e-8,
    visit_exponent: float = 1.0,
    visit_aggregator: str = "max",
) -> np.ndarray:
  """Port of qtransforms.qtransform_completed_by_mix_value for one node."""
  qvalues = tree.qvalues(b, node_index)
  visit_counts = tree.children_visits[b, node_index]
  raw_value = tree.raw_values[b, node_index]
  prior_probs = _softmax(tree.children_prior_logits[b, node_index])

  if use_mixed_value:
    value = _compute_mixed_value(raw_value, qvalues, visit_counts, prior_probs)
  else:
    value = raw_value
  completed = _complete_qvalues(qvalues, visit_counts, value)

  if rescale_values:
    completed = _rescale_qvalues(completed, epsilon)

  if visit_aggregator == "max":
    visit_agg = np.max(visit_counts, axis=-1)
  elif visit_aggregator == "sum":
    visit_agg = np.sum(visit_counts, axis=-1)
  elif visit_aggregator == "mean":
    visit_agg = np.sum(visit_counts, axis=-1) / visit_counts.shape[-1]
  elif visit_aggregator == "log_sum":
    visit_agg = np.log(1.0 + np.sum(visit_counts, axis=-1))
  else:
    raise ValueError(f"Unknown visit_aggregator: {visit_aggregator}")

  visit_scale = (maxvisit_init + visit_agg) ** visit_exponent
  return visit_scale * value_scale * completed


# Default qtransform partial used by the policy (mirrors qtransforms defaults).
QTransform = Callable[[CpuTree, int, int], np.ndarray]


# =============================================================================
# Action selection (numpy ports of action_selection.py).
# =============================================================================
def _root_action_selection(tree: CpuTree, b: int, node_index: int, *,
                           num_simulations: int,
                           max_num_considered_actions: int,
                           considered_table: np.ndarray,
                           qtransform: QTransform) -> int:
  """Port of gumbel_muzero_root_action_selection."""
  visit_counts = tree.children_visits[b, node_index]
  prior_logits = tree.children_prior_logits[b, node_index]
  completed_qvalues = qtransform(tree, b, node_index)

  num_valid_actions = int(np.sum(1 - tree.root_invalid_actions[b]))
  num_considered = min(max_num_considered_actions, num_valid_actions)
  simulation_index = int(np.sum(visit_counts, axis=-1))
  considered_visit = considered_table[num_considered, simulation_index]
  to_argmax = score_considered(
      considered_visit, tree.root_gumbel[b], prior_logits, completed_qvalues,
      visit_counts)
  return masked_argmax(to_argmax, tree.root_invalid_actions[b])


def _interior_action_selection(tree: CpuTree, b: int, node_index: int, *,
                              qtransform: QTransform) -> int:
  """Port of gumbel_muzero_interior_action_selection (normalize_advantages=False)."""
  visit_counts = tree.children_visits[b, node_index]
  prior_logits = tree.children_prior_logits[b, node_index]
  completed_qvalues = qtransform(tree, b, node_index)
  probs = _softmax(prior_logits + completed_qvalues)
  to_argmax = probs - visit_counts / (1 + np.sum(visit_counts, axis=-1,
                                                 keepdims=True))
  return int(np.argmax(to_argmax, axis=-1))


# =============================================================================
# simulate / expand / backward (numpy ports of search.py).
# =============================================================================
def _simulate_one(tree: CpuTree, b: int, max_depth: int, *,
                  num_simulations: int, max_num_considered_actions: int,
                  considered_table: np.ndarray,
                  qtransform: QTransform) -> Tuple[int, int]:
  """Traverse one tree to a leaf. Port of search.simulate (single b)."""
  node_index = ROOT_INDEX
  action = NO_PARENT
  next_node_index = ROOT_INDEX
  depth = 0
  is_continuing = True
  while is_continuing:
    node_index = next_node_index
    if depth == 0:
      action = _root_action_selection(
          tree, b, node_index, num_simulations=num_simulations,
          max_num_considered_actions=max_num_considered_actions,
          considered_table=considered_table, qtransform=qtransform)
    else:
      action = _interior_action_selection(
          tree, b, node_index, qtransform=qtransform)
    next_node_index = tree.children_index[b, node_index, action]
    depth += 1
    is_continuing = (next_node_index != UNVISITED) and (depth < max_depth)
  return node_index, int(action)


def _update_tree_node(tree: CpuTree, node_index: np.ndarray,
                      prior_logits: np.ndarray, value: np.ndarray,
                      embedding: Any,
                      embeddings_leaves: Optional[list] = None) -> None:
  """Port of search.update_tree_node (in-place). node_index shape [B].

  `embeddings_leaves`: the pre-flattened `tree.embeddings` leaf list (see
  `search`/`search_opt`'s per-sim loop), when the caller has one cached. Skips
  re-flattening `tree.embeddings` (its structure/leaf identities never change
  across simulations, only leaf contents) and the per-leaf `jax.tree.map`
  lambda dispatch -- both pure Python overhead, not data movement (`embedding`
  is already host numpy by the time this runs; see `expand`/`expand_opt`).
  """
  batch_range = np.arange(tree.batch_size)
  new_visit = tree.node_visits[batch_range, node_index] + 1
  tree.children_prior_logits[batch_range, node_index] = prior_logits
  tree.raw_values[batch_range, node_index] = value
  tree.node_values[batch_range, node_index] = value
  tree.node_visits[batch_range, node_index] = new_visit
  if embeddings_leaves is not None:
    for buf, emb in zip(embeddings_leaves, jax.tree_util.tree_leaves(embedding)):
      buf[batch_range, node_index] = emb
  else:
    jax.tree.map(
        lambda buf, emb: _scatter_node(buf, batch_range, node_index, emb),
        tree.embeddings, embedding)


def _scatter_node(buf: np.ndarray, batch_range: np.ndarray,
                  node_index: np.ndarray, emb: np.ndarray) -> None:
  buf[batch_range, node_index] = np.asarray(emb)


def expand(tree: CpuTree, recurrent_fn: base.RecurrentFn, params, rng_key,
           parent_index: np.ndarray, action: np.ndarray,
           next_node_index: np.ndarray,
           embeddings_leaves: Optional[list] = None,
           embeddings_treedef: Optional[Any] = None) -> None:
  """Evaluate leaves and write the new nodes. Port of search.expand.

  `recurrent_fn` is called once on the full batch (one leaf per b).

  `embeddings_leaves`/`embeddings_treedef`: pre-flattened `tree.embeddings`
  (see `search`'s per-sim loop) -- skips re-deriving the pytree structure via
  `jax.tree.map`/`tree_flatten` every simulation for both the gather (here)
  and the scatter (passed through to `_update_tree_node`).
  """
  batch_range = np.arange(tree.batch_size)
  # Gather parent embeddings (env_state) host-side; recurrent_fn may move them.
  if embeddings_leaves is not None:
    parent_emb = jax.tree_util.tree_unflatten(
        embeddings_treedef,
        [buf[batch_range, parent_index] for buf in embeddings_leaves])
  else:
    parent_emb = jax.tree.map(
        lambda buf: buf[batch_range, parent_index], tree.embeddings)

  step, embedding = recurrent_fn(params, rng_key, action, parent_emb)
  # One combined device->host transfer instead of one np.asarray() per pytree
  # leaf: each separate call pays its own fixed D2H dispatch latency, which
  # dominates over actual data volume at chess scale (measured ~2000us/sim
  # saved by batching all ~20 leaves of (step, embedding) into one transfer).
  step, embedding = jax.device_get((step, embedding))
  prior_logits = step.prior_logits
  reward = step.reward
  discount = step.discount
  value = step.value

  _update_tree_node(tree, next_node_index, prior_logits, value, embedding,
                    embeddings_leaves)

  new_depths = tree.node_depths[batch_range, parent_index] + 1
  tree.children_index[batch_range, parent_index, action] = next_node_index
  tree.children_rewards[batch_range, parent_index, action] = reward
  tree.children_discounts[batch_range, parent_index, action] = discount
  tree.parents[batch_range, next_node_index] = parent_index
  tree.action_from_parent[batch_range, next_node_index] = action
  tree.node_depths[batch_range, next_node_index] = new_depths


def _backward_one(tree: CpuTree, b: int, leaf_index: int) -> None:
  """Propagate value to the root for one tree. Port of search.backward."""
  index = leaf_index
  leaf_value = tree.node_values[b, index]
  while index != ROOT_INDEX:
    parent = tree.parents[b, index]
    count = tree.node_visits[b, parent]
    action = tree.action_from_parent[b, index]
    reward = tree.children_rewards[b, parent, action]
    leaf_value = reward + tree.children_discounts[b, parent, action] * leaf_value
    parent_value = (tree.node_values[b, parent] * count + leaf_value) / (
        count + 1.0)
    children_value = tree.node_values[b, index]
    children_count = tree.children_visits[b, parent, action] + 1

    tree.node_values[b, parent] = parent_value
    tree.node_visits[b, parent] = count + 1
    tree.children_values[b, parent, action] = children_value
    tree.children_visits[b, parent, action] = children_count
    index = parent


# =============================================================================
# k-indexed ("opt") path: mirror of mctx.gumbel_muzero_policy_opt.
#
# The tree stores only K child slots per node (the top-K actions by prior at
# that node) instead of all A actions; `children_k_indices[b, node, k]` maps a
# slot back to a real action. Every per-node array is [B, N, K], so the numpy
# selectors, the qtransform, and the Cython simulate/backward hot loops all run
# unchanged with the action dim = K -- the k-indexing is purely (a) a top-K at
# expand time and (b) a slot->action lookup before each recurrent_fn call. This
# is mctxcpu's analog of mctx's `search_opt` and is the main speed lever at chess-
# scale action counts (A in the thousands, K a few dozen).
# =============================================================================
def _top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
  """Top-`k` action indices per row, descending by score (mirrors `top_k`).

  `scores` is `[B, A]`. Returns `[B, k]` int32, descending by score with ties
  broken by ascending index -- identical selection to
  `np.argsort(-scores, kind="stable")[:, :k]` and to `jax.lax.top_k` for
  distinct scores.

  Uses `argpartition` (O(A) introselect) rather than a full O(A log A) sort or a
  Cython insertion scan (O(A*k)); at chess scale (A in the thousands, k a few
  dozen) this is the fastest exact option and is the reason the top-K stays in
  numpy rather than moving into the Cython hot loops.

  Ties: `argpartition` may pick a different equal-scored element at the k-th
  boundary than a stable sort would, but the only exact ties in practice are
  among masked-illegal logits (all == finfo.min), reachable only when fewer than
  k legal actions remain. Those slots carry zero visits and are invalid-masked
  in selection, so which illegal action fills a leftover slot never changes a
  decision or a (real-action) visit count.
  """
  scores = np.asarray(scores)
  batch, num_actions = scores.shape
  if k >= num_actions:
    order = np.argsort(-scores, axis=-1, kind="stable")
    return np.ascontiguousarray(order[:, :k], dtype=np.int32)
  # k largest (unordered), then order by (-score, index): sort the partitioned
  # indices ascending first so the stable score-sort resolves ties by index.
  part = np.argpartition(-scores, kth=k - 1, axis=-1)[:, :k]
  part.sort(axis=-1)
  row = np.arange(batch)[:, None]
  order = np.argsort(-scores[row, part], axis=-1, kind="stable")
  return np.ascontiguousarray(
      np.take_along_axis(part, order, axis=-1), dtype=np.int32)


def instantiate_tree_from_root_opt(
    root: base.RootFnOutput,
    num_simulations: int,
    invalid_actions: np.ndarray,
    gumbel: np.ndarray,
    num_k_actions: int,
) -> CpuTree:
  """Allocate K-wide host storage and write the root's K Gumbel-top-K survivors.

  Selection of the K survivors uses `prior_logits + gumbel` (Gumbel-Top-K), but
  the stored per-slot prior is the *clean* (then invalid-masked) prior, exactly
  as `mctx.gumbel_muzero_policy_opt` does.
  """
  prior_logits = np.asarray(root.prior_logits)  # unmasked [B, A]
  value = np.asarray(root.value)
  assert prior_logits.ndim == 2, "root.prior_logits must be [B, A]"
  batch_size, num_actions = prior_logits.shape
  assert num_k_actions <= num_actions, "num_k_actions must be <= num_actions"
  num_nodes = num_simulations + 1
  data_dtype = value.dtype
  bn = (batch_size, num_nodes)
  bnk = (batch_size, num_nodes, num_k_actions)
  bidx = np.arange(batch_size)[:, None]

  _check_children_memory_budget(
      batch_size, num_nodes, num_k_actions, num_arrays=7,
      path="k-indexed (opt)",
      suggestion=(
          "width here is num_k_actions. Lower num_k_actions, num_simulations, "
          "or batch_size to fit."))

  # Gumbel-Top-K survivors over prior+gumbel; gather clean prior/gumbel/invalid.
  k_indices = _top_k_indices(prior_logits + gumbel, num_k_actions)  # [B, K]
  k_prior = prior_logits[bidx, k_indices]                           # [B, K]
  k_gumbel = np.asarray(gumbel)[bidx, k_indices].astype(prior_logits.dtype)
  k_invalid = np.asarray(invalid_actions)[bidx, k_indices]
  k_masked_prior = mask_invalid_actions(k_prior, k_invalid)

  embeddings = jax.tree.map(
      lambda x: _zeros_like_node(np.asarray(x), bn), root.embedding)

  tree = CpuTree(
      node_visits=np.zeros(bn, dtype=np.int32),
      raw_values=np.zeros(bn, dtype=data_dtype),
      node_values=np.zeros(bn, dtype=data_dtype),
      node_depths=np.zeros(bn, dtype=np.int32),
      parents=np.full(bn, NO_PARENT, dtype=np.int32),
      action_from_parent=np.full(bn, NO_PARENT, dtype=np.int32),
      children_index=np.full(bnk, UNVISITED, dtype=np.int32),
      children_prior_logits=np.zeros(bnk, dtype=prior_logits.dtype),
      children_visits=np.zeros(bnk, dtype=np.int32),
      children_rewards=np.zeros(bnk, dtype=data_dtype),
      children_discounts=np.zeros(bnk, dtype=data_dtype),
      children_values=np.zeros(bnk, dtype=data_dtype),
      embeddings=embeddings,
      root_invalid_actions=np.ascontiguousarray(k_invalid, dtype=data_dtype),
      root_gumbel=np.ascontiguousarray(k_gumbel, dtype=prior_logits.dtype),
      children_k_indices=np.full(bnk, NO_PARENT, dtype=np.int32),
  )
  root_idx = np.full([batch_size], ROOT_INDEX, dtype=np.int32)
  _update_tree_node_opt(
      tree, root_idx, k_masked_prior, k_indices, value, root.embedding)
  return tree


def _update_tree_node_opt(tree: CpuTree, node_index: np.ndarray,
                          prior_logits: np.ndarray, k_indices: np.ndarray,
                          value: np.ndarray, embedding: Any,
                          embeddings_leaves: Optional[list] = None) -> None:
  """Like `_update_tree_node` but also records the slot->action map."""
  _update_tree_node(tree, node_index, prior_logits, value, embedding,
                    embeddings_leaves)
  batch_range = np.arange(tree.batch_size)
  tree.children_k_indices[batch_range, node_index] = k_indices


def expand_opt(tree: CpuTree, recurrent_fn: base.RecurrentFn, params, rng_key,
               parent_index: np.ndarray, k_action: np.ndarray,
               next_node_index: np.ndarray, num_k_actions: int,
               embeddings_leaves: Optional[list] = None,
               embeddings_treedef: Optional[Any] = None) -> None:
  """Evaluate a leaf (via its *real* action) and write its top-K children.

  `k_action` is a slot index into the parent's K children; the real action fed
  to `recurrent_fn` is `children_k_indices[b, parent, k_action]`.

  `embeddings_leaves`/`embeddings_treedef`: see `expand`.
  """
  batch_range = np.arange(tree.batch_size)
  bidx = batch_range[:, None]
  if embeddings_leaves is not None:
    parent_emb = jax.tree_util.tree_unflatten(
        embeddings_treedef,
        [buf[batch_range, parent_index] for buf in embeddings_leaves])
  else:
    parent_emb = jax.tree.map(
        lambda buf: buf[batch_range, parent_index], tree.embeddings)
  real_action = tree.children_k_indices[batch_range, parent_index, k_action]

  step, embedding = recurrent_fn(params, rng_key, real_action, parent_emb)
  # One combined device->host transfer instead of one np.asarray() per pytree
  # leaf: each separate call pays its own fixed D2H dispatch latency, which
  # dominates over actual data volume at chess scale (measured ~2000us/sim
  # saved by batching all ~20 leaves of (step, embedding) into one transfer).
  step, embedding = jax.device_get((step, embedding))
  reward = step.reward
  discount = step.discount
  value = step.value

  # This node's K survivors. Two sources:
  #  - device top-K: recurrent_fn already returned [B, K] logits + [B, K] real
  #    action indices (a RecurrentFnOutputTopK), so nothing wider than K crossed
  #    back from the accelerator -- just adopt them.
  #  - host top-K: recurrent_fn returned full [B, A] logits; select here.
  device_k_indices = getattr(step, "k_indices", None)
  if device_k_indices is not None:
    k_indices = np.ascontiguousarray(device_k_indices, dtype=np.int32)  # [B, K]
    k_logits = np.asarray(step.prior_logits)                            # [B, K]
    assert k_indices.shape == (tree.batch_size, num_k_actions), (
        "RecurrentFnOutputTopK.k_indices must be [B, num_k_actions]")
    assert k_logits.shape[-1] == num_k_actions, (
        "device top-K prior_logits must be [B, num_k_actions]")
  else:
    prior_logits = np.asarray(step.prior_logits)             # [B, A]
    k_indices = _top_k_indices(prior_logits, num_k_actions)  # [B, K]
    k_logits = prior_logits[bidx, k_indices]                 # [B, K]

  _update_tree_node_opt(
      tree, next_node_index, k_logits, k_indices, value, embedding,
      embeddings_leaves)

  new_depths = tree.node_depths[batch_range, parent_index] + 1
  tree.children_index[batch_range, parent_index, k_action] = next_node_index
  tree.children_rewards[batch_range, parent_index, k_action] = reward
  tree.children_discounts[batch_range, parent_index, k_action] = discount
  tree.parents[batch_range, next_node_index] = parent_index
  tree.action_from_parent[batch_range, next_node_index] = k_action
  tree.node_depths[batch_range, next_node_index] = new_depths


def search_opt(
    params,
    rng_key,
    *,
    root: base.RootFnOutput,
    recurrent_fn: base.RecurrentFn,
    num_simulations: int,
    num_k_actions: int,
    max_num_considered_actions: int,
    invalid_actions: np.ndarray,
    gumbel: np.ndarray,
    qtransform: "QTransform",
    max_depth: Optional[int] = None,
    use_cython: bool = False,
    qtransform_config: Optional[dict] = None,
) -> CpuTree:
  """k-indexed host MCTS loop. Mirrors `search` but with K child slots/node.

  The Cython `simulate_batch`/`backward_batch` are reused verbatim: with K-wide
  arrays their action dim is K, and `out_action` is a slot index that `expand`
  maps back to a real action.
  """
  batch_size, num_actions = np.asarray(root.prior_logits).shape
  if max_depth is None:
    max_depth = num_simulations

  considered_table = np.asarray(seq_halving.get_table_of_considered_visits(
      max_num_considered_actions, num_simulations))

  tree = instantiate_tree_from_root_opt(
      root, num_simulations, invalid_actions, gumbel, num_k_actions)
  batch_range = np.arange(batch_size)
  # Flatten once: tree.embeddings' leaf objects are mutated in place and never
  # replaced, so this stays valid for the whole loop -- avoids re-deriving the
  # pytree structure via jax.tree.map/tree_flatten every simulation.
  embeddings_leaves, embeddings_treedef = jax.tree_util.tree_flatten(
      tree.embeddings)

  cython = use_cython and (_cy is not None)
  if cython:
    cfg = dict(value_scale=0.1, maxvisit_init=50.0, rescale_values=False,
               use_mixed_value=True, epsilon=1e-8, visit_exponent=1.0,
               visit_aggregator="max")
    if qtransform_config:
      cfg.update(qtransform_config)
    considered_table_i32 = np.ascontiguousarray(considered_table, np.int32)
    parent_index = np.empty(batch_size, dtype=np.int32)
    k_action = np.empty(batch_size, dtype=np.int32)

  for i in range(num_simulations):
    rng_key, expand_key = jax.random.split(rng_key)

    if cython:
      _cy.simulate_batch(
          tree.children_index, tree.children_prior_logits,
          tree.children_rewards, tree.children_discounts, tree.children_values,
          tree.children_visits, tree.node_visits, tree.raw_values,
          tree.root_invalid_actions, tree.root_gumbel, considered_table_i32,
          parent_index, k_action, max_depth, num_simulations,
          max_num_considered_actions, cfg["value_scale"], cfg["maxvisit_init"],
          cfg["rescale_values"], cfg["use_mixed_value"], cfg["epsilon"],
          cfg["visit_exponent"], _VISIT_AGG_CODE[cfg["visit_aggregator"]])
    else:
      parent_index = np.empty(batch_size, dtype=np.int32)
      k_action = np.empty(batch_size, dtype=np.int32)
      for b in range(batch_size):
        p, a = _simulate_one(
            tree, b, max_depth, num_simulations=num_simulations,
            max_num_considered_actions=max_num_considered_actions,
            considered_table=considered_table, qtransform=qtransform)
        parent_index[b] = p
        k_action[b] = a

    next_node_index = tree.children_index[batch_range, parent_index, k_action]
    next_node_index = np.ascontiguousarray(
        np.where(next_node_index == UNVISITED, i + 1, next_node_index),
        dtype=np.int32)

    expand_opt(tree, recurrent_fn, params, expand_key,
               parent_index, k_action, next_node_index, num_k_actions,
               embeddings_leaves, embeddings_treedef)

    if cython:
      _cy.backward_batch(
          next_node_index, tree.parents, tree.node_visits, tree.node_values,
          tree.action_from_parent, tree.children_rewards,
          tree.children_discounts, tree.children_values, tree.children_visits)
    else:
      for b in range(batch_size):
        _backward_one(tree, b, int(next_node_index[b]))

  return tree


# =============================================================================
# Search driver + policy wrapper.
# =============================================================================
def search(
    params,
    rng_key,
    *,
    root: base.RootFnOutput,
    recurrent_fn: base.RecurrentFn,
    num_simulations: int,
    max_num_considered_actions: int,
    invalid_actions: np.ndarray,
    root_gumbel: np.ndarray,
    qtransform: QTransform,
    max_depth: Optional[int] = None,
    use_cython: bool = False,
    qtransform_config: Optional[dict] = None,
) -> CpuTree:
  """Host MCTS loop. Mirrors search.search for the Gumbel MuZero selectors.

  If `use_cython` and the compiled extension is available, the per-simulation
  `simulate` and `backward` run in Cython (`qtransform_config` supplies the
  inlined qtransform params and must match `qtransform`); otherwise the numpy
  reference is used.
  """
  batch_size, num_actions = np.asarray(root.prior_logits).shape
  if max_depth is None:
    max_depth = num_simulations

  considered_table = np.asarray(seq_halving.get_table_of_considered_visits(
      max_num_considered_actions, num_simulations))

  tree = instantiate_tree_from_root(
      root, num_simulations, invalid_actions, root_gumbel)
  batch_range = np.arange(batch_size)
  # Flatten once: tree.embeddings' leaf objects are mutated in place and never
  # replaced, so this stays valid for the whole loop -- avoids re-deriving the
  # pytree structure via jax.tree.map/tree_flatten every simulation.
  embeddings_leaves, embeddings_treedef = jax.tree_util.tree_flatten(
      tree.embeddings)

  cython = use_cython and (_cy is not None)
  if cython:
    cfg = dict(value_scale=0.1, maxvisit_init=50.0, rescale_values=False,
               use_mixed_value=True, epsilon=1e-8, visit_exponent=1.0,
               visit_aggregator="max")
    if qtransform_config:
      cfg.update(qtransform_config)
    considered_table_i32 = np.ascontiguousarray(considered_table, np.int32)
    parent_index = np.empty(batch_size, dtype=np.int32)
    action = np.empty(batch_size, dtype=np.int32)

  for i in range(num_simulations):
    rng_key, expand_key = jax.random.split(rng_key)

    if cython:
      _cy.simulate_batch(
          tree.children_index, tree.children_prior_logits,
          tree.children_rewards, tree.children_discounts, tree.children_values,
          tree.children_visits, tree.node_visits, tree.raw_values,
          tree.root_invalid_actions, tree.root_gumbel, considered_table_i32,
          parent_index, action, max_depth, num_simulations,
          max_num_considered_actions, cfg["value_scale"], cfg["maxvisit_init"],
          cfg["rescale_values"], cfg["use_mixed_value"], cfg["epsilon"],
          cfg["visit_exponent"], _VISIT_AGG_CODE[cfg["visit_aggregator"]])
    else:
      parent_index = np.empty(batch_size, dtype=np.int32)
      action = np.empty(batch_size, dtype=np.int32)
      for b in range(batch_size):
        p, a = _simulate_one(
            tree, b, max_depth, num_simulations=num_simulations,
            max_num_considered_actions=max_num_considered_actions,
            considered_table=considered_table, qtransform=qtransform)
        parent_index[b] = p
        action[b] = a

    # New node gets index i+1 unless the (max_depth) leaf already exists.
    next_node_index = tree.children_index[batch_range, parent_index, action]
    next_node_index = np.ascontiguousarray(
        np.where(next_node_index == UNVISITED, i + 1, next_node_index),
        dtype=np.int32)

    expand(tree, recurrent_fn, params, expand_key,
           parent_index, action, next_node_index,
           embeddings_leaves, embeddings_treedef)

    if cython:
      _cy.backward_batch(
          next_node_index, tree.parents, tree.node_visits, tree.node_values,
          tree.action_from_parent, tree.children_rewards,
          tree.children_discounts, tree.children_values, tree.children_visits)
    else:
      for b in range(batch_size):
        _backward_one(tree, b, int(next_node_index[b]))

  return tree


def gumbel_muzero_policy(
    params,
    rng_key,
    root: base.RootFnOutput,
    recurrent_fn: base.RecurrentFn,
    num_simulations: int,
    invalid_actions: Optional[np.ndarray] = None,
    max_depth: Optional[int] = None,
    *,
    qtransform: QTransform = qtransform_completed_by_mix_value,
    max_num_considered_actions: int = 16,
    gumbel_scale: float = 1.0,
    use_cython: bool = False,
    qtransform_config: Optional[dict] = None,
    num_k_actions: Optional[int] = None,
) -> base.PolicyOutput:
  """CPU mirror of policies.gumbel_muzero_policy. Returns a PolicyOutput.

  `qtransform` is a callable `(tree, b, node_index) -> [A]` completed Q-values
  (use functools.partial to bind config, mirroring the JAX qtransform partial).

  `num_k_actions`: opt-in flag for the k-indexed path (mctxcpu's mirror of
  `mctx.gumbel_muzero_policy_opt`). When `None` (default) the full-width base
  path runs unchanged. When set to an int `K <= num_actions`, the tree keeps
  only the top-K child actions per node -- the main speed lever at chess-scale
  action counts. Decision-exact vs `mctx.gumbel_muzero_policy_opt` at
  `gumbel_scale=0` (same `num_k_actions`).
  """
  if num_k_actions is not None:
    return _gumbel_muzero_policy_opt(
        params, rng_key, root, recurrent_fn, num_simulations,
        invalid_actions=invalid_actions, max_depth=max_depth,
        qtransform=qtransform,
        max_num_considered_actions=max_num_considered_actions,
        gumbel_scale=gumbel_scale, use_cython=use_cython,
        qtransform_config=qtransform_config, num_k_actions=num_k_actions)

  prior_logits = np.asarray(root.prior_logits)
  value = np.asarray(root.value)
  batch_size, num_actions = prior_logits.shape
  if invalid_actions is None:
    invalid_actions = np.zeros_like(prior_logits)
  invalid_actions = np.asarray(invalid_actions)

  # Mask invalid actions on the root prior (as in the JAX policy).
  masked_prior = mask_invalid_actions(prior_logits, invalid_actions)
  root = root.replace(prior_logits=masked_prior)

  # Gumbel noise for the root, shape [B, A].
  rng_key, gumbel_rng = jax.random.split(rng_key)
  gumbel = gumbel_scale * np.asarray(
      jax.random.gumbel(gumbel_rng, shape=prior_logits.shape,
                        dtype=prior_logits.dtype))

  tree = search(
      params, rng_key, root=root, recurrent_fn=recurrent_fn,
      num_simulations=num_simulations,
      max_num_considered_actions=max_num_considered_actions,
      invalid_actions=invalid_actions, root_gumbel=gumbel,
      qtransform=qtransform, max_depth=max_depth,
      use_cython=use_cython, qtransform_config=qtransform_config)

  # Final action: best of the most-visited, by gumbel + logits + completed q.
  visit_counts = tree.children_visits[:, ROOT_INDEX].astype(value.dtype)
  actions = np.empty(batch_size, dtype=np.int32)
  completed_q = np.empty((batch_size, num_actions), dtype=value.dtype)
  for b in range(batch_size):
    cq = qtransform(tree, b, ROOT_INDEX)
    completed_q[b] = cq
    considered_visit = np.max(visit_counts[b], axis=-1, keepdims=True)
    to_argmax = score_considered(
        considered_visit, gumbel[b], masked_prior[b], cq, visit_counts[b])
    actions[b] = masked_argmax(to_argmax, invalid_actions[b])

  completed_logits = mask_invalid_actions(masked_prior + completed_q,
                                          invalid_actions)
  action_weights = _softmax(completed_logits)

  return base.PolicyOutput(
      action=actions,
      action_weights=action_weights,
      search_tree=tree,
  )


def _gumbel_muzero_policy_opt(
    params,
    rng_key,
    root: base.RootFnOutput,
    recurrent_fn: base.RecurrentFn,
    num_simulations: int,
    invalid_actions: Optional[np.ndarray],
    max_depth: Optional[int],
    *,
    qtransform: QTransform,
    max_num_considered_actions: int,
    gumbel_scale: float,
    use_cython: bool,
    qtransform_config: Optional[dict],
    num_k_actions: int,
) -> base.PolicyOutput:
  """k-indexed policy: mctxcpu mirror of `mctx.gumbel_muzero_policy_opt`.

  The final action is chosen among the root's K survivors (same Sequential-
  Halving score as the base path, over K), then mapped back to a real action via
  the root's slot->action table. `action_weights` is the K-survivor search
  policy scattered into `[B, A]` (zeros on non-survivor actions); it is not the
  advantage-weighted training target that mctx's opt returns, so treat it as the
  visit/completed-q policy over the survivors.
  """
  prior_logits = np.asarray(root.prior_logits)  # unmasked [B, A]
  value = np.asarray(root.value)
  batch_size, num_actions = prior_logits.shape
  if invalid_actions is None:
    invalid_actions = np.zeros_like(prior_logits)
  invalid_actions = np.asarray(invalid_actions)

  # Gumbel noise for the root, [B, A]; survivors are picked in search_opt.
  rng_key, gumbel_rng = jax.random.split(rng_key)
  gumbel = gumbel_scale * np.asarray(
      jax.random.gumbel(gumbel_rng, shape=prior_logits.shape,
                        dtype=prior_logits.dtype))

  tree = search_opt(
      params, rng_key, root=root, recurrent_fn=recurrent_fn,
      num_simulations=num_simulations, num_k_actions=num_k_actions,
      max_num_considered_actions=max_num_considered_actions,
      invalid_actions=invalid_actions, gumbel=gumbel, qtransform=qtransform,
      max_depth=max_depth, use_cython=use_cython,
      qtransform_config=qtransform_config)

  # Root survivor data (all K-wide) lives in the tree after search_opt.
  k_indices = tree.children_k_indices[:, ROOT_INDEX]       # [B, K] slot->action
  k_masked_prior = tree.children_prior_logits[:, ROOT_INDEX]  # [B, K]
  k_gumbel = tree.root_gumbel                              # [B, K]
  k_invalid = tree.root_invalid_actions                   # [B, K]
  visit_counts = tree.children_visits[:, ROOT_INDEX].astype(value.dtype)  # [B,K]

  actions = np.empty(batch_size, dtype=np.int32)
  action_weights = np.zeros((batch_size, num_actions), dtype=value.dtype)
  for b in range(batch_size):
    cq = qtransform(tree, b, ROOT_INDEX)  # [K]
    considered_visit = np.max(visit_counts[b], axis=-1, keepdims=True)
    to_argmax = score_considered(
        considered_visit, k_gumbel[b], k_masked_prior[b], cq, visit_counts[b])
    k_action = masked_argmax(to_argmax, k_invalid[b])
    actions[b] = int(k_indices[b, k_action])

    # Survivor search policy, scattered back to real-action space.
    k_logits = mask_invalid_actions(
        (k_masked_prior[b] + cq)[None], k_invalid[b][None])[0]
    action_weights[b, k_indices[b]] = _softmax(k_logits[None])[0]

  return base.PolicyOutput(
      action=actions,
      action_weights=action_weights,
      search_tree=tree,
  )
