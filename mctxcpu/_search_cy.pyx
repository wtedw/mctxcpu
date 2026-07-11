# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Cython hot loops for mctxcpu: batched simulate (select) and backward.

These are faithful ports of `_simulate_one` / `_backward_one` in
`mctxcpu/search.py`, with the Gumbel root/interior selection and the
`qtransform_completed_by_mix_value` math inlined into typed, `nogil` C loops.

Float caveat: the selection math uses exp/pow/log, so results are not
*bitwise* identical to numpy (libm differs in the last ULP). Decisions
(argmax selections, and therefore integer visit counts) match for any
well-separated values; backward uses only +,*,/ and reproduces the numpy
float32 running mean exactly.
"""

from libc.math cimport exp, log, pow, INFINITY
from libc.stdlib cimport malloc, free


cdef double _LOW_LOGIT = -1e9
cdef float _TINY_F32 = 1.1754944e-38  # np.finfo(float32).tiny


cdef void _completed_q(
    int b, int node, int A,
    float[:, :, ::1] children_prior_logits,
    float[:, :, ::1] children_rewards,
    float[:, :, ::1] children_discounts,
    float[:, :, ::1] children_values,
    int[:, :, ::1] children_visits,
    float[:, ::1] raw_values,
    double value_scale, double maxvisit_init, bint rescale_values,
    bint use_mixed_value, double epsilon, double visit_exponent,
    int visit_aggregator,
    double* cq, double* qv, double* pp) nogil:
  """Fills `cq[0:A]` with completed, scaled Q-values for node (b, node)."""
  cdef int a
  cdef double maxl, z, sum_probs, weighted_q, value, raw_value
  cdef double lo, hi, visit_agg, visit_scale
  cdef long sum_visit
  cdef int vc

  # softmax(prior) -> pp, clamped to tiny (used only for the mixed value).
  maxl = -INFINITY
  for a in range(A):
    if children_prior_logits[b, node, a] > maxl:
      maxl = children_prior_logits[b, node, a]
  z = 0.0
  for a in range(A):
    pp[a] = exp(children_prior_logits[b, node, a] - maxl)
    z += pp[a]
  for a in range(A):
    pp[a] = pp[a] / z
    if pp[a] < _TINY_F32:
      pp[a] = _TINY_F32

  # Raw Q-values and total visits.
  sum_visit = 0
  for a in range(A):
    qv[a] = (children_rewards[b, node, a]
             + children_discounts[b, node, a] * children_values[b, node, a])
    sum_visit += children_visits[b, node, a]

  # Mixed value (Appendix D), or raw value.
  raw_value = raw_values[b, node]
  if use_mixed_value:
    sum_probs = 0.0
    weighted_q = 0.0
    for a in range(A):
      if children_visits[b, node, a] > 0:
        sum_probs += pp[a]
    if sum_probs > 0.0:
      for a in range(A):
        if children_visits[b, node, a] > 0:
          weighted_q += pp[a] * qv[a]
      weighted_q = weighted_q / sum_probs
    value = (raw_value + sum_visit * weighted_q) / (sum_visit + 1.0)
  else:
    value = raw_value

  # Complete unvisited actions with `value`.
  for a in range(A):
    if children_visits[b, node, a] > 0:
      cq[a] = qv[a]
    else:
      cq[a] = value

  if rescale_values:
    lo = INFINITY
    hi = -INFINITY
    for a in range(A):
      if cq[a] < lo:
        lo = cq[a]
      if cq[a] > hi:
        hi = cq[a]
    if hi - lo < epsilon:
      hi = lo + epsilon
    for a in range(A):
      cq[a] = (cq[a] - lo) / (hi - lo)

  # Aggregate visit counts into a scalar scale.
  if visit_aggregator == 0:      # max
    vc = 0
    for a in range(A):
      if children_visits[b, node, a] > vc:
        vc = children_visits[b, node, a]
    visit_agg = vc
  elif visit_aggregator == 1:    # sum
    visit_agg = sum_visit
  elif visit_aggregator == 2:    # mean
    visit_agg = (<double>sum_visit) / A
  else:                          # log_sum
    visit_agg = log(1.0 + sum_visit)

  visit_scale = pow(maxvisit_init + visit_agg, visit_exponent)
  for a in range(A):
    cq[a] = visit_scale * value_scale * cq[a]


def simulate_batch(
    int[:, :, ::1] children_index,
    float[:, :, ::1] children_prior_logits,
    float[:, :, ::1] children_rewards,
    float[:, :, ::1] children_discounts,
    float[:, :, ::1] children_values,
    int[:, :, ::1] children_visits,
    int[:, ::1] node_visits,
    float[:, ::1] raw_values,
    float[:, ::1] root_invalid_actions,
    float[:, ::1] root_gumbel,
    int[:, ::1] considered_table,
    int[::1] out_parent,
    int[::1] out_action,
    int max_depth, int num_simulations, int max_num_considered_actions,
    double value_scale, double maxvisit_init, bint rescale_values,
    bint use_mixed_value, double epsilon, double visit_exponent,
    int visit_aggregator):
  """Batched tree descent. Writes (parent, action) per row into out_*."""
  cdef int B = children_index.shape[0]
  cdef int A = children_index.shape[2]
  cdef int b, a, node, action, nextn, depth, cont
  cdef int num_valid, num_considered, sim_index, considered_visit
  cdef double maxp, best, score, val, logit, z, maxv, prob, to_argmax
  cdef long sv
  cdef double* cq
  cdef double* qv
  cdef double* pp

  with nogil:
    cq = <double*>malloc(A * sizeof(double))
    qv = <double*>malloc(A * sizeof(double))
    pp = <double*>malloc(A * sizeof(double))

    for b in range(B):
      node = 0
      action = -1
      nextn = 0
      depth = 0
      cont = 1
      while cont:
        node = nextn
        _completed_q(
            b, node, A, children_prior_logits, children_rewards,
            children_discounts, children_values, children_visits, raw_values,
            value_scale, maxvisit_init, rescale_values, use_mixed_value,
            epsilon, visit_exponent, visit_aggregator, cq, qv, pp)

        if depth == 0:
          # ---- Gumbel root selection (Sequential Halving) ----
          num_valid = 0
          for a in range(A):
            if root_invalid_actions[b, a] == 0:
              num_valid += 1
          num_considered = max_num_considered_actions
          if num_valid < num_considered:
            num_considered = num_valid
          sim_index = 0
          for a in range(A):
            sim_index += children_visits[b, node, a]
          considered_visit = considered_table[num_considered, sim_index]

          maxp = -INFINITY
          for a in range(A):
            if children_prior_logits[b, node, a] > maxp:
              maxp = children_prior_logits[b, node, a]

          best = -INFINITY
          action = 0
          for a in range(A):
            logit = children_prior_logits[b, node, a] - maxp
            val = root_gumbel[b, a] + logit + cq[a]
            if val < _LOW_LOGIT:
              val = _LOW_LOGIT
            if children_visits[b, node, a] != considered_visit:
              val = -INFINITY  # penalty
            if root_invalid_actions[b, a] != 0:
              score = -INFINITY
            else:
              score = val
            if score > best:
              best = score
              action = a
        else:
          # ---- Gumbel interior (deterministic) selection ----
          maxv = -INFINITY
          for a in range(A):
            val = children_prior_logits[b, node, a] + cq[a]
            if val > maxv:
              maxv = val
          z = 0.0
          for a in range(A):
            pp[a] = exp(children_prior_logits[b, node, a] + cq[a] - maxv)
            z += pp[a]
          sv = 0
          for a in range(A):
            sv += children_visits[b, node, a]
          best = -INFINITY
          action = 0
          for a in range(A):
            prob = pp[a] / z
            to_argmax = prob - children_visits[b, node, a] / (1.0 + sv)
            if to_argmax > best:
              best = to_argmax
              action = a

        nextn = children_index[b, node, action]
        depth += 1
        cont = (nextn != -1) and (depth < max_depth)

      out_parent[b] = node
      out_action[b] = action

    free(cq)
    free(qv)
    free(pp)


def backward_batch(
    int[::1] leaf_index,
    int[:, ::1] parents,
    int[:, ::1] node_visits,
    float[:, ::1] node_values,
    int[:, ::1] action_from_parent,
    float[:, :, ::1] children_rewards,
    float[:, :, ::1] children_discounts,
    float[:, :, ::1] children_values,
    int[:, :, ::1] children_visits):
  """Batched value backup to the root. Mirrors search.backward exactly."""
  cdef int B = leaf_index.shape[0]
  cdef int b, index, parent, action, count
  cdef float leaf_value, reward
  cdef double parent_value

  with nogil:
    for b in range(B):
      index = leaf_index[b]
      leaf_value = node_values[b, index]
      while index != 0:
        parent = parents[b, index]
        count = node_visits[b, parent]
        action = action_from_parent[b, index]
        reward = children_rewards[b, parent, action]
        leaf_value = reward + children_discounts[b, parent, action] * leaf_value
        # numpy promotes float32 * int32 -> float64 in the running mean.
        parent_value = ((<double>node_values[b, parent]) * count
                        + (<double>leaf_value)) / (count + 1.0)
        children_values[b, parent, action] = node_values[b, index]
        node_values[b, parent] = <float>parent_value
        node_visits[b, parent] = count + 1
        children_visits[b, parent, action] = children_visits[b, parent, action] + 1
        index = parent
