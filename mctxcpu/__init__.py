"""mctxcpu: host/CPU MCTS mirroring ``mctx.gumbel_muzero_policy``.

Tree bookkeeping (simulate / expand / backward) runs on the host in numpy (or
Cython); the user-supplied ``recurrent_fn`` / ``root_fn`` is the only device
work. Intended for AlphaZero eval where the env stays on the CPU and only the
observation crosses to the TPU for ``model.apply``.
"""

# Note: the low-level `search()` driver lives at `mctxcpu.search.search`; it is not
# re-exported here so that `mctxcpu.search` keeps resolving to the submodule rather
# than being shadowed by the function.
from mctxcpu.search import CpuTree
from mctxcpu.search import cython_available
from mctxcpu.search import gumbel_muzero_policy
from mctxcpu.search import NO_PARENT
from mctxcpu.search import qtransform_completed_by_mix_value
from mctxcpu.search import RecurrentFnOutputTopK
from mctxcpu.search import ROOT_INDEX
from mctxcpu.search import UNVISITED

__version__ = "0.1.0"

__all__ = [
    "CpuTree",
    "cython_available",
    "gumbel_muzero_policy",
    "qtransform_completed_by_mix_value",
    "RecurrentFnOutputTopK",
    "ROOT_INDEX",
    "NO_PARENT",
    "UNVISITED",
    "__version__",
]
