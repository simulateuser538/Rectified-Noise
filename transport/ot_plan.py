import torch as th

try:
    # Optional: use SciPy's Hungarian algorithm if available for exact OT on minibatches.
    from scipy.optimize import linear_sum_assignment  # type: ignore

    _HAS_SCIPY = True
except ImportError:  # pragma: no cover - optional dependency
    linear_sum_assignment = None  # type: ignore
    _HAS_SCIPY = False


class SimpleOTPlanSampler:
    """
    A minimal OT plan sampler for minibatch coupling, inspired by OT-CFM but implemented
    locally to avoid external pip dependencies.

    Given two minibatches x0, x1, it computes a cost matrix with squared Euclidean
    distance and derives a coupling (permutation) between them:

    - If SciPy is available, uses the Hungarian algorithm (exact 1-1 assignment).
    - Otherwise, falls back to a simple greedy nearest-neighbour matching.
    """

    def __init__(self, use_hungarian: bool = True):
        # If SciPy is missing, we silently fall back to greedy matching.
        self.use_hungarian = use_hungarian and _HAS_SCIPY

    def _flatten(self, x: th.Tensor) -> th.Tensor:
        if x.dim() > 2:
            return x.reshape(x.shape[0], -1)
        return x

    def _compute_cost(self, x0: th.Tensor, x1: th.Tensor) -> th.Tensor:
        x0_flat = self._flatten(x0)
        x1_flat = self._flatten(x1)
        return th.cdist(x0_flat, x1_flat) ** 2

    def _hungarian_indices(self, cost: th.Tensor):
        # cost: [B, B]
        cost_np = cost.detach().cpu().numpy()
        row_ind, col_ind = linear_sum_assignment(cost_np)  # type: ignore[arg-type]
        return th.from_numpy(row_ind), th.from_numpy(col_ind)

    def _greedy_indices(self, cost: th.Tensor):
        """
        Simple greedy 1-1 matching:
        - Repeatedly pick the minimal remaining entry in the cost matrix
          and mark its row/column as used.
        """
        B = cost.shape[0]
        # Work on CPU for easier masking logic
        c = cost.detach().cpu().clone()
        row_taken = th.zeros(B, dtype=th.bool)
        col_taken = th.zeros(B, dtype=th.bool)

        row_matches = th.empty(B, dtype=th.long)
        col_matches = th.empty(B, dtype=th.long)

        for k in range(B):
            # Set used rows/cols to +inf so they are not selected again
            c_masked = c.clone()
            c_masked[row_taken] = th.inf
            c_masked[:, col_taken] = th.inf

            # Find global minimum
            idx = th.argmin(c_masked)
            i = (idx // B).item()
            j = (idx % B).item()

            row_taken[i] = True
            col_taken[j] = True

            row_matches[k] = i
            col_matches[k] = j

        return row_matches, col_matches

    def sample_plan(self, x0: th.Tensor, x1: th.Tensor):
        """
        Compute a simple OT-like coupling between x0 and x1 and return re-ordered
        minibatches x0[i], x1[j].

        Parameters
        ----------
        x0 : Tensor, shape (bs, *dim)
            source minibatch
        x1 : Tensor, shape (bs, *dim)
            target minibatch

        Returns
        -------
        x0[i] : Tensor, shape (bs, *dim)
        x1[j] : Tensor, shape (bs, *dim)
        """
        assert x0.shape[0] == x1.shape[0], "x0 and x1 must have the same batch size for OT pairing."
        cost = self._compute_cost(x0, x1)

        if self.use_hungarian:
            i, j = self._hungarian_indices(cost)
        else:
            i, j = self._greedy_indices(cost)

        i = i.to(x0.device)
        j = j.to(x1.device)
        return x0[i], x1[j]

