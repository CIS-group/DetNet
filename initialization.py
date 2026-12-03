"""Reproduce the untrained initialization used in the DetNet experiments."""

import torch
from torch import nn

from detnet import HIDDEN, DetNet, _transformer


def _consume_legacy_prefix(chirality_width):
    # Keep RNG draws from historical allocations. Their weights are never used by DetNet.
    for _ in range(4):
        _transformer()
    for input_width, output_width in (
        (HIDDEN, HIDDEN),
        (HIDDEN, chirality_width),
        (3 * HIDDEN, HIDDEN),
        (HIDDEN, chirality_width),
        (HIDDEN, HIDDEN),
        (5 * HIDDEN, HIDDEN),
    ):
        nn.Linear(input_width, output_width)
    _transformer(HIDDEN + chirality_width)
    _transformer()
    nn.Linear(HIDDEN + chirality_width, HIDDEN)


def initialize_model(seed, heads, ordering, pair_mode=None):
    """Build C1 and, for C4, reuse its shape-compatible parameters and first head."""
    if heads not in (1, 4) or (heads == 4 and pair_mode is not None):
        raise ValueError("Choose C1 for pair classification or C1/C4 for single-graph prediction")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        c1_ordering = ordering if heads == 1 else "learned"
        c1 = DetNet(1, c1_ordering, pair_mode, _historical_init=_consume_legacy_prefix)
        if heads == 1:
            return c1

        torch.random.default_generator.manual_seed(seed)
        c4 = DetNet(4, ordering, _historical_init=_consume_legacy_prefix)
        c1_state = c1.state_dict()
        c4_state = c4.state_dict()
        first_head = "local.heads.0."
        for name, value in c4_state.items():
            source = "local." + name[len(first_head):] if name.startswith(first_head) else name
            if source in c1_state and c1_state[source].shape == value.shape:
                c4_state[name] = c1_state[source]
        c4.load_state_dict(c4_state)
        return c4
