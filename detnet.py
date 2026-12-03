"""DetNet for R/S classification, stereoisomer classification, and ligand ranking."""

from itertools import permutations

import torch
from torch import nn
from torch_geometric.nn import TransformerConv, global_add_pool, global_max_pool, global_mean_pool
from torch_geometric.utils import sort_edge_index, to_dense_batch


HIDDEN = 128
RBF_DIM = 16
DROPOUT = 0.05


def _mlp(widths, *, normalize=False):
    layers = []
    for index, (input_width, output_width) in enumerate(zip(widths[:-1], widths[1:])):
        layers.append(nn.Linear(input_width, output_width))
        if index < len(widths) - 2:
            layers.append(nn.SiLU())
    if normalize:
        layers.extend([nn.SiLU(), nn.LayerNorm(widths[-1])])
    return nn.Sequential(*layers)


def _transformer(input_width=HIDDEN):
    return TransformerConv(input_width, HIDDEN, heads=1, edge_dim=HIDDEN, beta=True, dropout=DROPOUT)


class GaussianSmearing(nn.Module):
    def __init__(self):
        super().__init__()
        offset = torch.linspace(0.0, 5.0, RBF_DIM)
        self.register_buffer("offset", offset)
        self.coeff = -0.5 / (offset[1] - offset[0]).item() ** 2

    def forward(self, distance):
        distance = distance.view(-1, 1) - self.offset.view(1, -1)
        return torch.exp(self.coeff * distance.pow(2))


class VectorLayerNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(HIDDEN))

    def forward(self, vectors):
        scale = torch.sqrt(vectors.pow(2).mean(dim=(1, 2), keepdim=True) + 1e-8)
        return vectors / scale * self.scale.view(1, -1, 1)


class ScalarVectorLayer(nn.Module):
    """Graph Transformer and MolNet_Equi-inspired message passing."""

    def __init__(self, *, _historical_init=False):
        super().__init__()
        self.scalar_conv = _transformer()
        self.rbf = GaussianSmearing()
        self.s_to_s = nn.Linear(2 * HIDDEN, HIDDEN)
        self.v_to_s = nn.Linear(2 * HIDDEN + RBF_DIM, HIDDEN)
        self.scalar_linear = nn.Linear(2 * HIDDEN, HIDDEN)
        self.scalar_update = nn.Sequential(
            nn.Linear(HIDDEN, HIDDEN), nn.SiLU(), nn.Dropout(DROPOUT), nn.Linear(HIDDEN, HIDDEN)
        )
        self.s_to_v = nn.Linear(2 * HIDDEN, HIDDEN)
        self.v_to_v = nn.Linear(2 * HIDDEN, HIDDEN, bias=False)
        if _historical_init:
            # Reproduce the parent initializer, then keep only the two active vector paths.
            nn.Linear(2 * HIDDEN, HIDDEN)
            parent_mixing = nn.Linear(3 * HIDDEN, HIDDEN, bias=False)
            self.vector_linear = nn.Linear(2 * HIDDEN, HIDDEN, bias=False, device="meta")
            self.vector_linear.weight = nn.Parameter(parent_mixing.weight[:, :2 * HIDDEN].clone())
        else:
            self.vector_linear = nn.Linear(2 * HIDDEN, HIDDEN, bias=False)
        self.scalar_activation = nn.SiLU()
        self.vector_activation = nn.Tanh()
        self.scalar_norm = nn.LayerNorm(HIDDEN)
        self.vector_norm = VectorLayerNorm()

    def forward(self, scalars, vectors, positions, edges, bonds):
        transformer = self.scalar_activation(self.scalar_conv(scalars, edges, bonds))
        indices = torch.arange(scalars.size(0), device=edges.device, dtype=edges.dtype)
        src, dst = torch.cat([edges, torch.stack([indices, indices])], dim=1)
        relative = positions[dst] - positions[src]
        distance = torch.sqrt(relative.pow(2).sum(dim=-1) + 1e-8)
        scalar_pair = torch.cat([scalars[dst], scalars[src]], dim=-1)
        s_to_s = self.scalar_activation(self.s_to_s(scalar_pair))
        norm_input = torch.cat(
            [vectors[dst].norm(dim=-1), vectors[src].norm(dim=-1), self.rbf(distance)], dim=-1
        )
        v_to_s = self.scalar_activation(self.v_to_s(norm_input))
        scalar_message = self.scalar_linear(torch.cat([s_to_s, v_to_s], dim=-1))

        vector_pair = torch.cat([vectors[dst], vectors[src]], dim=1).transpose(1, 2)
        v_to_v = self.v_to_v(vector_pair).transpose(1, 2)
        s_to_v = self.vector_activation(self.s_to_v(scalar_pair)).unsqueeze(-1) * relative.unsqueeze(1)
        vector_message = self.vector_linear(torch.cat([v_to_v, s_to_v], dim=1).transpose(1, 2))
        vector_message = vector_message.transpose(1, 2)

        scalar_sum = scalars.new_zeros(scalars.shape)
        vector_sum = vectors.new_zeros(vectors.shape)
        scalar_sum.index_add_(0, dst, scalar_message)
        vector_sum.index_add_(0, dst, vector_message)
        return self.scalar_norm(transformer + self.scalar_update(scalar_sum)), self.vector_norm(
            vectors + vector_sum
        )


class OrderedLocal(nn.Module):
    """One DetConv head with four signed triplets and context-dependent mixing."""

    def __init__(self, ordering):
        super().__init__()
        self.ordering = ordering
        self.priority = _mlp([385, HIDDEN, 1])
        self.context = _mlp([664, HIDDEN, 4])
        self.mix = nn.Linear(4, 4, bias=False)
        self.gate = _mlp([4, 32, 4])
        with torch.no_grad():
            self.mix.weight.copy_(torch.eye(4))
            self.gate[-1].weight.zero_()
            self.gate[-1].bias.zero_()
        self.register_buffer("triplets", torch.tensor([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]))
        orders = torch.tensor(list(permutations(range(4))))
        self.register_buffer("permutations", orders, persistent=False)
        if ordering != "learned":
            self.priority.requires_grad_(False)

    def block(self, center, features, positions, valid):
        triplets = positions[..., self.triplets, :]
        determinant = (triplets[..., 0, :] * torch.cross(
            triplets[..., 1, :], triplets[..., 2, :], dim=-1
        )).sum(-1)
        gram = positions @ positions.transpose(-1, -2)
        context = torch.cat(
            [center, features.flatten(-2), gram.flatten(-2), determinant.abs(), valid.to(features.dtype)],
            dim=-1,
        )
        weighted = determinant * self.context(context)
        return self.mix(weighted) * (2 * torch.sigmoid(self.gate(weighted.abs())))

    def sorted_features(self, center, features, positions, valid, priority):
        if self.ordering == "input":
            return self.block(center, features, positions, valid)

        # Keep the padded slot after the valid neighbors.
        low = priority.masked_fill(~valid, torch.inf).amin(-1, keepdim=True) - 1
        padded = torch.where(valid, priority, low)
        order = padded.argsort(-1, descending=True)
        sorted_mask = valid.gather(1, order)
        if self.ordering == "learned":
            count = valid.sum(-1, keepdim=True).clamp_min(1)
            mean = (priority * valid).sum(-1, keepdim=True) / count
            variance = ((priority - mean).square() * valid).sum(-1, keepdim=True) / count
            standardized = (priority - mean) / variance.clamp_min(1e-6).sqrt()
            sorted_score = standardized.gather(1, order)
            logits = -(sorted_score[:, :, None] - standardized[:, None, :]).square()
            compatible = (sorted_mask[:, :, None] & valid[:, None, :]) | (
                ~sorted_mask[:, :, None] & ~valid[:, None, :]
            )
            logits = logits.masked_fill(~compatible, torch.finfo(logits.dtype).min)
            for _ in range(5):
                logits = logits - torch.logsumexp(logits, -1, keepdim=True)
                logits = logits - torch.logsumexp(logits, -2, keepdim=True)
            soft = logits.exp()
            hard = nn.functional.one_hot(order, num_classes=4).to(features.dtype)
            matrix = hard + (soft - soft.detach())
            ordered_features = matrix @ features
            ordered_positions = matrix @ positions
        else:
            ordered_features = features.gather(1, order[:, :, None].expand(-1, -1, HIDDEN))
            ordered_positions = positions.gather(1, order[:, :, None].expand(-1, -1, 3))

        result = self.block(center, ordered_features, ordered_positions, sorted_mask)
        sorted_scores = padded.gather(1, order)
        tied = (
            ((sorted_scores[:, 1:] - sorted_scores[:, :-1]).abs() <= 1e-7)
            & sorted_mask[:, 1:] & sorted_mask[:, :-1]
        ).any(-1)
        if bool(tied.any()):
            orders = self.permutations
            compatible = ((padded[tied][:, orders] - sorted_scores[tied, None, :]).abs() <= 1e-7).all(-1)
            candidates = self.block(
                center[tied, None, :].expand(-1, len(orders), -1),
                features[tied][:, orders, :],
                positions[tied][:, orders, :],
                valid[tied][:, orders],
            )
            result = result.clone()
            result[tied] = (candidates * compatible[:, :, None]).sum(1) / compatible.sum(
                1, keepdim=True
            ).clamp_min(1)
        return result

    def forward(self, scalars, positions, edges, bonds, fixed_priority):
        src, dst = edges
        degree = torch.bincount(dst, minlength=scalars.size(0))
        if bool((degree > 4).any()):
            raise ValueError("DetConv supports at most four bonded neighbors")
        active = degree >= 3
        out = scalars.new_zeros((scalars.size(0), 4))
        if not bool(active.any()):
            return out

        relative = positions[src] - positions[dst]
        if self.ordering == "learned":
            distance = torch.linalg.vector_norm(relative, dim=-1, keepdim=True)
            priority = self.priority(torch.cat([scalars[dst], scalars[src], bonds, distance], -1))
        elif self.ordering == "input":
            priority = scalars.new_zeros((len(src), 1))
        else:
            priority = fixed_priority[src].reshape(-1, 1)
        dense, valid = to_dense_batch(
            torch.cat([scalars[src], relative, priority], -1),
            dst, batch_size=scalars.size(0), max_num_nodes=4,
        )
        selected = dense[active]
        out[active] = self.sorted_features(
            scalars[active], selected[:, :, :HIDDEN], selected[:, :, HIDDEN:HIDDEN + 3],
            valid[active], selected[:, :, HIDDEN + 3],
        )
        return out


class ParallelDetConv(nn.Module):
    def __init__(self, ordering):
        super().__init__()
        self.heads = nn.ModuleList([OrderedLocal(ordering) for _ in range(4)])

    def forward(self, scalars, positions, edges, bonds, fixed_priority):
        return torch.cat([head(scalars, positions, edges, bonds, fixed_priority) for head in self.heads], -1)


class ChiralityMessage(nn.Module):
    def __init__(self, chirality_width):
        super().__init__()
        self.message = _mlp([3 * HIDDEN + 2 * chirality_width + RBF_DIM, HIDDEN, HIDDEN])
        self.update = _mlp([2 * HIDDEN + chirality_width, HIDDEN, HIDDEN])
        self.norm = nn.LayerNorm(HIDDEN)
        self.register_buffer("rbf_centers", torch.linspace(0.0, 5.0, RBF_DIM))

    def forward(self, states, chirality, positions, edges, bonds):
        src, dst = edges
        distance = torch.linalg.vector_norm(positions[src] - positions[dst], dim=-1, keepdim=True)
        rbf = torch.exp(-((distance - self.rbf_centers) / 0.5).square())
        message = self.message(
            torch.cat([states[dst], states[src], chirality[dst], chirality[src], bonds, rbf], -1)
        )
        aggregate = torch.zeros_like(states).index_add(0, dst, message)
        degree = torch.bincount(dst, minlength=states.size(0)).clamp_min(1).to(states.dtype)[:, None]
        return self.norm(states + self.update(torch.cat([states, aggregate / degree, chirality], -1)))


class DetNet(nn.Module):
    """C1 or C4 DetNet. Input graphs contain scalar, pos, edge_index and edge_attr.

    Use 50 scalar features per atom and integer bond type indices from 0 to 3.
    Fixed ordering reads ordering_features columns 0 (CIP) and 1 (fixed random).
    Input graphs have directed edges for both directions of each bond.
    """

    def __init__(self, heads=1, ordering="learned", pair_mode=None, *, _historical_init=None):
        super().__init__()
        if heads not in (1, 4):
            raise ValueError("DetNet uses one or four DetConv heads")
        if ordering not in ("learned", "input", "cip", "random") or (ordering == "input" and heads != 1):
            raise ValueError("Invalid ordering for the requested number of heads")
        if pair_mode not in (None, "node_mul", "pool_mul") or (pair_mode and heads != 1):
            raise ValueError("Pair classifiers use the C1 encoder")
        self.ordering = ordering
        self.pair_mode = pair_mode
        width = 4 * heads
        self.scalar_embed = nn.Linear(50, HIDDEN)
        self.scalar_embed2 = nn.Linear(HIDDEN, HIDDEN)
        self.edge_embed = nn.Embedding(4, HIDDEN)
        if _historical_init is not None:
            # The retired layers consumed RNG draws before the active architecture was built.
            _historical_init(width)
        self.sc_fc_1 = nn.Linear(3 * HIDDEN, HIDDEN)
        self.sc_fc_2 = nn.Linear(HIDDEN, HIDDEN)
        self.fc_1 = nn.Linear(HIDDEN, 1)
        self.dropout = nn.Dropout(DROPOUT)
        self.fused_layers = nn.ModuleList(
            [ScalarVectorLayer(_historical_init=_historical_init is not None and heads == 1) for _ in range(4)]
        )
        self.fused_concat_emd = nn.Linear(5 * HIDDEN, HIDDEN)
        self.vector_norm_proj = nn.Sequential(nn.Linear(HIDDEN, HIDDEN), nn.SiLU(), nn.LayerNorm(HIDDEN))
        self.eq_chiral_proj = nn.Sequential(nn.Linear(HIDDEN + width, HIDDEN), nn.SiLU(), nn.LayerNorm(HIDDEN))
        self.silu = nn.SiLU()
        self.local = OrderedLocal(ordering) if heads == 1 else ParallelDetConv(ordering)
        self.inject = _mlp([HIDDEN + width, HIDDEN, HIDDEN], normalize=True)
        self.chiral_messages = nn.ModuleList([ChiralityMessage(width), ChiralityMessage(width)])
        self.global_context = _mlp([2 * HIDDEN, HIDDEN, HIDDEN], normalize=True)
        self.broadcast_value = _mlp([2 * HIDDEN + width, HIDDEN, HIDDEN])
        self.broadcast_gate = _mlp([2 * HIDDEN + width, HIDDEN, HIDDEN])
        self.broadcast_norm = nn.LayerNorm(HIDDEN)

    def predict_from_pooled(self, pooled):
        hidden = self.dropout(pooled)
        hidden = self.dropout(self.silu(self.sc_fc_1(hidden)))
        hidden = self.dropout(self.silu(self.sc_fc_2(hidden)))
        return self.fc_1(hidden).view(-1)

    def readout_branches(self, data):
        edges, edge_types = sort_edge_index(data.edge_index, data.edge_attr, sort_by_row=False)
        bonds = self.edge_embed(edge_types.long().reshape(-1))
        scalars = self.silu(self.scalar_embed2(self.silu(self.scalar_embed(data.scalar))))
        vectors = scalars.new_zeros((scalars.size(0), HIDDEN, 3))
        layers = [scalars]
        for layer in self.fused_layers:
            scalars, vectors = layer(scalars, vectors, data.pos, edges, bonds)
            layers.append(scalars)
        scalars = self.fused_concat_emd(torch.cat(layers, dim=-1))
        fixed_priority = None
        if self.ordering in ("cip", "random"):
            column = 0 if self.ordering == "cip" else 1
            fixed_priority = data.ordering_features[:, column:column + 1].float()
        chirality = self.local(scalars, data.pos, edges, bonds, fixed_priority)

        combined = torch.cat([scalars, chirality], dim=-1)
        states = self.inject(combined)
        for layer in self.chiral_messages:
            states = layer(states, chirality, data.pos, edges, bonds)
        context = self.global_context(torch.cat(
            [global_mean_pool(states, data.batch), global_max_pool(states, data.batch)], dim=-1
        ))
        broadcast = torch.cat([states, context[data.batch], chirality], dim=-1)
        post = self.broadcast_norm(states + torch.sigmoid(self.broadcast_gate(broadcast)) * self.broadcast_value(
            broadcast
        ))
        vector_norm = torch.sqrt(vectors.square().sum(-1) + 1e-8)
        return post, self.vector_norm_proj(vector_norm), self.eq_chiral_proj(combined)

    def forward(self, data, partner=None):
        if self.pair_mode is None:
            if partner is not None:
                raise ValueError("This DetNet instance expects a single graph batch")
            pooled = torch.cat([global_add_pool(x, data.batch) for x in self.readout_branches(data)], dim=-1)
        else:
            if partner is None or not torch.equal(data.ptr, partner.ptr):
                raise ValueError("Pair classification requires atom-aligned batches")
            left = torch.cat(self.readout_branches(data), dim=-1)
            right = torch.cat(self.readout_branches(partner), dim=-1)
            if self.pair_mode == "node_mul":
                pooled = global_add_pool(left * right, data.batch)
            else:
                pooled = global_add_pool(left, data.batch) * global_add_pool(right, partner.batch)
        return self.predict_from_pooled(pooled)
