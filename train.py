"""Train DetNet on prepared PyTorch Geometric graphs.

Examples:
    python train.py --task rs --data-dir data --output-dir runs/rs42 --seed 42 --test
    python train.py --task stereo2 --data-dir data --output-dir runs/stereo2_42 --test
    python train.py --task ranking --data-dir data --output-dir runs/ranking42 --test

Data layout (use trusted local .pt and .pkl files):
    rs_<split>.pt: dict containing graphs and training pairs of graph indices.
        R/S test permutations also use center_indices, one per test graph.
    stereo2_<split>.pt / stereo3_<split>.pt: dict with groups of
        (original, enantiomer, diastereomer) atom-aligned graphs.
    ranking_<split>.pt: ordered list of graphs with an individual docking target in y.
    ranking_<split>_full_pairs.pkl: pairs of conformer index lists for the ligands.

Splits are train, validation, and test. Pair and center indices refer to the
corresponding saved split. The R/S and docking targets are stored in graph.y.
In fixed-ordering experiments graph.ordering_features contains CIP and fixed
random priorities in columns 0 and 1. See detnet.py for the graph inputs.

Dependencies: PyTorch, PyTorch Geometric, NumPy, and scikit-learn.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import pickle
import random

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader as GraphDataLoader

from initialization import initialize_model


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def renumber(graph, seed, center=None):
    generator = torch.Generator().manual_seed(seed)
    if center is None or center < 0:
        order = torch.randperm(graph.num_nodes, generator=generator)
    else:
        neighbors = graph.edge_index[0, graph.edge_index[1] == center].unique()
        order = torch.arange(graph.num_nodes)
        if len(neighbors) >= 2:
            order[neighbors[:2]] = neighbors[:2].flip(0)
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(graph.num_nodes)
    result = graph.clone()
    result.scalar = graph.scalar[order]
    result.pos = graph.pos[order]
    if "ordering_features" in graph:
        result.ordering_features = graph.ordering_features[order]
    result.edge_index = inverse[graph.edge_index]
    return result


class RenumberedGraphs(torch.utils.data.Dataset):
    def __init__(self, graphs, seed):
        self.graphs = graphs
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, index):
        return renumber(self.graphs[index], self.seed * 100_000_000 + self.epoch * 1_000_000 + index)


class RSPairSampler(torch.utils.data.Sampler):
    def __init__(self, pairs, seed):
        self.pairs = pairs
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return 2 * len(self.pairs)

    def __iter__(self):
        generator = np.random.default_rng(self.seed * 100_000 + self.epoch)
        for index in generator.permutation(len(self.pairs)):
            yield from self.pairs[int(index)]


class RankingPairSampler(torch.utils.data.Sampler):
    def __init__(self, ligand_pairs):
        self.pairs = [(left[0], right[0]) for left, right in ligand_pairs]
        self.indices = {index for pair in self.pairs for index in pair}
        self.by_graph = {index: pair for pair in self.pairs for index in pair}
        if len(self.indices) != 2 * len(self.pairs):
            raise ValueError("A training conformer belongs to more than one ranking pair")

    def __len__(self):
        return 2 * len(self.pairs)

    def __iter__(self):
        seen = set()
        indices = list(self.indices)
        np.random.shuffle(indices)
        for index in indices:
            if index not in seen:
                pair = self.by_graph[index]
                seen.update(pair)
                yield from pair


def stereo_collate(groups):
    left, right, targets = [], [], []
    for original, enantiomer, diastereomer in groups:
        left.extend([original, original])
        right.extend([enantiomer, diastereomer])
        targets.extend([0.0, 1.0])
    return Batch.from_data_list(left), Batch.from_data_list(right), torch.tensor(targets)


def load_split(data_dir, task, split):
    data = torch.load(data_dir / f"{task}_{split}.pt", map_location="cpu", weights_only=False)
    pairs = None
    if task == "ranking":
        with (data_dir / f"ranking_{split}_full_pairs.pkl").open("rb") as file:
            pairs = pickle.load(file)
    return data, pairs


def train_loader(args, data, pairs):
    if args.task == "ranking":
        return GraphDataLoader(data, batch_size=128, sampler=RankingPairSampler(pairs))
    if args.task == "rs":
        graphs = RenumberedGraphs(data["graphs"], args.seed) if args.renumber_training else data["graphs"]
        return GraphDataLoader(graphs, batch_size=128, sampler=RSPairSampler(data["pairs"], args.seed))
    generator = torch.Generator().manual_seed(args.seed)
    return torch.utils.data.DataLoader(
        data["groups"], batch_size=8, shuffle=True, collate_fn=stereo_collate, generator=generator
    )


def evaluation_loader(task, data):
    if task.startswith("stereo"):
        return torch.utils.data.DataLoader(data["groups"], batch_size=32, collate_fn=stereo_collate)
    graphs = data["graphs"] if task == "rs" else data
    return GraphDataLoader(graphs, batch_size=256, shuffle=False)


def batch_output(model, batch, device):
    if model.pair_mode:
        left, right, targets = batch
        return model(left.to(device), right.to(device)), targets.to(device)
    batch = batch.to(device)
    return model(batch), batch.y.view(-1).float()


def ranking_accuracy(predictions, targets, ligand_pairs):
    correct = total = 0
    for left, right in ligand_pairs:
        left, right = np.asarray(left, dtype=int), np.asarray(right, dtype=int)
        true_gap = float(targets[left].mean() - targets[right].mean())
        if true_gap == 0:
            continue
        predicted_gap = float(predictions[left].mean() - predictions[right].mean())
        total += 1
        correct += int(predicted_gap * true_gap > 0)
    if not total:
        raise ValueError("Ranking evaluation requires pairs with distinct docking targets")
    return correct / total, total


@torch.no_grad()
def evaluate(model, loader, device, ligand_pairs=None):
    model.eval()
    predictions, targets = [], []
    for batch in loader:
        output, target = batch_output(model, batch, device)
        predictions.append(output.cpu())
        targets.append(target.cpu())
    predictions = torch.cat(predictions)
    targets = torch.cat(targets)
    if not torch.isfinite(predictions).all() or not torch.isfinite(targets).all():
        raise ValueError("Nonfinite prediction or target")
    pred_np, target_np = predictions.numpy(), targets.numpy()
    if ligand_pairs is not None:
        accuracy, count = ranking_accuracy(pred_np, target_np, ligand_pairs)
        metrics = {
            "mse": float(np.mean((pred_np - target_np) ** 2)),
            "mae": float(np.mean(np.abs(pred_np - target_np))),
            "ranking_acc": accuracy,
            "ranking_total": count,
        }
    else:
        auc = float(roc_auc_score(target_np, pred_np)) if np.unique(target_np).size == 2 else None
        metrics = {
            "bce": nn.functional.binary_cross_entropy_with_logits(predictions, targets).item(),
            "accuracy": float(np.mean((pred_np > 0) == target_np)),
            "auc": auc,
            "samples": len(targets),
        }
    return metrics, pred_np


def evaluate_test(args, model, device):
    data, pairs = load_split(args.data_dir, args.task, "test")
    metrics, original = evaluate(model, evaluation_loader(args.task, data), device, pairs)
    if args.task == "rs" and "center_indices" in data:
        metrics["permutation_tests"] = {}
        for name in ("neighbor_swap", "random_renumber"):
            transformed = []
            for index, graph in enumerate(data["graphs"]):
                center = int(data["center_indices"][index]) if name == "neighbor_swap" else None
                transformed.append(renumber(graph, 20261027 + index, center))
            result, permuted = evaluate(
                model, GraphDataLoader(transformed, batch_size=256, shuffle=False), device
            )
            metrics["permutation_tests"][name] = {
                "accuracy": result["accuracy"],
                "prediction_consistency": float(np.mean((permuted > 0) == (original > 0))),
            }
    return metrics


def train(args):
    torch.set_num_threads(1)
    seed_all(args.seed)
    device = torch.device(args.device)
    ranking = args.task == "ranking"
    heads = 4 if ranking else 1
    pair_mode = args.pair_mode if args.task.startswith("stereo") else None
    model = initialize_model(args.seed, heads, args.ordering, pair_mode).to(device)
    train_data, train_pairs = load_split(args.data_dir, args.task, "train")
    validation_data, validation_pairs = load_split(args.data_dir, args.task, "validation")
    training = train_loader(args, train_data, train_pairs)
    validation = evaluation_loader(args.task, validation_data)
    if not len(training) or not len(validation):
        raise ValueError("Training and validation splits must both be nonempty")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5 if ranking else 0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    loss_function = nn.MSELoss() if ranking else nn.BCEWithLogitsLoss()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    checkpoint = args.output_dir / "best_model.pt"
    history_file = args.output_dir / "metrics.csv"
    seed_all(args.seed)
    best_key, best_epoch, stale = None, None, 0

    for epoch in range(1, args.epochs + 1):
        if isinstance(training.dataset, RenumberedGraphs):
            training.dataset.epoch = epoch
        if isinstance(training.sampler, RSPairSampler):
            training.sampler.epoch = epoch
        model.train()
        loss_total, target_count = 0.0, 0
        for batch in training:
            optimizer.zero_grad(set_to_none=True)
            output, target = batch_output(model, batch, device)
            loss = loss_function(output, target)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite training loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * target.numel()
            target_count += target.numel()

        metrics, _ = evaluate(model, validation, device, validation_pairs)
        key = (metrics["ranking_acc"], -metrics["mse"]) if ranking else (-metrics["bce"],)
        if not all(math.isfinite(value) for value in key):
            raise ValueError(f"Nonfinite validation metric at epoch {epoch}")
        if best_key is None or key >= best_key:
            best_key, best_epoch, stale = key, epoch, 0
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(model.state_dict(), temporary)
            temporary.replace(checkpoint)
        else:
            stale += 1
        scheduler.step()
        row = {"epoch": epoch, "train_loss": loss_total / target_count}
        row.update({f"validation_{key}": value for key, value in metrics.items()})
        row["lr_next_epoch"] = optimizer.param_groups[0]["lr"]
        with history_file.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=row.keys())
            if epoch == 1:
                writer.writeheader()
            writer.writerow(row)
        print(json.dumps(row), flush=True)
        if not ranking and stale >= 100:
            break

    if args.test:
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        results = evaluate_test(args, model, device)
        (args.output_dir / "test_metrics.json").write_text(
            json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    print(f"Best validation checkpoint at epoch {best_epoch}: {checkpoint}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=("rs", "stereo2", "stereo3", "ranking"), required=True)
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing the prepared splits")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for metrics and checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--ordering", choices=("learned", "input", "cip", "random"), default="learned")
    parser.add_argument("--pair-mode", choices=("node_mul", "pool_mul"), default="node_mul")
    parser.add_argument("--renumber-training", action="store_true", help="Renumber training atoms every epoch for R/S")
    parser.add_argument("--test", action="store_true", help="Evaluate the selected checkpoint on the test split")
    args = parser.parse_args()
    if args.epochs < 1 or args.seed < 0:
        parser.error("--epochs must be positive and --seed must be nonnegative")
    if args.renumber_training and args.task != "rs":
        parser.error("--renumber-training applies only to R/S classification")
    if args.task == "ranking" and args.ordering == "input":
        parser.error("use learned, CIP, or fixed random ordering for ranking")
    if not args.task.startswith("stereo") and args.pair_mode != "node_mul":
        parser.error("--pair-mode applies only to stereoisomer classification")
    return args


if __name__ == "__main__":
    train(parse_args())
