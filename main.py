from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from baseline_models import run_random_forest_baseline, run_simple_gcn_baseline
from data_pipeline import TemporalDataset, TemporalSnapshot, load_temporal_dataset, summarize_dataset
from numpy_backend import (
    render_model_comparison,
    render_representative_trajectories,
    render_scatter,
    render_selection_curve,
    save_numpy_model,
    train_numpy_reconstructor,
    write_search_history,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ModuleNotFoundError:  # pragma: no cover - handled at runtime
    torch = None
    nn = None
    F = None

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:  # pragma: no cover - handled at runtime
    plt = None


if torch is not None:

    class DenseGraphConvolution(nn.Module):
        def __init__(self, in_features: int, out_features: int):
            super().__init__()
            self.linear = nn.Linear(in_features, out_features)

        def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
            degree = adjacency.sum(dim=-1).clamp(min=1.0)
            norm = degree.pow(-0.5)
            normalized = norm.unsqueeze(-1) * adjacency * norm.unsqueeze(0)
            return normalized @ self.linear(x)


    class TemporalEncoding(nn.Module):
        def __init__(self, hidden_dim: int, max_len: int):
            super().__init__()
            encoding = torch.zeros(max_len, hidden_dim)
            position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, hidden_dim, 2).float() * (-math.log(10000.0) / hidden_dim))
            encoding[:, 0::2] = torch.sin(position * div_term)
            encoding[:, 1::2] = torch.cos(position * div_term)
            self.register_buffer("encoding", encoding)

        def forward(self, x: torch.Tensor, time_index: int) -> torch.Tensor:
            return x + self.encoding[time_index].unsqueeze(0)


    class EGCUBlock(nn.Module):
        def __init__(self, hidden_dim: int):
            super().__init__()
            self.graph_conv = DenseGraphConvolution(hidden_dim, hidden_dim)
            self.gru_cell = nn.GRUCell(hidden_dim, hidden_dim)
            self.norm = nn.LayerNorm(hidden_dim)

        def forward(
            self,
            x: torch.Tensor,
            adjacency: torch.Tensor,
            hidden_state: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            spatial = F.elu(self.graph_conv(x, adjacency))
            if hidden_state is None:
                hidden_state = torch.zeros_like(spatial)
            updated = self.gru_cell(spatial, hidden_state)
            return self.norm(updated + x), updated


    class EGCUHReconstructor(nn.Module):
        def __init__(self, input_dim: int, hidden_dim: int, num_heads: int, dropout: float, max_len: int):
            super().__init__()
            if hidden_dim % num_heads != 0:
                raise ValueError("hidden_dim must be divisible by num_heads.")

            self.feature_projection = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            self.temporal_encoding = TemporalEncoding(hidden_dim=hidden_dim, max_len=max_len)
            self.egcu1 = EGCUBlock(hidden_dim=hidden_dim)
            self.egcu2 = EGCUBlock(hidden_dim=hidden_dim)
            self.attention = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.attention_norm = nn.LayerNorm(hidden_dim)
            self.feed_forward = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 2, hidden_dim),
            )
            self.feed_forward_norm = nn.LayerNorm(hidden_dim)
            self.output_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1),
            )
            self.dropout = dropout

        def forward_snapshot(
            self,
            features: torch.Tensor,
            adjacency: torch.Tensor,
            time_index: int,
            states: tuple[torch.Tensor | None, torch.Tensor | None] | None = None,
        ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
            state1, state2 = states if states is not None else (None, None)
            x = self.feature_projection(features)
            x = self.temporal_encoding(x, time_index)
            x, state1 = self.egcu1(x, adjacency, state1)
            x = F.dropout(x, p=self.dropout, training=self.training)
            x, state2 = self.egcu2(x, adjacency, state2)
            x = F.dropout(x, p=self.dropout, training=self.training)

            attended, _ = self.attention(x.unsqueeze(0), x.unsqueeze(0), x.unsqueeze(0), need_weights=False)
            x = self.attention_norm(x + attended.squeeze(0))
            x = self.feed_forward_norm(x + self.feed_forward(x))
            prediction = self.output_head(x).squeeze(-1)
            return prediction, (state1, state2)


@dataclass
class TrainingConfig:
    epochs: int
    learning_rate: float
    weight_decay: float
    patience: int
    hidden_dim: int
    num_heads: int
    dropout: float
    train_ratio: float
    seed: int
    device: str
    run_baselines: bool
    make_plots: bool


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def ensure_torch_available() -> None:
    if torch is None:
        raise RuntimeError(
            "PyTorch is not installed. Install the dependencies in requirements.txt before running training mode."
        )


def chronological_split(items: list[Any], train_ratio: float) -> tuple[list[Any], list[Any]]:
    if len(items) < 2:
        raise ValueError("At least two temporal snapshots are required for a chronological split.")
    split_index = int(math.floor(len(items) * train_ratio))
    split_index = max(1, min(split_index, len(items) - 1))
    return items[:split_index], items[split_index:]


def snapshot_to_torch(snapshot: TemporalSnapshot, device: str) -> dict[str, Any]:
    return {
        "year": snapshot.year,
        "features": torch.tensor(snapshot.features, dtype=torch.float32, device=device),
        "labels": torch.tensor(snapshot.labels, dtype=torch.float32, device=device),
        "label_mask": torch.tensor(snapshot.label_mask, dtype=torch.float32, device=device),
        "adjacency": torch.tensor(snapshot.adjacency, dtype=torch.float32, device=device),
    }


def prepare_torch_snapshots(dataset: TemporalDataset, device: str) -> list[dict[str, Any]]:
    return [snapshot_to_torch(snapshot, device=device) for snapshot in dataset.snapshots]


def masked_mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor | None:
    active = mask > 0.5
    if int(active.sum().item()) == 0:
        return None
    residual = prediction[active] - target[active]
    return torch.mean(residual.pow(2))


def compute_metrics(predictions: list[float], references: list[float]) -> dict[str, float | None]:
    if not predictions or not references:
        return {"MSE": None, "RMSE": None, "MAE": None}
    pred = np.asarray(predictions, dtype=np.float64)
    ref = np.asarray(references, dtype=np.float64)
    residual = pred - ref
    mse = float(np.mean(np.square(residual)))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(residual)))
    return {"MSE": mse, "RMSE": rmse, "MAE": mae}


def evaluate_sequence(
    model: EGCUHReconstructor,
    snapshots: list[dict[str, Any]],
    brand_names: list[str],
    evaluation_years: set[int] | None = None,
) -> dict[str, Any]:
    model.eval()
    rows: list[dict[str, Any]] = []
    predictions: list[float] = []
    references: list[float] = []
    states: tuple[torch.Tensor | None, torch.Tensor | None] | None = None

    with torch.no_grad():
        for time_index, snapshot in enumerate(snapshots):
            output, states = model.forward_snapshot(
                snapshot["features"],
                snapshot["adjacency"],
                time_index=time_index,
                states=states,
            )
            active = snapshot["label_mask"] > 0.5
            year = int(snapshot["year"])
            if evaluation_years is not None and year not in evaluation_years:
                continue

            active_indices = torch.nonzero(active, as_tuple=False).flatten().tolist()
            for index in active_indices:
                pred_value = float(output[index].detach().cpu().item())
                ref_value = float(snapshot["labels"][index].detach().cpu().item())
                predictions.append(pred_value)
                references.append(ref_value)
                rows.append(
                    {
                        "year": year,
                        "brand": brand_names[index],
                        "prediction": pred_value,
                        "reference_pdv_proxy": ref_value,
                    }
                )

    return {"metrics": compute_metrics(predictions, references), "rows": rows}


def train_model(
    dataset: TemporalDataset,
    snapshots: list[dict[str, Any]],
    config: TrainingConfig,
) -> dict[str, Any]:
    ensure_torch_available()

    train_snapshots, validation_snapshots = chronological_split(snapshots, train_ratio=config.train_ratio)
    train_years = {int(snapshot["year"]) for snapshot in train_snapshots}
    validation_years = {int(snapshot["year"]) for snapshot in validation_snapshots}

    model = EGCUHReconstructor(
        input_dim=len(dataset.feature_names),
        hidden_dim=config.hidden_dim,
        num_heads=config.num_heads,
        dropout=config.dropout,
        max_len=len(snapshots) + 4,
    ).to(config.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    history: list[dict[str, float | int]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_val_mse = float("inf")
    patience_counter = 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        optimizer.zero_grad()
        states: tuple[torch.Tensor | None, torch.Tensor | None] | None = None
        losses: list[torch.Tensor] = []

        for time_index, snapshot in enumerate(train_snapshots):
            output, states = model.forward_snapshot(
                snapshot["features"],
                snapshot["adjacency"],
                time_index=time_index,
                states=states,
            )
            loss = masked_mse(output, snapshot["labels"], snapshot["label_mask"])
            if loss is not None:
                losses.append(loss)

        if not losses:
            raise RuntimeError("No observed labels were available during training.")

        objective = torch.stack(losses).mean()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        validation_summary = evaluate_sequence(
            model=model,
            snapshots=snapshots,
            brand_names=dataset.benchmark_brands,
            evaluation_years=validation_years,
        )
        val_mse = validation_summary["metrics"]["MSE"]
        if val_mse is None:
            raise RuntimeError("Validation MSE could not be computed because no validation labels were observed.")

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(objective.detach().cpu().item()),
                "validation_mse": float(val_mse),
            }
        )

        if val_mse < best_val_mse:
            best_val_mse = float(val_mse)
            patience_counter = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    train_summary = evaluate_sequence(model, snapshots, dataset.benchmark_brands, evaluation_years=train_years)
    validation_summary = evaluate_sequence(model, snapshots, dataset.benchmark_brands, evaluation_years=validation_years)
    full_summary = evaluate_sequence(model, snapshots, dataset.benchmark_brands, evaluation_years=None)

    baseline_results: dict[str, Any] = {}
    if config.run_baselines:
        baseline_results["random_forest"] = run_random_forest_baseline(
            train_snapshots=train_snapshots,
            validation_snapshots=validation_snapshots,
            seed=config.seed,
        )
        baseline_results["simple_gcn"] = run_simple_gcn_baseline(
            train_snapshots=train_snapshots,
            validation_snapshots=validation_snapshots,
            input_dim=len(dataset.feature_names),
            hidden_dim=max(16, config.hidden_dim // 2),
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            epochs=min(config.epochs, 200),
            seed=config.seed,
            device=config.device,
        )

    return {
        "model": model,
        "history": history,
        "train_years": sorted(train_years),
        "validation_years": sorted(validation_years),
        "train_metrics": train_summary["metrics"],
        "validation_metrics": validation_summary["metrics"],
        "full_metrics": full_summary["metrics"],
        "prediction_rows": full_summary["rows"],
        "baseline_results": baseline_results,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_training_history(path: Path, history: list[dict[str, float | int]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "train_loss", "validation_mse"])
        writer.writeheader()
        for row in history:
            writer.writerow(row)


def write_predictions(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["year", "brand", "prediction", "reference_pdv_proxy"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def maybe_write_plots(output_dir: Path, history: list[dict[str, float | int]], predictions: list[dict[str, Any]]) -> None:
    if plt is None or not history or not predictions:
        return

    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    validation_mse = [row["validation_mse"] for row in history]

    plt.figure(figsize=(10, 5))
    plt.plot(epochs, train_loss, label="Train Loss")
    plt.plot(epochs, validation_mse, label="Validation MSE")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Weakly Supervised PDV Reconstruction")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curve.png", dpi=200)
    plt.close()

    observed = [row["reference_pdv_proxy"] for row in predictions]
    fitted = [row["prediction"] for row in predictions]
    plt.figure(figsize=(6, 6))
    plt.scatter(observed, fitted, alpha=0.6)
    lower = min(observed + fitted)
    upper = max(observed + fitted)
    plt.plot([lower, upper], [lower, upper], linestyle="--")
    plt.xlabel("Reference PDV Proxy")
    plt.ylabel("Reconstructed PDV Proxy")
    plt.title("Observed vs. Reconstructed Proxy Values")
    plt.tight_layout()
    plt.savefig(output_dir / "prediction_scatter.png", dpi=200)
    plt.close()


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit or train the weakly supervised temporal reconstruction package "
            "for Beijing time-honored brands."
        )
    )
    parser.add_argument("--mode", choices=["audit", "train"], default="audit")
    parser.add_argument("--base-path", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--benchmark-year", type=int, default=None)
    parser.add_argument("--include-all-brands", action="store_true")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch is not None and torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    base_path = Path(args.base_path).resolve()
    dataset = load_temporal_dataset(
        base_path=base_path,
        benchmark_year=args.benchmark_year,
        include_all_brands=args.include_all_brands,
    )
    audit = summarize_dataset(dataset)

    output_dir = Path(args.output_dir).resolve() if args.output_dir else base_path / "outputs" / args.mode
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "data_audit.json", audit)

    if args.mode == "audit":
        print(json.dumps(audit, ensure_ascii=False, indent=2))
        return

    set_seed(args.seed)

    if torch is None:
        results = train_numpy_reconstructor(dataset=dataset, train_ratio=args.train_ratio, seed=args.seed)
        metrics_payload = {
            "framing": {
                "task": "partial-overlap weak-label reconstruction",
                "label": "expert-derived PDV proxy",
                "scope": "within-domain Beijing case study",
                "backend": results["backend"],
            },
            "data_audit": audit,
            "train_years": results["train_years"],
            "validation_years": results["validation_years"],
            "train_metrics": results["train_metrics"],
            "validation_metrics": results["validation_metrics"],
            "full_metrics": results["full_metrics"],
            "baseline_results": results["baseline_results"],
            "paper_alignment_note": results["paper_alignment_note"],
        }
        write_json(output_dir / "metrics.json", metrics_payload)
        write_search_history(output_dir / "training_history.csv", results["history"])
        write_predictions(output_dir / "predictions.csv", results["prediction_rows"])
        save_numpy_model(output_dir / "egcu_h_numpy_fallback_model.npz", results["model_state"])
        render_selection_curve(output_dir / "loss_curve.png", results["history"])
        render_scatter(output_dir / "prediction_scatter.png", results["prediction_rows"])
        render_model_comparison(output_dir / "model_comparison.png", metrics_payload)
        render_representative_trajectories(
            output_dir / "representative_trajectories.png",
            results["prediction_rows"],
            brands=["鹤年堂", "便宜坊", "同仁堂"],
        )
        print(json.dumps(metrics_payload, ensure_ascii=False, indent=2))
        return

    ensure_torch_available()

    torch_snapshots = prepare_torch_snapshots(dataset=dataset, device=args.device)
    config = TrainingConfig(
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        patience=args.patience,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        dropout=args.dropout,
        train_ratio=args.train_ratio,
        seed=args.seed,
        device=args.device,
        run_baselines=not args.skip_baselines,
        make_plots=not args.skip_plots,
    )
    results = train_model(dataset=dataset, snapshots=torch_snapshots, config=config)

    metrics_payload = {
        "framing": {
            "task": "partial-overlap weak-label reconstruction",
            "label": "expert-derived PDV proxy",
            "scope": "within-domain Beijing case study",
            "backend": "torch",
        },
        "data_audit": audit,
        "train_years": results["train_years"],
        "validation_years": results["validation_years"],
        "train_metrics": results["train_metrics"],
        "validation_metrics": results["validation_metrics"],
        "full_metrics": results["full_metrics"],
        "baseline_results": results["baseline_results"],
    }
    write_json(output_dir / "metrics.json", metrics_payload)
    write_training_history(output_dir / "training_history.csv", results["history"])
    write_predictions(output_dir / "predictions.csv", results["prediction_rows"])

    model_path = output_dir / "egcu_h_model.pt"
    torch.save(results["model"].state_dict(), model_path)

    if config.make_plots:
        maybe_write_plots(output_dir, results["history"], results["prediction_rows"])

    print(json.dumps(metrics_payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
