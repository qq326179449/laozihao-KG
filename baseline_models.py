from __future__ import annotations

from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ModuleNotFoundError:  # pragma: no cover - handled at runtime
    torch = None
    nn = None
    F = None

try:
    from sklearn.ensemble import RandomForestRegressor
except ModuleNotFoundError:  # pragma: no cover - handled at runtime
    RandomForestRegressor = None


def compute_regression_metrics(predictions: list[float], references: list[float]) -> dict[str, float | None]:
    if not predictions or not references:
        return {"MSE": None, "RMSE": None, "MAE": None}

    pred = np.asarray(predictions, dtype=np.float64)
    ref = np.asarray(references, dtype=np.float64)
    residual = pred - ref
    mse = float(np.mean(np.square(residual)))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(residual)))
    return {"MSE": mse, "RMSE": rmse, "MAE": mae}


def prepare_tabular_rows(snapshots: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    rows: list[np.ndarray] = []
    labels: list[float] = []
    for snapshot in snapshots:
        features = snapshot["features"].detach().cpu().numpy()
        targets = snapshot["labels"].detach().cpu().numpy()
        masks = snapshot["label_mask"].detach().cpu().numpy() > 0.5
        for index, observed in enumerate(masks):
            if observed:
                rows.append(features[index])
                labels.append(float(targets[index]))
    if not rows:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    return np.vstack(rows).astype(np.float32), np.asarray(labels, dtype=np.float32)


def run_random_forest_baseline(
    train_snapshots: list[dict[str, Any]],
    validation_snapshots: list[dict[str, Any]],
    seed: int,
) -> dict[str, Any]:
    if RandomForestRegressor is None:
        return {"status": "unavailable", "reason": "scikit-learn is not installed."}

    x_train, y_train = prepare_tabular_rows(train_snapshots)
    x_val, y_val = prepare_tabular_rows(validation_snapshots)
    if len(x_train) == 0 or len(x_val) == 0:
        return {"status": "unavailable", "reason": "Insufficient observed rows for the Random Forest baseline."}

    model = RandomForestRegressor(n_estimators=200, random_state=seed)
    model.fit(x_train, y_train)
    predictions = model.predict(x_val)
    metrics = compute_regression_metrics(predictions.tolist(), y_val.tolist())
    return {"status": "ok", "metrics": metrics}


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


    class SimpleGCNReconstructor(nn.Module):
        def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
            super().__init__()
            self.conv1 = DenseGraphConvolution(input_dim, hidden_dim)
            self.conv2 = DenseGraphConvolution(hidden_dim, hidden_dim)
            self.output = nn.Linear(hidden_dim, 1)
            self.dropout = dropout

        def forward(self, features: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
            x = F.relu(self.conv1(features, adjacency))
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.relu(self.conv2(x, adjacency))
            x = F.dropout(x, p=self.dropout, training=self.training)
            return self.output(x).squeeze(-1)


def _masked_mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor | None:
    active = mask > 0.5
    if int(active.sum().item()) == 0:
        return None
    residual = prediction[active] - target[active]
    return torch.mean(residual.pow(2))


def run_simple_gcn_baseline(
    train_snapshots: list[dict[str, Any]],
    validation_snapshots: list[dict[str, Any]],
    input_dim: int,
    hidden_dim: int,
    learning_rate: float,
    weight_decay: float,
    epochs: int,
    seed: int,
    device: str,
) -> dict[str, Any]:
    if torch is None:
        return {"status": "unavailable", "reason": "PyTorch is not installed."}

    torch.manual_seed(seed)
    model = SimpleGCNReconstructor(input_dim=input_dim, hidden_dim=hidden_dim, dropout=0.2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    for _ in range(epochs):
        model.train()
        losses: list[torch.Tensor] = []
        for snapshot in train_snapshots:
            prediction = model(snapshot["features"], snapshot["adjacency"])
            loss = _masked_mse(prediction, snapshot["labels"], snapshot["label_mask"])
            if loss is not None:
                losses.append(loss)
        if not losses:
            break
        optimizer.zero_grad()
        objective = torch.stack(losses).mean()
        objective.backward()
        optimizer.step()

    model.eval()
    predictions: list[float] = []
    references: list[float] = []
    with torch.no_grad():
        for snapshot in validation_snapshots:
            output = model(snapshot["features"], snapshot["adjacency"])
            active = snapshot["label_mask"] > 0.5
            predictions.extend(output[active].detach().cpu().numpy().tolist())
            references.extend(snapshot["labels"][active].detach().cpu().numpy().tolist())

    return {"status": "ok", "metrics": compute_regression_metrics(predictions, references)}
