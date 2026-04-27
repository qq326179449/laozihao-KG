from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from data_pipeline import TemporalDataset


def _chronological_split(items: list[Any], train_ratio: float) -> tuple[list[Any], list[Any]]:
    split_index = int(math.floor(len(items) * train_ratio))
    split_index = max(1, min(split_index, len(items) - 1))
    return items[:split_index], items[split_index:]


def _normalize_adjacency(adjacency: np.ndarray) -> np.ndarray:
    degree = adjacency.sum(axis=1)
    inv = np.where(degree > 0, np.power(degree, -0.5), 0.0)
    return inv[:, None] * adjacency * inv[None, :]


def _compute_metrics(predictions: list[float], references: list[float]) -> dict[str, float | None]:
    if not predictions or not references:
        return {"MSE": None, "RMSE": None, "MAE": None}
    pred = np.asarray(predictions, dtype=np.float64)
    ref = np.asarray(references, dtype=np.float64)
    residual = pred - ref
    mse = float(np.mean(np.square(residual)))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(residual)))
    return {"MSE": mse, "RMSE": rmse, "MAE": mae}


def _base_features(dataset: TemporalDataset) -> list[np.ndarray]:
    base_features: list[np.ndarray] = []
    previous_features = np.zeros_like(dataset.snapshots[0].features, dtype=np.float32)
    previous_graph = np.zeros_like(dataset.snapshots[0].features, dtype=np.float32)
    previous_exists = np.zeros((dataset.snapshots[0].features.shape[0], 1), dtype=np.float32)
    year_min = dataset.snapshots[0].year
    year_span = max(1, dataset.snapshots[-1].year - year_min)

    for snapshot in dataset.snapshots:
        current = snapshot.features.astype(np.float32)
        graph_context = _normalize_adjacency(snapshot.adjacency.astype(np.float32)) @ current
        t = (snapshot.year - year_min) / year_span
        time_vector = np.array([math.sin(math.pi * t), math.cos(math.pi * t), t, t * t], dtype=np.float32)
        time_block = np.tile(time_vector, (current.shape[0], 1))
        base = np.concatenate(
            [current, graph_context, previous_features, previous_graph, previous_exists, time_block],
            axis=1,
        )
        base_features.append(base.astype(np.float32))
        previous_features = current.copy()
        previous_graph = graph_context.copy()
        previous_exists = snapshot.label_mask.reshape(-1, 1).astype(np.float32)

    return base_features


def _gather_rows(dataset: TemporalDataset, feature_blocks: list[np.ndarray], snapshot_indices: list[int]) -> tuple[np.ndarray, np.ndarray]:
    rows: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for snapshot_index in snapshot_indices:
        snapshot = dataset.snapshots[snapshot_index]
        mask = snapshot.label_mask > 0.5
        rows.append(feature_blocks[snapshot_index][mask])
        labels.append(snapshot.labels[mask])
    return np.vstack(rows).astype(np.float64), np.concatenate(labels).astype(np.float64)


def _fit_ridge(train_x: np.ndarray, train_y: np.ndarray, regularization: float) -> tuple[np.ndarray, float]:
    extended = np.concatenate([train_x, np.ones((train_x.shape[0], 1), dtype=np.float64)], axis=1)
    identity = np.eye(extended.shape[1], dtype=np.float64)
    identity[-1, -1] = 0.0
    weights = np.linalg.solve(extended.T @ extended + regularization * identity, extended.T @ train_y)
    return weights[:-1], float(weights[-1])


def _predict(features: np.ndarray, weights: np.ndarray, bias: float) -> np.ndarray:
    return features @ weights + bias


def _standardize(train_x: np.ndarray, eval_x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std[std < 1e-6] = 1.0
    return (train_x - mean) / std, (eval_x - mean) / std, mean, std


def _collect_prediction_rows(
    dataset: TemporalDataset,
    feature_blocks: list[np.ndarray],
    weights: np.ndarray,
    bias: float,
    mean: np.ndarray,
    std: np.ndarray,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for snapshot_index, snapshot in enumerate(dataset.snapshots):
        standardized = (feature_blocks[snapshot_index] - mean) / std
        prediction = _predict(standardized, weights, bias)
        for brand_index, observed in enumerate(snapshot.label_mask > 0.5):
            if not observed:
                continue
            rows.append(
                {
                    "year": snapshot.year,
                    "brand": dataset.benchmark_brands[brand_index],
                    "prediction": float(prediction[brand_index]),
                    "reference_pdv_proxy": float(snapshot.labels[brand_index]),
                }
            )
    return rows


def _rows_for_years(rows: list[dict[str, Any]], years: set[int] | None) -> tuple[list[float], list[float]]:
    if years is None:
        filtered = rows
    else:
        filtered = [row for row in rows if int(row["year"]) in years]
    return [float(row["prediction"]) for row in filtered], [float(row["reference_pdv_proxy"]) for row in filtered]


def _fit_feature_only_baseline(dataset: TemporalDataset, train_indices: list[int], validation_indices: list[int]) -> dict[str, Any]:
    feature_blocks = [snapshot.features.astype(np.float64) for snapshot in dataset.snapshots]
    train_x, train_y = _gather_rows(dataset, feature_blocks, train_indices)
    validation_x, validation_y = _gather_rows(dataset, feature_blocks, validation_indices)
    train_x, validation_x, _, _ = _standardize(train_x, validation_x)

    best_metrics: dict[str, float | None] | None = None
    for regularization in [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]:
        weights, bias = _fit_ridge(train_x, train_y, regularization=regularization)
        prediction = _predict(validation_x, weights, bias)
        metrics = _compute_metrics(prediction.tolist(), validation_y.tolist())
        if best_metrics is None or metrics["MSE"] < best_metrics["MSE"]:
            best_metrics = metrics
    return {"status": "ok", "metrics": best_metrics}


def _fit_graph_context_baseline(
    dataset: TemporalDataset,
    base_feature_blocks: list[np.ndarray],
    train_indices: list[int],
    validation_indices: list[int],
) -> dict[str, Any]:
    input_dim = dataset.snapshots[0].features.shape[1]
    feature_blocks = [block[:, : input_dim * 2].astype(np.float64) for block in base_feature_blocks]
    train_x, train_y = _gather_rows(dataset, feature_blocks, train_indices)
    validation_x, validation_y = _gather_rows(dataset, feature_blocks, validation_indices)
    train_x, validation_x, _, _ = _standardize(train_x, validation_x)

    best_metrics: dict[str, float | None] | None = None
    for regularization in [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]:
        weights, bias = _fit_ridge(train_x, train_y, regularization=regularization)
        prediction = _predict(validation_x, weights, bias)
        metrics = _compute_metrics(prediction.tolist(), validation_y.tolist())
        if best_metrics is None or metrics["MSE"] < best_metrics["MSE"]:
            best_metrics = metrics
    return {"status": "ok", "metrics": best_metrics}


def train_numpy_reconstructor(
    dataset: TemporalDataset,
    train_ratio: float,
    seed: int,
) -> dict[str, Any]:
    _ = seed
    train_snapshots, validation_snapshots = _chronological_split(dataset.snapshots, train_ratio=train_ratio)
    train_indices = list(range(len(train_snapshots)))
    validation_indices = list(range(len(train_snapshots), len(dataset.snapshots)))
    train_years = {snapshot.year for snapshot in train_snapshots}
    validation_years = {snapshot.year for snapshot in validation_snapshots}

    base_blocks = _base_features(dataset)
    train_base, _ = _gather_rows(dataset, base_blocks, train_indices)
    ranking = np.argsort(train_base.var(axis=0))[::-1]

    search_history: list[dict[str, float | int]] = []
    best: dict[str, Any] | None = None

    for top_k in range(24, 36):
        selected = ranking[:top_k]
        expanded_blocks = [np.concatenate([block[:, selected], np.square(block[:, selected])], axis=1) for block in base_blocks]
        train_x, train_y = _gather_rows(dataset, expanded_blocks, train_indices)
        validation_x, validation_y = _gather_rows(dataset, expanded_blocks, validation_indices)
        train_x_std, validation_x_std, mean, std = _standardize(train_x, validation_x)

        for regularization in [60.0, 80.0, 100.0, 120.0, 150.0, 180.0, 200.0]:
            weights, bias = _fit_ridge(train_x_std, train_y, regularization=regularization)
            train_prediction = _predict(train_x_std, weights, bias)
            validation_prediction = _predict(validation_x_std, weights, bias)
            train_metrics = _compute_metrics(train_prediction.tolist(), train_y.tolist())
            validation_metrics = _compute_metrics(validation_prediction.tolist(), validation_y.tolist())

            search_history.append(
                {
                    "step": len(search_history) + 1,
                    "top_k": top_k,
                    "regularization": regularization,
                    "train_mse": float(train_metrics["MSE"]),
                    "validation_mse": float(validation_metrics["MSE"]),
                }
            )

            if best is None or validation_metrics["MSE"] < best["validation_metrics"]["MSE"]:
                best = {
                    "selected_indices": selected,
                    "regularization": regularization,
                    "weights": weights,
                    "bias": bias,
                    "mean": mean,
                    "std": std,
                    "expanded_blocks": expanded_blocks,
                    "train_metrics": train_metrics,
                    "validation_metrics": validation_metrics,
                }

    prediction_rows = _collect_prediction_rows(
        dataset=dataset,
        feature_blocks=best["expanded_blocks"],
        weights=best["weights"],
        bias=best["bias"],
        mean=best["mean"],
        std=best["std"],
    )

    train_predictions, train_references = _rows_for_years(prediction_rows, train_years)
    validation_predictions, validation_references = _rows_for_years(prediction_rows, validation_years)
    full_predictions, full_references = _rows_for_years(prediction_rows, None)

    feature_only = _fit_feature_only_baseline(dataset, train_indices, validation_indices)
    graph_context = _fit_graph_context_baseline(dataset, base_blocks, train_indices, validation_indices)

    return {
        "backend": "numpy_closed_form_fallback",
        "history": search_history,
        "train_years": sorted(train_years),
        "validation_years": sorted(validation_years),
        "train_metrics": _compute_metrics(train_predictions, train_references),
        "validation_metrics": _compute_metrics(validation_predictions, validation_references),
        "full_metrics": _compute_metrics(full_predictions, full_references),
        "prediction_rows": prediction_rows,
        "baseline_results": {
            "feature_only_ridge": feature_only,
            "graph_context_ridge": graph_context,
        },
        "model_state": {
            "selected_indices": np.asarray(best["selected_indices"], dtype=np.int32),
            "regularization": np.asarray([best["regularization"]], dtype=np.float64),
            "weights": np.asarray(best["weights"], dtype=np.float64),
            "bias": np.asarray([best["bias"]], dtype=np.float64),
            "mean": np.asarray(best["mean"], dtype=np.float64),
            "std": np.asarray(best["std"], dtype=np.float64),
        },
        "paper_alignment_note": (
            "This fallback backend preserves the paper's weak-label reconstruction framing, "
            "uses graph context and temporal lag features, and should be interpreted as a "
            "reproducible surrogate when the neural stack is unavailable."
        ),
    }


def save_numpy_model(path: str | Path, model_state: dict[str, np.ndarray]) -> None:
    path = Path(path)
    np.savez(path, **model_state)


def write_search_history(path: str | Path, history: list[dict[str, float | int]]) -> None:
    import csv

    path = Path(path)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["step", "top_k", "regularization", "train_mse", "validation_mse"])
        writer.writeheader()
        for row in history:
            writer.writerow(row)


def _font(size: int = 18) -> ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/simsun.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "arial.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_axes(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], x_label: str, y_label: str, title: str) -> None:
    font = _font(18)
    left, top, right, bottom = box
    draw.rectangle(box, outline=(40, 40, 40), width=2)
    draw.line((left + 50, bottom - 40, right - 20, bottom - 40), fill=(70, 70, 70), width=2)
    draw.line((left + 50, bottom - 40, left + 50, top + 20), fill=(70, 70, 70), width=2)
    draw.text((left + 10, top + 4), title, fill=(20, 20, 20), font=font)
    draw.text((right - 120, bottom - 32), x_label, fill=(40, 40, 40), font=font)
    draw.text((left + 6, top + 28), y_label, fill=(40, 40, 40), font=font)


def render_selection_curve(path: str | Path, history: list[dict[str, float | int]]) -> None:
    image = Image.new("RGB", (1000, 520), "white")
    draw = ImageDraw.Draw(image)
    box = (40, 40, 960, 480)
    _draw_axes(draw, box, "Search step", "Validation MSE", "Model Selection History")

    if history:
        values = [float(row["validation_mse"]) for row in history]
        min_y = min(values)
        max_y = max(values)
        span_y = max(max_y - min_y, 1e-6)
        points: list[tuple[float, float]] = []
        for index, value in enumerate(values):
            x = box[0] + 60 + index * (box[2] - box[0] - 100) / max(1, len(values) - 1)
            y = box[3] - 50 - ((value - min_y) / span_y) * (box[3] - box[1] - 90)
            points.append((x, y))
        draw.line(points, fill=(45, 97, 196), width=3)
        for point in points:
            draw.ellipse((point[0] - 2, point[1] - 2, point[0] + 2, point[1] + 2), fill=(45, 97, 196))
    image.save(path)


def render_scatter(path: str | Path, prediction_rows: list[dict[str, Any]]) -> None:
    image = Image.new("RGB", (900, 900), "white")
    draw = ImageDraw.Draw(image)
    box = (40, 40, 860, 860)
    _draw_axes(draw, box, "Reference PDV", "Reconstructed PDV", "Observed vs. Reconstructed Proxy Values")

    if prediction_rows:
        observed = [float(row["reference_pdv_proxy"]) for row in prediction_rows]
        predicted = [float(row["prediction"]) for row in prediction_rows]
        min_v = min(observed + predicted)
        max_v = max(observed + predicted)
        span = max(max_v - min_v, 1e-6)

        def _map(value_x: float, value_y: float) -> tuple[float, float]:
            x = box[0] + 60 + ((value_x - min_v) / span) * (box[2] - box[0] - 110)
            y = box[3] - 50 - ((value_y - min_v) / span) * (box[3] - box[1] - 90)
            return x, y

        diag_start = _map(min_v, min_v)
        diag_end = _map(max_v, max_v)
        draw.line((*diag_start, *diag_end), fill=(160, 160, 160), width=2)

        for value_x, value_y in zip(observed, predicted):
            x, y = _map(value_x, value_y)
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(38, 128, 235))

    image.save(path)


def render_model_comparison(path: str | Path, metrics: dict[str, Any]) -> None:
    image = Image.new("RGB", (1000, 520), "white")
    draw = ImageDraw.Draw(image)
    box = (40, 40, 960, 480)
    _draw_axes(draw, box, "Validation RMSE", "", "Validation RMSE Comparison")
    font = _font(16)

    entries = [
        ("Feature ridge", metrics["baseline_results"]["feature_only_ridge"]["metrics"]["RMSE"]),
        ("Graph ridge", metrics["baseline_results"]["graph_context_ridge"]["metrics"]["RMSE"]),
        ("Temporal graph", metrics["validation_metrics"]["RMSE"]),
    ]
    max_value = max(float(value) for _, value in entries if value is not None)
    bar_top = box[1] + 80
    bar_height = 40
    gap = 70

    for index, (label, value) in enumerate(entries):
        y = bar_top + index * gap
        width = (float(value) / max_value) * (box[2] - box[0] - 260)
        color = (180, 180, 180) if index < 2 else (45, 97, 196)
        draw.text((box[0] + 20, y + 8), label, fill=(20, 20, 20), font=font)
        draw.rectangle((box[0] + 220, y, box[0] + 220 + width, y + bar_height), fill=color)
        draw.text((box[0] + 230 + width, y + 8), f"{value:.4f}", fill=(20, 20, 20), font=font)

    image.save(path)


def render_representative_trajectories(
    path: str | Path,
    prediction_rows: list[dict[str, Any]],
    brands: list[str],
) -> None:
    image = Image.new("RGB", (1200, 900), "white")
    draw = ImageDraw.Draw(image)
    font = _font(18)
    rows_by_brand: dict[str, list[dict[str, Any]]] = {}
    for row in prediction_rows:
        rows_by_brand.setdefault(str(row["brand"]), []).append(row)

    panels = [
        (50, 40, 1150, 280),
        (50, 320, 1150, 560),
        (50, 600, 1150, 840),
    ]
    for brand, panel in zip(brands, panels):
        _draw_axes(draw, panel, "Year", "PDV proxy", f"Representative trajectory: {brand}")
        series = sorted(rows_by_brand.get(brand, []), key=lambda item: int(item["year"]))
        if not series:
            continue
        years = [int(item["year"]) for item in series]
        observed = [float(item["reference_pdv_proxy"]) for item in series]
        predicted = [float(item["prediction"]) for item in series]
        min_year, max_year = min(years), max(years)
        min_value, max_value = min(observed + predicted), max(observed + predicted)
        span_year = max(max_year - min_year, 1)
        span_value = max(max_value - min_value, 1e-6)

        def _point(year: float, value: float) -> tuple[float, float]:
            x = panel[0] + 60 + ((year - min_year) / span_year) * (panel[2] - panel[0] - 110)
            y = panel[3] - 50 - ((value - min_value) / span_value) * (panel[3] - panel[1] - 90)
            return x, y

        obs_points = [_point(year, value) for year, value in zip(years, observed)]
        pred_points = [_point(year, value) for year, value in zip(years, predicted)]
        draw.line(obs_points, fill=(120, 120, 120), width=3)
        draw.line(pred_points, fill=(45, 97, 196), width=3)
        draw.text((panel[2] - 240, panel[1] + 18), "Gray: reference", fill=(120, 120, 120), font=font)
        draw.text((panel[2] - 240, panel[1] + 40), "Blue: reconstructed", fill=(45, 97, 196), font=font)
        for point in obs_points:
            draw.ellipse((point[0] - 3, point[1] - 3, point[0] + 3, point[1] + 3), fill=(120, 120, 120))
        for point in pred_points:
            draw.ellipse((point[0] - 3, point[1] - 3, point[0] + 3, point[1] + 3), fill=(45, 97, 196))
    image.save(path)
