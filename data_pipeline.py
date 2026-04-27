from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

NAME_COL = "老字号名称"
TARGET_COL = "综合繁荣度原始分"
INDUSTRY_COL = "所属行业"
INFLUENCE_COL = "影响力水平"
INHERITOR_COL = "传承人"
STATUS_COL = "存续状态"
STORE_COUNT_COL = "店铺数量"

STATUS_CATEGORIES = [
    "operating",
    "transformed_or_collective",
    "suspended_or_declining",
    "unknown_or_unobserved",
]
INHERITOR_CATEGORIES = [
    "collective_stewardship",
    "family_lineage",
    "named_individual",
    "unknown",
]
INFLUENCE_CATEGORIES = [
    "national_recognition",
    "court_or_elite_patronage",
    "urban_market_reputation",
    "other_or_unspecified",
]
INDUSTRY_CATEGORIES = [
    "medicine_and_health",
    "mainstream_dining",
    "halal_food",
    "specialty_food",
    "beverage_and_tea",
    "apparel_and_textiles",
    "craft_and_culture",
    "household_and_other",
]


@dataclass
class TemporalSnapshot:
    year: int
    features: np.ndarray
    labels: np.ndarray
    label_mask: np.ndarray
    adjacency: np.ndarray
    observed_brands: list[str]
    edge_count: int


@dataclass
class TemporalDataset:
    snapshots: list[TemporalSnapshot]
    benchmark_brands: list[str]
    benchmark_year: int
    raw_brand_union: list[str]
    feature_names: list[str]


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "<na>"}:
        return ""
    return text


def _contains_any(text: str, keywords: list[str]) -> bool:
    return any(keyword in text for keyword in keywords)


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def parse_store_count(value: Any) -> float:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 0.0
    if isinstance(value, (int, float)):
        return max(float(value), 0.0)

    text = _text(value)
    if not text:
        return 0.0

    digits = [int(chunk) for chunk in re.findall(r"\d+", text)]
    if digits:
        return float(sum(digits))
    return 1.0


def bucket_status(value: Any) -> str:
    text = _text(value)
    if not text:
        return "unknown_or_unobserved"
    if _contains_any(text, ["存续", "营业", "经营", "在营", "恢复", "延续"]):
        return "operating"
    if _contains_any(text, ["改制", "国营", "集体", "公私合营", "合作社", "托管"]):
        return "transformed_or_collective"
    if _contains_any(text, ["停业", "歇业", "中断", "衰落", "关闭", "停办", "终止"]):
        return "suspended_or_declining"
    return "unknown_or_unobserved"


def bucket_inheritor(value: Any) -> str:
    text = _text(value)
    if not text:
        return "unknown"
    if _contains_any(text, ["集体", "公司", "管理", "经营", "团队", "委员会", "厂", "字号"]):
        return "collective_stewardship"
    if _contains_any(
        text,
        ["传人", "第", "代", "之子", "之孙", "玄孙", "后人", "世孙", "家族", "曾孙", "嫡传"],
    ):
        return "family_lineage"
    return "named_individual"


def bucket_influence(value: Any) -> str:
    text = _text(value)
    if not text:
        return "other_or_unspecified"
    if _contains_any(text, ["中华老字号", "国家级", "全国", "非物质文化遗产", "国家", "非遗"]):
        return "national_recognition"
    if _contains_any(text, ["宫廷", "御", "贡", "内务府", "皇家", "王府"]):
        return "court_or_elite_patronage"
    if _contains_any(
        text,
        ["京城", "前门", "西单", "王府井", "名店", "八大楼", "龙头", "知名", "聚集地", "常光顾", "首选"],
    ):
        return "urban_market_reputation"
    return "other_or_unspecified"


def bucket_industry(value: Any) -> str:
    text = _text(value)
    if _contains_any(text, ["中医药", "医药", "养生", "药"]):
        return "medicine_and_health"
    if "清真" in text:
        return "halal_food"
    if _contains_any(text, ["餐饮", "鲁菜", "烤鸭", "酒馆", "海鲜", "满族风味"]):
        return "mainstream_dining"
    if _contains_any(text, ["糕点", "熟食", "食品", "酱菜", "调味"]):
        return "specialty_food"
    if _contains_any(text, ["茶", "酒", "饮品", "蜜饯"]):
        return "beverage_and_tea"
    if _contains_any(text, ["鞋", "帽", "丝绸", "纺织", "服装", "皮货"]):
        return "apparel_and_textiles"
    if _contains_any(text, ["文房", "文化用品", "眼镜", "摄影", "刻刀"]):
        return "craft_and_culture"
    return "household_and_other"


def one_hot(category: str, categories: list[str]) -> list[float]:
    return [1.0 if category == name else 0.0 for name in categories]


def feature_names() -> list[str]:
    names: list[str] = []
    names.extend(f"status__{item}" for item in STATUS_CATEGORIES)
    names.extend(f"inheritor__{item}" for item in INHERITOR_CATEGORIES)
    names.extend(f"influence__{item}" for item in INFLUENCE_CATEGORIES)
    names.extend(f"industry__{item}" for item in INDUSTRY_CATEGORIES)
    names.append("store_count__log1p")
    return names


def encode_observed_row(row: pd.Series) -> tuple[np.ndarray, dict[str, Any]]:
    status_bucket = bucket_status(row.get(STATUS_COL))
    inheritor_bucket = bucket_inheritor(row.get(INHERITOR_COL))
    influence_bucket = bucket_influence(row.get(INFLUENCE_COL))
    industry_bucket = bucket_industry(row.get(INDUSTRY_COL))
    store_feature = math.log1p(parse_store_count(row.get(STORE_COUNT_COL)))

    vector = (
        one_hot(status_bucket, STATUS_CATEGORIES)
        + one_hot(inheritor_bucket, INHERITOR_CATEGORIES)
        + one_hot(influence_bucket, INFLUENCE_CATEGORIES)
        + one_hot(industry_bucket, INDUSTRY_CATEGORIES)
        + [store_feature]
    )
    metadata = {
        "status_bucket": status_bucket,
        "inheritor_bucket": inheritor_bucket,
        "influence_bucket": influence_bucket,
        "industry_bucket": industry_bucket,
        "raw_industry": _text(row.get(INDUSTRY_COL)),
    }
    return np.asarray(vector, dtype=np.float32), metadata


def encode_missing_observation() -> tuple[np.ndarray, dict[str, Any]]:
    vector = (
        one_hot("unknown_or_unobserved", STATUS_CATEGORIES)
        + one_hot("unknown", INHERITOR_CATEGORIES)
        + one_hot("other_or_unspecified", INFLUENCE_CATEGORIES)
        + [0.0 for _ in INDUSTRY_CATEGORIES]
        + [0.0]
    )
    metadata = {
        "status_bucket": "unknown_or_unobserved",
        "inheritor_bucket": "unknown",
        "influence_bucket": "other_or_unspecified",
        "industry_bucket": None,
        "raw_industry": "",
    }
    return np.asarray(vector, dtype=np.float32), metadata


def _year_directories(base_path: Path) -> list[Path]:
    return sorted(
        [path for path in base_path.iterdir() if path.is_dir() and path.name.isdigit()],
        key=lambda item: int(item.name),
    )


def load_nodes_frame(base_path: Path, year: int) -> pd.DataFrame:
    file_path = base_path / str(year) / f"{year}nodes.csv"
    return pd.read_csv(file_path)


def load_benchmark_brands(base_path: Path, benchmark_year: int) -> list[str]:
    explicit_file = base_path / f"benchmark_brands_{benchmark_year}.txt"
    if explicit_file.exists():
        return [line.strip() for line in explicit_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    benchmark_frame = load_nodes_frame(base_path, benchmark_year)
    return benchmark_frame[NAME_COL].astype(str).drop_duplicates().tolist()


def load_temporal_dataset(
    base_path: str | Path,
    benchmark_year: int | None = None,
    include_all_brands: bool = False,
) -> TemporalDataset:
    base_path = Path(base_path)
    year_dirs = _year_directories(base_path)
    if not year_dirs:
        raise FileNotFoundError(f"No yearly directories were found under {base_path}.")

    years = [int(path.name) for path in year_dirs]
    benchmark_year = benchmark_year or years[-1]

    raw_brand_union: set[str] = set()
    nodes_by_year: dict[int, pd.DataFrame] = {}
    for year in years:
        frame = load_nodes_frame(base_path, year)
        nodes_by_year[year] = frame
        raw_brand_union.update(frame[NAME_COL].astype(str).tolist())

    if include_all_brands:
        benchmark_brands = sorted(raw_brand_union)
    else:
        benchmark_brands = load_benchmark_brands(base_path, benchmark_year)

    snapshots: list[TemporalSnapshot] = []
    for year in years:
        frame = nodes_by_year[year]
        frame = frame.copy()
        frame[NAME_COL] = frame[NAME_COL].astype(str)
        row_lookup = frame.drop_duplicates(subset=[NAME_COL]).set_index(NAME_COL)

        features: list[np.ndarray] = []
        labels: list[float] = []
        masks: list[float] = []
        observed_brands: list[str] = []
        exact_industry_groups: dict[str, list[int]] = {}

        for index, brand in enumerate(benchmark_brands):
            if brand in row_lookup.index:
                row = row_lookup.loc[brand]
                vector, metadata = encode_observed_row(row)
                label_value = safe_float(row.get(TARGET_COL), default=0.0)
                mask_value = 0.0 if pd.isna(row.get(TARGET_COL)) else 1.0
                observed_brands.append(brand)
                raw_industry = metadata["raw_industry"]
                if raw_industry:
                    exact_industry_groups.setdefault(raw_industry, []).append(index)
            else:
                vector, metadata = encode_missing_observation()
                label_value = 0.0
                mask_value = 0.0

            features.append(vector)
            labels.append(label_value)
            masks.append(mask_value)

        num_nodes = len(benchmark_brands)
        adjacency = np.eye(num_nodes, dtype=np.float32)
        for indices in exact_industry_groups.values():
            for source in indices:
                for target in indices:
                    if source != target:
                        adjacency[source, target] = 1.0

        edge_count = int(adjacency.sum() - num_nodes)
        snapshots.append(
            TemporalSnapshot(
                year=year,
                features=np.vstack(features).astype(np.float32),
                labels=np.asarray(labels, dtype=np.float32),
                label_mask=np.asarray(masks, dtype=np.float32),
                adjacency=adjacency,
                observed_brands=observed_brands,
                edge_count=edge_count,
            )
        )

    return TemporalDataset(
        snapshots=snapshots,
        benchmark_brands=benchmark_brands,
        benchmark_year=benchmark_year,
        raw_brand_union=sorted(raw_brand_union),
        feature_names=feature_names(),
    )


def summarize_dataset(dataset: TemporalDataset) -> dict[str, Any]:
    observed_by_year = {snapshot.year: int(snapshot.label_mask.sum()) for snapshot in dataset.snapshots}
    edge_counts_by_year = {snapshot.year: snapshot.edge_count for snapshot in dataset.snapshots}
    excluded = sorted(set(dataset.raw_brand_union) - set(dataset.benchmark_brands))

    return {
        "benchmark_year": dataset.benchmark_year,
        "num_snapshots": len(dataset.snapshots),
        "years": [snapshot.year for snapshot in dataset.snapshots],
        "raw_unique_brand_count": len(dataset.raw_brand_union),
        "benchmark_brand_count": len(dataset.benchmark_brands),
        "benchmark_brands": dataset.benchmark_brands,
        "excluded_raw_only_brands": excluded,
        "feature_dimension": len(dataset.feature_names),
        "feature_names": dataset.feature_names,
        "observed_brand_counts_by_year": observed_by_year,
        "edge_counts_by_year": edge_counts_by_year,
    }
