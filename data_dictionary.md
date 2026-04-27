# Data Dictionary and Encoding Notes

This document records how the public engineering package operationalizes the revised manuscript's methodological framing.

## 1. Corpus Scope

### Raw archive

The yearly folders contain two files per time slice:

- `{year}nodes.csv`: one row per observed brand in that year
- `{year}edges.csv`: attribute triples in the form `(名称, 内容, 列名称, 年份)`

### Benchmark set

The raw archive contains 42 unique brand names across all years. The manuscript benchmark uses 41 brands, fixed by the 2025 benchmark-year roster listed in `benchmark_brands_2025.txt`. This keeps the released code aligned with the paper's reported case study.

The additional archive-only brand is:

- `一得阁`

It appears only once in the current raw archive and is excluded from the default benchmark for comparability, though users can include it via `--include-all-brands`.

## 2. Raw Node Columns

The loader expects the following columns in each yearly `nodes.csv` file:

- `老字号名称`
- `创始年份`
- `创始人`
- `所属朝代`
- `经营业务`
- `经商理念`
- `所属行业`
- `影响力水平`
- `名人到访次数`
- `店铺数量`
- `主要店铺位置`
- `传承人`
- `存续状态`
- `综合繁荣度原始分`

The model uses only a reduced subset of these fields as direct inputs.

## 3. Weak Label

`综合繁荣度原始分` is treated in code as `pdv_proxy`, a weak supervisory signal derived from the broader expert-defined AHP framework. It is **not** treated as an independently observed historical truth.

## 4. Model Inputs

The released code uses the 21-dimensional reduced feature design described in the revised paper:

### 4.1 Survival Status (4 dimensions)

Buckets:

1. `operating`
2. `transformed_or_collective`
3. `suspended_or_declining`
4. `unknown_or_unobserved`

Current data are dominated by `存续`, but the encoder keeps all four states so the public package can handle future extensions without changing tensor shape.

### 4.2 Inheritor (4 dimensions)

Buckets:

1. `collective_stewardship`
2. `family_lineage`
3. `named_individual`
4. `unknown`

Examples:

- `集体管理` -> `collective_stewardship`
- `王氏传人`, `第十五代`, `玄孙` -> `family_lineage`
- a personal name without lineage markers -> `named_individual`

### 4.3 Influence Level (4 dimensions)

Buckets:

1. `national_recognition`
2. `court_or_elite_patronage`
3. `urban_market_reputation`
4. `other_or_unspecified`

This converts highly heterogeneous historical descriptions into a stable reduced representation while preserving interpretive differences relevant to symbolic legitimacy.

### 4.4 Industry (8 dimensions)

Buckets:

1. `medicine_and_health`
2. `mainstream_dining`
3. `halal_food`
4. `specialty_food`
5. `beverage_and_tea`
6. `apparel_and_textiles`
7. `craft_and_culture`
8. `household_and_other`

The model uses these 8 buckets for node features, while same-industry graph edges are constructed from the more specific raw industry strings to avoid over-connecting unrelated brands.

### 4.5 Number of Stores (1 dimension)

`店铺数量` is parsed conservatively:

- exact numbers are extracted from strings such as `15家` or `150家连锁店`
- composite strings such as `1家+1处加工坊` sum their numeric parts
- non-numeric but non-empty strings default to `1`
- missing values default to `0`

The released feature is `log1p(store_count)`.

## 5. Missing Historical Observations

If a benchmark brand is not observed in a given historical snapshot:

- the label mask is set to 0
- the PDV proxy is excluded from loss and metric computation for that time slice
- status is encoded as `unknown_or_unobserved`
- inheritor is encoded as `unknown`
- influence defaults to `other_or_unspecified`
- industry receives an all-zero vector
- store count is set to 0

This avoids treating absent historical observations as genuine zero-prosperity evidence.

## 6. Graph Construction

Each yearly snapshot is converted into a brand-level graph with:

- self-loops for all benchmark brands
- bidirectional edges between brands sharing the same raw `所属行业` string in that year

The package therefore preserves the manuscript's within-domain edge-enhancement logic while keeping the graph simple enough for transparent auditing.

## 7. Provenance and Public Release

The current raw CSVs do not yet contain per-cell provenance tags. The engineering package is prepared for public release in two ways:

1. the benchmark roster, feature rules, and graph-building logic are fully explicit
2. the code can be extended to ingest future provenance columns without altering the public benchmark shape

When the repository is released, provenance notes for restricted archival materials should be documented alongside the processed benchmark tables.
