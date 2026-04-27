# 北京老字号时序建模工程说明

本工程用于对北京老字号品牌数据进行时序重构、特征编码、图结构构建、模型训练、基线比较与结果导出。工程包含 1405—2025 年的逐年品牌节点数据与属性三元组数据，可用于复现实验流程、检查数据结构，并生成预测结果与可视化图表。

> 说明：本压缩包当前主要提供代码与数据。如果包内没有 `outputs/final_run/` 目录，说明尚未附带预生成实验结果；用户可按照本文档中的命令重新生成完整输出结果。

---

## 1. 工程内容

```text
beijing_time_honored_brands/
├── main.py                         # 主程序入口
├── data_pipeline.py                # 数据读取、特征编码、掩码处理、图结构构建
├── numpy_backend.py                # 无 PyTorch 环境下的 NumPy 回退后端
├── baseline_models.py              # 基线模型与比较实验
├── tt.py                           # 兼容性入口脚本
├── requirements.txt                # 基础运行依赖
├── data_dictionary.md              # 字段说明与编码规则
├── benchmark_brands_2025.txt       # 默认 41 个基准品牌名单
├── 1405/
│   ├── 1405nodes.csv               # 1405 年节点数据
│   └── 1405edges.csv               # 1405 年属性三元组数据
├── 1425/
│   ├── 1425nodes.csv
│   └── 1425edges.csv
└── ...
```

年份范围为 1405—2025 年，时间步长为 20 年，共 32 个时间切片。

---

## 2. 数据说明

每个年份文件夹包含两个 CSV 文件：

```text
{year}nodes.csv
{year}edges.csv
```

### 2.1 `{year}nodes.csv`

节点文件是模型训练和审计的主要输入文件。每一行对应一个老字号品牌在该年份时间切片中的状态记录。

主要字段包括：

```text
老字号名称
创始年份
创始人
所属朝代
经营业务
经商理念
所属行业
影响力水平
名人到访次数
店铺数量
主要店铺位置
传承人
存续状态
综合繁荣度原始分
```

其中，`综合繁荣度原始分` 是模型预测或重构的核心目标变量之一。

### 2.2 `{year}edges.csv`

边文件为属性三元组展开形式，主要用于数据审计、人工检查和知识图谱表达。当前代码中的模型图结构主要由 `nodes.csv` 中的原始行业字段动态构建，而不是直接读取 `edges.csv` 作为邻接矩阵输入。

具体来说，当前图结构构建逻辑为：

1. 每个品牌节点默认与自身相连；
2. 属于相同行业的品牌节点之间建立连接；
3. 得到每个年份时间切片下的品牌关系图。

因此，`edges.csv` 的主要用途是辅助说明和审计品牌属性关系。如果需要改为直接基于 `edges.csv` 构建图结构，需要进一步修改 `data_pipeline.py` 中的图构建逻辑。

---

## 3. 环境要求

建议使用：

```text
Python >= 3.10
```

基础依赖建议包括：

```text
numpy>=1.24
pandas>=2.0
scikit-learn>=1.4
matplotlib>=3.7
pillow>=10.0
```

如果需要使用 PyTorch 后端，可额外安装：

```text
torch>=2.1
```

### 3.1 推荐安装方式

建议先创建独立虚拟环境：

```bash
python -m venv .venv
```

Windows：

```bash
.venv\Scripts\activate
```

macOS / Linux：

```bash
source .venv/bin/activate
```

安装基础依赖：

```bash
pip install -r requirements.txt
```

如果需要安装 PyTorch，请根据本机 CUDA 或 CPU 环境安装相应版本。CPU 版本可参考：

```bash
pip install torch
```

> 注意：如果 `requirements.txt` 中没有 `pillow`，请手动补充 `pillow>=10.0`，否则运行 `numpy_backend.py` 中的图像导出相关函数时可能报错。

---

## 4. 快速运行

### 4.1 数据审计

用于检查品牌数量、时间切片数量、基准品牌名单、特征维度等信息：

```bash
python main.py --mode audit
```

典型审计结果包括：

```text
raw_unique_brand_count: 42
benchmark_brand_count: 41
feature_dimension: 21
num_snapshots: 32
benchmark_year: 2025
```

其中，`raw_unique_brand_count` 表示原始数据中出现过的唯一品牌数量；`benchmark_brand_count` 表示用于默认实验的 2025 年基准品牌数量。

### 4.2 模型训练与结果生成

如果希望重新生成实验结果，可运行：

```bash
python main.py --mode train --output-dir outputs/final_run
```

运行完成后，通常会在 `outputs/final_run/` 下生成：

```text
data_audit.json
metrics.json
predictions.csv
training_history.csv
loss_curve.png
prediction_scatter.png
model_comparison.png
representative_trajectories.png
```

如果压缩包中没有 `outputs/final_run/`，请使用上述命令自行生成。

---

## 5. 输出文件说明

### 5.1 `data_audit.json`

记录数据审计结果，包括品牌数量、时间切片数量、特征维度、排除品牌等。

### 5.2 `metrics.json`

记录模型评估指标，例如误差、拟合程度或基线比较结果。具体字段以实际代码输出为准。

### 5.3 `predictions.csv`

记录模型对品牌繁荣度或相关目标变量的预测结果，可用于后续统计分析、论文表格整理或可视化。

### 5.4 `training_history.csv`

记录训练过程中的损失变化或其他中间指标，可用于检查模型是否收敛。

### 5.5 可视化图像

常见图像包括：

```text
loss_curve.png                  # 损失曲线
prediction_scatter.png           # 预测值与真实值散点图
model_comparison.png             # 模型比较图
representative_trajectories.png  # 代表性品牌轨迹图
```

---

## 6. 重要实现说明

### 6.1 品牌基准名单

默认实验使用 `benchmark_brands_2025.txt` 中的 41 个品牌作为基准品牌集合。原始数据中可能包含更多品牌，审计程序会报告未纳入基准名单的品牌。

例如，若审计结果中出现：

```text
excluded_raw_only_brands: ["一得阁"]
```

表示该品牌存在于原始数据中，但未被纳入当前默认基准品牌集合。

### 6.2 缺失值处理

不同年份中，部分品牌可能尚未创立、已经消亡，或部分属性缺失。工程通过时间切片和掩码机制处理这些情况。具体规则请参考：

```text
data_pipeline.py
data_dictionary.md
```

### 6.3 图结构构建

当前图结构不是直接从 `{year}edges.csv` 中读取，而是由 `nodes.csv` 的行业字段生成。相同行业品牌之间建立连接，并保留自连接。

这种做法的优点是图结构稳定、可复现、与品牌行业属性直接对应；缺点是暂时没有充分利用 `edges.csv` 中更细粒度的属性三元组关系。

### 6.4 后端选择

当前工程设计为：

1. 如果本地安装了 PyTorch，则可使用 PyTorch 相关模型；
2. 如果没有安装 PyTorch，则可使用 `numpy_backend.py` 中的轻量后端；
3. 不同后端的结果可能存在差异。

为了保证论文复现的一致性，建议在正式发布版本中进一步增加如下参数：

```bash
python main.py --mode train --backend numpy
python main.py --mode train --backend torch
python main.py --mode train --backend auto
```

如果当前版本尚未实现 `--backend` 参数，请以代码默认逻辑为准。

---

## 7. 推荐复现流程

建议按以下顺序复现实验：

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 审计数据
python main.py --mode audit

# 3. 运行训练并生成输出
python main.py --mode train --output-dir outputs/final_run

# 4. 查看结果
# 打开 outputs/final_run/ 中的 metrics.json、predictions.csv 和图像文件
```

如果训练过程报错，请优先检查：

1. Python 版本是否为 3.10 及以上；
2. `pillow` 是否已安装；
3. 当前工作目录是否为工程根目录；
4. 年份文件夹是否完整；
5. `benchmark_brands_2025.txt` 是否存在；
6. `requirements.txt` 中依赖是否全部安装成功。

---

## 8. 常见问题

### Q1：为什么压缩包里没有 `outputs/final_run/`？

这说明当前包只包含代码与数据，没有附带预生成结果。请运行：

```bash
python main.py --mode train --output-dir outputs/final_run
```

运行完成后即可生成结果目录。

### Q2：为什么 `edges.csv` 没有被模型直接使用？

当前版本将 `edges.csv` 作为属性三元组展开文件，主要用于数据审计和知识图谱表达。模型实际使用的邻接关系由品牌行业字段动态生成。如果研究目标需要利用更复杂的属性关系，可以在后续版本中改为读取 `edges.csv` 构建多关系图或异构图。

### Q3：为什么原始品牌数是 42，但基准品牌数是 41？

因为当前实验以 `benchmark_brands_2025.txt` 中的品牌名单为基准集合。部分出现在原始数据中的品牌可能未被纳入默认实验集合。具体排除项可通过 `python main.py --mode audit` 查看。

### Q4：没有安装 PyTorch 能不能运行？

理论上可以使用 NumPy 回退后端运行部分流程。但如果 `requirements.txt` 强制安装了 `torch`，则会默认要求 PyTorch 环境。为了避免歧义，建议将基础依赖和 PyTorch 依赖分开管理。

### Q5：运行时报 `No module named PIL` 怎么办？

安装 Pillow：

```bash
pip install pillow
```

并建议在 `requirements.txt` 中加入：

```text
pillow>=10.0
```

---

## 9. 发布前检查清单

正式提交或上传补充材料前，建议检查以下项目：

- [ ] `README.md` 中描述的目录和实际压缩包内容一致；
- [ ] `requirements.txt` 包含 `pillow>=10.0`；
- [ ] 如果 README 声称包含 `outputs/final_run/`，则压缩包内确实包含该目录；
- [ ] 如果不附带结果，应明确说明需要用户自行运行训练命令；
- [ ] 年份文件夹完整，覆盖 1405—2025 年；
- [ ] 每个年份文件夹均包含 `{year}nodes.csv` 和 `{year}edges.csv`；
- [ ] `benchmark_brands_2025.txt` 存在且编码正常；
- [ ] `python main.py --mode audit` 可以正常运行；
- [ ] `python main.py --mode train --output-dir outputs/final_run` 可以正常运行；
- [ ] 压缩包内部路径使用标准 `/` 分隔符，而不是 Windows 反斜杠 `\`；
- [ ] 不包含本地绝对路径、个人隐私信息、临时缓存文件或无关系统文件。

---

## 10. 建议引用说明

如果本工程作为论文补充材料发布，可在论文或补充材料中说明：

```text
The supplementary package contains the source code, temporal brand data, data dictionary, benchmark brand list, and scripts for data auditing, model training, baseline comparison, and result visualization. The generated outputs can be reproduced by running the training command provided in README.md.
```

中文说明可写为：

```text
本补充材料包包含源代码、时序品牌数据、字段说明、基准品牌名单，以及用于数据审计、模型训练、基线比较和结果可视化的脚本。用户可根据 README.md 中的运行命令重新生成实验输出结果。
```

---

## 11. 版本说明

当前版本为代码与数据整理版，重点保证数据结构清晰、实验流程可检查、核心脚本可复现。后续版本可进一步补充：

1. 固定随机种子；
2. 明确后端选择参数；
3. 增加 `requirements-torch.txt`；
4. 增加 `LICENSE`；
5. 增加示例输出目录；
6. 增加更详细的模型参数说明；
7. 增加基于 `edges.csv` 的多关系图建模版本。
