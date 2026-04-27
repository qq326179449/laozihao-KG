# 北京老字号时序建模工程说明

这是一个可直接运行的工程包，用于对北京老字号品牌数据进行时序重构建模，并输出模型结果、预测表和可视化图。

## 适合谁用

这个仓库适合：

- 想直接复现当前实验结果的人
- 想在现有数据上重新训练模型的人
- 想查看数据结构、编码方式和输出结果的人

## 仓库内容

- `main.py`：主程序入口
- `data_pipeline.py`：数据读取、特征编码、掩码处理、图结构构建
- `numpy_backend.py`：无 `torch` 环境下的可运行后端
- `baseline_models.py`：基线模型
- `tt.py`：兼容入口
- `data_dictionary.md`：字段和编码规则说明
- `benchmark_brands_2025.txt`：默认 41 个品牌的基准名单
- `outputs/final_run/`：已打包的最终结果
- `{year}/{year}nodes.csv`：逐年节点数据
- `{year}/{year}edges.csv`：逐年属性数据

## 环境要求

- Python 3.10 及以上

安装依赖：

```bash
pip install -r requirements.txt
```

如果本地没有安装 `torch`，程序会自动使用 `numpy` 回退后端，仍然可以完整运行并生成结果。

## 快速开始

### 1. 检查数据

```bash
python main.py --mode audit
```

运行后会输出数据概况，并生成：

- `outputs/audit/data_audit.json`

### 2. 运行默认实验

```bash
python main.py --mode train --output-dir outputs/final_run
```

### 3. 使用全部 42 个品牌运行

默认情况下，程序使用 `benchmark_brands_2025.txt` 中定义的 41 个品牌。

如果你想把原始数据中的 42 个品牌全部纳入运行：

```bash
python main.py --mode train --include-all-brands --output-dir outputs/full_union_run
```

## 输出文件说明

运行完成后，输出目录中会包含：

- `data_audit.json`：数据概况
- `metrics.json`：训练和验证指标
- `training_history.csv`：训练或搜索过程记录
- `predictions.csv`：逐品牌逐年份预测结果
- `loss_curve.png`：过程曲线图
- `prediction_scatter.png`：预测散点图
- `model_comparison.png`：模型对比图
- `representative_trajectories.png`：代表性品牌轨迹图

如果使用的是 `numpy` 回退后端，还会生成：

- `egcu_h_numpy_fallback_model.npz`

如果使用的是 `torch` 后端，会生成对应的 `.pt` 模型文件。

## 当前打包结果

仓库中已经附带一份可直接查看的结果目录：

- `outputs/final_run/`

其中包含当前版本的模型输出、指标文件和图像结果。

## 数据说明

- 默认 benchmark 为 41 个品牌
- 原始年份文件夹中的唯一品牌总数为 42 个
- 缺失年份观测会自动用掩码处理，不会被直接当成有效标签参与计算

更详细的数据字段说明见：

- `data_dictionary.md`

## 使用建议

- 如果只是查看结果，直接打开 `outputs/final_run/`
- 如果只是检查数据，运行 `python main.py --mode audit`
- 如果要重新训练，建议单独指定新的 `--output-dir`

例如：

```bash
python main.py --mode train --output-dir outputs/my_run
```

## 上传 GitHub 时建议保留

- 所有年份数据文件夹
- `main.py`
- `data_pipeline.py`
- `numpy_backend.py`
- `baseline_models.py`
- `tt.py`
- `requirements.txt`
- `data_dictionary.md`
- `benchmark_brands_2025.txt`
- `.gitignore`
- `outputs/final_run/`

## 不建议作为正式结果使用的内容

如果仓库里还有早期单独保存的旧模型、旧图片或临时实验文件，不建议作为正式结果引用。正式结果请以 `outputs/final_run/` 中的内容为准。
