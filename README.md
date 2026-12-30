<div align="center">

# 基于多变量与滞后特征的极端降水识别及高维特征对比分析

**京津冀三站 Open-Meteo 历史天气 API 多源日尺度数据的时序机器学习实验（2014–2023）**

用公开气象日数据，根据前期气象条件识别当天是否发生极端降水，并系统比较不同模型、特征组合、特征选择与 PCA 降维的效果。

</div>

---

## 0. 项目速览

| 项目 | 内容 |
| --- | --- |
| 研究区域 | 北京、天津、石家庄（京津冀平原三站；Open-Meteo 多源网格点：ERA5/ERA5-Land/IFS） |
| 时间范围 | 2014-01-01 至 2023-12-31，日尺度，10 年 |
| 样本规模 | 原始 10,956 站点-日；剔除预热后 10,935 行；56 个工程特征（建模表共 67 列） |
| 标签 | 站点日降水 ≥ 训练期 95% 分位（北京 8.90、天津 9.20、石家庄 7.82 mm）；588 个极端事件（5.38%） |
| 特征工程 | F1=16（前 1 日基础）、F2=28（+lag2/3）、F3=56（+滚动/变化/交互/日历）；严格只用 t-1 及更早气象信息 |
| 模型 | 逻辑回归、随机森林、RBF-SVM、XGBoost；5 个随机种子 |
| 验证 | 按日期 70/15/15 划分；验证集 F1 选阈值，测试集仅最终评价；训练期 4 折扩展窗口 CV 补充 |
| 主指标 | PR-AUC（average precision）、F1、Recall、Precision、ROC-AUC、FNR/FPR |
| 复现性 | 固定种子 42/2024/7/123/2025；原始数据与响应已保存；脚本 00→09；pytest 测试 |

> **数据快照**：原始数据下载于 2026-12-30（UTC 时间与 SHA256 见 [`data/raw/download_log.json`](data/raw/download_log.json)）。完整实验协议见 [`docs/experiment_protocol.md`](docs/experiment_protocol.md)。

---

## 1. 项目目标

本项目建立“**用前 1–3 日气象条件识别当天极端降水**”的二分类任务，并回答四个研究问题：

1. **RQ1**：前期气象特征能否识别极端降水？
2. **RQ2**：增加滞后特征（F1 → F2）是否真的有帮助？
3. **RQ3**：加入滑动统计、变化、交互与日历特征后（F2 → F3），高维是否造成过拟合或稳定性下降？
4. **RQ4**：特征选择（Top-k）或 PCA 降维能否提高性能与稳定性？

围绕这四个问题，项目还系统检查：

- 类别不平衡处理（无权重、类别权重、验证集选阈值、训练集内随机过采样）对精确率/召回率权衡的影响；
- 标签阈值从 90% 到 95% 再到 99% 分位的敏感性；
- 站点与季节差异、2023 年“23·7”极端过程的影响；
- 过拟合（训练–测试差距）、多次随机种子稳定性、验证集与测试集的不一致；
- 可解释性（验证集置换重要性）与统计不确定性（bootstrap 置信区间、扩展窗口 CV）。

**第一版定位**：不追求高准确率，而追求实验设计合理、结果可复现、分析诚实。已完成可运行的数据管线、60 次主实验拟合、80 次特征选择拟合、80 次 PCA 拟合、100 次不平衡拟合、60 次阈值敏感性拟合与 48 次 CV 拟合，以及图表、测试、notebook 和报告。

---

## 2. 数据来源

### 2.1 数据集

- **来源**：[Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)（免费、公开、无需 API Key）。按官方文档，Historical API 默认采用多源再分析/模式产品的最佳匹配，可能包括 **ERA5（0.25°，再分析）、ERA5-Land（0.1°，再分析）与 ECMWF IFS（9 km，2017 年起，模式产品）**等来源；本项目请求**未固定 `models` 参数**，获取的是 API 默认多源日尺度数据，**不能称为“单一 ERA5 产品”，也不能把逐日数值归因于单一产品**。所有来源均为网格产品，不是站点实测（Hersbach et al., 2020）。
- **下载日期**：2026-12-30；原始响应 JSON 保存在 `data/raw/api_responses/`，合并表为 `data/raw/weather_raw.csv`（10,956 行 × 21 列），下载元数据与 SHA256 见 `data/raw/download_log.json`。
- **站点**（请求坐标 → API 返回网格点）：
  - 北京：39.9042°N, 116.4074°E → 39.89°N, 116.36°E，网格高程 47 m；
  - 天津：39.0842°N, 117.2009°E → 39.12°N, 117.20°E，网格高程 2 m；
  - 石家庄：38.0428°N, 114.5149°E → 38.07°N, 114.47°E，网格高程 75 m。
- **15 个逐日变量**：平均/最高/最低气温、平均相对湿度、露点温度、海平面气压、平均风速、最大阵风、主导风向、日降水量、短波辐射总量、参考蒸散量、日照时数、平均云量、降水时数。
- **单位统一**：清洗阶段将风速/阵风由 km/h 转为 m/s，日照由 s 转为 h；其余保持 °C、%、hPa、mm、MJ/m²。

### 2.2 数据性质与使用边界

> **重要**：本项目使用 Open-Meteo Historical Weather API 默认多源再分析/模式日尺度数据（ERA5/ERA5-Land 再分析与 ECMWF IFS 等，未固定 `models`），**不是“单一 ERA5 产品”，不是气象站实测，也不是小时级观测**。多源默认最佳匹配与网格平均会平滑/扰动局地强对流和地形效应，不同来源的日值可能明显不同；默认匹配规则也可能随 API 更新而变化。三站均位于京津冀平原，不能代表山区、沿海或全国其他区域。

**来源敏感性实测**：北京 2023-07-29 至 07-31 的默认日降水为 26.2、55.8、76.6 mm，显式指定 `models=era5` 时为 22.3、79.9、76.3 mm，ERA5-Land 则无降水。这直接说明默认数据并非单一 ERA5 产品，换用不同来源会改变关键日值；因此本项目的 2023 年“23·7”相关数字与测试指标应与该数据来源绑定理解，不能直接外推到 ERA5 或站点观测。

数据许可与引用：Open-Meteo 官方 Licence 页面（<https://open-meteo.com/en/licence>）说明 API 数据采用 **CC BY 4.0** 许可、免费用于非商业用途；其底层 ERA5/ERA5-Land 等数据还应遵循 Copernicus/ECMWF 的署名要求。使用或转发本项目数据时请保留来源、下载日期、未固定 `models` 的多源说明与许可说明。

重新下载数据（可选；仓库已包含原始数据，脚本默认复用缓存）：

```powershell
python src/00_download_data.py --force
```

---

## 3. 目录结构

```text
extreme-rainfall-ml/
├── README.md
├── requirements.txt
├── config.yaml
├── run_all.ps1                     # 一键运行 00→09 与 pytest，并写入 docs/run_log.txt（Windows PowerShell）
├── data/
│   ├── raw/
│   │   ├── weather_raw.csv
│   │   ├── stations_metadata.csv
│   │   ├── download_log.json
│   │   └── api_responses/{beijing,tianjin,shijiazhuang}.json
│   └── processed/
│       ├── clean_data.csv
│       ├── features.csv
│       └── modeling_dataset.csv
├── src/
│   ├── 00_download_data.py         # Open-Meteo 下载 + 原始响应存档
│   ├── 01_check_data.py            # 数据质量检查与变量分布图
│   ├── 02_clean_data.py            # 去重、单位、网格、物理校验、因果填充
│   ├── 03_make_features.py         # F1/F2/F3 因果特征
│   ├── 04_make_labels.py           # q90/q95/q99 标签、阈值、时间划分
│   ├── 05_train_models.py          # E1 模型×特征组、5 seeds、阈值选择
│   ├── 06_feature_analysis.py      # E2–E7：选择/PCA/不平衡/敏感性/CV/解释
│   ├── 07_make_figures.py          # 全部图表
│   ├── 08_make_report.py           # HTML→PDF 报告生成
│   ├── 09_make_run_screenshot.py   # 由真实运行日志渲染 docs/run_screenshot.png
│   ├── run_pipeline.py             # Python 端到端驱动（UTF-8 日志、pytest、截图刷新）
│   ├── common.py / features.py / modeling_utils.py / plotting.py
├── notebooks/
│   ├── exploratory_analysis.ipynb  # 已执行的 EDA 与结果概览
│   └── build_notebook.py           # notebook 生成/执行脚本
├── figures/                        # 全部 PNG 图表 + figure_manifest.json
├── results/                        # 全部实验 CSV/JSON（勿手改）
├── tests/
│   ├── conftest.py
│   ├── test_data.py                # 数据、特征因果性、标签与划分
│   ├── test_leakage.py             # 测试集/验证集/过采样泄漏边界
│   ├── test_experiments.py         # E1–E6 结果 schema 与一致性
│   ├── test_highdim.py             # 高维/敏感性/解释结果
│   ├── test_independent_recompute.py # 独立复算主配置等关键指标
│   └── test_artifacts.py           # 图表、notebook、README、报告 PDF
├── report/
│   └── report.css                  # 报告版式（供 08 使用）
└── docs/
    ├── project_report.pdf          # 中文项目报告（最终交付）
    ├── project_report.html         # 报告 HTML 版
    ├── experiment_protocol.md      # 预注册实验协议与字段约定
    ├── verification.md             # 独立验证与泄漏审计记录
    ├── run_screenshot.png          # 由真实运行日志渲染的运行截图
    └── run_log.txt                 # 端到端复跑日志
```

---

## 4. 运行环境与安装

**测试环境**：Windows 11，Python 3.13.3；numpy 2.5.0、pandas 3.0.5、scikit-learn 1.9.1、scipy 1.18.1、xgboost 3.5.0、matplotlib 3.11.0、PyYAML 6.0.5、PyMuPDF 2.3、pytest 9.2.0。完整固定版本见 [`requirements.txt`](requirements.txt)。

```powershell
# 1) 创建并激活虚拟环境（Windows PowerShell）
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2) 安装依赖
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3) 验证安装
python -c "import sklearn, xgboost, pandas, numpy, matplotlib; print('environment ok')"
```

macOS / Linux：`python3 -m venv .venv && source .venv/bin/activate`，其余命令相同。若 PowerShell 执行策略阻止激活，可直接使用 `.venv\Scripts\python.exe` 运行全部脚本。

**报告生成额外依赖**：`src/08_make_report.py` 调用本机 Chrome 或 Edge 无头打印（Windows 默认路径已自动探测），并用 PyMuPDF 写入页眉、页脚与书签；不使用浏览器时，其余 00–07 脚本、图表与测试均不受影响。

---

## 5. 运行顺序

在项目根目录依次执行：

```powershell
python src/00_download_data.py      # 复用 data/raw 缓存；--force 重新下载
python src/01_check_data.py
python src/02_clean_data.py
python src/03_make_features.py
python src/04_make_labels.py
python src/05_train_models.py
python src/06_feature_analysis.py
python src/07_make_figures.py
python src/08_make_report.py        # 生成 docs/project_report.pdf
python src/09_make_run_screenshot.py  # 由真实运行日志渲染 docs/run_screenshot.png
pytest -q
```

或一键执行（在项目根目录，`run_all.ps1` 调用 `src/run_pipeline.py`，依次运行 00→09、执行 pytest，并在 pytest 后自动刷新截图；完整 UTF-8 日志写入 `docs/run_log.txt`）：

```powershell
powershell -ExecutionPolicy Bypass -File run_all.ps1
```

| 步骤 | 作用 | 主要产物 | 预计耗时（本机） |
| --- | --- | --- | --- |
| 00 | 下载/缓存三站 10 年 Open-Meteo 多源日数据 | `data/raw/*`、`download_log.json` | 首次约 20–60 s（受 API 限流影响）；缓存后 <1 s |
| 01 | 数据质量检查 | `results/data_statistics.csv`、`figures/variable_distribution.png` | <5 s |
| 02 | 清洗与因果缺失处理 | `data/processed/clean_data.csv`、`cleaning_report.json` | <5 s |
| 03 | 特征工程 | `data/processed/features.csv`、`feature_summary.csv` | <5 s |
| 04 | 阈值、标签与时间划分 | `data/processed/modeling_dataset.csv`、`label_statistics.csv` | <5 s |
| 05 | E1 主实验（60 次拟合） | `model_comparison.csv`、`feature_comparison.csv` 等 | 约 2 分钟（本次 119.8 s） |
| 06 | E2–E7 高维与误差分析（368 次拟合 + 分析） | 选择/PCA/不平衡/敏感性/CV/解释结果 | 约 13 分钟（本次 777.8 s） |
| 07 | 全部图表 | `figures/*.png`、`figure_manifest.json` | 约 20–60 s |
| 08 | 报告 HTML → PDF | `docs/project_report.pdf`、`docs/project_report.html` | 约 10–20 s |
| 09 | 由真实运行日志渲染运行截图（pytest 后驱动自动刷新，纳入测试结果） | `docs/run_screenshot.png` | 约 5 s × 2 |
| — | pytest 测试 | 测试结果 | 约 10–30 s |

> 最终全量复跑 `run_all.ps1`（含 00→09、pytest 与截图刷新）实测 **951.8 s（约 15.9 分钟）**：E1 119.8 s；E2–E7 合计 777.8 s（E2 157.2 s、E3 144.9 s、E4 314.3 s、E5 116.9 s、E6 35.7 s、E7 8.4 s）；pytest 48 passed in 15.88 s。具体随机器性能与 Chrome/字体环境变化；完整日志见 [`docs/run_log.txt`](docs/run_log.txt)，分段耗时记录在 `results/experiment_log.json`。

---

## 6. 实验设计摘要

### 6.1 标签与时间划分

- **主标签**：对每个站点，`label = 1[当天降水量 ≥ 训练期该站日降水量 95% 分位]`；训练期阈值仅由 2014-01-01 至 2020-12-31 计算，固定后应用于全期。q90、q99 标签同理，用于敏感性分析。
- **口径说明**：这是项目自定义的相对极端口径（前 5% 降水日，阈值 7.82–9.20 mm），**不等同于气象业务极端事件标准**；全部 588 个极端事件的中位日降水量为 15.8 mm，达到 24 小时 50 mm 暴雨量级的仅 39 个（6.6%）。
- **时间划分**：训练集 2014-01-08 至 2020-12-31（7,650 行 / 388 正例）；验证集 2021-01-01 至 2022-06-30（1,638 行 / 99 正例）；测试集 2022-07-01 至 2023-12-31（1,647 行 / 101 正例）。按日期切分，同日三站落在同一集合；验证集选阈值，测试集只用于最终评价。

### 6.2 特征组

| 特征组 | 维数 | 内容 |
| --- | --- | --- |
| F1 基础 | 16 | 前 1 日气温（均/高/低/温差）、湿度、露点、气压、风速、阵风、风向 sin/cos、降水、短波辐射、参考蒸散、日照、云量 |
| F2 基础+滞后 | 28 | F1 + 均温、湿度、气压、风速、降水、云量的 lag2/lag3（6 × 2） |
| F3 全特征 | 56 | F2 + 6 项降水滚动统计、7 项滑动均值、6 项变化/温度露点差、3 项交互、6 项日历特征（3/5/7 日窗口；先 shift 再 rolling/diff） |

**因果约束**：所有输入特征只使用第 t-1 日及更早的气象观测；日历特征由日期 t 决定（事前已知）；当天降水只用于定义标签，不作为输入。标准化、特征选择与 PCA 只在训练集（或 CV 训练折）上拟合；随机过采样只在训练集内部进行。

### 6.3 模型与评价

- 逻辑回归（C=1.0，lbfgs，class_weight=balanced，StandardScaler）；
- 随机森林（300 棵树，min_samples_leaf=5，max_features=sqrt，class_weight=balanced_subsample）；
- RBF-SVM（C=1.0，gamma=scale，probability=True，class_weight=balanced，StandardScaler）；
- XGBoost（300 棵树，learning_rate=0.05，max_depth=4，subsample=0.9，colsample_bytree=0.9，reg_lambda=1.0，scale_pos_weight=n_neg/n_pos）。
- 评价：Accuracy、Precision、Recall、F1、ROC-AUC、PR-AUC、FNR、FPR；主指标 PR-AUC，同时报告验证集 F1 最优阈值与 0.5 默认阈值；重复 5 个随机种子。
- 完整定义与字段：见 [`docs/experiment_protocol.md`](docs/experiment_protocol.md) 与 [`config.yaml`](config.yaml)。

---

<!-- MAIN_RESULTS_START -->
## 7. 主要结果

> 全部数字来自 `results/` 实际输出；完整表格、图与讨论见 [`docs/project_report.pdf`](docs/project_report.pdf)。测试集只在最终评价时读取；主配置按**验证集 PR-AUC 均值**预先选定，未用测试集改选。

### 7.1 四个研究问题的直接回答

1. **RQ1：前期气象特征能识别极端降水，但精确率有限。** 按验证集选出的主配置为**逻辑回归 + F2**：测试 PR-AUC **0.375**（测试集事件率基线 0.061 的约 6.1 倍）、F1 **0.441**、Recall **0.495**、Precision **0.397**、ROC-AUC **0.899**。阈值由验证集选为 0.87，测试集 TP=50、FN=51、FP=76、TN=1470，漏报率 50.5%、误报率 4.9%。排序能力远高于随机基线（未做正式显著性检验），但漏掉约一半极端事件，且主配置 Accuracy 92.3% **低于“全预测为非极端”的多数类基线 93.9%**——不能只看 Accuracy。
2. **RQ2：增加滞后特征没有稳定增益。** LR 的 F2 验证 PR-AUC 从 0.341 升至 0.357，但测试 PR-AUC 从 0.382 降至 0.375、F1 从 0.466 降至 0.441；RF 测试 PR-AUC 仅从 0.305 升至 0.308（小于种子方差），SVM 基本持平（0.297→0.296），XGBoost 下降（0.324→0.309）。结论对模型不一致，不能宣称滞后特征普遍有效。
3. **RQ3：F3 的 56 维特征普遍变差，过拟合证据因模型而异。** F3 下四个模型的测试 PR-AUC 均未超过各自 F1：LR 0.375（F2）→0.319（F3），RF 0.308→0.294，SVM 0.296→0.267，XGB 0.309→0.312（仅 XGB 较 F2 微升 0.003）；F3 的 LR 训练–测试 PR-AUC 差由负转正（−0.062→+0.015），出现高维过拟合迹象。RF/XGB 在 F1 时已有很大的训练–测试差距（0.65、0.51），其过拟合并非仅由 F3 引起；种子间标准差也未随维度单调上升。F3 存在精确线性依赖，PCA 有效秩仅 43，名义 56 维包含明显冗余。
4. **RQ4：特征选择/PCA 对部分模型有帮助，但未超过简洁基线。** SelectKBest 仅让 LR 相对 F3 略升（Top-20 测试 PR-AUC 0.332 vs F3 0.319），却让 RF/SVM/XGB 变差；PCA-95% 保留 19 个主成分，使 RF 在 PCA-30 时升至 0.351、LR 在 PCA-95 时升至 0.336，但都低于 LR+F1（0.382）或 LR+F2（0.375）。主配置只在 E1 的 12 个模型×特征组中按验证集选出；若把 E3 的 PCA 配置纳入比较，LR+PCA30 的验证 PR-AUC（0.367）实际高于 LR+F2（0.357），但测试仅 0.335，验证–测试排序并不一致；RF+PCA30 的验证 PR-AUC（0.324）则低于原 F3（0.357）。因此不能宣称 PCA 提升泛化或稳定性。

### 7.2 E1 主实验：4 模型 × 3 特征组（测试集，5 seeds 均值）

| 模型 | 特征组 | 验证 PR-AUC | 测试 PR-AUC | 测试 F1 | Recall | Precision | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 逻辑回归 | F1（16） | 0.341 | 0.382 | 0.466 | 0.535 | 0.412 | 0.897 |
| **逻辑回归** | **F2（28）★** | **0.357** | **0.375** | **0.441** | **0.495** | **0.397** | **0.899** |
| 逻辑回归 | F3（56） | 0.347 | 0.319 | 0.384 | 0.465 | 0.326 | 0.886 |
| 随机森林 | F1（16） | 0.348 | 0.305 | 0.401 | 0.564 | 0.312 | 0.890 |
| 随机森林 | F2（28） | 0.340 | 0.308 | 0.396 | 0.584 | 0.300 | 0.886 |
| 随机森林 | F3（56） | 0.357 | 0.294 | 0.374 | 0.547 | 0.287 | 0.876 |
| SVM | F1（16） | 0.193 | 0.297 | 0.366 | 0.636 | 0.257 | 0.885 |
| SVM | F2（28） | 0.233 | 0.296 | 0.390 | 0.580 | 0.295 | 0.869 |
| SVM | F3（56） | 0.241 | 0.267 | 0.364 | 0.624 | 0.257 | 0.861 |
| XGBoost | F1（16） | 0.325 | 0.324 | 0.382 | 0.687 | 0.266 | 0.891 |
| XGBoost | F2（28） | 0.321 | 0.309 | 0.359 | 0.442 | 0.307 | 0.886 |
| XGBoost | F3（56） | 0.336 | 0.312 | 0.391 | 0.547 | 0.307 | 0.884 |

> ★ 主配置按验证集 PR-AUC 最高选出；但它与第二名 RF+F3（验证 PR-AUC 0.357）几乎并列。**LR+F1 的测试 PR-AUC 0.382 / F1 0.466 略高于主配置的 0.375 / 0.441**，但我们不按测试结果事后改选，正文同时报告两者。LR/SVM 为确定性算法（SVM 的 Platt 概率校准仍有极小种子差异），表中未列种子标准差；RF/XGB 的误差棒见报告与 `figures/error_bars.png`。

![模型与特征组测试表现](figures/model_metrics_comparison.png)

![特征数量与性能关系](figures/feature_count_performance.png)

### 7.3 高维方法摘要（测试 PR-AUC）

| 模型 | F1 | F2 | F3 | E2 最佳 SelectKBest | E3 最佳 PCA | 该模型最佳测试 PR-AUC |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 逻辑回归 | **0.382** | 0.375 | 0.319 | Top-20：0.332 | PCA-95：0.336（19 PCs） | 0.382（F1） |
| 随机森林 | 0.305 | 0.308 | 0.294 | Top-10：0.297 | PCA-30：0.351 | 0.351（PCA-30） |
| SVM | **0.297** | 0.296 | 0.267 | Top-30：0.223 | PCA-30：0.268 | 0.297（F1） |
| XGBoost | **0.324** | 0.309 | 0.312 | Top-10：0.281 | PCA-30：0.316 | 0.324（F1） |

- **特征选择**：LR 的 Top-10/20/30 测试 PR-AUC 为 0.330/0.332/0.294，较 F3 的 0.319 仅小幅改善；RF 为 0.297/0.290/0.271（全特征 0.294），SVM 为 0.211/0.204/0.223（全特征 0.267），XGB 为 0.281/0.269/0.247（全特征 0.312）。验证集上 LR+KBest 提升明显（val PR-AUC 0.410–0.413 vs F3 0.347），但测试提升有限，说明验证集选择对 f_classif 排名并不稳健。
- **PCA**：95% 方差需保留 19 个主成分（累计 0.950）；前 10/20/30 个主成分解释 84.4%/95.7%/99.2%。有效秩 43，后 13 个成分方差≈0（如 `precip_mean3 = precip_sum3/3` 等精确线性依赖）。PCA-30 使 RF 从 0.294 升至 0.351，但验证 PR-AUC（0.324）低于原始 F3（0.357）；LR 的 PCA-30 验证 PR-AUC 0.367 高于主配置，却只得到测试 PR-AUC 0.335。降维对部分模型有效，但没有一个配置超过 LR+F1/F2。
- **验证–测试不一致**：E2 中 LR 的验证 PR-AUC 最高达 0.413；E3 中 LR+PCA30 验证 PR-AUC 0.367、LR+PCA95 0.319；它们在测试集上的表现均未超过主配置的 0.375。小验证集（99 个正例）上的模型选择存在真实风险，应以嵌套 CV/外部验证进一步检验。

![PCA 解释方差](figures/pca_explained_variance.png)

### 7.4 类别不平衡与标签阈值敏感性

**E4 类别不平衡（F3 全特征，4 模型 × 5 策略 × 5 seeds = 100 次拟合）**：

- **无权重 + 阈值 0.5**：Accuracy 高达 93.2%–93.8%，但 Recall 仅 6.3%–12.1%、F1 仅 0.112–0.178——模型几乎不预测极端，准确率陷阱最直观。
- **类别权重 + 阈值 0.5**：LR Recall 87.1%、Precision 19.6%、F1 32.1%；XGB Recall 58.6%、Precision 28.5%、F1 38.3%；RF Recall 26.3%、F1 30.2%；SVM 因 Platt 概率尺度与 0.5 不适配，Recall 仅 3.0%、F1 5.3%。SVM 在“过采样 + 0.5”下 F1 回升至 0.352，主要是过采样把概率尺度推过阈值，其 PR-AUC 反而从 0.267 降至 0.261，不能据此说过采样提升了排序能力。
- **类别权重 + 验证集阈值**：四个模型均取得各自最高的 F1——LR **0.384**、RF **0.374**、SVM **0.364**、XGB **0.391**；对应验证阈值 0.13–0.84，Recall 46.5%–62.4%、Precision 25.7%–32.6%。
- **训练集内随机过采样（正例 388→7,262）**：未显示优势。固定阈值 F1 为 LR 0.323、RF 0.321、SVM 0.352、XGB 0.386；加验证阈值后为 LR 0.383、RF 0.369、SVM 0.353、XGB 0.371，均未超过类别权重 + 验证阈值；XGB 的 PR-AUC 还由 0.312 降至 0.300，训练成本明显增加。
- **结论**：类别权重 + 验证集阈值是性价比最高的组合；阈值选择比“是否加权/过采样”更能决定 F1 与查全–误报权衡。类别加权/过采样会小幅改变排序（如 LR 无权重 PR-AUC 0.327 vs 类别权重 0.319），但主要价值在于把默认工作点移向少数类。

**E5 标签阈值敏感性（q90 / q95 / q99，F3，重新训练 4 模型 × 5 seeds = 60 次拟合）**：

- **q90（测试正例 189，正例率 11.48%；阈值仅 2.7–3.2 mm）**：任务更宽泛。XGBoost 测试 PR-AUC **0.461**、F1 0.448、Recall 0.728、Precision 0.324；LR 0.447/0.444/0.476/0.417；RF 0.424/0.435；SVM 0.354/0.407。**q95 下 LR 优于 XGB 的排序在 q90 下反转**，说明“最佳模型”依赖事件定义；同时 q90 的 PR-AUC 基线升至 0.115，绝对值不可与 q95 直接比较。
- **q95（主口径，测试正例 101）**：LR 0.319/0.384（PR-AUC/F1），XGB 0.312/0.391，RF 0.294/0.374，SVM 0.267/0.364。
- **q99（测试正例仅 25，正例率 1.52%；阈值 22.11–29.24 mm）**：PR-AUC 0.101–0.139（随机基线约 0.015）、F1 0.124–0.165；SVM PR-AUC 最高（0.139），XGB F1 最高（0.165），但 LR Recall 0.68 的代价是 Precision 仅 0.068、F1 0.124。25 个正例下方差很大，排序不能作为可靠结论。
- **结论**：阈值从 q90 改到 q95 再到 q99，不仅改变正例率与 PR-AUC 基线，也改变模型排名与查全–误报权衡。本项目“LR+F2 在 q95 上领先”的结论仅适用于 q95 自定义口径；q99 更接近强降水但正例太少，需更长时段/更多站点或分层建模。

### 7.5 稳定性、可解释性与误差分析

- **扩展窗口 CV（训练期 2017–2020，4 折 × 3 seeds，F3，阈值固定 0.5）**：PR-AUC 为 LR **0.324 ± 0.063**、RF 0.275 ± 0.060、SVM 0.275 ± 0.045、XGB 0.278 ± 0.035；LR 均值最高但时间折间波动最大（折均值 .265–.408），XGB 的 PR-AUC 方差最小。F1@0.5 为 XGB **0.341**、LR 0.283、RF 0.281、SVM 仅 0.086（0.5 阈值下再次出现概率尺度失配）；2020 折四个模型均明显变难。CV 仅作训练期稳定性补充，不参与主配置选择。
- **2023 年“23·7”过程**：2023-07-29 至 2023-08-01 的 12 个测试样本中有 11 个极端站点-日；主配置命中 10 个、漏报 1 个（2023-07-29 石家庄 28.3 mm，概率 0.834 < 阈值 0.87），该窗口内无假阳性。该过程贡献了主配置 50 个 TP 中的 10 个（20%）；若移除该过程，测试 Recall 将从 49.5% 降至约 44.4%。
- **大漏报与误报**：漏报中位降水量 15.5 mm、命中 17.8 mm，而误报仅 0.1 mm（多为“闷热高湿但未达阈值”的日期）。测试集 13 个 ≥50 mm 极端站点-日中仅命中 6 个，漏掉 7 个（如 2022-08-18 天津 66.7 mm、2023-09-09 北京 64.5 mm、2022-07-27 石家庄 62.4 mm）。
- **站点差异**：北京/天津/石家庄 Recall 约 0.52/0.62/0.35，F1 约 0.49/0.51/0.32；石家庄最弱。三站测试正例为 33/34/34。
- **季节差异**：夏季 77 个正例（占测试极端事件 76.2%），Recall 0.60、Precision 0.45、F1 0.51；春季/秋季各 11 个正例，Recall 均约 0.18；冬季仅 2 个正例且全部漏报。整体指标主要由夏季驱动，不能解读为各季节同等可靠。
- **可解释性**：主配置验证集置换重要性前五为前 1 日露点（0.240）、前 1 日云量（0.158）、前 2 日湿度（0.064）、前 2 日均温（0.060）、前 1 日均温（0.057）；前 1 日降水（0.051）、前 3 日气压（0.047）也较重要。水汽、云量、气压下降与前期降水构成合理前兆，但这是模型依赖而非因果关系，相关特征之间会替代。
- **不确定性**：测试 PR-AUC bootstrap 95% CI 为 [0.290, 0.475]，Recall 为 [0.390, 0.592]，F1 为 [0.359, 0.517]；101 个正例下点估计波动很大，LR+F1 与 LR+F2 的 0.007 差异远小于该区间宽度，不应被过度解读；项目未做正式配对显著性检验。
- **极端值稳健性**：仅对训练集做 1%/99% 特征截断后，测试 PR-AUC 0.375→0.337、Recall 0.495→0.594、Precision 0.397→0.343、F1 0.441→0.435；主结论不变，但阈值工作点对极端值处理敏感。

![主配置测试混淆矩阵](figures/confusion_matrix.png)

![主配置验证集置换重要性](figures/feature_importance.png)

<!-- MAIN_RESULTS_END -->

---

## 8. 图表与结果文件

### 8.1 图表（`figures/`）

| 文件 | 内容 |
| --- | --- |
| `variable_distribution.png` | 三站主要气象要素日尺度分布 |
| `extreme_count.png` | 极端事件年际/年内分布、站点×月份热力图 |
| `correlation_heatmap.png` | 训练集代表特征与标签的 Spearman 相关 |
| `model_metrics_comparison.png` | 4 模型 × 3 特征组测试 PR-AUC/F1/Recall/ROC-AUC |
| `feature_count_performance.png` | 特征数量与测试表现、训练–测试差距 |
| `error_bars.png` | 多种子重复实验误差棒与种子间标准差 |
| `roc_curve.png` / `pr_curve.png` | F3 全特征下模型测试 ROC/PR 曲线（5 seeds） |
| `confusion_matrix.png` | 主配置（LR+F2，seed=42）测试混淆矩阵与错误结构 |
| `pca_explained_variance.png` | 训练集 PCA 累计解释方差与 95% 阈值 |
| `feature_selection_comparison.png` | SelectKBest 不同 k 的测试表现 |
| `feature_importance.png` | 主配置验证集置换重要性 Top 15 |
| `imbalance_comparison.png` | 五种类别不平衡策略对比 |
| `threshold_sensitivity.png` | q90/q95/q99 标签阈值敏感性 |
| `station_season_performance.png` | 主配置按站点、季节的测试表现 |
| `cv_stability.png` | 训练期 4 折扩展窗口 CV 稳定性 |

### 8.2 结果表（`results/`）

- 数据质量与标签：`data_statistics.csv`、`raw_variable_summary.csv`、`cleaning_report.json`、`data_quality.json`、`label_thresholds.csv`、`label_statistics.csv`、`split_summary.csv`、`extreme_event_distribution.csv`；
- 主实验 E1：`model_comparison.csv`、`feature_comparison.csv`、`confusion_matrix.csv`、`predictions_test.csv`、`best_config.json`；
- 高维与稳健性：`feature_selection_comparison.csv`、`pca_comparison.csv`、`pca_variance.csv`、`imbalance_comparison.csv`、`threshold_sensitivity.csv`、`cv_results.csv`、`cv_summary.csv`、`cv_fold_summary.csv`；
- 解释与误差：`feature_importance.csv`、`station_season_performance.csv`、`bootstrap_ci.csv`、`outlier_robustness.csv`、`selected_features_top20.csv`、`selected_features_by_k.csv`；
- 元数据：`experiment_log.json`、`primary_test_predictions.csv`、`selection_candidates.csv`。

---

## 9. 运行截图

运行截图见 [`docs/run_screenshot.png`](docs/run_screenshot.png)，完整文本日志见 [`docs/run_log.txt`](docs/run_log.txt)。截图由 `src/09_make_run_screenshot.py` 根据真实 `docs/run_log.txt` 节选渲染生成（非桌面截屏，便于复现与审阅）。

![运行截图](docs/run_screenshot.png)

---

## 10. 测试与复现

```powershell
pytest -q
```

测试覆盖以下方面（详见 `tests/` 与 `docs/verification.md`）：

- **数据与标签**：原始 schema、站点/日期范围、连续性与去重；站点阈值、q95 正例数与时间划分边界；
- **因果与泄漏**：扰动 t 日及未来气象/降水，断言 t 日及以前的特征不变；特征组不含 `precip`；滚动/滞后公式核对；标准化、SelectKBest、PCA 只在训练折拟合；验证集选阈值；测试集不参与模型/特征选择；
- **结果一致性**：结果文件 schema、行数、指标范围、混淆矩阵恒等式、`best_config` 与验证集 PR-AUC 排序一致；
- **产物与报告**：关键图表/结果文件存在、PDF 可读且页数/章节达标、报告关键数字与 `results/` 一致。

**可复现性要点**：

1. 固定随机种子 `42, 2024, 7, 123, 2025`；数据划分、阈值网格与预处理顺序均写入配置/协议；
2. 原始 API 响应与合并数据已提交，设置 `PYTHONHASHSEED` 与固定种子；
3. 测试集只在最终评价使用，主配置按验证集 PR-AUC 选出，不按测试结果改选；
4. 报告数字由 `src/08_make_report.py` 从 `results/` 读取并生成，避免手抄错误；
5. 独立验证者复算主配置测试指标并检查泄漏边界，记录于 [`docs/verification.md`](docs/verification.md)。

已执行的 EDA notebook：[`notebooks/exploratory_analysis.ipynb`](notebooks/exploratory_analysis.ipynb)（包含数据概览、标签分布、相关结构与结果概览，使用 nbclient 执行并保留输出）。

---

## 11. 个人贡献

> **作者：________（请填写姓名 / 学号 / 班级）**

本项目为可复现的课程/竞赛项目交付物。**本版本在 AI 编程助手（DeepSeek Harness）协助下完成数据下载、代码实现、实验运行、图表生成与文稿初稿，并由独立验证者完成测试与泄漏审计；作者对研究设计、结果解释、报告定稿和最终提交内容负责。** 提交前请作者按实际情况核对下列分工，不要虚报未参与的工作：

- **研究设计与问题定义**：确定任务边界、RQ1–RQ4、标签口径、时间划分与验证规则；
- **数据获取与质量控制**：Open-Meteo 历史天气 API 多源数据（ERA5/ERA5-Land/IFS 默认组合）下载、原始响应存档、质量检查、清洗与因果缺失策略；
- **标签与特征工程**：q90/q95/q99 标签、F1/F2/F3 特征（16/28/56 维）与因果性测试；
- **建模与高维实验**：四类模型、5 seeds、SelectKBest、PCA、不平衡策略、阈值敏感性、扩展窗口 CV、置换重要性、分组误差与 bootstrap；
- **可视化与报告**：图表、报告 PDF、README、GitHub 目录与复现说明；
- **验证与复核**：pytest、EDA notebook、独立复算与泄漏审计。

如为小组项目，请补充成员姓名、学号、各自负责模块与贡献比例，并说明 AI 工具的使用范围。

---

## 12. 项目不足

1. **标签口径不是业务极端标准**：q95 阈值仅 7.82–9.20 mm，588 个事件中仅 39 个（6.6%）达到 24 小时 50 mm 暴雨量级，中位降水量 15.8 mm；q99 仅 130 个正例、测试集 25 个，方差大。模型识别的是“历史前 5% 的相对强降水日”，不能直接等同官方极端事件。
2. **多源网格而非站点实测**：Open-Meteo 默认多源最佳匹配（ERA5/ERA5-Land/ECMWF IFS 等，未固定 `models`）、日尺度、三站平原城市；不能称为“单一 ERA5 产品”，也不能逐日归因于单一产品，默认匹配规则可能随 API 更新而改变，精确复现依赖保存的原始快照；网格平滑与日聚合会削弱局地强对流，不能外推到山区、沿海或全国。
3. **仅用前一日及更早信息**：未使用当天早晨探空、雷达、卫星或数值预报，结果不能直接解释为当天早晨可发布的业务预警能力。
4. **验证设计有限**：单次时间划分、验证 99 正例/测试 101 正例；5 个种子只重复模型随机性，不重复时间划分；无嵌套 CV；测试 PR-AUC 的 bootstrap 95% CI 跨度约 0.18；未做多重比较校正与显著性检验。
5. **测试期分布漂移**：2021 年（84 个，7.67%）与测试期 2022 年下半年（43/552 = 7.8%）事件偏多；2023 年全年 58 个（约 5.3%）与常年相近，但 2023 年 7 月 28 日–8 月 2 日强降水过程贡献 11 个测试极端站点-日（10.9%），同一次过程跨日跨站样本相关，有效样本量小于名义值。
6. **模型与不平衡比较范围有限**：固定超参数、未调参；只比较随机过采样，未尝试 SMOTE、Focal Loss、概率校准或成本敏感学习；概率未校准，不同模型阈值差异大。
7. **可解释性有限**：置换重要性在验证集上计算，相关特征会互相替代，不能解释为因果；未做 SHAP、部分依赖或逐过程案例复盘；分组误差在冬季仅 2 个正例，季节结论不稳定。
8. **工程限制**：报告 PDF 生成依赖本机 Chrome/Edge 与中文字体；未配置 CI/Docker；上游 API 数据可能更新；作者身份信息待填写。

---

## 13. 后续计划

- **数据**：扩充到京津冀山区/沿海及全国更多站点，使用雨量站、雷达、卫星降水产品；引入小时级数据、当天早晨观测与数值预报产品，构造真正的预警场景。
- **标签**：同时报告 q95/q99、业务暴雨标准（24h ≥ 50 mm）与返回期阈值；采用滚动历史窗口或固定气候基准；对持续性强降水过程去簇化，避免相关样本重复计权。
- **验证**：采用嵌套滚动原点 CV；概率校准（Platt/isotonic）、Brier score、可靠性曲线与 cost-loss 决策曲线；报告置信区间与配对显著性检验；按年份/事件分组评估稳定性。
- **模型与高维**：L1/L2/Elastic Net、稳定特征选择、嵌套超参数搜索；SMOTE/Focal Loss/成本敏感学习、轻量集成；SHAP/ALE 与物理一致性检查；在数据量允许时尝试时空深度模型（ConvLSTM/Transformer）。
- **可解释与落地**：复盘 2016-07-20、2023-07-29 至 08-01 等过程；与业务人员定义漏报/误报成本，建立独立年份的前瞻性验证与漂移监测；形成“模型概率 + 阈值 + 人工会商”的闭环。
- **工程**：增加 CI、环境锁定与数据版本管理；把报告生成改为跨平台（如纯 ReportLab 或 Playwright）并补充自动化数据更新。

---

## 14. 参考资料

1. Open-Meteo. Historical Weather API documentation[EB/OL]. <https://open-meteo.com/en/docs/historical-weather-api>（访问日期：2026-12-30）.
2. Open-Meteo. Licence[EB/OL]. <https://open-meteo.com/en/licence>（访问日期：2026-12-30）.
3. Hersbach, H., Bell, B., Berrisford, P., et al. The ERA5 global reanalysis[J]. *Quarterly Journal of the Royal Meteorological Society*, 2020, 146(730): 1999–2049. <https://doi.org/10.1002/qj.3803>
4. Pedregosa, F., Varoquaux, G., Gramfort, A., et al. Scikit-learn: Machine learning in Python[J]. *Journal of Machine Learning Research*, 2011, 12: 2825–2830. <https://jmlr.org/papers/v12/pedregosa11a.html>
5. Breiman, L. Random forests[J]. *Machine Learning*, 2001, 45(1): 5–32. <https://doi.org/10.1023/A:1010933404324>
6. Cortes, C., Vapnik, V. Support-vector networks[J]. *Machine Learning*, 1995, 20(3): 273–297. <https://doi.org/10.1007/BF00994018>
7. Chen, T., Guestrin, C. XGBoost: A scalable tree boosting system[C]//*Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 2016: 785–794. <https://doi.org/10.1145/2939672.2939785>
8. Saito, T., Rehmsmeier, M. The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets[J]. *PLoS ONE*, 2015, 10(3): e0118432. <https://doi.org/10.1371/journal.pone.0118432>
9. 中国气象局. 降水量等级：GB/T 28592—2012[S]. 北京：中国标准出版社，2012.
10. Lundberg, S. M., Lee, S. I. A unified approach to interpreting model predictions[C]//*Advances in Neural Information Processing Systems 30*, 2017: 4765–4774. <https://arxiv.org/abs/1705.07874>

---

## 15. 数据与代码许可

- **代码**：MIT License（见 [`LICENSE`](LICENSE)）。
- **数据**：原始数据来自 Open-Meteo Historical Weather API（默认多源：ERA5/ERA5-Land/ECMWF IFS 等），按 Open-Meteo Licence 采用 **CC BY 4.0** 许可、免费用于非商业用途；底层 ERA5/ERA5-Land 等数据应同时遵循 Copernicus/ECMWF 的署名要求。使用、再分发或发表时请引用 Open-Meteo、ERA5（Hersbach et al., 2020）与本仓库，并说明数据为默认多源组合、未固定 `models`。
- **引用本仓库**：可采用“作者. 基于多变量与滞后特征的极端降水识别及高维特征对比分析[CP/OL]. 2026. <https://github.com/TripleX331/extreme-rainfall-ml>.”并在提交前补充姓名。

---

## 16. GitHub 仓库

本仓库已创建并推送到 GitHub：

- **仓库地址**：<https://github.com/TripleX331/extreme-rainfall-ml>
- **可见性**：**Public（公开）**，任何人可访问、克隆、引用与复现。
- **独立管理**：本目录是独立 Git 仓库（独立 `.git`、独立远程、独立分支与标签），不隶属于其他项目仓库，可单独 clone、运行与维护。
- **克隆**：

```powershell
git clone https://github.com/TripleX331/extreme-rainfall-ml.git
cd extreme-rainfall-ml
```

- **分支与标签**：`main` 分支、`v1.0.0` 标签。
- **本地复现后更新**：

```powershell
git add -A
git commit -m "Update results and report"
git push
```

> 不要提交 `.venv/`、`__pycache__/`、`.pytest_cache/` 等环境文件；`.gitignore` 已配置。原始与处理后数据、完整结果与报告已随仓库纳入版本管理以保证可直接复现；若目标平台限制数据文件，可改为通过 `00_download_data.py` 重新获取。
> 注意：仓库作者身份占位（`作者：________`）需要由作者本人填写；本版本在 AI 编程助手协助下完成，具体说明见“个人贡献”与报告第 15 章。
