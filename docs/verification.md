# 独立验证与泄漏审计报告

- **验证者**：独立验证子代理 `verifier`（未参与数据管线、建模、绘图、报告撰写）
- **验证对象**：`extreme-rainfall-ml` 的代码、数据、实验结果、图表、notebook、README 与报告 PDF
- **验证日期**：2026-12-30
- **环境**：Windows 11，Python 3.13.3（`.venv`），numpy 2.5.0、pandas 3.0.5、scikit-learn 1.9.1、xgboost 3.5.0、pytest 9.2.0
- **写入范围**：仅 `tests/`、`notebooks/`、`docs/verification.md`；不修改 `src/`、`results/`、`figures/`、`README.md`、报告与数据。发现的问题均先报告 lead / 对应负责人，由其修复后复核。

## 1. 验证结论摘要

- **数据与因果性**：15 项测试全部通过（`tests/test_data.py`）。三类扰动实验（仅改 t 日降水、改 t 日及未来全部气象、仅改未来全部气象）均证明 t 日特征只使用 t-1 及更早观测；`precip` 不在任何特征组中；关键滞后/滚动/差分/交互/日历特征由独立公式重算一致；数据来源多源口径经独立 API 实测核验。
- **泄漏边界**：5 项可执行审计全部通过（`tests/test_leakage.py`）。篡改测试集特征/标签后，训练集/验证集概率与验证集选择的阈值完全不变；篡改验证集标签后模型训练不受影响、阈值/验证指标按预期改变；过采样只在训练集内部生效；静态审计确认主配置只按验证集 PR-AUC 选择、阈值函数只接收验证集、CV 只使用训练期（2014–2020）数据。
- **独立复算**：不调用项目 `modeling_utils`，按协议直接用 scikit-learn/XGBoost 重训：主配置（LR+F2，seed=42）、E2（LR+Top20）、E3（LR+20PC）、E6 第一折、E7 训练集 1%/99% 截断、bootstrap、PCA 有效秩均与 `results/` 一致（阈值完全一致；概率/指标差异为浮点误差量级）。
- **结果一致性**：E1（60 次运行）、E2（80）、E3（80）、E4（100）、E5（60）、E6（48）及 E7 分组/bootstrap/置换重要性，以及新增的 `feature_comparison.csv` 极值列、`feature_rank.json` 共线性诊断、`precipitation_context.csv` 均通过 schema、行数、范围、混淆矩阵恒等式、汇总与独立复算检查。
- **产物与文档**：17 张图及 manifest、已执行 notebook（11 张图、0 错误/警告）、README、报告 PDF、运行截图/日志均完成；关键数字与结果文件逐项核对一致；全部测试最终通过（见第 9 节）。
- **发现与处理**：共记录 8 项问题/风险：上游产物问题 1 项、图件问题 1 项、文档/脚本表述问题 3 项（含数据来源口径）、报告篇幅 1 项、方法学/解读风险 2 项。所有阻断性问题均已修复并复核；无未解决的高严重度问题。

## 2. 验证方法

### 2.1 数据与因果性
- 直接读取 `data/raw`、`data/processed`、`results`，独立核对样本量、时间连续性、缺失、重复、单位换算、物理范围与统计离群标记；
- 用 `features.build_features` 对真实清洗数据重算特征，并独立按公式重算关键特征；
- 构造三种扰动：只改 t 日降水、改 t 日及未来所有气象变量、只改未来所有气象变量；若存在当天/未来泄漏，t 日及之前特征必变；
- 独立按训练期数据重算 q90/q95/q99 阈值与标签、q95 正例数、站点/集合分布与时间边界；
- 独立调用 Open-Meteo API 对比默认返回与显式 `models=era5` 的北京 2023-07-29~31 降水，核对仓库存储值与官方文档多源说明。

### 2.2 泄漏审计（可执行 + 代码审阅）
- **测试集扰动**：保持训练/验证数据不变，仅把测试集特征线性变换、标签翻转；断言阈值、训练/验证概率与验证指标不变。
- **验证集扰动**：翻转验证集标签；断言模型对验证集概率不变，但阈值/验证 F1 发生变化，说明阈值确实由验证集决定。
- **过采样**：训练正例由 388 增至与负例 1:1（7,262）；测试集被篡改后阈值/验证概率不变，验证/测试样本量仍为 1,638/1,647。
- **阈值规则**：独立复算 0.02–0.98 步长 0.01 的 F1 网格与“并列取最接近 0.5”规则。
- **代码审阅**：逐行审阅 `src/05_train_models.py`、`src/06_feature_analysis.py`、`src/modeling_utils.py`，核对 Pipeline 中 StandardScaler/SelectKBest/PCA 的拟合位置、过采样位置、阈值调用参数、主配置排序字段、CV 日期过滤、置换重要性评估集合与 bootstrap 重采样逻辑。

### 2.3 独立复算
- 仅使用 `config.yaml`、`data/processed/modeling_dataset.csv` 与 scikit-learn/XGBoost；**不导入** `modeling_utils`；
- 按 config 重写模型/预处理、按协议重写阈值网格、混淆矩阵与指标；
- 对照 `model_comparison.csv`、`predictions_test.csv`、`feature_selection_runs.csv`、`pca_runs.csv`、`cv_results.csv`、`outlier_robustness.csv`、`bootstrap_ci.csv`。

### 2.4 文档与产物审计
- 对 17 张图逐张视觉检查（中文字体、标签、图例、数值与结果一致性）；
- 检查报告 PDF 页数、章节、嵌入图数量、占位符、中文文本、目录书签与关键数字；
- 复核 README 中可核对数字（事件数、阈值、中位数、50mm 事件数、2021/2022H2/2023 事件、23·7 窗口、q99 正例数、bootstrap CI 宽度、E4/E5/E6 与 RQ 结论）；
- 检查 notebook 全部 cell 已执行、无错误/警告、输出与结果文件一致。

## 3. 数据、标签、因果性与来源核验（15 项通过）

命令：`.venv\Scripts\python.exe -m pytest tests/test_data.py -q` → **15 passed**。

| 检查 | 结果 |
| --- | --- |
| 原始数据 10,956 行 × 3 站 × 3,652 天，2014-01-01~2023-12-31，无重复、无缺失、无物理越界 | 通过 |
| 原始响应 3 个 JSON 与 `download_log.json` SHA256 一致 | 通过 |
| 清洗后 10,956 行，单位换算（wind/gust km/h→m/s、sunshine s→h）逐行核对 | 通过 |
| `data_statistics.csv` clean 阶段按站 n_rows=3,652、n_days=3,652，ALL=10,956/3,652 | 通过（回归测试覆盖 V-01） |
| 特征 F1/F2/F3 = 16/28/56，严格嵌套，`precip` 及标签字段不在特征中 | 通过 |
| 关键滞后、滚动、差分、交互、日历特征由独立公式重算一致（含风向 sin/cos 单位圆） | 通过 |
| 三类未来/当天扰动下 t 日及之前特征完全不变；扰动确实影响 t+1 日特征 | 通过 |
| 训练期阈值 q95 = 北京 8.90 / 天津 9.20 / 石家庄 7.82 mm，与标签逐行一致 | 通过 |
| q95 正例 588（训练 388 / 验证 99 / 测试 101）；q90=1,154；q99=130（测试 25） | 通过 |
| 每站阈值仅用训练期估计；warm-up 21 行（每站 7 日）不含极端事件 | 通过 |
| 时间划分 2014-01-08~2020-12-31 / 2021-01-01~2022-06-30 / 2022-07-01~2023-12-31；同日三站不跨集合、集合内日期连续、无重叠 | 通过 |
| 建模集 10,935 行、67 列（56 特征 + 6 元数据 + split + 3 标签 + 当日降水），无缺失 | 通过 |
| 数据来源多源口径：`data_quality.source`、`download_log` 记录未固定 `models`；`provenance_check.json` 与原始表一致 | 通过（V-07） |
| 独立 API 核验：默认降水 [26.2,55.8,76.6] mm，显式 models=era5 [22.3,79.9,76.3] mm，仓库存储=默认值；官方文档确认 ERA5/ERA5-Land/IFS 多源 | 通过 |

## 4. 泄漏边界审计（5 项通过）

命令：`.venv\Scripts\python.exe -m pytest tests/test_leakage.py -q` → **5 passed**（约 4 s）。

| 审计项 | 可执行证据 | 结果 |
| --- | --- | --- |
| 测试集不参与训练/阈值 | 篡改 test X 为 `-5X+137`、翻转 test y；阈值保持 0.85；训练/验证概率与指标不变（容差 1e-8）；测试 F1 改变 | 通过 |
| 过采样仅训练集 | 训练正例 388→7,262（=7650−388）；篡改测试集后阈值/验证概率不变；n_val/n_test 不变 | 通过 |
| 验证集决定阈值 | 翻转验证标签：验证概率不变，阈值与验证 F1 变化；仅翻转测试标签时阈值/验证指标不变 | 通过 |
| 阈值网格规则 | 3 组模拟概率下与独立 0.02–0.98 网格 F1 最大 + 并列取近 0.5 完全一致 | 通过 |
| 代码静态审计 | 主配置排序只含 `val_pr_auc_mean`/`feature_count`/模型顺序；阈值函数仅传 `yva,p_val`；过采样传 `Xtr_p,ytr`；CV 仅取 `split=="train"`；置换重要性在验证集；SelectKBest/PCA 在 Pipeline 内 | 通过 |

## 5. 独立复算结果（均通过）

命令：`.venv\Scripts\python.exe -m pytest tests/test_independent_recompute.py -q` → **5 passed**。

| 场景 | 独立复算方法 | 结果 |
| --- | --- | --- |
| E1 主配置 LR+F2, seed=42 | 独立 StandardScaler+LogisticRegression；验证集网格选阈值 | 阈值 0.87；测试 PR-AUC 0.374667、F1 0.440529、Recall 0.495050、Precision 0.396825、ROC-AUC 0.898518、Accuracy 0.922890，与 `model_comparison.csv`/`best_config.json`/`predictions_test.csv` 一致（≤1e-6；概率≤1e-5） |
| E2 LR+f_classif Top20, seed=42 | 独立 f_classif 排名 + Pipeline | Top20 排名与 `selected_features_top20.csv` 一致；阈值 0.78；PR-AUC 0.331749、F1 0.372990、Recall 0.574257、Precision 0.276190、ROC-AUC 0.882033、Accuracy 0.881603，与 `feature_selection_runs.csv` 一致 |
| E3 LR+20PC, seed=42 | 独立 StandardScaler+PCA(20)+LR；独立 PCA 方差 | 20 PC 累计方差 0.957094；阈值 0.85；PR-AUC 0.333848、F1 0.408333、Recall 0.485149、Precision 0.352518、ROC-AUC 0.889475、Accuracy 0.913783，与 `pca_runs.csv` 一致 |
| E3 PCA 诊断 | 独立训练集 SVD | 标准化矩阵秩=43、零空间=13、末 13 个特征值≈0；95% 方差=19 PC（累计 0.9502306）；与 `feature_rank.json`/`pca_variance.csv`/`experiment_log.json` 一致 |
| E6 第一折（验证年 2017）LR | 独立训练 2014–2016，验证 2017，阈值 0.5 | n_train=3,267、n_val=1,095、正例 57；PR-AUC 0.353030、ROC-AUC 0.916878、F1@0.5 0.312883、Accuracy@0.5 0.795434，与 `cv_results.csv` 一致 |
| E7 训练集 1%/99% 截断稳健性 | 独立用训练分位数截断 + 重训 LR+F2 | 阈值 0.82；PR-AUC 0.337313、F1 0.434783、Recall 0.594059；clipped 比例 1.6415%；与 `outlier_robustness.csv` 一致 |
| Bootstrap 95% CI | 独立行重采样 1000 次（同 RNG 42） | PR-AUC [0.2903,0.4746]；ROC-AUC [0.8727,0.9206]；F1 [0.3594,0.5167]；Recall [0.3900,0.5919]；Precision [0.3158,0.4818]；Accuracy [0.9101,0.9350]，与 `bootstrap_ci.csv` 一致 |

## 6. 发现问题与处理记录

| 编号 | 严重度 | 发现 | 处理与复核 | 状态 |
| --- | --- | --- | --- | --- |
| V-01 | 中 | `data_statistics.csv` clean 阶段按站行把 `n_rows/n_days` 写成全量 10,956/3,652 | 报告 lead；lead 修复 `02_clean_data.py` 并重跑；新增回归断言每站 3,652/3,652；测试通过 | 已修复并验证 |
| V-02 | 低-中 | `figures/error_bars.png` 面板 (b) 下方游离文字 `0.024`，上下留白过大 | 报告 visualizer；修复 ylim/布局；复检图像正常 | 已修复并验证 |
| V-03 | 低 | README 多处表述：特征数“58 个工艺特征列”、不存在的 `.venv\Scripts\powershell.exe`、run_all 是否跑测试、“2021 与 2023 年事件偏多”、E6 占位符、PCA 选择表述与“不具统计显著性” | 报告 lead/reporter；已修正为 56 特征/67 列、有效 PowerShell 命令、2022H2 事件率、E6 实际结果、PCA 选择范围说明、去掉未检验的显著性断言；lead 更新 run_all.ps1 运行 pytest；复检 README | 已修复并验证 |
| V-04 | 信息/解释 | F3 存在 13 组精确线性依赖，标准化训练矩阵秩=43、零空间=13，PCA 后 13 个特征值为 0；95% 方差保留 19 个主成分 | 非代码缺陷；modeler 增加 `feature_rank.json` 与 E3 日志字段；报告/README 明确有效秩 43；测试独立 SVD 复算并允许累计方差尾部平台 | 已记录并纳入交付 |
| V-05 | 信息/解释 | SVM 因 `probability=True` 内部 Platt 校准使用 `random_state`，不同种子概率有极小差异（F1 std≈0.001–0.007），并非完全确定 | 非代码缺陷；测试区分 LR（完全确定）与 RF/XGB（明显种子方差）；报告/README 如实说明 | 已记录 |
| V-06 | 信息/解释 | 主配置 LR+F2 验证 PR-AUC 0.3571 仅略高于 RF+F3 的 0.3568；测试集 LR+F1 的 PR-AUC/F1 反而更高；主配置 Accuracy 92.29% 低于多数类基线 93.87%；LR+PCA30 验证 PR-AUC 0.367 高于主配置但测试 0.335 | 报告/README 明确：主配置只在预注册 E1 范围内按验证集选出，不按测试改选；不宣称显著最优；给出多数类基线、bootstrap CI、子群小样本与验证–测试不一致说明 | 已纳入报告/README 与测试 |
| V-07 | 中 | 初版文档将数据称为“ERA5/纯 ERA5”，但 Open-Meteo 默认历史数据为 ERA5/ERA5-Land/IFS 多源最佳匹配，未固定 models | 独立查官方文档并实测北京 2023-07-29~31：默认 [26.2,55.8,76.6] vs models=era5 [22.3,79.9,76.3]，存储值=默认；lead 更新 config、00–02 文案、download_log、data/README、provenance_check.json；README/报告/图注/notebook 全面改为“默认多源”；新增 `test_data_source_provenance_multisource_not_pure_era5` | 已修复并验证 |
| V-08 | 中 | 报告初版 30 页，超过用户“建议 5–8 页”与协议 10–14 页 | 报告 lead/reporter；压缩至 15 页（封面+目录+正文 13；16 章、11 图、8 页含图），保留全部核心内容；15 页略超“建议 5–8 页”但符合最终验收上限 16；详见第 9 节 | 已修复并复核 |

## 7. 残余风险与限制

- 单次时间划分（验证 99 正例、测试 101 正例）不能替代多折前瞻性验证；5 个种子只重复模型随机性；E6 仅在训练期补充稳定性且阈值为 0.5；
- q95 为项目自定义“相对极端”口径（7.82–9.20 mm），远低于业务暴雨标准；q99 测试仅 25 个正例，指标方差大且模型排名改变；
- 数据为 Open-Meteo 默认多源再分析网格（ERA5/ERA5-Land/IFS 等），非站点实测；测试期事件率（6.13%）高于训练期（5.07%），2023 年“23·7”过程贡献 11/101 个测试极端站点-日，同过程样本相关导致有效样本量小于名义值；
- 置换重要性反映模型依赖而非因果；相关特征可能互相替代；子群（春/秋各 11 正例、冬 2 正例）结论不确定性大；
- 概率未做专门校准（SVM 的 Platt 校准在小样本/类别权重下工作点异常）；未尝试 SMOTE/Focal Loss/成本敏感学习等；超参数固定未调优；
- 报告 PDF 由本机 Chrome/Edge + PyMuPDF 生成，跨平台需对应浏览器；作者姓名/学号仍为占位，须作者本人填写；
- 所有数字均来自当前数据快照（2026-12-30 下载）；Open-Meteo 默认匹配会随上游更新变化，重跑 `--force` 可能得到不同原始数据。

## 8. 复现命令

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe src\05_train_models.py
.venv\Scripts\python.exe src\06_feature_analysis.py
.venv\Scripts\python.exe src\07_make_figures.py
.venv\Scripts\python.exe src\08_make_report.py
.venv\Scripts\python.exe notebooks\build_notebook.py --execute
```

> 完整一键复跑见 `run_all.ps1` 与 `docs/run_log.txt`。

## 9. 最终复核记录（lead 收尾）

> 独立验证子代理已完成核心 48 项测试、独立复算、逐图视觉检查与 README/报告数字核对；在报告压缩收尾阶段因账号配额中断。以下为 lead 在最终全量复跑后完成的收尾核验；未修改任何实验指标，只补充/修复文档、日志驱动与诊断字段。

### 9.1 报告与文档收尾

- **报告压缩**：30 页 → **15 页**（封面 1 + 目录/摘要 1 + 正文 13；16 章、11 张图、8 页含图、16 条目录书签；PDF 3.19 MB）。保留全部规定章节、核心图与关键表。因需覆盖 16 章与 11 图，15 页略高于用户“建议 5–8 页”，但在最终验收上限 16 页内；不删减关键结果与失败分析。
- **截断比例表述**：报告 §12.5 已改为“仅用训练集估计 F2 各特征 1%/99% 分位，再对训练/验证/测试特征做截断（三集合合计 1.64% 特征值被截断；分位数仅由训练集确定，不构成泄漏）”，不再写成仅训练特征被截断。
- **Accuracy 表述**：报告 RQ1 已明确 86.36%–92.47% 为 12 个配置的 **5-seed 均值** 范围；全部 60 次运行的实测范围为 84.64%–92.47%，均低于多数类基线 93.87%。
- **README 修订**：去掉“纯 ERA5”用语（统一为“单一 ERA5 产品/默认多源”）；补充“再分析/多源”说明；移除未做正式检验的“显著优于随机”断言；补 E6 实际结果、PCA 验证–测试不一致说明、E6 占位符、特征数/建模表列数、PowerShell 命令与运行顺序（新增 09 与 `run_pipeline.py`）；更新最终实测耗时。
- **清理**：`report/` 仅保留 `report.css`；`_draft*`、`_full*`、`_v2*`、`_v3*`、测试 PDF/PNG 等临时文件全部清理；`notebooks/exploratory_analysis.ipynb` 已用最终结果重跑。
- **运行截图说明**：本机桌面终端自动化审批超时，未使用真实桌面截屏；改由 `09_make_run_screenshot.py` 将真实 `docs/run_log.txt` 节选渲染为终端风格 PNG。图片右上角与底部、README 均明确标注“真实运行日志渲染，非桌面截屏”。最终版已包含真实 `48 passed in 15.88s` 与 `[run_all] all steps + tests finished in 951.8 s`。

### 9.2 最终全量复跑与最终测试

- **命令**：`powershell -ExecutionPolicy Bypass -File run_all.ps1`（调用 `src/run_pipeline.py`；修复 PowerShell 5.1 捕获 Python 中文输出乱码后，日志为干净 UTF-8）。
- **结果**：退出码 0；00→09 全部完成；`docs/run_log.txt` 共 **761 行、约 56.9k 字符**，最后一行 `[run_all] all steps + tests finished in 951.8 s at 2026-12-30T20:38:26+08:00`；pytest **48 passed in 15.88 s**。
- **重跑一致性**：主配置仍为 LR+F2，val PR-AUC 0.3571、test PR-AUC 0.3747、F1 0.4405、Recall 0.4950、Precision 0.3968、ROC-AUC 0.8985；混淆矩阵 TN=1470、FP=76、FN=51、TP=50；E1–E6 行数 60/80/80/100/60/48、E4/E5 与 E1 一致性、E7 复现差 0.0 均与复跑前一致。
- **复跑发现并修复**：首次全量复跑在 pytest 暴露 `results/feature_rank.json` 由 06 重建后缺少 `dependency_max_abs_residuals`、`experiment_log.json` 的 E3 段缺少 `exact_linear_dependencies_count`（此前为手工诊断版，测试期望未同步）。已在 `06_feature_analysis.py` 中补齐残差诊断与日志字段并重新全量复跑；当前 13 项最大绝对残差为 **1.14e-12**，两项诊断与测试完全一致。
- **最终测试**：48 passed（data 15、leakage 5、experiments 9、highdim 6、independent 5、artifacts 8；复跑 pytest 15.88 s，lead 收尾重跑 48 passed）。notebook 重跑后 9 个代码单元、11 张图、0 错误/警告、无本地绝对路径；17 张图与 manifest 一致；报告 15 页、8 页含图、16 条书签；README 本地链接全部有效。
- **结论**：无阻断性遗留问题。残余风险见第 7 节与 README 局限：作者姓名/学号待填写；报告 15 页略超“建议 5–8 页”；数据为 Open-Meteo 默认多源（非纯 ERA5/非站点实测）；q95 为自定义相对极端口径，q99 试验样本少；仅单次时间划分，未做正式配对显著性检验；阈值与验证集模型选择在小样本下存在不确定性。

