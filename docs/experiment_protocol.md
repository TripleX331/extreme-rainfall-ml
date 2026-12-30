# 实验协议与结果字段约定（v1.0）

> 本文件是建模、绘图、报告与验证共同遵守的契约。任何对实验设置的更改必须同步更新本文件。

## 1. 研究问题

1. 仅利用前期气象条件，能否识别当天极端降水？
2. 增加滞后特征（F1 → F2）是否带来稳定增益？
3. 加入滑动统计、变化、交互与日历特征后（F2 → F3），高维是否导致过拟合或稳定性下降？
4. 特征选择（Top-k）或 PCA 降维能否提高稳定性/泛化？
5. 类别不平衡处理方式、标签分位阈值、站点与季节差异如何影响结论？

## 2. 数据、标签与划分（已由 00–04 脚本固定）

- 数据：Open-Meteo Historical Weather API 默认多源历史日尺度数据（官方文档：ERA5 / ERA5-Land / ECMWF IFS 等；请求未固定 models 参数，不能逐日归因于单一产品；实测存储值不同于显式 models=era5，详见 data/raw/provenance_check.json），北京、天津、石家庄，2014-01-01 至 2023-12-31，日尺度 15 个气象变量。
- 输入特征：F1=16、F2=28、F3=56；全部只使用 t-1 及更早气象观测；日历特征由日期 t 确定（事前已知）。`precip` 仅用于定义标签，不得作为特征。
- 主标签：站点日降水量 ≥ 该站**训练期（2014-01-01~2020-12-31）**日降水 95% 分位（北京 8.90、天津 9.20、石家庄 7.82 mm），固定阈值应用于全期。
- 敏感性标签：`label_q90`、`label_q99`，阈值同样只用训练期；`label` 即 q95。
- 时间划分：train 2014-01-08~2020-12-31（2550 天，7650 行，388 正例）；val 2021-01-01~2022-06-30（546 天，1638 行，99 正例）；test 2022-07-01~2023-12-31（549 天，1647 行，101 正例）。
- 建模集 `data/processed/modeling_dataset.csv`，10,935 行，无缺失。
- 测试集只用于最终评价；模型/特征组/阈值/降维/特征选择决策只看训练集与验证集。
- 所有随机种子来自 `config.yaml`：42, 2024, 7, 123, 2025；主种子 42。

## 3. 模型与主实验设置

| key | 模型 | 关键参数 | 主设置类别权重 |
|---|---|---|---|
| logistic_regression | 逻辑回归 | C=1.0, lbfgs, max_iter=3000 | class_weight='balanced' |
| random_forest | 随机森林 | n_estimators=300, min_samples_leaf=5, max_features='sqrt' | class_weight='balanced_subsample' |
| svm | RBF-SVM | C=1.0, gamma='scale', probability=True | class_weight='balanced' |
| xgboost | XGBoost | n_estimators=300, lr=0.05, max_depth=4, subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0, tree_method='hist' | scale_pos_weight = n_neg/n_pos（仅训练集计算） |

预处理：LR/SVM 用 `StandardScaler`；树模型不缩放。所有预处理、特征选择、PCA 只在训练数据上拟合。

### 3.1 主实验 E1：模型 × 特征组

- 4 模型 × 3 特征组（F1/F2/F3）× 5 seeds = 60 次独立拟合。
- 每次拟合：训练集训练 → 验证集预测概率 → 在验证集上选 F1 最优阈值（候选 0.02~0.98，步长 0.01；并列时取更接近 0.5 者）→ 将该阈值应用于训练/验证/测试 → 记录指标与耗时。
- 同时记录 0.5 默认阈值下的测试 F1/Recall/Precision/Accuracy 作为对照。
- 主指标：PR-AUC（average precision）；辅助：ROC-AUC、F1、Recall、Precision、Accuracy、FNR、FPR。
- 主配置选择：`feature_comparison.csv` 中 **验证集 PR-AUC 均值最高** 的模型×特征组；仅在验证集上选择，不看测试集。若完全并列，取特征更少者，再按模型顺序。
- E1 保存 test 预测概率，供曲线、混淆矩阵、站点/季节误差分析使用。

### 3.2 E2：特征选择

- 特征组 F3（56 维），`SelectKBest(f_classif)`，k ∈ {10, 20, 30}；并包含全特征 k=56 对照。
- 4 模型 × 4 档 × 5 seeds = 80 次拟合。选择器只在训练折内拟合；LR/SVM 在缩放后进入模型，树模型不缩放（f_classif 对单调缩放不敏感）。
- 阈值规则同 E1。另输出训练集 f_classif 得分 Top 20 及被选特征清单。

### 3.3 E3：PCA 降维

- 特征组 F3，先 `StandardScaler` 再 PCA（仅在训练集拟合）。
- 设置：`pca_95`（累计解释方差 ≥ 95%，实际保留主成分数由训练集决定）、`pca_10`、`pca_20`、`pca_30`；并含无 PCA 对照（取自 E1 F3）。
- 4 模型 × 4 个 PCA 设置 × 5 seeds = 80 次拟合；记录保留主成分数、累计解释方差、训练时间与指标。
- 输出完整 PCA 解释方差表 `pca_variance.csv`（56 个成分，训练集拟合）。

### 3.4 E4：类别不平衡策略

- 特征组 F3；4 模型 × 5 策略 × 5 seeds。
- 策略：
  - `none_0.5`：无类别权重，阈值 0.5；
  - `balanced_0.5`：类别权重（RF 用 balanced_subsample，XGB 用 scale_pos_weight），阈值 0.5；
  - `balanced_val_f1`：类别权重 + 验证集 F1 最优阈值（即 E1 主设置，可复用 E1 结果）；
  - `oversample_0.5`：仅训练集内随机过采样至正负 1:1，无类别权重，阈值 0.5；
  - `oversample_val_f1`：仅训练集内随机过采样至 1:1 + 验证集 F1 最优阈值。
- 过采样必须在训练集内部完成（先按训练集拟合缩放等预处理，再对训练数组重采样；验证/测试绝不参与）；记录采样后正例数。

### 3.5 E5：标签阈值敏感性

- 分别用 `label_q90`、`label`(q95)、`label_q99` 作为目标，F3 特征组，4 模型 × 5 seeds，类别权重 balanced，阈值规则同 E1。
- 验证集和测试集正例率随标签阈值改变；记录训练/验证/测试正例数、极端率、验证/测试指标。
- 结论要指出 q99 正例过少带来的估计方差，不能简单断言“阈值不影响”。

### 3.6 E6：训练期扩展窗口时间序列 CV（稳定性补充）

- 仅用训练期数据（2014–2020）做 4 折扩展窗口：验证年份依次为 2017、2018、2019、2020；训练集为之前所有年份。
- 4 模型 × F3 × 4 折 × seeds [42, 2024, 7] = 48 次拟合；类别权重 balanced；不调阈值，报告 PR-AUC、ROC-AUC、F1@0.5。
- 每一折都从头拟合预处理/特征权重；仅作稳定性补充，不参与主配置选择。

### 3.7 E7：解释与误差分析（主配置，seed=42）

- 验证集置换重要性（permutation importance，scoring=average_precision，n_repeats=10，random_state=42），不触碰测试集；输出均值、标准差、排名。
- 测试集按站点、季节分组计算 PR-AUC/ROC-AUC/Precision/Recall/F1/FNR 与正例/预测正例数。
- 测试集 1000 次 bootstrap 重采样，给出 PR-AUC、ROC-AUC、F1、Recall、Precision 的 95% 置信区间。
- 离群稳健性：对主配置，在训练集上拟合 1%/99% 分位截断（winsorization），比较测试指标；用于说明极端值处理影响，不用于主结果。

## 4. 指标定义

- Accuracy=(TP+TN)/(TP+FP+FN+TN)；Precision=TP/(TP+FP)；Recall=TP/(TP+FN)；F1=2PR/(P+R)。
- ROC-AUC = `roc_auc_score`；PR-AUC = `average_precision_score`。
- FNR=1-Recall=FN/(FN+TP)；FPR=FP/(FP+TN)；Specificity=1-FPR。
- 指标计算使用 `sklearn.metrics`；若某组无正例/负例则相应指标为 NaN 并在报告中说明。

## 5. 结果文件字段（最低要求）

### 5.1 `results/model_comparison.csv`（E1，逐次运行，60 行）

必须含：`run_id, model, model_label, feature_group, feature_count, dim_reduction, selection, imbalance_strategy, seed, threshold, train_time_sec, accuracy, precision, recall, f1, roc_auc, pr_auc`（以上无前缀=测试集）；另加 `val_*`、`train_*` 同指标；`test_f1_default, test_recall_default, test_precision_default, test_accuracy_default`；`test_tn, test_fp, test_fn, test_tp`；`train_test_f1_gap, train_test_pr_auc_gap`。

### 5.2 `results/feature_comparison.csv`（E1 聚合）

每组 `model, model_label, feature_group, feature_count, n_seeds`；对 `test_accuracy, test_precision, test_recall, test_f1, test_roc_auc, test_pr_auc, train_f1, train_pr_auc, val_f1, val_pr_auc` 给出 `_mean`/`_std`；加 `overfit_f1_gap_mean, overfit_pr_auc_gap_mean, train_time_sec_mean, threshold_mean`。

### 5.3 `results/confusion_matrix.csv`

E1 全部 60 次运行在测试集上的混淆矩阵：`model, model_label, feature_group, seed, threshold, tn, fp, fn, tp, recall, precision, f1, false_negative_rate, false_positive_rate, specificity`。

### 5.4 `results/predictions_test.csv`（E1 测试集预测明细）

`model, feature_group, seed, date, station_id, station, y_true, y_prob, y_pred, threshold, split`；仅测试集，用于 ROC/PR 曲线与误差分析。

### 5.5 `results/feature_selection_comparison.csv`

`model, model_label, k, n_features, n_seeds, selection_method, test_pr_auc_mean/std, test_f1_mean/std, test_recall_mean/std, test_precision_mean/std, test_roc_auc_mean/std, val_pr_auc_mean/std, train_test_f1_gap_mean, train_time_sec_mean, threshold_mean`。k=56 为全特征对照。

### 5.6 `results/pca_comparison.csv`

`model, model_label, pca_setting, n_components, cumulative_explained_variance, n_seeds, ...test metrics mean/std..., val_pr_auc_mean/std, train_time_sec_mean, threshold_mean`。pca_setting ∈ {none, pca_95, pca_10, pca_20, pca_30}。

### 5.7 `results/pca_variance.csv`

`component, explained_variance_ratio, cumulative_explained_variance`（56 行，训练集标准化后 PCA）。

### 5.8 `results/imbalance_comparison.csv`

`model, model_label, strategy, threshold_rule, n_seeds, threshold_mean, test_pr_auc_mean/std, test_f1_mean/std, test_recall_mean/std, test_precision_mean/std, test_roc_auc_mean/std, test_accuracy_mean/std, train_positives_after_sampling_mean`。

### 5.9 `results/threshold_sensitivity.csv`

`label_name, quantile, model, model_label, n_train_pos, n_val_pos, n_test_pos, train_extreme_rate, val_extreme_rate, test_extreme_rate, threshold_mean, val_pr_auc_mean/std, test_pr_auc_mean/std, test_f1_mean/std, test_recall_mean/std, test_precision_mean/std, test_roc_auc_mean/std`。

### 5.10 `results/cv_results.csv` 与 `cv_summary.csv`

逐折：`fold, val_year, train_start, train_end, val_start, val_end, model, model_label, seed, n_train, n_val, val_positives, pr_auc, roc_auc, f1_05, roc_auc...`；汇总：模型级 mean/std。

### 5.11 `results/feature_importance.csv`

`rank, feature, description_cn, importance_mean, importance_std, method, scoring, evaluation_split`。

### 5.12 `results/station_season_performance.csv`

`grouping, group, model, feature_group, seed, threshold, n, n_positive, n_predicted_positive, precision, recall, f1, roc_auc, pr_auc, false_negative_rate`。

### 5.13 其他

`results/best_config.json`、`results/bootstrap_ci.csv`、`results/outlier_robustness.csv`、`results/experiment_log.json`、`results/selected_features_top20.csv`。

## 6. 绘图（07）最低要求

生成下列 PNG（命名固定）：`variable_distribution.png`（由 01 已生成，07 可保留/重绘）、`extreme_count.png`、`correlation_heatmap.png`、`model_metrics_comparison.png`、`feature_count_performance.png`、`pca_explained_variance.png`、`roc_curve.png`、`pr_curve.png`、`confusion_matrix.png`、`feature_importance.png`、`error_bars.png`；建议补充 `imbalance_comparison.png`、`threshold_sensitivity.png`、`station_season_performance.png`、`cv_stability.png`。

要求：中文正常显示、统一配色（见 `src/plotting.py`）、图注/坐标轴清晰、可直接嵌入报告；模型色：LR 蓝、RF 绿、SVM 橙、XGB 紫；F1/F2/F3 用蓝色系深浅。

## 7. 报告与 README

- `docs/project_report.pdf`（中文，≥5–8 页，建议 10–12 页），覆盖 16 个规定章节；全部数字必须来自脚本结果，不得手写猜测；引用图表与结果文件；诚实说明局限（多源默认匹配网格数据、自定义阈值、q95 阈值偏低、仅 3 站、2023 年极端事件、验证集调参、阈值敏感性、季节依赖、仅前期气象信息等）。
- `README.md`：项目目标、数据来源、环境、安装、运行顺序、主要结果表、个人贡献、不足与计划、参考资料、目录结构、截图、复现说明。
- 报告必须有“个人贡献”与“参考资料”；个人身份信息留待作者填写，不得编造姓名/学号。

## 8. 质量门槛

- `pytest -q` 全部通过。
- 所有结果文件可被 `07/08` 脚本从 `results/` 读取；不存在 NaN 字符串混入。
- 从命令行按 README 顺序可复现：00→01→02→03→04→05→06→07→08。
- 验证者需独立检查：特征无未来泄漏、标准化/选择/PCA 仅训练折拟合、阈值仅验证集选择、测试集未参与决策、数字与报告一致。
