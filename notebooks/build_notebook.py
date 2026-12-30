"""Generate and execute notebooks/exploratory_analysis.ipynb."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "exploratory_analysis.ipynb"
cells: list = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""# 极端降水识别：探索性数据分析与结果概览

**项目**：基于多变量与滞后特征的极端降水识别及高维特征对比分析  
**数据**：北京、天津、石家庄 2014–2023 年日尺度再分析数据（Open-Meteo Historical API 默认多源：ERA5 / ERA5-Land / ECMWF IFS；未固定 `models` 参数）  
**任务**：用第 t-1 日及更早的气象信息，判断第 t 日是否发生站点极端降水（训练期 95% 分位阈值）。

本 notebook 用于：
1. 检查数据质量、标签定义、时间划分与类别不平衡；
2. 探索极端事件的季节/站点差异，以及特征的相关结构与单变量信号；
3. 在建模完成后展示 `results/` 中的主要实验结果（自动判断结果文件是否存在）。

> **重要声明**：本 notebook 的相关性/单变量分析只用于理解数据，不用于挑选模型特征；正式的特征选择、标准化、PCA 与阈值选择都严格在训练折/验证集内完成。95% 分位是项目自定义的相对极端事件定义，不等同于官方极端事件标准。

**复现**：先按 README 顺序运行 `src/00`–`src/06` 生成数据与结果，再执行本 notebook。
""")

code("""from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd()
if not (ROOT / "config.yaml").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from plotting import (
    setup_style, STATION_COLORS, STATION_LABELS, MODEL_COLORS,
    GROUP_COLORS, feature_display,
)
from common import MODEL_LABELS
from features import F3_FEATURES, feature_groups

%matplotlib inline
setup_style()
plt.rcParams["figure.dpi"] = 110
pd.set_option("display.max_columns", 35)
pd.set_option("display.width", 180)

raw = pd.read_csv(ROOT / "data/raw/weather_raw.csv", encoding="utf-8-sig", parse_dates=["date"])
clean = pd.read_csv(ROOT / "data/processed/clean_data.csv", encoding="utf-8-sig", parse_dates=["date"])
model = pd.read_csv(ROOT / "data/processed/modeling_dataset.csv", encoding="utf-8-sig", parse_dates=["date"])

season_map = {12: "冬季", 1: "冬季", 2: "冬季", 3: "春季", 4: "春季", 5: "春季",
              6: "夏季", 7: "夏季", 8: "夏季", 9: "秋季", 10: "秋季", 11: "秋季"}
model["month"] = model["date"].dt.month
model["year"] = model["date"].dt.year
model["season"] = model["month"].map(season_map)

SPLIT_LABELS = {"train": "训练集", "val": "验证集", "test": "测试集"}
SPLIT_COLORS = {"train": "#4C78A8", "val": "#F28E2B", "test": "#59A14F"}

print(f"pandas {pd.__version__} | numpy {np.__version__} | matplotlib {plt.matplotlib.__version__}")
print("路径口径: 均相对项目根目录；原始/处理/结果/图表分别位于 data/、results/、figures/")
print(f"建模样本: {len(model):,} 行 × {model.shape[1]} 列 | 极端事件: {int(model['label'].sum()):,} 个 ({model['label'].mean():.2%})")
""")

md("""## 1. 数据概览

数据为 Open-Meteo Historical API 默认组合的网格再分析日尺度序列（综合 ERA5、ERA5-Land 与 ECMWF IFS；本项目未固定单一 `models` 参数），覆盖三个华北平原城市。原始数据 15 个逐日气象变量，预热期（每站前 7 日）后进入建模。
""")

code("""station_summary = (
    raw.groupby(["station_id", "station"])
    .agg(开始日期=("date", "min"), 结束日期=("date", "max"), 行数=("date", "size"), 日数=("date", "nunique"))
    .reset_index()
)
display(station_summary)

raw_summary = pd.read_csv(ROOT / "results/raw_variable_summary.csv", encoding="utf-8-sig")
display(raw_summary[["description_cn", "unit_raw", "mean", "std", "min", "median", "q99", "max"]].round(2))

clean_stats = pd.read_csv(ROOT / "results/data_statistics.csv", encoding="utf-8-sig")
display(clean_stats[clean_stats["stage"] == "clean"][["station", "n_rows", "n_days", "start_date", "end_date", "missing_cells", "duplicate_rows", "outlier_flags_iqr"]])
print(f"原始数据: {len(raw):,} 行 | 清洗后: {len(clean):,} 行 | 建模集: {len(model):,} 行")
print("清洗策略: 去重、连续日网格、单位统一（风速 m/s、日照 h）、物理越界置空、非降水输入最多 2 日因果前向填充；极端降水与 IQR 离群值全部保留。")
print("缺失与重复: 原始 0 缺失 / 0 重复；预处理后无缺失，离群仅标记不删除。")
""")

md("""**初步观察**：三站各 3,652 天，样本量完全平衡；Open-Meteo 再分析数据完整度很高，因此本项目的清洗不会改变样本量或极端事件数。数据质量检查见 `results/data_quality.json` 与 `results/cleaning_report.json`。
""")

md("""## 2. 标签定义、阈值与类别不平衡

主标签使用**训练期（2014-01-01 至 2020-12-31）**各站日降水量的 95% 分位作为固定阈值，再应用于验证/测试集；90% 与 99% 分位作为敏感性标签。
""")

code("""thresholds = pd.read_csv(ROOT / "results/label_thresholds.csv", encoding="utf-8-sig")
display(thresholds[["station", "train_mean_daily_precip_mm", "q90_train_mm", "q95_train_mm", "q99_train_mm", "q90_full_mm", "q95_full_mm", "q99_full_mm"]])

split_summary = pd.read_csv(ROOT / "results/split_summary.csv", encoding="utf-8-sig")
display(split_summary[["split", "start_date", "end_date", "n_days", "n_rows", "n_extreme", "extreme_rate", "share_of_rows"]])

label_counts = (model.groupby("split")["label"].agg(n="size", events="sum").reindex(["train", "val", "test"]))
label_counts["rate"] = label_counts["events"] / label_counts["n"]
label_counts.index = [SPLIT_LABELS[s] for s in label_counts.index]
display(label_counts)

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3))
order = ["train", "val", "test"]
x = np.arange(len(order))
counts = [int(model.loc[model["split"] == s, "label"].sum()) for s in order]
bars = axes[0].bar(x, counts, color=[SPLIT_COLORS[s] for s in order], width=0.58)
for b, v in zip(bars, counts):
    axes[0].text(b.get_x() + b.get_width() / 2, v + 1.5, str(v), ha="center", va="bottom", fontweight="bold")
axes[0].set_xticks(x, [SPLIT_LABELS[s] for s in order])
axes[0].set_ylabel("极端事件数（行）")
axes[0].set_title("各集合极端事件数量")
axes[0].set_ylim(0, max(counts) * 1.18)

for i, s in enumerate(order):
    sub = model[model["split"] == s]
    per_station = sub.groupby("station_id")["label"].mean().reindex(["beijing", "tianjin", "shijiazhuang"])
    axes[1].bar(np.arange(3) + (i - 1) * 0.25, per_station.values, width=0.24,
                color=SPLIT_COLORS[s], label=SPLIT_LABELS[s])
axes[1].set_xticks(np.arange(3), [STATION_LABELS[s] for s in ["beijing", "tianjin", "shijiazhuang"]])
axes[1].set_ylabel("极端事件率")
axes[1].set_title("分站点极端事件率")
axes[1].legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0))
axes[1].set_ylim(0, 0.09)
fig.suptitle("类别分布与时间划分（主标签 q95，训练期阈值）", y=1.02)
fig.tight_layout()
plt.show()

print(f"总体正例率: {model['label'].mean():.4%}；多数类基线准确率: {1 - model['label'].mean():.4%}")
print(f"随机分类的 PR-AUC 基线约等于正例率 ({model['label'].mean():.3f})，因此 Accuracy 高并不代表模型有识别能力。")
""")

md("""**观察**：类别明显不平衡（极端事件约占 5.4%），因此后续重点看 PR-AUC、Recall、F1 与漏报率，而不是 Accuracy。验证集与测试集正例率（约 6.0%–6.1%）高于训练集，说明事件发生频率存在年际波动；评估时需结合 PR-AUC 基线（约 0.061）解读。训练集阈值仅由 2014–2020 年估计，避免使用验证/测试期信息。
""")

md("""## 3. 极端事件的时间与站点分布

极端降水在华北平原具有显著季节集中性。下面分别查看月分布、年际变化和站点×季节结构。
""")

code("""monthly = model.groupby("month").agg(n=("label", "size"), events=("label", "sum"))
monthly["rate"] = monthly["events"] / monthly["n"]
yearly = model.groupby("year").agg(n=("label", "size"), events=("label", "sum"))
yearly["rate"] = yearly["events"] / yearly["n"]
annual_station = model.groupby(["year", "station_id"])["label"].sum().unstack(fill_value=0).reindex(columns=["beijing", "tianjin", "shijiazhuang"])
season_order = ["春季", "夏季", "秋季", "冬季"]
season_station = model.groupby(["station_id", "season"])["label"].sum().unstack().reindex(index=["beijing", "tianjin", "shijiazhuang"], columns=season_order)

fig = plt.figure(figsize=(16.2, 4.8), layout="constrained")
gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.15, 1.05], wspace=0.05)
ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[0, 1])
ax3 = fig.add_subplot(gs[0, 2])

ax1.bar(monthly.index, monthly["events"], color="#9ECAE1", edgecolor="#2171B5", linewidth=0.9)
ax1.set_xticks(range(1, 13))
ax1.set_xlabel("月份")
ax1.set_ylabel("极端事件数", color="#2171B5")
ax1.set_title("月分布：7–8 月高度集中")
ax1b = ax1.twinx()
ax1b.plot(monthly.index, monthly["rate"], color="#C0392B", marker="o", linewidth=1.8)
ax1b.set_ylabel("事件率", color="#C0392B")
ax1b.grid(False)
ax1.set_ylim(0, monthly["events"].max() * 1.18)

bottom = np.zeros(len(annual_station))
for sid in ["beijing", "tianjin", "shijiazhuang"]:
    ax2.bar(annual_station.index, annual_station[sid], bottom=bottom, color=STATION_COLORS[sid],
            label=STATION_LABELS[sid], width=0.72)
    bottom += annual_station[sid].to_numpy()
for i, v in enumerate(bottom):
    ax2.text(annual_station.index[i], v + 1.0, f"{int(v)}", ha="center", va="bottom", fontsize=8.5)
ax2.set_xticks(annual_station.index)
ax2.set_xlabel("年份")
ax2.set_ylabel("极端事件数")
ax2.set_title("年际变化（按站点堆叠）")
ax2.legend(ncol=3, loc="upper left", fontsize=8.5)
ax2.set_ylim(0, bottom.max() * 1.2)

width = 0.24
for j, sid in enumerate(["beijing", "tianjin", "shijiazhuang"]):
    ax3.bar(np.arange(4) + (j - 1) * width, season_station.loc[sid].values, width=width,
            color=STATION_COLORS[sid], label=STATION_LABELS[sid])
ax3.set_xticks(np.arange(4), season_order)
ax3.set_ylabel("极端事件数")
ax3.set_title("季节 × 站点分布")
ax3.legend(fontsize=8.5, loc="upper right")

fig.suptitle("极端降水事件的时间与站点分布（2014–2023，主标签 q95）")
plt.show()

jja_share = monthly.loc[[6, 7, 8], "events"].sum() / monthly["events"].sum()
ja_share = monthly.loc[[7, 8], "events"].sum() / monthly["events"].sum()
print(f"7–8 月事件占比: {ja_share:.1%}；夏季（6–8 月）占比: {jja_share:.1%}；冬季仅 {int(monthly.loc[[12, 1, 2], 'events'].sum())} 个事件。")
print(f"事件最多的年份: {int(yearly['events'].idxmax())} 年（{int(yearly['events'].max())} 个，事件率 {yearly['rate'].max():.1%}）；事件率最低年份: {int(yearly['rate'].idxmin())} 年。")
print("站点 × 季节事件数：")
display(season_station)
""")

md("""**观察**：
- 极端事件具有极强的季节集中性，7–8 月贡献约 58% 的事件，6–8 月合计约 67%，6–9 月合计约 76%；冬季仅 9 个事件（约 1.5%）。
- 2021 年事件数最多（84 个），说明年际波动不可忽略；验证集与测试集事件率也高于训练集。
- 三个站点的事件总数接近，但季节构成略有差异（石家庄春季事件相对较多）。
- 这意味着日历/季节特征既可能提供真实的气候背景信息，也可能让模型走“季节捷径”。正式实验必须使用**按时间划分**的验证/测试集，并检查春/秋季误报与夏季漏报；不能把测试期的事件完全当作同分布样本。
""")

md("""## 4. 特征相关结构与单变量信号

以下分析只作描述性探索：Spearman 相关用于观察前一日降水、温湿压与极端事件标签的单调关联，以及特征之间的共线性。该分析**不用于**选择进入模型的特征；正式的特征选择只在训练折内拟合。
""")

code("""spearman = model[F3_FEATURES + ["label"]].corr(method="spearman")["label"].drop("label")
spearman = spearman.sort_values(key=lambda s: s.abs(), ascending=False)
top15 = spearman.head(15).iloc[::-1]

fig, ax = plt.subplots(figsize=(9.2, 5.6))
colors = ["#C0392B" if v > 0 else "#4C78A8" for v in top15.values]
bars = ax.barh([feature_display(f) for f in top15.index], top15.values, color=colors, alpha=0.88)
for b, v in zip(bars, top15.values):
    ax.text(v + (0.004 if v >= 0 else -0.004), b.get_y() + b.get_height() / 2, f"{v:+.3f}",
            va="center", ha="left" if v >= 0 else "right", fontsize=8.5)
ax.axvline(0, color="#444444", linewidth=0.8)
ax.set_xlabel("与极端降水标签的 Spearman 相关系数（全期描述性）")
ax.set_title("单变量信号 Top 15（全期描述性，不用于模型特征选择）")
ax.set_xlim(-0.05, max(0.34, top15.max() + 0.06))
fig.tight_layout()
plt.show()

print("与标签相关性最高的 10 个特征（仅作 EDA）：")
print(spearman.head(10).round(3).to_string())
""")

code("""corr_matrix = model[F3_FEATURES].corr(method="spearman")
pairs = []
for i, a in enumerate(F3_FEATURES):
    for b in F3_FEATURES[i + 1:]:
        pairs.append((a, b, corr_matrix.loc[a, b]))
pairs_df = pd.DataFrame(pairs, columns=["feature_a", "feature_b", "spearman_r"])
pairs_df["abs_r"] = pairs_df["spearman_r"].abs()
print("特征间高共线性对（|Spearman r| ≥ 0.85，Top 12）：")
print(pairs_df.sort_values("abs_r", ascending=False).head(12)[["feature_a", "feature_b", "spearman_r"]].round(3).to_string(index=False))

sel = ["precip_lag1", "precip_sum3", "precip_sum7", "precip_max3", "wet_days3",
       "rh_mean_lag1", "rh_mean_ma3", "pressure_lag1", "temp_mean_lag1",
       "dew_point_lag1", "wind_speed_lag1", "cloud_cover_lag1",
       "temp_x_rh", "is_rainy_season", "month_cos", "precip_sum3_x_wind"]
heat = model[sel].corr(method="spearman")
fig, ax = plt.subplots(figsize=(11.2, 9.0))
im = ax.imshow(heat.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(sel)), [feature_display(f) for f in sel], rotation=45, ha="right", fontsize=8.8)
ax.set_yticks(range(len(sel)), [feature_display(f) for f in sel], fontsize=8.8)
for i in range(len(sel)):
    for j in range(len(sel)):
        v = heat.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.1,
                color="white" if abs(v) > 0.55 else "#222222")
ax.set_title("代表性特征的 Spearman 相关矩阵（全期描述性）")
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.78, label="Spearman ρ")
fig.tight_layout()
plt.show()
""")

md("""**观察**：
- 与极端事件关联最强的单变量包括前 1 日降水、露点温度、湿度、最低气温和前几日累计降水（|ρ| 约 0.23–0.29），单变量信号总体偏弱，说明极端降水不是简单的“头一天下雨→第二天极端”规则。
- 温度、湿度和降水族内部存在强共线性：例如 `precip_sum3` 与 `precip_max3` 相关接近 1，湿度滑动均值与 lag1 约 0.88，气压与温度约 −0.85；这为高维模型的共线性、过拟合风险以及 PCA/特征选择的必要性提供了直观背景。
- 单变量相关可能被季节混杂（温度/湿度/雨季同时随季节变化），相关不等于因果；后续需要靠时间外验证和验证集重要性判断真实预测贡献。
""")

md("""## 5. 建模结果概览（读取 `results/`）

以下内容来自 `src/05_train_models.py` 与 `src/06_feature_analysis.py` 的实际输出。若结果文件尚不存在，本节会给出提示；运行完整流程后重新执行本 notebook 即可看到完整结果。
""")

code("""res_dir = ROOT / "results"
fig_dir = ROOT / "figures"
have_results = (res_dir / "feature_comparison.csv").exists() and (res_dir / "best_config.json").exists()
print("结果文件状态:", "已生成" if have_results else "尚未生成（请先运行 05/06；当前仅展示 EDA）")
if have_results:
    fc = pd.read_csv(res_dir / "feature_comparison.csv", encoding="utf-8-sig")
    mc = pd.read_csv(res_dir / "model_comparison.csv", encoding="utf-8-sig")
    best = json.loads((res_dir / "best_config.json").read_text(encoding="utf-8"))
    model_order = ["logistic_regression", "random_forest", "svm", "xgboost"]
    group_order = ["F1", "F2", "F3"]
    pr_pivot = fc.pivot(index="model", columns="feature_group", values="test_pr_auc_mean").reindex(index=model_order, columns=group_order)
    f1_pivot = fc.pivot(index="model", columns="feature_group", values="test_f1_mean").reindex(index=model_order, columns=group_order)
    pr_pivot.index = [MODEL_LABELS[m] for m in pr_pivot.index]
    f1_pivot.index = [MODEL_LABELS[m] for m in f1_pivot.index]
    print("E1 测试集 PR-AUC（5 seeds 均值）：")
    display(pr_pivot.round(3))
    print("E1 测试集 F1（验证集 F1 最优阈值，5 seeds 均值）：")
    display(f1_pivot.round(3))
    best_row = fc.loc[fc["val_pr_auc_mean"].idxmax()]
    print("按验证集 PR-AUC 均值选出的主配置（不看测试集）：", MODEL_LABELS.get(best_row["model"], best_row["model"]), "/", best_row["feature_group"])
    print("best_config.json：")
    print(json.dumps(best, ensure_ascii=False, indent=2)[:1200])
    show_cols = ["model_label", "feature_group", "feature_count", "test_pr_auc_mean", "test_pr_auc_std", "test_f1_mean", "test_recall_mean", "test_precision_mean", "test_roc_auc_mean", "overfit_f1_gap_mean"]
    display(fc[(fc["model"] == best_row["model"]) & (fc["feature_group"] == best_row["feature_group"])][show_cols].round(3))
    for name in ["model_metrics_comparison.png", "feature_count_performance.png", "error_bars.png"]:
        p = fig_dir / name
        if p.exists():
            from IPython.display import Image, display as show
            print(f"图表: figures/{name}")
            show(Image(filename=str(p), width=920))
else:
    print("尚未找到 results/feature_comparison.csv 或 best_config.json；运行 05/06 后重跑本 notebook。")
""")

md("""## 6. 高维特征分析结果（E2–E7）

本节汇总特征选择、PCA、类别不平衡、标签阈值敏感性、时间序列 CV 与特征重要性。所有表格来自 `results/`。
""")

code("""if have_results:
    fs_path = res_dir / "feature_selection_comparison.csv"
    pca_path = res_dir / "pca_comparison.csv"
    if fs_path.exists():
        fs = pd.read_csv(fs_path, encoding="utf-8-sig")
        fs_pivot = fs.pivot_table(index="model", columns="k", values="test_pr_auc_mean", aggfunc="mean")
        fs_pivot = fs_pivot.reindex(index=[m for m in model_order if m in fs_pivot.index])
        fs_pivot.index = [MODEL_LABELS[m] for m in fs_pivot.index]
        print("E2 特征选择：测试集 PR-AUC（行=模型，列=保留特征数 k；k=56 为全特征对照）")
        display(fs_pivot.round(3))
    else:
        print("未找到 feature_selection_comparison.csv")
    if pca_path.exists():
        pca = pd.read_csv(pca_path, encoding="utf-8-sig")
        pca_order = [c for c in ["none", "pca_95", "pca_10", "pca_20", "pca_30"] if c in set(pca["pca_setting"])]
        pca_pivot = pca.pivot_table(index="model", columns="pca_setting", values="test_pr_auc_mean", aggfunc="mean")
        pca_pivot = pca_pivot.reindex(index=[m for m in model_order if m in pca_pivot.index], columns=pca_order)
        pca_pivot.index = [MODEL_LABELS[m] for m in pca_pivot.index]
        print("E3 PCA：测试集 PR-AUC（行=模型，列=降维设置）")
        display(pca_pivot.round(3))
        comp = pca.groupby("pca_setting").agg(n_components=("n_components", "first"), cum_var=("cumulative_explained_variance", "first")).reindex(pca_order)
        print("PCA 保留成分数与累计解释方差：")
        display(comp.round(3))
    else:
        print("未找到 pca_comparison.csv")
    var_path = res_dir / "pca_variance.csv"
    if var_path.exists():
        pv = pd.read_csv(var_path, encoding="utf-8-sig")
        n95 = int((pv["cumulative_explained_variance"] < 0.95).sum()) + 1
        print(f"F3 特征训练集 PCA：达到 95% 累计解释方差需要 {n95} 个主成分；前 10 个主成分累计解释 {pv.loc[min(9, len(pv) - 1), 'cumulative_explained_variance']:.1%}。")
else:
    print("等待建模结果后展示 E2/E3。")
""")

code("""if have_results:
    for fname, label in [("imbalance_comparison.csv", "E4 类别不平衡策略"),
                         ("threshold_sensitivity.csv", "E5 标签阈值敏感性")]:
        path = res_dir / fname
        if path.exists():
            df = pd.read_csv(path, encoding="utf-8-sig")
            print(f"{label}（{fname}）：")
            if fname == "imbalance_comparison.csv":
                pv = df.pivot_table(index="model", columns="strategy", values="test_f1_mean", aggfunc="mean")
                pv.index = [MODEL_LABELS.get(m, m) for m in pv.index]
                display(pv.round(3))
                pv2 = df.pivot_table(index="model", columns="strategy", values="test_pr_auc_mean", aggfunc="mean")
                pv2.index = [MODEL_LABELS.get(m, m) for m in pv2.index]
                print("对应测试集 PR-AUC：")
                display(pv2.round(3))
            else:
                pv = df.pivot_table(index="model", columns="quantile", values="test_pr_auc_mean", aggfunc="mean")
                pv.index = [MODEL_LABELS.get(m, m) for m in pv.index]
                display(pv.round(3))
                pv2 = df.pivot_table(index="model", columns="quantile", values="test_f1_mean", aggfunc="mean")
                pv2.index = [MODEL_LABELS.get(m, m) for m in pv2.index]
                print("对应测试集 F1：")
                display(pv2.round(3))
        else:
            print(f"未找到 {fname}")
    cv_path = res_dir / "cv_summary.csv"
    if cv_path.exists():
        cv = pd.read_csv(cv_path, encoding="utf-8-sig")
        print("E6 训练期扩展窗口时间序列 CV：")
        display(cv.round(3))
    imp_path = res_dir / "feature_importance.csv"
    if imp_path.exists():
        imp = pd.read_csv(imp_path, encoding="utf-8-sig")
        keep = [c for c in ["rank", "description_cn", "importance_mean", "importance_std"] if c in imp.columns]
        print("E7 主配置验证集置换重要性 Top 12：")
        display(imp.head(12)[keep].round(4))
    ss_path = res_dir / "station_season_performance.csv"
    if ss_path.exists():
        ss = pd.read_csv(ss_path, encoding="utf-8-sig")
        keep = [c for c in ["grouping", "group", "n", "n_positive", "n_predicted_positive", "precision", "recall", "f1", "pr_auc", "false_negative_rate"] if c in ss.columns]
        print("E7 主配置测试集站点/季节分组表现：")
        display(ss[keep].round(3))
    for name in ["feature_importance.png", "pca_explained_variance.png", "confusion_matrix.png", "station_season_performance.png"]:
        p = fig_dir / name
        if p.exists():
            from IPython.display import Image, display as show
            print(f"图表: figures/{name}")
            show(Image(filename=str(p), width=900))
else:
    print("等待建模结果后展示 E4–E7。")
""")

md("""## 7. 小结与阅读提示

- **任务定义**：极端降水为正类（约 5.4%），属于典型的不平衡二分类；Accuracy 不是主指标，PR-AUC 的随机基线约等于正例率（0.054；测试集约 0.061），召回率、F1 与漏报率更关键。
- **时间结构**：事件集中在夏季（7–8 月约 58%，6–9 月约 76%），2021 年事件偏多；按时间划分的测试集覆盖 2022-07 至 2023-12，包含不同年际背景，不能简单用随机划分替代。
- **高维与共线性**：56 个特征中存在大量高度相关的前期降水族、温湿压族；高维模型可能过拟合，线性模型可借助正则化、特征选择或 PCA 降低方差，但这些方法是否有效需由验证集与重复实验判断。
- **阈值与评估**：95% 分位阈值（每站约 7.8–9.2 mm）是项目自定义的“相对极端”口径，阈值偏低、并非官方极端事件标准；90%/99% 敏感性分析用于检验结论对标签定义的稳健性。
- **诚实性**：本 notebook 的相关性分析不参与模型特征选择；正式实验中的标准化、特征选择、PCA、过采样与阈值调优均需在训练/验证集内完成。完整实验结论以 `results/` 与 `docs/project_report.pdf` 为准。

### 复现命令

```powershell
python src/00_download_data.py
python src/01_check_data.py
python src/02_clean_data.py
python src/03_make_features.py
python src/04_make_labels.py
python src/05_train_models.py
python src/06_feature_analysis.py
python src/07_make_figures.py
python notebooks/build_notebook.py --execute
```

### 参考

- Open-Meteo Historical Weather API: <https://open-meteo.com/en/docs/historical-weather-api>
- Open-Meteo 默认多源再分析（ERA5 / ERA5-Land / ECMWF IFS）：<https://open-meteo.com/en/docs/historical-weather-api>；ERA5 文献: Hersbach et al. (2020), *The ERA5 global reanalysis*, QJRMS.
- 项目内部文档: `docs/experiment_protocol.md`、`docs/project_report.pdf`、`README.md`。
""")


def build():
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"name": "extreme-rainfall-ml", "display_name": "Python (extreme-rainfall-ml)", "language": "python"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        "title": "极端降水识别：探索性数据分析与结果概览",
    }
    return nb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true", help="用 nbclient 执行并保存输出")
    args = parser.parse_args()
    nb = build()
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    if args.execute:
        from jupyter_client.kernelspec import find_kernel_specs
        from nbclient import NotebookClient
        os.environ.setdefault("JUPYTER_PATH", str(ROOT / ".venv" / "share" / "jupyter"))
        # 运行期临时文件放到 .venv/.tmp（已被 .gitignore 忽略），避免在仓库根目录留下杂物；
        # 同时避免用户目录只读时 IPython history.sqlite 报错。
        tmp_root = ROOT / ".venv" / ".tmp"
        (tmp_root / "ipython").mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("IPYTHONDIR", str(tmp_root / "ipython"))
        os.environ.setdefault("TMP", str(tmp_root))
        os.environ.setdefault("TEMP", str(tmp_root))
        specs = find_kernel_specs()
        kernel_name = "extreme-rainfall-ml" if "extreme-rainfall-ml" in specs else "python3"
        print(f"Executing with kernel: {kernel_name}")
        client = NotebookClient(nb, timeout=900, kernel_name=kernel_name,
                                resources={"metadata": {"path": str(ROOT)}})
        client.execute()
        nbf.write(nb, NOTEBOOK_PATH)
        print(f"Executed notebook saved: {NOTEBOOK_PATH}")
    else:
        nbf.write(nb, NOTEBOOK_PATH)
        print(f"Notebook written (not executed): {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()


