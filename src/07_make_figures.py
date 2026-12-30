"""07_make_figures.py — 生成全部项目图表（数据类 + 实验类）。

用法：
    python src/07_make_figures.py              # 生成所有可用图表（依赖 results/ 结果；缺失则跳过并提示）
    python src/07_make_figures.py --only-data  # 仅生成数据类图（不依赖建模结果）
    python src/07_make_figures.py --only model_metrics_comparison,roc_curve

设计约定：
- 统一使用 src/plotting.py 的中文字体、配色与保存函数；
- 图标题为描述性文字，不嵌入“图 N”编号，编号由报告排版决定；
- 每张图均在图下注明数据来源、计算口径与必要的基线/限制；
- 不臆造数据：模型类图只读取 results/ 下由 05/06 脚本生成的文件。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

from common import (GROUP_LABELS, MODEL_LABELS, MODEL_ORDER, MODEL_SHORT_LABELS,
                    ROOT, load_config, read_csv, rel_path, save_json)
from features import F1_FEATURES, F2_FEATURES, F3_FEATURES, FEATURE_LABELS
from plotting import (ACCENT, GROUP_COLORS, MODEL_COLORS, NEUTRAL, STATION_COLORS,
                      STATION_LABELS, feature_display, savefig, setup_style)

CFG = load_config()
FIG_DIR = rel_path(CFG["paths"]["figures_dir"])
RESULT_DIR = rel_path(CFG["paths"]["results_dir"])
NOTE_COLOR = "#5A5A5A"
INK = "#25313C"

DATA_FIGURES = ["variable_distribution", "extreme_count", "correlation_heatmap"]
EXPERIMENT_FIGURES = [
    "model_metrics_comparison",
    "feature_count_performance",
    "pca_explained_variance",
    "roc_curve",
    "pr_curve",
    "confusion_matrix",
    "feature_importance",
    "error_bars",
    "imbalance_comparison",
    "threshold_sensitivity",
    "station_season_performance",
    "cv_stability",
    "feature_selection_comparison",
    "pca_performance",
]


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------
def result_path(name: str) -> Path:
    return RESULT_DIR / name


def load_result(name: str) -> pd.DataFrame | None:
    p = result_path(name)
    if not p.exists():
        return None
    try:
        return read_csv(p)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] 读取 {name} 失败: {exc}")
        return None


def load_json_result(name: str) -> dict[str, Any] | None:
    p = result_path(name)
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def model_label(key: str) -> str:
    return MODEL_LABELS.get(key, key)


def footnote(fig: plt.Figure, text: str, y: float = 0.012, size: float = 8.0) -> None:
    fig.text(0.5, y, text, ha="center", va="bottom", fontsize=size,
             color=NOTE_COLOR, linespacing=1.35)


def suptitle(fig: plt.Figure, text: str, y: float = 0.985) -> None:
    fig.suptitle(text, x=0.5, y=y, ha="center", va="top",
                 fontsize=15, fontweight="bold", color=INK)


def style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.grid(True, axis=grid_axis, color="#E5E5E5", linewidth=0.75)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def fmt_pct(x: float, digits: int = 1) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x * 100:.{digits}f}%"


def fmt_num(x: float, digits: int = 3) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.{digits}f}"


def save_and_log(fig: plt.Figure, name: str, manifest: list[dict[str, Any]], desc: str, source: str) -> None:
    out = FIG_DIR / f"{name}.png"
    savefig(fig, out)
    manifest.append({"file": f"figures/{name}.png", "title": desc, "source": source})
    print(f"[saved] figures/{name}.png")


# ---------------------------------------------------------------------------
# 数据类图 1：变量分布（重绘，统一单位与风格）
# ---------------------------------------------------------------------------
def fig_variable_distribution(manifest: list[dict[str, Any]]) -> None:
    clean = read_csv(CFG["data"]["clean_file"])
    clean["date"] = pd.to_datetime(clean["date"])
    panels = [
        ("precip", "日降水量（log1p 变换，mm）", True),
        ("temp_mean", "日平均气温 (°C)", False),
        ("temp_max", "日最高气温 (°C)", False),
        ("temp_min", "日最低气温 (°C)", False),
        ("rh_mean", "日平均相对湿度 (%)", False),
        ("dew_point", "日平均露点温度 (°C)", False),
        ("pressure", "日平均气压 (hPa)", False),
        ("wind_speed", "日平均风速 (m/s)", False),
        ("shortwave", "日短波辐射 (MJ/m²)", False),
        ("et0", "参考蒸散量 (mm)", False),
        ("sunshine", "日照时数 (h)", False),
        ("cloud_cover", "日平均云量 (%)", False),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(13.2, 9.7))
    axes = axes.ravel()
    station_order = ["beijing", "tianjin", "shijiazhuang"]
    for ax, (var, title, log_transform) in zip(axes, panels):
        vals_all = []
        for sid in station_order:
            s = clean.loc[clean["station_id"] == sid, var].dropna().astype(float)
            if log_transform:
                s = np.log1p(s)
            vals_all.append(s.to_numpy())
        lo = min(np.nanpercentile(v, 0.5) for v in vals_all)
        hi = max(np.nanpercentile(v, 99.5) for v in vals_all)
        bins = np.linspace(lo, hi, 34)
        for sid, vals in zip(station_order, vals_all):
            ax.hist(vals, bins=bins, density=True, histtype="stepfilled", alpha=0.22,
                    color=STATION_COLORS[sid], label=STATION_LABELS[sid])
            ax.hist(vals, bins=bins, density=True, histtype="step", linewidth=1.35,
                    color=STATION_COLORS[sid])
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=7)
        ax.set_ylabel("密度", fontsize=9.0)
        ax.tick_params(labelsize=8.4)
        ax.grid(True, axis="y", color="#E8E8E8", linewidth=0.65)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles = [mpatches.Patch(color=STATION_COLORS[s], alpha=0.65, label=STATION_LABELS[s]) for s in station_order]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.955), fontsize=10.5)
    suptitle(fig, "三站主要气象要素的日尺度分布（2014–2023）")
    footnote(fig, "数据：Open-Meteo 历史天气 API 默认多源日尺度数据（ERA5/ERA5-Land/IFS 等最佳匹配；北京、天津、石家庄，n=10,956 站-日）；已统一单位（风速 m/s、日照 h）。\n"
                  "阴影为各站经验密度；降水经 log1p 变换并在 0.5%–99.5% 分位范围内显示；云量在 0% 与 100% 处有堆积，属格点气象产品特征。")
    fig.tight_layout(rect=[0.0, 0.055, 1.0, 0.93])
    save_and_log(fig, "variable_distribution", manifest,
                 "三站主要气象要素日尺度分布", "data/processed/clean_data.csv")


# ---------------------------------------------------------------------------
# 数据类图 2：极端事件时间分布
# ---------------------------------------------------------------------------
def fig_extreme_count(manifest: list[dict[str, Any]]) -> None:
    df = read_csv(CFG["data"]["modeling_file"])
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    order = ["beijing", "tianjin", "shijiazhuang"]
    years = sorted(df["year"].unique())
    months = list(range(1, 13))
    fig = plt.figure(figsize=(12.8, 9.8))
    gs = GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.25)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])
    # (a) 年度堆叠柱
    pivot_year = df.pivot_table(index="year", columns="station_id", values="label", aggfunc="sum", fill_value=0)
    bottom = np.zeros(len(years))
    for sid in order:
        vals = pivot_year.reindex(years, fill_value=0)[sid].to_numpy() if sid in pivot_year.columns else np.zeros(len(years))
        ax1.bar(years, vals, bottom=bottom, width=0.68, color=STATION_COLORS[sid],
                edgecolor="white", linewidth=0.7, label=STATION_LABELS[sid], zorder=3)
        bottom += vals
    for x, total in zip(years, bottom):
        ax1.text(x, total + 2.2, f"{int(total)}", ha="center", va="bottom", fontsize=8.6, color=INK)
    ax1.set_xticks(years)
    ax1.set_xticklabels([str(y) for y in years], rotation=0, fontsize=8.4)
    ax1.set_ylabel("极端样本数（站点-日）", fontsize=9.8)
    ax1.set_ylim(0, bottom.max() * 1.17)
    ax1.set_title("(a) 逐年极端样本数（按站点堆叠）", fontsize=11.2, loc="left", color=INK)
    ax1.legend(loc="upper left", ncol=3, fontsize=8.2, handlelength=1.1, columnspacing=0.9)
    style_axes(ax1)
    # (b) 月度堆叠柱 + 事件率
    pivot_month = df.pivot_table(index="month", columns="station_id", values="label", aggfunc="sum", fill_value=0).reindex(months, fill_value=0)
    bottom = np.zeros(len(months))
    for sid in order:
        vals = pivot_month[sid].to_numpy() if sid in pivot_month.columns else np.zeros(len(months))
        ax2.bar(months, vals, bottom=bottom, width=0.72, color=STATION_COLORS[sid],
                edgecolor="white", linewidth=0.5, zorder=3)
        bottom += vals
    ax2.axvspan(5.5, 8.5, color="#F4E3C1", alpha=0.55, zorder=0)
    ax2.text(7.0, bottom.max() * 1.06, "主雨季（6–9 月）", ha="center", va="bottom", fontsize=8.4,
             color="#8A6D3B", zorder=7, bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))
    rate_m = df.groupby("month")["label"].mean().reindex(months)
    ax2b = ax2.twinx()
    ax2b.plot(months, rate_m.to_numpy(), color=INK, marker="o", markersize=4.2, linewidth=1.5,
              markerfacecolor="white", markeredgewidth=1.3, label="极端事件率（右轴）", zorder=5)
    ax2b.set_ylim(0, 0.24)
    ax2b.set_ylabel("极端事件率", fontsize=9.2, color=INK)
    ax2b.tick_params(axis="y", labelsize=8.2, colors=INK)
    ax2b.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax2b.grid(False)
    ax2b.spines["top"].set_visible(False)
    ax2.set_xticks(months)
    ax2.set_xticklabels([f"{m}月" for m in months], fontsize=7.8)
    ax2.set_ylabel("极端样本数（站点-日）", fontsize=9.8)
    ax2.set_ylim(0, bottom.max() * 1.28)
    ax2.set_title("(b) 逐月极端样本数与事件率", fontsize=11.2, loc="left", color=INK)
    handles_b = [mpatches.Patch(color=STATION_COLORS[s], label=STATION_LABELS[s]) for s in order]
    handles_b.append(mlines.Line2D([], [], color=INK, marker="o", markersize=4, linewidth=1.5,
                                   markerfacecolor="white", label="事件率（右轴）"))
    ax2.legend(handles=handles_b, loc="upper left", ncol=2, fontsize=7.6, handlelength=1.1, columnspacing=0.8)
    style_axes(ax2)
    # (c) 站点 × 月份热力图
    heat = df.pivot_table(index="station_id", columns="month", values="label", aggfunc="sum", fill_value=0).reindex(index=order, columns=months, fill_value=0)
    im = ax3.imshow(heat.to_numpy(), aspect="auto", cmap="Blues", vmin=0, vmax=max(1, heat.to_numpy().max()))
    ax3.set_xticks(range(len(months)))
    ax3.set_xticklabels([f"{m}" for m in months], fontsize=8.4)
    ax3.set_yticks(range(len(order)))
    row_totals = heat.sum(axis=1).to_numpy()
    ax3.set_yticklabels([f"{STATION_LABELS[s]}（n={int(t)}）" for s, t in zip(order, row_totals)], fontsize=9.4)
    ax3.set_xlabel("月份", fontsize=9.6)
    threshold = heat.to_numpy().max() * 0.55
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            val = heat.iat[i, j]
            ax3.text(j, i, f"{int(val)}", ha="center", va="center", fontsize=8.2,
                     color="white" if val > threshold else INK)
    cb = fig.colorbar(im, ax=ax3, fraction=0.035, pad=0.025)
    cb.set_label("极端样本数（站点-日）", fontsize=8.7)
    cb.ax.tick_params(labelsize=7.8)
    cb.outline.set_visible(False)
    ax3.set_title("(c) 站点 × 月份极端样本数", fontsize=11.2, loc="left", color=INK)
    ax3.grid(False)
    for s in ax3.spines.values():
        s.set_visible(False)
    # (d) 各站总数/占比
    stats = df.groupby("station_id")["label"].agg(["sum", "mean"]).reindex(order)
    ypos = np.arange(len(order))[::-1]
    bars = ax4.barh(ypos, stats["sum"].to_numpy(), height=0.56,
                    color=[STATION_COLORS[s] for s in order], alpha=0.88, zorder=3)
    for y, (sid, row) in zip(ypos, stats.iterrows()):
        ax4.text(row["sum"] + 3, y, f"{int(row['sum'])} 个  ({row['mean']*100:.2f}%)",
                 va="center", ha="left", fontsize=9.2, color=INK)
    ax4.set_yticks(ypos)
    ax4.set_yticklabels([STATION_LABELS[s] for s in order], fontsize=10)
    ax4.set_xlim(0, stats["sum"].max() * 1.42)
    ax4.set_xlabel("极端样本数（站点-日）", fontsize=9.8)
    ax4.set_title("(d) 各站极端样本数与占比", fontsize=11.2, loc="left", color=INK)
    style_axes(ax4, grid_axis="x")
    fig.suptitle("极端降水的年内与年际分布：高度集中于盛夏", x=0.5, y=0.985, ha="center", va="top",
                 fontsize=15.5, fontweight="bold", color=INK)
    footnote(fig, "数据：Open-Meteo 历史天气 API 默认多源三站日数据（ERA5/ERA5-Land/IFS 等最佳匹配，2014–2023）；标签为站点训练期 95% 分位阈值（北京 8.90、天津 9.20、石家庄 7.82 mm）。\n"
                  "样本单位为“站点-日”而非独立天气过程；2021 年起为验证期，2022 年 7 月起为测试期。月份统计使用全期数据，仅作探索性描述。",
             y=0.008, size=8.0)
    fig.subplots_adjust(left=0.065, right=0.975, top=0.90, bottom=0.135)
    save_and_log(fig, "extreme_count", manifest,
                 "极端事件年际与年内分布（堆叠柱、事件率、站点×月份热力图）",
                 "data/processed/modeling_dataset.csv")


# ---------------------------------------------------------------------------
# 数据类图 3：相关热力图（训练集）
# ---------------------------------------------------------------------------
def fig_correlation_heatmap(manifest: list[dict[str, Any]]) -> None:
    df = read_csv(CFG["data"]["modeling_file"])
    train = df[df["split"] == "train"].copy()
    cols = [
        "label", "precip_lag1", "precip_sum3", "precip_sum5", "precip_sum7",
        "precip_max3", "wet_days3", "rh_mean_lag1", "rh_mean_ma3",
        "dew_point_lag1", "dewpoint_depression", "pressure_lag1",
        "pressure_change1", "temp_mean_lag1", "temp_range_lag1",
        "wind_speed_lag1", "cloud_cover_lag1", "sunshine_lag1",
        "is_rainy_season", "month_sin",
    ]
    corr = train[cols].corr(method="spearman")
    n = len(cols)
    labels = ["极端降水标签" if c == "label" else feature_display(c) for c in cols]
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    data = corr.to_numpy().copy()
    data[mask] = np.nan
    fig, ax = plt.subplots(figsize=(12.0, 10.2))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#F4F4F4")
    im = ax.imshow(data, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels, rotation=48, ha="right", rotation_mode="anchor", fontsize=8.6)
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels, fontsize=8.6)
    ax.set_xlabel("特征（按降水历史 → 水汽 → 气压 → 热力 → 云辐射 → 日历排列）", fontsize=9.8, labelpad=10)
    for i in range(n):
        for j in range(n):
            if j > i:
                continue
            val = corr.iat[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.6,
                    color="white" if abs(val) > 0.58 else INK)
    # 类别分隔线（标签|<降水>|<水汽>|<气压>|<热力>|<云辐射>|<日历>）
    boundaries = [1, 7, 11, 14, 16, 18]
    for b in boundaries:
        ax.axhline(b - 0.5, color="white", linewidth=2.0)
        ax.axvline(b - 0.5, color="white", linewidth=2.0)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    # 对角线与标签强调
    cb = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.02, shrink=0.82)
    cb.set_label("Spearman 秩相关系数 ρ", fontsize=9.2)
    cb.ax.tick_params(labelsize=8.2)
    cb.outline.set_visible(False)
    suptitle(fig, "特征相关结构与极端降水的单变量关联（训练集）", y=0.985)
    footnote(fig, "数据：Open-Meteo 历史天气 API 默认多源三站日尺度数据；训练集 2014-01-08 至 2020-12-31（n=7,650 站-日）；图为 Spearman 秩相关下三角，数值保留两位小数。\n"
                  "“极端降水标签”由站点训练期 95% 分位定义；对角线为 1。相关仅描述统计关联，不代表因果，也未控制季节共同变化；未用于特征选择或调参。",
             y=0.008, size=8.0)
    fig.subplots_adjust(left=0.235, right=0.955, top=0.915, bottom=0.225)
    save_and_log(fig, "correlation_heatmap", manifest,
                 "训练集 20 个代表特征与极端降水标签的 Spearman 相关热力图",
                 "data/processed/modeling_dataset.csv (split=train)")


# ---------------------------------------------------------------------------
# 实验类图公共辅助
# ---------------------------------------------------------------------------
def require_cols(df: pd.DataFrame, cols: Iterable[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} 缺少列: {missing}")


def test_prevalence() -> float:
    """测试集极端样本比例（PR-AUC 随机基线）。"""
    summary = load_result("split_summary.csv")
    if summary is not None and "extreme_rate" in summary.columns:
        row = summary.loc[summary["split"] == "test"]
        if len(row):
            return float(row["extreme_rate"].iloc[0])
    df = read_csv(CFG["data"]["modeling_file"])
    return float(df.loc[df["split"] == "test", "label"].mean())


def primary_config() -> dict[str, Any]:
    """读取 05 选出的主配置；优先用 best_config.json，缺失时退回验证集 PR-AUC 最优行。"""
    best = load_json_result("best_config.json")
    if best and best.get("model") and best.get("feature_group"):
        return {
            "model": str(best["model"]), "feature_group": str(best["feature_group"]),
            "seed": int(best.get("analysis_seed", CFG["models"]["primary_seed"])),
            "model_label": str(best.get("model_label", model_label(str(best["model"])))),
            "selection": "best_config.json（验证集 PR-AUC 均值最高）",
        }
    fc = load_result("feature_comparison.csv")
    if fc is None or len(fc) == 0:
        raise FileNotFoundError("results/best_config.json 或 results/feature_comparison.csv")
    require_cols(fc, ["model", "feature_group", "val_pr_auc_mean"], "feature_comparison.csv")
    row = fc.sort_values("val_pr_auc_mean", ascending=False).iloc[0]
    return {
        "model": str(row["model"]), "feature_group": str(row["feature_group"]),
        "seed": int(CFG["models"]["primary_seed"]), "model_label": model_label(str(row["model"])),
        "selection": "feature_comparison.csv（验证集 PR-AUC 均值最高；best_config.json 缺失时的回退）",
    }


def primary_run_row() -> dict[str, Any]:
    """返回主配置在分析种子（42）下的一次运行结果。"""
    pc = primary_config()
    runs = load_result("model_comparison.csv")
    if runs is None:
        raise FileNotFoundError("results/model_comparison.csv")
    require_cols(runs, ["model", "feature_group", "seed", "threshold"], "model_comparison.csv")
    sub = runs[(runs["model"] == pc["model"]) & (runs["feature_group"] == pc["feature_group"]) & (runs["seed"] == pc["seed"])]
    if len(sub) == 0:
        # 若主配置分析的种子缺失，退回该配置第一个可用种子
        sub = runs[(runs["model"] == pc["model"]) & (runs["feature_group"] == pc["feature_group"])].sort_values("seed")
    if len(sub) == 0:
        raise ValueError(f"model_comparison.csv 中找不到主配置 {pc}")
    row = sub.iloc[0].to_dict()
    row.update(pc)
    row["seed"] = int(row["seed"])
    return row


def filter_primary(df: pd.DataFrame, pc: dict[str, Any]) -> pd.DataFrame:
    """在包含多模型/多种子的结果表中筛选主配置行；若无匹配则原样返回并提示。"""
    sub = df.copy()
    if "model" in sub.columns:
        sub = sub[sub["model"] == pc["model"]]
    if "feature_group" in sub.columns:
        sub = sub[sub["feature_group"] == pc["feature_group"]]
    if "seed" in sub.columns:
        seed_sub = sub[sub["seed"] == pc["seed"]]
        if len(seed_sub):
            sub = seed_sub
        else:
            sub = sub.sort_values("seed").head(max(1, 1))
    return sub


def load_e1_test_predictions() -> pd.DataFrame:
    pred = load_result("predictions_test.csv")
    if pred is None:
        raise FileNotFoundError("results/predictions_test.csv")
    require_cols(pred, ["model", "feature_group", "seed", "y_true", "y_prob"], "predictions_test.csv")
    pred = pred[pred["feature_group"] == "F3"].copy()
    if len(pred) == 0:
        raise ValueError("predictions_test.csv 中没有 F3 特征组的预测")
    return pred


def _offset_x(n: int, width: float = 0.32) -> np.ndarray:
    if n <= 1:
        return np.zeros(n)
    return np.linspace(-width, width, n)


# ---------------------------------------------------------------------------
# 实验类图
# ---------------------------------------------------------------------------
def fig_model_metrics_comparison(manifest: list[dict[str, Any]]) -> None:
    fc = load_result("feature_comparison.csv")
    if fc is None:
        raise FileNotFoundError("results/feature_comparison.csv")
    require_cols(fc, ["model", "feature_group", "feature_count"], "feature_comparison.csv")
    for metric in ["pr_auc", "f1", "recall", "roc_auc"]:
        require_cols(fc, [f"test_{metric}_mean", f"test_{metric}_std"], "feature_comparison.csv")
    groups = ["F1", "F2", "F3"]
    panels = [
        ("pr_auc", "(a) 测试集 PR-AUC（主指标）"),
        ("f1", "(b) 测试集 F1（验证集调阈值）"),
        ("recall", "(c) 测试集召回率 Recall"),
        ("roc_auc", "(d) 测试集 ROC-AUC"),
    ]
    base_rate = test_prevalence()
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.4))
    axes = axes.ravel()
    x = np.arange(len(MODEL_ORDER))
    width = 0.25
    for ax, (metric, title) in zip(axes, panels):
        ymax = 0.0
        for gi, g in enumerate(groups):
            vals, errs = [], []
            for m in MODEL_ORDER:
                row = fc[(fc["model"] == m) & (fc["feature_group"] == g)]
                if len(row):
                    vals.append(float(row[f"test_{metric}_mean"].iloc[0]))
                    errs.append(float(row[f"test_{metric}_std"].iloc[0]))
                else:
                    vals.append(np.nan)
                    errs.append(0.0)
            pos = x + (gi - 1) * width
            ax.bar(pos, vals, width=width * 0.9, color=GROUP_COLORS[g],
                   edgecolor="white", linewidth=0.8, label=GROUP_LABELS[g], zorder=3)
            clean_vals = [0.0 if np.isnan(v) else v for v in vals]
            ax.errorbar(pos, clean_vals, yerr=errs, fmt="none", ecolor="#333333",
                        elinewidth=1.0, capsize=2.4, capthick=0.9, zorder=5)
            for p, v, e in zip(pos, vals, errs):
                if not np.isnan(v):
                    ymax = max(ymax, v + e)
                    ax.text(p, v + e + 0.012, f"{v:.3f}", ha="center", va="bottom",
                            fontsize=6.4, color=INK, rotation=0)
        ax.set_xticks(x)
        ax.set_xticklabels([model_label(m) for m in MODEL_ORDER], fontsize=9.6)
        ax.set_ylabel("测试集得分", fontsize=9.5)
        ax.set_title(title, loc="left", fontsize=11.2, color=INK)
        top = ymax * 1.18 + 0.02 if ymax > 0 else 1.0
        if metric in ("pr_auc", "f1", "recall", "roc_auc"):
            top = min(top, 1.0) if metric != "pr_auc" else max(top, base_rate * 1.8)
        ax.set_ylim(0, top)
        if metric == "pr_auc":
            ax.axhline(base_rate, color=NEUTRAL, linestyle=(0, (3, 2)), linewidth=1.2, zorder=1)
            ax.text(-0.47, top * 0.95, f"虚线：随机基线 PR-AUC ≈ {base_rate:.3f}", ha="left", va="top",
                    fontsize=7.8, color=NOTE_COLOR,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
        style_axes(ax)
    handles = [mpatches.Patch(color=GROUP_COLORS[g], label=GROUP_LABELS[g]) for g in groups]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.945), fontsize=10.2)
    suptitle(fig, "不同模型与特征组的测试集表现（5 个随机种子均值 ± 标准差）")
    footnote(fig, "数据：测试集 2022-07 至 2023-12，n=1,647（极端样本 101，占 6.13%）；特征组 F1/F2/F3 分别为 16/28/56 维。\n"
                  "每个模型×特征组独立运行 5 个随机种子；阈值仅在验证集上按 F1 选择后用于测试；误差线为 ±1 标准差（ddof=1）；PR-AUC 虚线为测试集随机基线。",
             y=0.010, size=8.0)
    fig.tight_layout(rect=[0.0, 0.06, 1.0, 0.92])
    save_and_log(fig, "model_metrics_comparison", manifest,
                 "4 模型 × 3 特征组的测试集 PR-AUC/F1/Recall/ROC-AUC 对比",
                 "results/feature_comparison.csv")


def fig_feature_count_performance(manifest: list[dict[str, Any]]) -> None:
    fc = load_result("feature_comparison.csv")
    if fc is None:
        raise FileNotFoundError("results/feature_comparison.csv")
    require_cols(fc, ["model", "feature_group", "feature_count", "test_pr_auc_mean", "test_pr_auc_std",
                      "test_f1_mean", "test_f1_std", "overfit_pr_auc_gap_mean"], "feature_comparison.csv")
    groups = ["F1", "F2", "F3"]
    counts = {g: int(fc.loc[fc["feature_group"] == g, "feature_count"].iloc[0]) for g in groups}
    x_pos = np.arange(len(groups))
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.9))
    panels = [
        ("test_pr_auc", "(a) 测试集 PR-AUC"),
        ("test_f1", "(b) 测试集 F1"),
        ("overfit_pr_auc_gap_mean", "(c) 训练−测试 PR-AUC 差"),
    ]
    base_rate = test_prevalence()
    for ax, (metric, title) in zip(axes, panels):
        for m in MODEL_ORDER:
            sub = fc[fc["model"] == m].set_index("feature_group")
            if metric == "overfit_pr_auc_gap_mean":
                vals = [float(sub.loc[g, metric]) if g in sub.index else np.nan for g in groups]
                errs = [0.0] * len(groups)
            else:
                mean_col, std_col = f"{metric}_mean", f"{metric}_std"
                vals = [float(sub.loc[g, mean_col]) if g in sub.index else np.nan for g in groups]
                errs = [float(sub.loc[g, std_col]) if g in sub.index else 0.0 for g in groups]
            ax.errorbar(x_pos, vals, yerr=errs, color=MODEL_COLORS[m], marker="o",
                        markersize=5.8, markerfacecolor="white", markeredgewidth=1.5,
                        linewidth=1.9, capsize=2.8, elinewidth=1.0, label=model_label(m), zorder=4)
        if metric == "test_pr_auc":
            ax.axhline(base_rate, color=NEUTRAL, linestyle=(0, (3, 2)), linewidth=1.1, zorder=1)
            ax.text(2.19, base_rate, f"基线 {base_rate:.3f}", ha="right", va="bottom", fontsize=7.8, color=NOTE_COLOR)
        if metric == "overfit_pr_auc_gap_mean":
            ax.axhline(0, color=NEUTRAL, linewidth=0.9, zorder=1)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([f"F{i+1}\n{counts[g]} 维" for i, g in enumerate(groups)], fontsize=9.4)
        ax.set_title(title, loc="left", fontsize=11.2, color=INK)
        ax.set_xlim(-0.25, 2.25)
        if metric == "test_pr_auc":
            ax.set_ylabel("PR-AUC（均值 ± SD）", fontsize=9.8)
        elif metric == "test_f1":
            ax.set_ylabel("F1（均值 ± SD）", fontsize=9.8)
        else:
            ax.set_ylabel("训练 PR-AUC − 测试 PR-AUC", fontsize=9.8)
        style_axes(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.945), fontsize=9.8)
    suptitle(fig, "特征数量与模型表现：滞后与高维特征是否带来增益？")
    footnote(fig, "F1/F2/F3 分别包含 16/28/56 个特征；每点为 5 个随机种子的测试集均值，误差线为 ±1 SD；阈值由验证集 F1 选择。\n"
                  "面板 (c) 为各次运行的训练 PR-AUC 与测试 PR-AUC 之差在 5 个种子上的均值，数值越大表示对训练集拟合越强于泛化；测试集仅用于最终评价。",
             y=0.010, size=8.0)
    fig.tight_layout(rect=[0.0, 0.075, 1.0, 0.91])
    save_and_log(fig, "feature_count_performance", manifest,
                 "特征数量（16/28/56）与测试集 PR-AUC、F1 及训练-测试差的关系",
                 "results/feature_comparison.csv")


def fig_pca_explained_variance(manifest: list[dict[str, Any]]) -> None:
    pv = load_result("pca_variance.csv")
    if pv is None:
        raise FileNotFoundError("results/pca_variance.csv")
    require_cols(pv, ["explained_variance_ratio", "cumulative_explained_variance"], "pca_variance.csv")
    if "component" in pv.columns:
        comp = pv["component"].to_numpy(dtype=float)
    else:
        comp = np.arange(1, len(pv) + 1, dtype=float)
    evr = pv["explained_variance_ratio"].to_numpy(dtype=float)
    cum = pv["cumulative_explained_variance"].to_numpy(dtype=float)
    if cum.max() > 1.01:  # 兼容百分数写法
        cum = cum / 100.0
    if evr.max() > 1.01:
        evr = evr / 100.0
    k95_idx = int(np.searchsorted(cum, 0.95))
    k95 = int(comp[min(k95_idx, len(comp) - 1)])
    cum95 = float(cum[min(k95_idx, len(cum) - 1)])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6), gridspec_kw={"width_ratios": [1.45, 1.0]})
    ax1.plot(comp, cum * 100, color=GROUP_COLORS["F3"], linewidth=2.3, marker="o", markersize=3.2,
             markerfacecolor="white", markeredgewidth=1.0, label="累计解释方差")
    ax1.axhline(95, color=ACCENT, linestyle="--", linewidth=1.2, label="95% 阈值")
    ax1.axvline(k95, color=ACCENT, linestyle=":", linewidth=1.2)
    ax1.scatter([k95], [cum95 * 100], s=55, color=ACCENT, zorder=5, edgecolor="white", linewidth=1.0)
    ax1.annotate(f"保留 {k95} 个主成分\n累计 {cum95*100:.1f}%", xy=(k95, cum95 * 100),
                 xytext=(k95 + 5, cum95 * 100 - 18), fontsize=9.2, color=ACCENT,
                 arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.1),
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85))
    for k in [10, 20, 30]:
        if k <= len(comp):
            ax1.axvline(k, color="#B8B8B8", linewidth=0.7, linestyle="-", zorder=0)
            ax1.text(k, 3, f"{k}", ha="center", va="bottom", fontsize=7.6, color=NOTE_COLOR)
    ax1.set_xlim(1, len(comp))
    ax1.set_ylim(0, 102)
    ax1.set_xlabel("主成分个数（按解释方差降序）", fontsize=9.8)
    ax1.set_ylabel("累计解释方差 (%)", fontsize=9.8)
    ax1.set_title("(a) 累计解释方差与 95% 保留数", loc="left", fontsize=11.2, color=INK)
    ax1.legend(loc="lower right", fontsize=8.8)
    style_axes(ax1)
    n_show = min(20, len(comp))
    ax2.bar(comp[:n_show], evr[:n_show] * 100, color="#6BAED6", edgecolor="white", linewidth=0.6, zorder=3)
    for i in range(min(5, n_show)):
        ax2.text(comp[i], evr[i] * 100 + 0.5, f"{evr[i]*100:.1f}", ha="center", va="bottom", fontsize=7.4, color=INK)
    ax2.set_xlim(0.3, n_show + 0.7)
    ax2.set_xlabel("主成分序号（前 20 个）", fontsize=9.8)
    ax2.set_ylabel("单个主成分解释方差 (%)", fontsize=9.8)
    ax2.set_title("(b) 碎石图（前 20 个主成分）", loc="left", fontsize=11.2, color=INK)
    style_axes(ax2)
    suptitle(fig, "F3 特征主成分解释方差（训练集标准化后 PCA）")
    footnote(fig, "基于训练集 2014-01-08 至 2020-12-31（n=7,650）对 F3 的 56 个特征做标准化 + PCA；PCA 仅在训练集拟合，未使用验证/测试集。\n"
                  f"累计解释方差达到 95% 需保留 {k95} 个主成分（实际 {cum95*100:.1f}%），说明高维特征间存在明显相关结构；保留数会决定后续模型输入维度。",
             y=0.010, size=8.0)
    fig.tight_layout(rect=[0.0, 0.075, 1.0, 0.91])
    save_and_log(fig, "pca_explained_variance", manifest,
                 "F3 主成分累计解释方差曲线与碎石图（95% 保留主成分数）",
                 "results/pca_variance.csv")


def fig_roc_curve(manifest: list[dict[str, Any]]) -> None:
    pred = load_e1_test_predictions()
    fpr_grid = np.linspace(0, 1, 201)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    for m in MODEL_ORDER:
        sub = pred[pred["model"] == m]
        if len(sub) == 0:
            continue
        seeds = sorted(sub["seed"].unique())
        curves, aucs = [], []
        for s in seeds:
            d = sub[sub["seed"] == s]
            fpr, tpr, _ = roc_curve(d["y_true"], d["y_prob"])
            curves.append(np.interp(fpr_grid, fpr, tpr))
            aucs.append(float(roc_auc_score(d["y_true"], d["y_prob"])))
        mean_curve = np.mean(curves, axis=0)
        std_curve = np.std(curves, axis=0, ddof=1) if len(curves) > 1 else np.zeros_like(mean_curve)
        auc_mean, auc_sd = float(np.mean(aucs)), float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0
        ax.plot(fpr_grid, mean_curve, color=MODEL_COLORS[m], linewidth=2.0,
                label=f"{model_label(m)}  AUC={auc_mean:.3f}±{auc_sd:.3f}")
        ax.fill_between(fpr_grid, mean_curve - std_curve, mean_curve + std_curve,
                        color=MODEL_COLORS[m], alpha=0.12, linewidth=0)
    ax.plot([0, 1], [0, 1], color=NEUTRAL, linestyle="--", linewidth=1.2, label="随机猜测 AUC=0.500")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_aspect("equal")
    ax.set_xlabel("假正率 FPR = FP / (FP + TN)", fontsize=10)
    ax.set_ylabel("真正率 TPR = Recall", fontsize=10)
    ax.set_title("测试集 ROC 曲线", loc="left", fontsize=11.5, color=INK)
    ax.legend(loc="lower right", fontsize=8.2, handlelength=1.8)
    style_axes(ax)
    suptitle(fig, "F3 全特征下各模型的测试集 ROC 曲线（5 种子）")
    footnote(fig, "F3 全特征，测试集 n=1,647（极端 101）；每个随机种子独立计算 ROC 并线性插值到共同 FPR 网格，曲线为 5 种子均值，阴影为 ±1 SD；\n"
                  "图例 AUC 为 5 个种子 ROC-AUC 的均值 ± 标准差；模型概率来自 05 主实验（验证集调阈值不影响 ROC）。",
             y=0.008, size=7.9)
    fig.tight_layout(rect=[0.0, 0.065, 1.0, 0.93])
    save_and_log(fig, "roc_curve", manifest,
                 "F3 下四模型测试集 ROC 曲线（5 种子均值±SD 与 AUC）",
                 "results/predictions_test.csv")


def fig_pr_curve(manifest: list[dict[str, Any]]) -> None:
    pred = load_e1_test_predictions()
    recall_grid = np.linspace(0, 1, 201)
    base_rate = test_prevalence()
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    for m in MODEL_ORDER:
        sub = pred[pred["model"] == m]
        if len(sub) == 0:
            continue
        seeds = sorted(sub["seed"].unique())
        curves, aps = [], []
        for s in seeds:
            d = sub[sub["seed"] == s]
            precision, recall, _ = precision_recall_curve(d["y_true"], d["y_prob"])
            order = np.argsort(recall, kind="mergesort")
            p_i = np.interp(recall_grid, recall[order], precision[order])
            curves.append(p_i)
            aps.append(float(average_precision_score(d["y_true"], d["y_prob"])))
        mean_curve = np.mean(curves, axis=0)
        std_curve = np.std(curves, axis=0, ddof=1) if len(curves) > 1 else np.zeros_like(mean_curve)
        ap_mean, ap_sd = float(np.mean(aps)), float(np.std(aps, ddof=1)) if len(aps) > 1 else 0.0
        ax.plot(recall_grid, mean_curve, color=MODEL_COLORS[m], linewidth=2.0,
                label=f"{model_label(m)}  AP={ap_mean:.3f}±{ap_sd:.3f}")
        ax.fill_between(recall_grid, np.clip(mean_curve - std_curve, 0, 1),
                        np.clip(mean_curve + std_curve, 0, 1), color=MODEL_COLORS[m], alpha=0.12, linewidth=0)
    ax.axhline(base_rate, color=NEUTRAL, linestyle="--", linewidth=1.2)
    ax.text(0.012, base_rate + 0.022, f"随机基线 = 测试集极端率 {base_rate:.3f}",
            ha="left", va="bottom", fontsize=8.2, color=NOTE_COLOR,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.02)
    ax.set_xlabel("召回率 Recall", fontsize=10)
    ax.set_ylabel("精确率 Precision", fontsize=10)
    ax.set_title("测试集 PR 曲线", loc="left", fontsize=11.5, color=INK)
    ax.legend(loc="upper right", fontsize=8.2, handlelength=1.8)
    style_axes(ax)
    suptitle(fig, "F3 全特征下各模型的测试集 PR 曲线（5 种子）")
    footnote(fig, "F3 全特征，测试集 n=1,647（极端 101）；每个随机种子独立计算 PR 曲线并插值到共同 Recall 网格，曲线为 5 种子均值，阴影为 ±1 SD；\n"
                  "图例 AP = 平均精度（PR-AUC）的 5 种子均值 ± 标准差；水平虚线为随机分类器的 PR-AUC 基线（等于测试集极端率 0.061）。",
             y=0.008, size=7.9)
    fig.tight_layout(rect=[0.0, 0.065, 1.0, 0.93])
    save_and_log(fig, "pr_curve", manifest,
                 "F3 下四模型测试集 PR 曲线（5 种子均值±SD 与 AP）",
                 "results/predictions_test.csv")


def fig_confusion_matrix(manifest: list[dict[str, Any]]) -> None:
    pc = primary_config()
    row = primary_run_row()
    seed = int(row["seed"])
    threshold = float(row["threshold"])
    cm = load_result("confusion_matrix.csv")
    if cm is not None:
        require_cols(cm, ["model", "feature_group", "seed", "tn", "fp", "fn", "tp"], "confusion_matrix.csv")
        sub = cm[(cm["model"] == pc["model"]) & (cm["feature_group"] == pc["feature_group"]) & (cm["seed"] == seed)]
        if len(sub) == 0:
            raise ValueError("confusion_matrix.csv 中找不到主配置对应行")
        c = sub.iloc[0]
        tn, fp, fn, tp = int(c["tn"]), int(c["fp"]), int(c["fn"]), int(c["tp"])
        threshold = float(c["threshold"])
    else:
        pred = load_result("predictions_test.csv")
        if pred is None:
            raise FileNotFoundError("results/confusion_matrix.csv 或 results/predictions_test.csv")
        sub = pred[(pred["model"] == pc["model"]) & (pred["feature_group"] == pc["feature_group"]) & (pred["seed"] == seed)]
        tn = int(((sub["y_true"] == 0) & (sub["y_pred"] == 0)).sum())
        fp = int(((sub["y_true"] == 0) & (sub["y_pred"] == 1)).sum())
        fn = int(((sub["y_true"] == 1) & (sub["y_pred"] == 0)).sum())
        tp = int(((sub["y_true"] == 1) & (sub["y_pred"] == 1)).sum())
    n = tn + fp + fn + tp
    actual_pos = tp + fn
    actual_neg = tn + fp
    recall = tp / actual_pos if actual_pos else np.nan
    precision = tp / (tp + fp) if (tp + fp) else np.nan
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    specificity = tn / actual_neg if actual_neg else np.nan
    fnr = fn / actual_pos if actual_pos else np.nan
    fpr = fp / actual_neg if actual_neg else np.nan
    accuracy = (tp + tn) / n if n else np.nan
    fig = plt.figure(figsize=(11.8, 5.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.22], wspace=0.32)
    ax = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax.set_xlim(0, 2)
    ax.set_ylim(2, 0)
    cells = [
        [
            (tn, "TN 真负例", f"特异度 {specificity*100:.1f}%", "#E3EEF7", INK),
            (fp, "FP 假正例（误报）", f"误报率 {fpr*100:.1f}%", "#F7DED3", INK),
        ],
        [
            (fn, "FN 假负例（漏报）", f"漏报率 {fnr*100:.1f}%", "#C0392B", "white"),
            (tp, "TP 真正例（命中）", f"召回率 {recall*100:.1f}%", "#2C6E9B", "white"),
        ],
    ]
    for r in range(2):
        for cc in range(2):
            count, name, desc, face, tcolor = cells[r][cc]
            ax.add_patch(mpatches.Rectangle((cc + 0.025, r + 0.025), 0.95, 0.95,
                                            facecolor=face, edgecolor="white", linewidth=3.0))
            ax.text(cc + 0.5, r + 0.37, f"{count:,}", ha="center", va="center",
                    fontsize=23, fontweight="bold", color=tcolor)
            ax.text(cc + 0.5, r + 0.66, name, ha="center", va="center", fontsize=9.7, fontweight="bold", color=tcolor)
            ax.text(cc + 0.5, r + 0.82, desc, ha="center", va="center", fontsize=8.8, color=tcolor)
    ax.set_xticks([0.5, 1.5])
    ax.set_xticklabels(["预测：非极端 (0)", "预测：极端 (1)"], fontsize=9.4)
    ax.set_yticks([0.5, 1.5])
    ax.set_yticklabels(["实际：非极端 (0)", "实际：极端 (1)"], fontsize=9.4)
    ax.tick_params(length=0, pad=7)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("(a) 测试集混淆矩阵", loc="left", fontsize=11.4, color=INK, pad=10)
    metrics = [
        ("召回率 Recall", recall, "#2C6E9B"),
        ("精确率 Precision", precision, "#6BAED6"),
        ("F1", f1, "#59A14F"),
        ("特异度 Specificity", specificity, "#9E9E9E"),
        ("漏报率 FNR", fnr, "#C0392B"),
        ("误报率 FPR", fpr, "#E08B5A"),
    ]
    ypos = np.arange(len(metrics))[::-1]
    vals = [0.0 if np.isnan(v) else float(v) for _, v, _ in metrics]
    ax2.barh(ypos, vals, height=0.58, color=[c for _, _, c in metrics], alpha=0.92, zorder=3)
    for y, (name, v, _) in zip(ypos, metrics):
        ax2.text(0.0 if np.isnan(v) else v + 0.015, y, "—" if np.isnan(v) else f"{v:.3f}",
                 va="center", ha="left", fontsize=8.8, color=INK)
    ax2.set_yticks(ypos)
    ax2.set_yticklabels([name for name, _, _ in metrics], fontsize=9.3)
    ax2.set_xlim(0, 1.12)
    ax2.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_xlabel("比率（0–1）", fontsize=9.7)
    ax2.set_title("(b) 关键比率与错误结构", loc="left", fontsize=11.4, color=INK, pad=10)
    style_axes(ax2, grid_axis="x")
    suptitle(fig, "主配置的测试集混淆矩阵：漏报与误报结构", y=0.985)
    fg_text = GROUP_LABELS.get(pc["feature_group"], pc["feature_group"])
    fig.text(0.5, 0.918, f"主配置：{pc['model_label']} · {fg_text} · seed={seed} · 验证集 F1 最优阈值={threshold:.2f} · 测试集 Accuracy={accuracy:.3f}",
             ha="center", va="center", fontsize=9.4, color="#3D4A55")
    footnote(fig, f"测试集 n={n:,}（实际极端 {actual_pos} 个，占 {actual_pos/n*100:.2f}%；非极端 {actual_neg:,} 个）；主配置按验证集 PR-AUC 均值最高选择，阈值只由验证集确定，测试集仅作最终评价。\n"
                  "四格中第一行为大数字计数、第二行为类别名称、第三行为按实际类别归一化的比率；FN 为漏报（把极端判为非极端），FP 为误报。实际应用中漏报的代价通常高于误报。",
             y=0.010, size=8.0)
    fig.subplots_adjust(left=0.095, right=0.975, top=0.84, bottom=0.19)
    save_and_log(fig, "confusion_matrix", manifest,
                 "主配置测试集混淆矩阵与 Recall/Precision/F1/FNR/FPR",
                 "results/confusion_matrix.csv, results/best_config.json")


def fig_feature_importance(manifest: list[dict[str, Any]]) -> None:
    fi = load_result("feature_importance.csv")
    if fi is None:
        raise FileNotFoundError("results/feature_importance.csv")
    require_cols(fi, ["feature", "importance_mean", "importance_std"], "feature_importance.csv")
    pc = primary_config()
    n = min(15, len(fi))
    top = fi.sort_values("importance_mean", ascending=False).head(n).iloc[::-1].reset_index(drop=True)
    desc = top["description_cn"] if "description_cn" in top.columns else top["feature"].map(feature_display)
    desc = desc.fillna(top["feature"].map(feature_display))
    def _base_group(f: str) -> str:
        if f in F1_FEATURES:
            return "F1 基础特征"
        if f in F2_FEATURES:
            return "F2 滞后特征"
        if f in F3_FEATURES:
            return "F3 衍生特征"
        return "其他"
    groups = top["feature"].map(_base_group)
    gcolors = {"F1 基础特征": "#9ECAE1", "F2 滞后特征": "#4292C6", "F3 衍生特征": "#08519C", "其他": "#9E9E9E"}
    colors = groups.map(gcolors).tolist()
    height = max(5.6, 2.05 + 0.37 * n)
    fig, ax = plt.subplots(figsize=(11.3, height))
    y = np.arange(n)
    means = top["importance_mean"].to_numpy(dtype=float)
    stds = top["importance_std"].fillna(0).to_numpy(dtype=float)
    ax.barh(y, means, height=0.62, color=colors, edgecolor="white", linewidth=0.7, zorder=3)
    ax.errorbar(means, y, xerr=stds, fmt="none", ecolor="#333333", elinewidth=1.1,
                capsize=2.6, capthick=1.0, zorder=5)
    span = max(1e-6, float(np.nanmax(means + stds) - np.nanmin(means - stds)))
    left = min(0.0, float(np.nanmin(means - stds))) - 0.08 * span
    right = float(np.nanmax(means + stds)) + 0.30 * span
    for yi, m, sd in zip(y, means, stds):
        if m >= 0:
            ax.text(m + sd + 0.012 * span, yi, f"{m:.3f}", va="center", ha="left", fontsize=8.0, color=INK)
        else:
            ax.text(m - sd - 0.012 * span, yi, f"{m:.3f}", va="center", ha="right", fontsize=8.0, color=INK)
    ax.axvline(0, color="#666666", linewidth=0.9, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(desc, fontsize=9.4)
    ax.set_xlim(left, right)
    ax.set_xlabel("验证集 PR-AUC 下降量 Δ（置换后 − 原始；正值表示重要）", fontsize=9.8)
    ax.set_title(f"Top {n} 个最重要特征（按验证集 PR-AUC 置换重要性排序）", loc="left", fontsize=11.4, color=INK, pad=10)
    handles = [mpatches.Patch(color=gcolors[g], label=g) for g in ["F1 基础特征", "F2 滞后特征", "F3 衍生特征", "其他"] if g in set(groups)]
    ax.legend(handles=handles, loc="lower right", fontsize=8.4, title="特征所属层级", title_fontsize=8.4)
    style_axes(ax, grid_axis="x")
    method = str(fi["method"].iloc[0]) if "method" in fi.columns else "permutation_importance"
    scoring = str(fi["scoring"].iloc[0]) if "scoring" in fi.columns else "average_precision"
    split = str(fi["evaluation_split"].iloc[0]) if "evaluation_split" in fi.columns else "val"
    suptitle(fig, "主配置的验证集置换重要性", y=0.985)
    fg_text = GROUP_LABELS.get(pc["feature_group"], pc["feature_group"])
    fig.text(0.5, 0.948, f"主配置：{pc['model_label']} · {fg_text} · seed={pc['seed']} · 方法={method} · scoring={scoring} · 评估集={split}",
             ha="center", va="center", fontsize=8.9, color="#3D4A55")
    footnote(fig, "置换重要性在验证集上计算（而非测试集），重复 10 次，误差线为 ±1 SD；数值为打乱该特征后 PR-AUC 的下降量，越大越重要。\n"
                  "置换重要性反映模型对该特征的依赖，不等同于因果效应；相关特征之间可能互相替代，导致重要性被分摊。",
             y=0.010, size=8.0)
    fig.tight_layout(rect=[0.0, 0.065, 1.0, 0.925])
    save_and_log(fig, "feature_importance", manifest,
                 f"主配置验证集置换重要性 Top {n}（ΔPR-AUC）",
                 "results/feature_importance.csv, results/best_config.json")


def fig_error_bars(manifest: list[dict[str, Any]]) -> None:
    runs = load_result("model_comparison.csv")
    fc = load_result("feature_comparison.csv")
    if runs is None or fc is None:
        raise FileNotFoundError("results/model_comparison.csv 或 results/feature_comparison.csv")
    require_cols(runs, ["model", "feature_group", "seed", "test_pr_auc", "test_f1"], "model_comparison.csv")
    require_cols(fc, ["model", "feature_group", "test_pr_auc_std", "test_f1_std"], "feature_comparison.csv")
    if "experiment" in runs.columns:
        e1 = runs[runs["experiment"] == "E1"]
        if len(e1):
            runs = e1
    runs = runs[runs["feature_group"] == "F3"]
    groups = ["F1", "F2", "F3"]
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.1))
    axes = axes.ravel()
    jitter = np.linspace(-0.15, 0.15, 5)
    for ax, metric, title, ylab in [
        (axes[0], "test_pr_auc", "(a) F3：5 个种子的测试集 PR-AUC", "PR-AUC"),
        (axes[1], "test_f1", "(b) F3：5 个种子的测试集 F1", "F1"),
    ]:
        data: dict[str, np.ndarray] = {}
        for idx, m in enumerate(MODEL_ORDER):
            y = runs.loc[runs["model"] == m, metric].dropna().to_numpy(dtype=float)
            data[m] = y
        all_vals = np.concatenate([v for v in data.values() if len(v)]) if any(len(v) for v in data.values()) else np.array([0.0])
        ymin, ymax = float(all_vals.min()), float(all_vals.max())
        pad = max(0.03, (ymax - ymin) * 0.55)
        ax.set_ylim(max(0.0, ymin - pad * 0.8), ymax + pad * 1.8)
        for idx, m in enumerate(MODEL_ORDER):
            y = data[m]
            if len(y) == 0:
                continue
            xs = idx + jitter[:len(y)]
            ax.scatter(xs, y, s=30, color=MODEL_COLORS[m], alpha=0.55, edgecolor="white",
                       linewidth=0.6, zorder=3)
            mean = float(np.mean(y))
            sd = float(np.std(y, ddof=1)) if len(y) > 1 else 0.0
            ax.errorbar([idx], [mean], yerr=[sd], fmt="D", markersize=7.2, markerfacecolor="white",
                        markeredgecolor=MODEL_COLORS[m], markeredgewidth=1.7, ecolor=MODEL_COLORS[m],
                        elinewidth=1.9, capsize=5, capthick=1.3, zorder=5)
            ax.text(idx, mean + sd + pad * 0.16, f"{mean:.3f}±{sd:.3f}", ha="center", va="bottom",
                    fontsize=8.2, color=MODEL_COLORS[m], fontweight="bold")
        ax.set_xticks(range(len(MODEL_ORDER)))
        ax.set_xticklabels([model_label(m) for m in MODEL_ORDER], fontsize=9.6)
        ax.set_xlim(-0.55, len(MODEL_ORDER) - 0.45)
        ax.set_ylabel(ylab, fontsize=9.9)
        ax.set_title(title, loc="left", fontsize=11.2, color=INK)
        style_axes(ax)
    x = np.arange(len(MODEL_ORDER))
    width = 0.25
    for ax, metric, title, ylab in [
        (axes[2], "pr_auc", "(c) 各特征组的 PR-AUC 种子间标准差", "种子间标准差（PR-AUC）"),
        (axes[3], "f1", "(d) 各特征组的 F1 种子间标准差", "种子间标准差（F1）"),
    ]:
        all_vals = []
        for gi, g in enumerate(groups):
            vals = []
            for m in MODEL_ORDER:
                row = fc[(fc["model"] == m) & (fc["feature_group"] == g)]
                vals.append(float(row[f"test_{metric}_std"].iloc[0]) if len(row) else np.nan)
            all_vals.extend([v for v in vals if not np.isnan(v)])
            pos = x + (gi - 1) * width
            ax.bar(pos, vals, width=width * 0.9, color=GROUP_COLORS[g],
                   edgecolor="white", linewidth=0.8, label=GROUP_LABELS[g], zorder=3)
            for p, v in zip(pos, vals):
                if not np.isnan(v) and v >= 0.0005:
                    ax.text(p, v, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6, color=INK)
        top = max(all_vals) * 1.32 if all_vals and max(all_vals) > 0 else 0.05
        ax.set_ylim(0, top)
        ax.set_xticks(x)
        ax.set_xticklabels([model_label(m) for m in MODEL_ORDER], fontsize=9.6)
        ax.set_ylabel(ylab, fontsize=9.7)
        ax.set_title(title, loc="left", fontsize=11.2, color=INK)
        if ax is axes[2]:
            ax.legend(loc="upper left", fontsize=8.3, ncol=3, handlelength=1.1, columnspacing=0.8)
        style_axes(ax)
    suptitle(fig, "重复实验与稳定性：随机种子间波动")
    footnote(fig, "每个模型×特征组独立运行 5 个随机种子（42, 2024, 7, 123, 2025）；(a)(b) 为 F3 各次运行散点、均值与 ±1 SD 误差棒；\n"
                  "(c)(d) 为各特征组在 5 个种子上的测试指标样本标准差（ddof=1），越小表示对随机初始化/采样越不敏感；阈值由验证集 F1 选择。",
             y=0.010, size=8.0)
    fig.tight_layout(rect=[0.0, 0.07, 1.0, 0.925], h_pad=0.9, w_pad=1.6)
    save_and_log(fig, "error_bars", manifest,
                 "F3 五种子测试 PR-AUC/F1 散点与均值±SD，以及各特征组种子间标准差",
                 "results/model_comparison.csv, results/feature_comparison.csv")


def fig_imbalance_comparison(manifest: list[dict[str, Any]]) -> None:
    imb = load_result("imbalance_comparison.csv")
    if imb is None:
        raise FileNotFoundError("results/imbalance_comparison.csv")
    require_cols(imb, ["model", "strategy", "test_pr_auc_mean", "test_pr_auc_std",
                       "test_f1_mean", "test_f1_std"], "imbalance_comparison.csv")
    order = [s for s in CFG["experiments"]["imbalance_strategies"] if s in set(imb["strategy"])]
    order += [s for s in imb["strategy"].unique() if s not in order]
    short = {
        "none_0.5": "无权重\n阈值 0.5",
        "balanced_0.5": "类别权重\n阈值 0.5",
        "balanced_val_f1": "类别权重\n+验证阈值",
        "oversample_0.5": "训练过采样\n阈值 0.5",
        "oversample_val_f1": "训练过采样\n+验证阈值",
    }
    markers = {"logistic_regression": "o", "random_forest": "s", "svm": "^", "xgboost": "D"}
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0))
    x = np.arange(len(order))
    for ax, metric, title, ylab in [
        (axes[0], "pr_auc", "(a) 测试集 PR-AUC", "PR-AUC（均值 ± SD）"),
        (axes[1], "f1", "(b) 测试集 F1", "F1（均值 ± SD）"),
    ]:
        for m in MODEL_ORDER:
            sub = imb[imb["model"] == m].set_index("strategy")
            vals = [float(sub.loc[s, f"test_{metric}_mean"]) if s in sub.index else np.nan for s in order]
            errs = [float(sub.loc[s, f"test_{metric}_std"]) if s in sub.index else 0.0 for s in order]
            ax.errorbar(x, vals, yerr=errs, color=MODEL_COLORS[m], marker=markers[m],
                        markersize=5.6, markerfacecolor="white", markeredgewidth=1.4,
                        linewidth=1.8, capsize=2.8, elinewidth=1.0, label=model_label(m), zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels([short.get(s, s.replace("_", "\n")) for s in order], fontsize=8.4)
        ax.set_ylabel(ylab, fontsize=9.8)
        ax.set_title(title, loc="left", fontsize=11.2, color=INK)
        ax.set_xlim(-0.35, len(order) - 0.65)
        style_axes(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.94), fontsize=9.8)
    suptitle(fig, "类别不平衡处理策略的测试集效果（F3，5 种子均值 ± SD）")
    footnote(fig, "F3 全特征；每模型×策略 5 个随机种子，误差线为 ±1 SD；随机过采样仅在训练集内将正例补至 1:1，验证/测试集分布不变且不重采样。\n"
                  "类别权重：LR/SVM 为 class_weight=balanced，RF 为 balanced_subsample，XGB 为 scale_pos_weight=负/正；阈值 0.5 为默认，验证阈值为验证集 F1 最优。",
             y=0.010, size=8.0)
    fig.tight_layout(rect=[0.0, 0.075, 1.0, 0.905])
    save_and_log(fig, "imbalance_comparison", manifest,
                 "五种类别不平衡策略下四模型的测试 PR-AUC 与 F1",
                 "results/imbalance_comparison.csv")


def fig_threshold_sensitivity(manifest: list[dict[str, Any]]) -> None:
    ts = load_result("threshold_sensitivity.csv")
    if ts is None:
        raise FileNotFoundError("results/threshold_sensitivity.csv")
    require_cols(ts, ["label_name", "quantile", "model", "test_extreme_rate",
                       "test_pr_auc_mean", "test_pr_auc_std", "test_f1_mean", "test_f1_std",
                       "test_recall_mean", "test_recall_std"], "threshold_sensitivity.csv")
    order_df = ts[["label_name", "quantile", "test_extreme_rate"]].drop_duplicates().sort_values("quantile")
    order = list(order_df["label_name"])
    pos_counts = {}
    for lbl in order:
        n_pos = ts.loc[ts["label_name"] == lbl, "n_test_pos"]
        n_tot = ts.loc[ts["label_name"] == lbl, "n_test"]
        pos_counts[lbl] = (int(n_pos.iloc[0]) if len(n_pos) else np.nan,
                           int(n_tot.iloc[0]) if len(n_tot) else np.nan)
    markers = {"logistic_regression": "o", "random_forest": "s", "svm": "^", "xgboost": "D"}
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.9))
    x = np.arange(len(order))
    for ax, metric, title, ylab in [
        (axes[0], "pr_auc", "(a) 测试集 PR-AUC", "PR-AUC（均值 ± SD）"),
        (axes[1], "f1", "(b) 测试集 F1", "F1（均值 ± SD）"),
        (axes[2], "recall", "(c) 测试集 Recall", "Recall（均值 ± SD）"),
    ]:
        for m in MODEL_ORDER:
            sub = ts[ts["model"] == m].set_index("label_name")
            vals = [float(sub.loc[lbl, f"test_{metric}_mean"]) if lbl in sub.index else np.nan for lbl in order]
            errs = [float(sub.loc[lbl, f"test_{metric}_std"]) if lbl in sub.index else 0.0 for lbl in order]
            ax.errorbar(x, vals, yerr=errs, color=MODEL_COLORS[m], marker=markers[m],
                        markersize=5.6, markerfacecolor="white", markeredgewidth=1.4,
                        linewidth=1.8, capsize=2.8, elinewidth=1.0, label=model_label(m), zorder=4)
        if metric == "pr_auc":
            base = [float(order_df.loc[order_df["label_name"] == lbl, "test_extreme_rate"].iloc[0]) for lbl in order]
            ax.plot(x, base, color=NEUTRAL, linestyle=":", marker="x", markersize=6.0,
                    linewidth=1.3, label="随机基线=测试极端率", zorder=3)
        ax.set_xticks(x)
        tick_labels = []
        for lbl in order:
            npos, ntot = pos_counts[lbl]
            rate = (npos / ntot * 100) if (not np.isnan(npos) and ntot) else np.nan
            tick_labels.append(f"{lbl}\n正例 {npos}（{rate:.1f}%）")
        ax.set_xticklabels(tick_labels, fontsize=8.5)
        ax.set_ylabel(ylab, fontsize=9.7)
        ax.set_title(title, loc="left", fontsize=11.2, color=INK)
        ax.set_xlim(-0.28, len(order) - 0.72)
        style_axes(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 0.94), fontsize=9.2)
    suptitle(fig, "标签分位阈值敏感性：q90 / q95 / q99（重新训练）")
    footnote(fig, "各标签阈值仅由训练期各站日降水量分位数估计，并固定用于验证/测试；F3 全特征、类别权重 balanced、验证集 F1 选阈值；每模型 5 个种子，误差线 ±1 SD。\n"
                  "q99 测试正例很少，估计方差明显增大；PR-AUC 的随机基线随正例率变化（图中灰色点线），跨阈值不可直接比较 PR-AUC 绝对值，应结合基线、F1 与 Recall 解读。",
             y=0.010, size=8.0)
    fig.tight_layout(rect=[0.0, 0.075, 1.0, 0.905])
    save_and_log(fig, "threshold_sensitivity", manifest,
                 "标签分位阈值 q90/q95/q99 敏感性（PR-AUC、F1、Recall 与测试正例数）",
                 "results/threshold_sensitivity.csv")


def fig_station_season_performance(manifest: list[dict[str, Any]]) -> None:
    ss = load_result("station_season_performance.csv")
    if ss is None:
        raise FileNotFoundError("results/station_season_performance.csv")
    require_cols(ss, ["grouping", "group", "model", "feature_group", "seed", "n_positive",
                      "precision", "recall", "f1"], "station_season_performance.csv")
    pc = primary_config()
    sub = filter_primary(ss, pc)
    overall = sub[sub["grouping"] == "overall"]
    station = sub[sub["grouping"] == "station"].copy()
    season = sub[sub["grouping"] == "season"].copy()
    station_ids = {"beijing": 0, "tianjin": 1, "shijiazhuang": 2}
    station["_order"] = station["group_id"].map(station_ids).fillna(99) if "group_id" in station.columns else 99
    station = station.sort_values("_order")
    season_order = {"春季": 0, "夏季": 1, "秋季": 2, "冬季": 3}
    season["_order"] = season["group"].map(season_order).fillna(99)
    season = season.sort_values("_order")
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.3), gridspec_kw={"width_ratios": [1.0, 1.18]})
    metrics = [("recall", "召回率 Recall", "#2C6E9B"), ("precision", "精确率 Precision", "#6BAED6"), ("f1", "F1", "#59A14F")]
    width = 0.25
    for ax, data, title in [
        (axes[0], station, "(a) 按站点分组（测试集）"),
        (axes[1], season, "(b) 按季节分组（测试集）"),
    ]:
        x = np.arange(len(data))
        for i, (col, label, color) in enumerate(metrics):
            vals = data[col].to_numpy(dtype=float)
            pos = x + (i - 1) * width
            ax.bar(pos, np.nan_to_num(vals, nan=0.0), width=width * 0.9, color=color,
                   edgecolor="white", linewidth=0.8, label=label, zorder=3)
            for p, v in zip(pos, vals):
                if np.isnan(v):
                    ax.text(p, 0.018, "—", ha="center", va="bottom", fontsize=7.6, color=NOTE_COLOR)
                else:
                    ax.text(p, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.9, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{g}\n正例 {int(n)}" for g, n in zip(data["group"], data["n_positive"])], fontsize=9.0)
        ax.set_ylim(0, 0.82)
        ax.set_title(title, loc="left", fontsize=11.3, color=INK)
        ax.set_xlim(-0.55, len(data) - 0.45)
        style_axes(ax)
    axes[0].legend(loc="upper left", ncol=1, fontsize=8.6, frameon=True, facecolor="white",
                   edgecolor="none", framealpha=0.88, handlelength=1.3, labelspacing=0.35)
    suptitle(fig, "主配置在站点与季节子群上的测试表现", y=0.988)
    ov = overall.iloc[0] if len(overall) else None
    subtitle = f"主配置：{pc['model_label']} · {GROUP_LABELS.get(pc['feature_group'], pc['feature_group'])} · seed={pc['seed']}"
    if ov is not None:
        subtitle += f" · 整体 Recall={float(ov['recall']):.3f}，F1={float(ov['f1']):.3f}"
    fig.text(0.5, 0.908, subtitle, ha="center", va="center", fontsize=9.0, color="#3D4A55")
    footnote(fig, "测试集按站点与季节分组的 Precision/Recall/F1；括号内为各组正例数；主配置由验证集 PR-AUC 选出，阈值仅由验证集确定，分组分析只用于误差诊断、不用于调参。\n"
                  "冬季仅 2 个正例、春季与秋季各 11 个，子群样本量小，指标波动大；分组性能差异明显，不能把整体指标理解为各季节同等可靠。",
             y=0.010, size=8.0)
    fig.tight_layout(rect=[0.0, 0.075, 1.0, 0.88])
    save_and_log(fig, "station_season_performance", manifest,
                 "主配置在 3 个站点与 4 个季节子群上的 Precision/Recall/F1",
                 "results/station_season_performance.csv")


def fig_cv_stability(manifest: list[dict[str, Any]]) -> None:
    cv = load_result("cv_results.csv")
    if cv is None:
        raise FileNotFoundError("results/cv_results.csv")
    require_cols(cv, ["model", "fold", "seed", "pr_auc", "roc_auc", "f1_05"], "cv_results.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.8))
    for ax, metric, title, ylab in [
        (axes[0], "pr_auc", "(a) 验证集 PR-AUC", "PR-AUC"),
        (axes[1], "roc_auc", "(b) 验证集 ROC-AUC", "ROC-AUC"),
        (axes[2], "f1_05", "(c) 验证集 F1@0.5", "F1（阈值 0.5）"),
    ]:
        vals_by_model = {m: cv.loc[cv["model"] == m, metric].dropna().to_numpy(dtype=float) for m in MODEL_ORDER}
        all_vals = np.concatenate([v for v in vals_by_model.values() if len(v)]) if any(len(v) for v in vals_by_model.values()) else np.array([0.0])
        ymin, ymax = float(all_vals.min()), float(all_vals.max())
        pad = max(0.04, (ymax - ymin) * 0.5)
        for idx, m in enumerate(MODEL_ORDER):
            y = vals_by_model[m]
            if len(y) == 0:
                continue
            xs = idx + _offset_x(len(y), width=0.17)
            ax.scatter(xs, y, s=27, color=MODEL_COLORS[m], alpha=0.55, edgecolor="white",
                       linewidth=0.5, zorder=3)
            mean, sd = float(np.mean(y)), float(np.std(y, ddof=1)) if len(y) > 1 else 0.0
            ax.errorbar([idx], [mean], yerr=[sd], fmt="D", markersize=7.0, markerfacecolor="white",
                        markeredgecolor=MODEL_COLORS[m], markeredgewidth=1.6, ecolor=MODEL_COLORS[m],
                        elinewidth=1.8, capsize=5, capthick=1.2, zorder=5)
            ax.text(idx, mean + sd + pad * 0.14, f"{mean:.3f}±{sd:.3f}", ha="center", va="bottom",
                    fontsize=8.0, color=MODEL_COLORS[m], fontweight="bold")
        ax.set_xticks(range(len(MODEL_ORDER)))
        ax.set_xticklabels([model_label(m) for m in MODEL_ORDER], fontsize=9.4)
        ax.set_xlim(-0.55, len(MODEL_ORDER) - 0.45)
        ax.set_ylim(max(0.0, ymin - pad * 0.7), min(1.08, ymax + pad * 1.8))
        ax.set_ylabel(ylab, fontsize=9.8)
        ax.set_title(title, loc="left", fontsize=11.2, color=INK)
        style_axes(ax)
    suptitle(fig, "训练期扩展窗口交叉验证：模型稳定性补充")
    footnote(fig, "仅用训练期 2014–2020 做 4 折扩展窗口：验证年 2017–2020，训练集为之前所有年份；F3 全特征、类别权重 balanced；每模型 4 折 × 3 种子 = 12 次。\n"
                  "散点为单次验证结果，菱形为均值，误差棒为 ±1 SD；CV 不调阈值（F1 按 0.5），不接触测试集，也不参与主配置选择；结果反映训练期内的时间稳定性。",
             y=0.010, size=8.0)
    fig.tight_layout(rect=[0.0, 0.075, 1.0, 0.92])
    save_and_log(fig, "cv_stability", manifest,
                 "训练期 4 折扩展窗口 CV 的 PR-AUC/ROC-AUC/F1@0.5（4 折 × 3 种子）",
                 "results/cv_results.csv")


def fig_feature_selection(manifest: list[dict[str, Any]]) -> None:
    fs = load_result("feature_selection_comparison.csv")
    if fs is None:
        raise FileNotFoundError("results/feature_selection_comparison.csv")
    require_cols(fs, ["model", "k", "n_features", "test_pr_auc_mean", "test_pr_auc_std",
                      "test_f1_mean", "test_f1_std"], "feature_selection_comparison.csv")
    ks = sorted(int(k) for k in fs["k"].unique())
    n_features = {int(row["k"]): int(row["n_features"]) for _, row in fs[["k", "n_features"]].drop_duplicates().iterrows()}
    labels = [f"Top {k}\n({n_features[k]} 维)" if k < max(ks) else f"全部\n({n_features[k]} 维)" for k in ks]
    x = np.arange(len(ks))
    base_rate = test_prevalence()
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.9))
    for ax, metric, title, ylab in [
        (axes[0], "pr_auc", "(a) 测试集 PR-AUC", "PR-AUC（均值 ± SD）"),
        (axes[1], "f1", "(b) 测试集 F1", "F1（均值 ± SD）"),
        (axes[2], "recall", "(c) 测试集 Recall", "Recall（均值 ± SD）"),
    ]:
        for m in MODEL_ORDER:
            sub = fs[fs["model"] == m].set_index("k")
            vals = [float(sub.loc[k, f"test_{metric}_mean"]) if k in sub.index else np.nan for k in ks]
            errs = [float(sub.loc[k, f"test_{metric}_std"]) if k in sub.index else 0.0 for k in ks]
            ax.errorbar(x, vals, yerr=errs, color=MODEL_COLORS[m], marker="o", markersize=5.4,
                        markerfacecolor="white", markeredgewidth=1.4, linewidth=1.8, capsize=2.8,
                        elinewidth=1.0, label=model_label(m), zorder=4)
        if metric == "pr_auc":
            ax.axhline(base_rate, color=NEUTRAL, linestyle=(0, (3, 2)), linewidth=1.1, zorder=1)
            ax.text(len(ks) - 1.05, base_rate, f"基线 {base_rate:.3f}", ha="right", va="bottom",
                    fontsize=7.7, color=NOTE_COLOR)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.0)
        ax.set_xlim(-0.25, len(ks) - 0.75)
        ax.set_title(title, loc="left", fontsize=11.2, color=INK)
        ax.set_ylabel(ylab, fontsize=9.7)
        style_axes(ax)
    handles, labels_leg = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_leg, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.94), fontsize=9.7)
    suptitle(fig, "F3 特征选择：Top-k 与全特征的测试集表现")
    footnote(fig, "F3 全特征（56 维）经 SelectKBest(f_classif) 在训练集内选择 Top 10/20/30；k=56 为全特征对照；每点 5 个种子均值 ± SD；阈值由验证集 F1 选择。\n"
                  "选择器仅拟合训练集并通过 Pipeline 作用于验证/测试，避免选择偏差；若特征选择有效，应表现为相对全特征的性能回升或方差下降（需结合 PCA、种子稳定性与过拟合差综合判断）。",
             y=0.010, size=8.0)
    fig.tight_layout(rect=[0.0, 0.075, 1.0, 0.905])
    save_and_log(fig, "feature_selection_comparison", manifest,
                 "F3 下 Top 10/20/30 特征选择与全特征的测试 PR-AUC/F1/Recall",
                 "results/feature_selection_comparison.csv")

def fig_pca_performance(manifest: list[dict[str, Any]]) -> None:
    pcmp = load_result("pca_comparison.csv")
    if pcmp is None:
        raise FileNotFoundError("results/pca_comparison.csv")
    require_cols(pcmp, ["model", "pca_setting", "n_components", "cumulative_explained_variance",
                        "test_pr_auc_mean", "test_pr_auc_std", "test_f1_mean", "test_f1_std"], "pca_comparison.csv")
    order = ["none", "pca_10", "pca_20", "pca_30", "pca_95"]
    order = [s for s in order if s in set(pcmp["pca_setting"])]
    info = pcmp[["pca_setting", "n_components", "cumulative_explained_variance"]].drop_duplicates("pca_setting").set_index("pca_setting")
    labels = []
    for s in order:
        if s == "none":
            labels.append("无 PCA\n(56 维)")
        elif s == "pca_95":
            labels.append(f"PCA 95%\n({int(info.loc[s, 'n_components'])} 维)")
        else:
            k = int(s.split("_")[1])
            labels.append(f"PCA {k}\n({k} 维)")
    x = np.arange(len(order))
    base_rate = test_prevalence()
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.9))
    for ax, metric, title, ylab in [
        (axes[0], "pr_auc", "(a) 测试集 PR-AUC", "PR-AUC（均值 ± SD）"),
        (axes[1], "f1", "(b) 测试集 F1", "F1（均值 ± SD）"),
        (axes[2], "recall", "(c) 测试集 Recall", "Recall（均值 ± SD）"),
    ]:
        for m in MODEL_ORDER:
            sub = pcmp[pcmp["model"] == m].set_index("pca_setting")
            vals = [float(sub.loc[s, f"test_{metric}_mean"]) if s in sub.index else np.nan for s in order]
            errs = [float(sub.loc[s, f"test_{metric}_std"]) if s in sub.index else 0.0 for s in order]
            ax.errorbar(x, vals, yerr=errs, color=MODEL_COLORS[m], marker="o", markersize=5.4,
                        markerfacecolor="white", markeredgewidth=1.4, linewidth=1.8, capsize=2.8,
                        elinewidth=1.0, label=model_label(m), zorder=4)
        if metric == "pr_auc":
            ax.axhline(base_rate, color=NEUTRAL, linestyle=(0, (3, 2)), linewidth=1.1, zorder=1)
            ax.text(len(order) - 0.72, base_rate, f"基线 {base_rate:.3f}", ha="right", va="bottom",
                    fontsize=7.7, color=NOTE_COLOR)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.2)
        ax.set_xlim(-0.28, len(order) - 0.72)
        ax.set_title(title, loc="left", fontsize=11.2, color=INK)
        ax.set_ylabel(ylab, fontsize=9.7)
        style_axes(ax)
    handles, labels_leg = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_leg, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.94), fontsize=9.7)
    suptitle(fig, "PCA 降维设置与测试集表现（F3，5 种子均值 ± SD）")
    n95 = int(info.loc["pca_95", "n_components"]) if "pca_95" in info.index else "—"
    cum95 = float(info.loc["pca_95", "cumulative_explained_variance"]) if "pca_95" in info.index else np.nan
    footnote(fig, f"F3 全特征（56 维）经标准化后 PCA，仅在训练集拟合；pca_95 按累计解释方差≥95% 保留 {n95} 个主成分（实际 {cum95*100:.1f}%）；无 PCA 为 E1 F3 对照。\n"
                  "每模型×设置 5 个种子，阈值由验证集 F1 选择，误差线 ±1 SD；测试集仅最终评价。PCA 对 RF/LR 在部分设置下提升，但对 XGBoost/SVM 未必，需结合 PR-AUC、F1、Recall 与稳定性综合判断。",
             y=0.010, size=8.0)
    fig.tight_layout(rect=[0.0, 0.075, 1.0, 0.905])
    save_and_log(fig, "pca_performance", manifest,
                 "无 PCA / PCA-10/20/30/95% 设置下四模型的测试 PR-AUC、F1、Recall",
                 "results/pca_comparison.csv")

# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
FIG_BUILDERS = {
    "variable_distribution": fig_variable_distribution,
    "extreme_count": fig_extreme_count,
    "correlation_heatmap": fig_correlation_heatmap,
    "model_metrics_comparison": fig_model_metrics_comparison,
    "feature_count_performance": fig_feature_count_performance,
    "pca_explained_variance": fig_pca_explained_variance,
    "roc_curve": fig_roc_curve,
    "pr_curve": fig_pr_curve,
    "confusion_matrix": fig_confusion_matrix,
    "feature_importance": fig_feature_importance,
    "error_bars": fig_error_bars,
    "imbalance_comparison": fig_imbalance_comparison,
    "threshold_sensitivity": fig_threshold_sensitivity,
    "station_season_performance": fig_station_season_performance,
    "cv_stability": fig_cv_stability,
    "feature_selection_comparison": fig_feature_selection,
    "pca_performance": fig_pca_performance,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="生成极端降水项目图表")
    parser.add_argument("--only-data", action="store_true", help="仅生成数据类图")
    parser.add_argument("--only", type=str, default="", help="逗号分隔的图名，仅生成指定图")
    args = parser.parse_args()
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    if args.only:
        names = [n.strip() for n in args.only.split(",") if n.strip()]
        unknown = [n for n in names if n not in FIG_BUILDERS]
        if unknown:
            raise SystemExit(f"未知图名: {unknown}; 可选: {list(FIG_BUILDERS)}")
    elif args.only_data:
        names = DATA_FIGURES
    else:
        names = DATA_FIGURES + EXPERIMENT_FIGURES
    manifest_path = FIG_DIR / "figure_manifest.json"
    manifest: list[dict[str, Any]] = []
    if manifest_path.exists():
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                old = json.load(f)
            if isinstance(old, list):
                keep = {n for n in names}
                manifest = [m for m in old if m.get("file", "").split("/")[-1].replace(".png", "") not in keep]
        except Exception:  # noqa: BLE001
            manifest = []
    skipped: list[str] = []
    for name in names:
        try:
            FIG_BUILDERS[name](manifest)
        except NotImplementedError:
            print(f"[skip] {name}: 实验类图待建模结果/代码补充")
            skipped.append(name)
        except FileNotFoundError as exc:
            print(f"[skip] {name}: 缺少结果文件 {exc}")
            skipped.append(name)
        except Exception as exc:  # noqa: BLE001
            print(f"[error] {name}: {type(exc).__name__}: {exc}")
            skipped.append(name)
    if manifest:
        manifest_sorted = sorted(manifest, key=lambda m: m.get("file", ""))
        save_json(manifest_sorted, "figures/figure_manifest.json")
    print("=" * 78)
    print(f"完成 {len(manifest)} 张图；跳过 {len(skipped)} 张 {skipped if skipped else ''}")
    print("=" * 78)


if __name__ == "__main__":
    main()
