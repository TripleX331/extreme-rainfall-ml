"""01_check_data.py — 原始数据检查与质量概览。

完成：时间范围、站点、样本量、变量类型、缺失、重复、时间连续性、物理范围、
统计离群标记（仅标记不删除，极端降水更不删除），并输出：
    results/data_statistics.csv（raw 阶段）
    results/raw_variable_summary.csv
    results/data_quality.json
    figures/variable_distribution.png
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (GROUP_LABELS, load_config, print_header, print_saved, read_csv,
                    rel_path, save_json, write_csv)
from features import CLEAN_RENAME, CLEAN_VARS
from plotting import STATION_COLORS, STATION_LABELS, savefig, setup_style

UNITS = {
    "temperature_2m_mean": "°C", "temperature_2m_max": "°C", "temperature_2m_min": "°C",
    "relative_humidity_2m_mean": "%", "dew_point_2m_mean": "°C",
    "surface_pressure_mean": "hPa", "wind_speed_10m_mean": "km/h",
    "wind_gusts_10m_max": "km/h", "wind_direction_10m_dominant": "°",
    "precipitation_sum": "mm", "shortwave_radiation_sum": "MJ/m²",
    "et0_fao_evapotranspiration": "mm", "sunshine_duration": "s",
    "cloud_cover_mean": "%", "precipitation_hours": "h",
}
VARIABLE_CN = {
    "temperature_2m_mean": "日平均气温", "temperature_2m_max": "日最高气温",
    "temperature_2m_min": "日最低气温", "relative_humidity_2m_mean": "日平均相对湿度",
    "dew_point_2m_mean": "日平均露点温度", "surface_pressure_mean": "日平均气压",
    "wind_speed_10m_mean": "日平均风速", "wind_gusts_10m_max": "日最大阵风",
    "wind_direction_10m_dominant": "日主导风向", "precipitation_sum": "日降水量",
    "shortwave_radiation_sum": "日短波辐射总量", "et0_fao_evapotranspiration": "参考蒸散量",
    "sunshine_duration": "日照时数", "cloud_cover_mean": "日平均云量",
    "precipitation_hours": "降水时数",
}
PHYSICAL_RANGES = {
    "temperature_2m_mean": (-60, 60), "temperature_2m_max": (-60, 60),
    "temperature_2m_min": (-60, 60), "relative_humidity_2m_mean": (0, 100),
    "dew_point_2m_mean": (-70, 45), "surface_pressure_mean": (800, 1100),
    "wind_speed_10m_mean": (0, 150), "wind_gusts_10m_max": (0, 200),
    "wind_direction_10m_dominant": (0, 360), "precipitation_sum": (0, 500),
    "shortwave_radiation_sum": (0, 40), "et0_fao_evapotranspiration": (0, 25),
    "sunshine_duration": (0, 86400), "cloud_cover_mean": (0, 100),
    "precipitation_hours": (0, 24),
}


def quality_stats(df: pd.DataFrame, numeric_vars: list[str], stage: str = "raw",
                  station_violations: dict[str, int] | None = None,
                  station_outliers: dict[str, int] | None = None,
                  notes: str = "") -> list[dict]:
    station_violations = station_violations or {}
    station_outliers = station_outliers or {}
    rows = []
    for station_id, g in df.groupby("station_id", sort=False):
        g = g.sort_values("date")
        missing_cells = int(g[numeric_vars].isna().sum().sum())
        total_cells = int(len(g) * len(numeric_vars))
        rows.append({
            "stage": stage,
            "station_id": station_id,
            "station": g["station"].iloc[0],
            "n_rows": int(len(g)),
            "n_days": int(g["date"].nunique()),
            "start_date": str(g["date"].min().date()),
            "end_date": str(g["date"].max().date()),
            "missing_cells": missing_cells,
            "missing_rate": round(missing_cells / total_cells, 6) if total_cells else np.nan,
            "duplicate_rows": int(g.duplicated(subset=["station_id", "date"]).sum()),
            "physical_violations": int(station_violations.get(station_id, 0)),
            "outlier_flags_iqr": int(station_outliers.get(station_id, 0)),
            "notes": notes,
        })
    total_cells_all = int(len(df) * len(numeric_vars))
    agg = {
        "stage": stage, "station_id": "ALL", "station": "全部站点",
        "n_rows": int(len(df)), "n_days": int(df["date"].nunique()),
        "start_date": str(df["date"].min().date()), "end_date": str(df["date"].max().date()),
        "missing_cells": int(df[numeric_vars].isna().sum().sum()),
        "missing_rate": round(float(df[numeric_vars].isna().sum().sum()) / total_cells_all, 6) if total_cells_all else np.nan,
        "duplicate_rows": int(df.duplicated(subset=["station_id", "date"]).sum()),
        "physical_violations": int(sum(r["physical_violations"] for r in rows)),
        "outlier_flags_iqr": int(sum(r["outlier_flags_iqr"] for r in rows)),
        "notes": notes,
    }
    return rows + [agg]


def make_variable_distribution(df: pd.DataFrame, out_path: str) -> None:
    setup_style()
    panels = [
        ("precipitation_sum", "日降水量（log1p 变换，mm）", True),
        ("temperature_2m_mean", "日平均气温 (°C)", False),
        ("temperature_2m_max", "日最高气温 (°C)", False),
        ("temperature_2m_min", "日最低气温 (°C)", False),
        ("relative_humidity_2m_mean", "日平均相对湿度 (%)", False),
        ("dew_point_2m_mean", "日平均露点温度 (°C)", False),
        ("surface_pressure_mean", "日平均气压 (hPa)", False),
        ("wind_speed_10m_mean", "日平均风速 (km/h)", False),
        ("shortwave_radiation_sum", "日短波辐射 (MJ/m²)", False),
        ("et0_fao_evapotranspiration", "参考蒸散量 (mm)", False),
        ("sunshine_duration", "日照时数 (h)", False),
        ("cloud_cover_mean", "日平均云量 (%)", False),
    ]
    fig, axes = plt.subplots(4, 3, figsize=(14.4, 12.2))
    axes = axes.ravel()
    for ax, (var, title, log_transform) in zip(axes, panels):
        vals_all = []
        for station_id in ["beijing", "tianjin", "shijiazhuang"]:
            s = df.loc[df["station_id"] == station_id, var].dropna().astype(float)
            if log_transform:
                s = np.log1p(s)
            if var == "sunshine_duration":
                s = s / 3600.0  # 原始单位秒，图中转换为小时
            vals_all.append(s.to_numpy())
        lo = min(np.nanpercentile(v, 0.5) for v in vals_all)
        hi = max(np.nanpercentile(v, 99.5) for v in vals_all)
        bins = np.linspace(lo, hi, 34)
        for station_id, vals in zip(["beijing", "tianjin", "shijiazhuang"], vals_all):
            ax.hist(vals, bins=bins, density=True, histtype="stepfilled", alpha=0.28,
                    color=STATION_COLORS[station_id], label=STATION_LABELS[station_id])
            ax.hist(vals, bins=bins, density=True, histtype="step", linewidth=1.4,
                    color=STATION_COLORS[station_id])
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylabel("密度", fontsize=8.8)
        ax.tick_params(labelsize=8.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.005), fontsize=10.5)
    fig.suptitle("三站主要气象变量的日尺度分布（2014–2023）", y=1.035, x=0.5)
    fig.text(0.5, -0.012,
             "注：阴影为各站经验分布；降水经 log1p 变换并在 0.5%–99.5% 分位范围内显示。三站气候背景相近但湿度与风速存在系统差异。",
             ha="center", fontsize=8.8, color="#555555")
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    savefig(fig, out_path)


def main() -> None:
    cfg = load_config()
    raw_path = rel_path(cfg["data"]["raw_file"])
    if not raw_path.exists():
        raise FileNotFoundError(f"未找到原始数据 {raw_path}，请先运行 python src/00_download_data.py")
    df = read_csv(raw_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["station_id", "date"]).reset_index(drop=True)
    vars_ = list(cfg["data"]["daily_variables"])
    print_header("01 数据检查：原始多源历史日尺度数据集")
    print(f"数据来源 : {cfg['data']['source_name']}")
    print(f"时间范围 : {df['date'].min().date()} ~ {df['date'].max().date()}")
    print(f"站点数量 : {df['station_id'].nunique()}  {list(df['station'].unique())}")
    print(f"样本数量 : {len(df)} 行 × {len(df.columns)} 列（其中逐日变量 {len(vars_)} 个）")
    print(f"重复记录 : {df.duplicated(subset=['station_id', 'date']).sum()}")
    print(f"缺失单元格: {int(df[vars_].isna().sum().sum())} / {len(df) * len(vars_)}")
    print("\n各站时间连续性：")
    expected_days = (pd.Timestamp(cfg["data"]["end_date"]) - pd.Timestamp(cfg["data"]["start_date"])).days + 1
    continuity = {}
    for station_id, g in df.groupby("station_id"):
        full = pd.date_range(cfg["data"]["start_date"], cfg["data"]["end_date"], freq="D")
        missing_dates = sorted(set(full) - set(g["date"]))
        continuity[station_id] = {"expected_days": int(expected_days), "actual_days": int(len(g)),
                                  "missing_dates": [str(d.date()) for d in missing_dates]}
        print(f"  {g['station'].iloc[0]:4s}: 预期 {expected_days} 天，实际 {len(g)} 天，缺失日期 {len(missing_dates)} 个")
    # 物理范围检查
    physical_violations = {}
    violation_masks = {}
    for var in vars_:
        lo, hi = PHYSICAL_RANGES[var]
        mask = df[var].notna() & ((df[var] < lo) | (df[var] > hi))
        if var == "temperature_2m_max":
            mask = mask | (df[var] < df["temperature_2m_min"])
        if var == "temperature_2m_min":
            mask = mask | (df[var] > df["temperature_2m_max"])
        violation_masks[var] = mask
        physical_violations[var] = int(mask.sum())
    print(f"物理范围违规: {sum(physical_violations.values())}")
    # 统计离群（仅连续气象变量；降水是目标，不做 IQR 标记）；按站点 1.5×IQR
    iqr_cols = ["temperature_2m_mean", "temperature_2m_max", "temperature_2m_min",
                "relative_humidity_2m_mean", "dew_point_2m_mean", "surface_pressure_mean",
                "wind_speed_10m_mean", "wind_gusts_10m_max", "shortwave_radiation_sum",
                "et0_fao_evapotranspiration", "sunshine_duration", "cloud_cover_mean"]
    outlier_counts = {c: 0 for c in iqr_cols}
    outlier_mask = pd.Series(False, index=df.index)
    for station_id, idx in df.groupby("station_id").groups.items():
        g = df.loc[idx]
        for c in iqr_cols:
            q1, q3 = g[c].quantile(0.25), g[c].quantile(0.75)
            iqr = q3 - q1
            if iqr <= 0:
                continue
            m = (g[c] < q1 - 1.5 * iqr) | (g[c] > q3 + 1.5 * iqr)
            outlier_counts[c] += int(m.sum())
            outlier_mask.loc[g.index[m]] = True
    station_violations = {
        sid: int(sum(int(mask[df["station_id"] == sid].sum()) for mask in violation_masks.values()))
        for sid in df["station_id"].unique()
    }
    station_outliers = {sid: int(outlier_mask[df["station_id"] == sid].sum()) for sid in df["station_id"].unique()}
    # 各变量汇总
    summary_rows = []
    for var in vars_:
        s = df[var].dropna().astype(float)
        summary_rows.append({
            "variable": var, "clean_name": CLEAN_RENAME.get(var, var),
            "description_cn": VARIABLE_CN.get(var, var), "unit_raw": UNITS.get(var, ""),
            "n": int(s.size), "missing": int(df[var].isna().sum()),
            "mean": round(float(s.mean()), 4), "std": round(float(s.std()), 4),
            "min": round(float(s.min()), 4), "q01": round(float(s.quantile(0.01)), 4),
            "q25": round(float(s.quantile(0.25)), 4), "median": round(float(s.median()), 4),
            "q75": round(float(s.quantile(0.75)), 4), "q99": round(float(s.quantile(0.99)), 4),
            "max": round(float(s.max()), 4),
            "physical_violations": int(physical_violations.get(var, 0)),
            "iqr_outliers": int(outlier_counts.get(var, 0)),
        })
    write_csv(pd.DataFrame(summary_rows), "results/raw_variable_summary.csv")
    # 数据统计表（raw 阶段；02 会追加 clean 阶段）
    stats_rows = quality_stats(
        df, vars_, stage="raw", station_violations=station_violations,
        station_outliers=station_outliers,
        notes="原始数据阶段；离群仅标记、不删除",
    )
    write_csv(pd.DataFrame(stats_rows), "results/data_statistics.csv")
    # 数据字典（原始 15 变量 + 标签列）
    dict_rows = []
    for var in vars_:
        role = "目标（标签定义）" if var == "precipitation_sum" else ("建模输入（经清洗/滞后后使用）" if var not in ("precipitation_hours",) else "仅作质量检查，不进入模型")
        dict_rows.append({
            "raw_column": var, "clean_column": CLEAN_RENAME.get(var, var),
            "description_cn": VARIABLE_CN.get(var, var), "unit_raw": UNITS.get(var, ""),
            "role": role,
        })
    write_csv(pd.DataFrame(dict_rows), "results/data_dictionary.csv")
    # 质量报告 JSON
    quality = {
        "source": cfg["data"]["source_name"],
        "period": {"start": cfg["data"]["start_date"], "end": cfg["data"]["end_date"]},
        "n_rows": int(len(df)), "n_stations": int(df["station_id"].nunique()),
        "n_daily_variables": len(vars_),
        "duplicates": int(df.duplicated(subset=["station_id", "date"]).sum()),
        "missing_cells": int(df[vars_].isna().sum().sum()),
        "physical_violations": physical_violations,
        "iqr_outlier_counts": {k: int(v) for k, v in outlier_counts.items() if v > 0},
        "iqr_outlier_note": "仅对非降水连续变量按站点 1.5×IQR 标记；所有离群值均保留，不做删除或截断。",
        "continuity": continuity,
        "data_checks_passed": bool(
            df.duplicated(subset=["station_id", "date"]).sum() == 0
            and sum(physical_violations.values()) == 0
            and df[vars_].isna().sum().sum() == 0
        ),
    }
    save_json(quality, "results/data_quality.json")
    # 初步极端样本（全期 p95，仅用于数据检查；最终标签由 04 按训练期阈值生成）
    q95 = df.groupby("station_id")["precipitation_sum"].quantile(0.95)
    prov = df["precipitation_sum"] >= df["station_id"].map(q95)
    print(f"全期站点 p95 阈值（仅检查用）: {q95.round(2).to_dict()}")
    print(f"全期 p95 极端样本初步计数: {int(prov.sum())} / {len(df)} ({prov.mean():.2%})")
    make_variable_distribution(df, "figures/variable_distribution.png")
    print_saved(["results/data_statistics.csv", "results/raw_variable_summary.csv",
                 "results/data_quality.json", "results/data_dictionary.csv",
                 "figures/variable_distribution.png"])


if __name__ == "__main__":
    main()
