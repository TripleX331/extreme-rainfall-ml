"""02_clean_data.py — 清洗、单位统一、时间网格对齐与因果缺失处理。

原则：
1. 删除重复记录，按站点-日期排序，补齐连续日网格。
2. 统一单位：风速 km/h → m/s，日照 s → h。
3. 物理越界值置为缺失并记录；统计离群值只标记不删除，极端降水记录绝不删除。
4. 缺失处理只做「最多 2 日因果前向填充」，不使用未来观测插值，避免标签日信息泄漏。
   降水为目标变量，不做任何填充。

输出：
    data/processed/clean_data.csv
    results/cleaning_report.json
    results/data_statistics.csv（追加 clean 阶段）
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import (load_config, print_header, print_saved, read_csv, rel_path,
                    save_json, write_csv)
from features import CLEAN_RENAME, CLEAN_VARS, META_COLS

# 清洗后变量的物理有效范围（统一单位后）
VALID_RANGES = {
    "temp_mean": (-60, 60), "temp_max": (-60, 60), "temp_min": (-60, 60),
    "rh_mean": (0, 100), "dew_point": (-70, 45), "pressure": (800, 1100),
    "wind_speed": (0, 42), "wind_gust": (0, 56), "wind_dir": (0, 360),
    "precip": (0, 500), "shortwave": (0, 40), "et0": (0, 25),
    "sunshine": (0, 24), "cloud_cover": (0, 100), "precip_hours": (0, 24),
}
FILL_LIMIT_DAYS = 2


def main() -> None:
    cfg = load_config()
    raw_path = rel_path(cfg["data"]["raw_file"])
    clean_path = rel_path(cfg["data"]["clean_file"])
    if not raw_path.exists():
        raise FileNotFoundError(f"未找到原始数据 {raw_path}，请先运行 00_download_data.py")
    raw = read_csv(raw_path)
    raw["date"] = pd.to_datetime(raw["date"])
    n_raw = len(raw)
    print_header("02 数据清洗：去重、单位统一、连续网格与因果缺失处理")
    # 1) 去重
    n_dups = int(raw.duplicated(subset=["station_id", "date"]).sum())
    df = raw.drop_duplicates(subset=["station_id", "date"]).copy()
    df = df.sort_values(["station_id", "date"]).reset_index(drop=True)
    # 2) 重命名 + 单位统一
    df = df.rename(columns=CLEAN_RENAME)
    for col in ["wind_speed", "wind_gust"]:
        df[col] = (df[col] / 3.6).round(3)  # km/h -> m/s
    df["sunshine"] = (df["sunshine"] / 3600.0).round(3)  # s -> h
    print(f"单位转换: wind_speed/wind_gust km/h → m/s；sunshine s → h")
    # 3) 逐站重建连续日网格
    full_dates = pd.date_range(cfg["data"]["start_date"], cfg["data"]["end_date"], freq="D")
    parts = []
    missing_dates_log = {}
    for station_id, g in df.groupby("station_id", sort=False):
        g = g.sort_values("date")
        before = set(g["date"])
        missing_dates = [pd.Timestamp(d) for d in full_dates if d not in before]
        missing_dates_log[station_id] = [str(d.date()) for d in missing_dates]
        g = g.set_index("date").reindex(full_dates)
        g.index.name = "date"
        g["station_id"] = station_id
        g["station"] = df.loc[df["station_id"] == station_id, "station"].iloc[0]
        for meta_col in ["latitude", "longitude", "elevation_m"]:
            g[meta_col] = df.loc[df["station_id"] == station_id, meta_col].iloc[0]
        g = g.reset_index()
        parts.append(g)
    df = pd.concat(parts, ignore_index=True)
    df = df.sort_values(["date", "station_id"]).reset_index(drop=True)
    # 4) 物理范围校验，违规值置空
    invalid_counts = {}
    for var, (lo, hi) in VALID_RANGES.items():
        mask = df[var].notna() & ((df[var] < lo) | (df[var] > hi))
        if var == "temp_max":
            mask = mask | (df[var] < df["temp_min"])
        if var == "temp_min":
            mask = mask | (df[var] > df["temp_max"])
        invalid_counts[var] = int(mask.sum())
        df.loc[mask, var] = np.nan
    print(f"物理越界置空: {sum(invalid_counts.values())} 个单元格")
    # 5) 因果前向填充（非目标变量，最多 2 日）
    fill_cols = [c for c in CLEAN_VARS if c != "precip"]
    filled_counts = {}
    for col in fill_cols:
        before_missing = df[col].isna()
        filled = df.groupby("station_id", sort=False)[col].ffill(limit=FILL_LIMIT_DAYS)
        newly_filled = before_missing & filled.notna()
        filled_counts[col] = int(newly_filled.sum())
        df[col] = filled
    # 目标降水不填充
    print(f"因果前向填充: 共填补 {sum(filled_counts.values())} 个单元格（limit={FILL_LIMIT_DAYS} 日；降水不填）")
    # 6) 最终列顺序与保存
    keep_cols = META_COLS + CLEAN_VARS
    df = df[keep_cols].copy()
    for col in ["latitude", "longitude", "elevation_m"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    write_csv(df, clean_path)
    # 7) 清洗报告
    missing_after = {c: int(df[c].isna().sum()) for c in CLEAN_VARS}
    remaining_missing = int(sum(missing_after.values()))
    report = {
        "raw_rows": n_raw,
        "duplicate_rows_removed": n_dups,
        "clean_rows": int(len(df)),
        "clean_columns": keep_cols,
        "stations": sorted(df["station_id"].unique().tolist()),
        "date_range": [str(df["date"].min().date()), str(df["date"].max().date())],
        "missing_dates_reindexed": missing_dates_log,
        "unit_conversions": {"wind_speed": "km/h ÷ 3.6 → m/s", "wind_gust": "km/h ÷ 3.6 → m/s", "sunshine": "s ÷ 3600 → h"},
        "physical_violations_set_nan": invalid_counts,
        "causal_forward_fill": {"limit_days": FILL_LIMIT_DAYS, "excluded_variables": ["precip"], "filled_cells_by_variable": filled_counts},
        "missing_cells_after_clean": missing_after,
        "remaining_missing_cells": remaining_missing,
        "outlier_policy": "仅对非降水连续变量的 1.5×IQR 离群做标记，不删除、不截断；极端降水全部保留。",
        "precipitation_missing": int(df["precip"].isna().sum()),
        "notes": [
            "Open-Meteo 默认多源历史数据原始完整性很高；本流程不人为制造缺失，也不删除极端降水。",
            "未使用双向时间插值：对特征而言，用 t+1 观测填补 t 日会通过滞后特征泄漏未来信息；故只允许最多 2 日因果前向填充。",
            "降水为目标变量，任何缺失均不填补，留待 04 阶段连同预热行一起剔除并记录。",
        ],
    }
    save_json(report, "results/cleaning_report.json")
    # 8) 追加 clean 阶段统计
    stats_path = "results/data_statistics.csv"
    if rel_path(stats_path).exists():
        stats = read_csv(stats_path)
        raw_stats = stats[stats["stage"] == "raw"].copy()
        clean_stats = raw_stats.copy()
        clean_stats["stage"] = "clean"
        is_all = clean_stats["station_id"] == "ALL"
        per_station = clean_stats.loc[~is_all, "station_id"].tolist()
        clean_stats.loc[is_all, "n_rows"] = len(df)
        clean_stats.loc[is_all, "n_days"] = int(df["date"].nunique())
        clean_stats.loc[is_all, "start_date"] = str(df["date"].min().date())
        clean_stats.loc[is_all, "end_date"] = str(df["date"].max().date())
        clean_stats.loc[is_all, "missing_cells"] = remaining_missing
        clean_stats.loc[is_all, "missing_rate"] = round(remaining_missing / (len(df) * len(CLEAN_VARS)), 6)
        clean_stats.loc[is_all, "duplicate_rows"] = int(df.duplicated(subset=["station_id", "date"]).sum())
        clean_stats.loc[is_all, "physical_violations"] = 0
        clean_stats.loc[is_all, "notes"] = "清洗后阶段；物理越界值置空，非降水输入最多 2 日因果前向填充，离群标记保留"
        for sid in per_station:
            g = df[df["station_id"] == sid]
            mask = clean_stats["station_id"] == sid
            clean_stats.loc[mask, "n_rows"] = int(len(g))
            clean_stats.loc[mask, "n_days"] = int(g["date"].nunique())
            clean_stats.loc[mask, "start_date"] = str(g["date"].min().date())
            clean_stats.loc[mask, "end_date"] = str(g["date"].max().date())
            clean_stats.loc[mask, "missing_cells"] = int(g[CLEAN_VARS].isna().sum().sum())
            clean_stats.loc[mask, "missing_rate"] = round(float(g[CLEAN_VARS].isna().sum().sum()) / (len(g) * len(CLEAN_VARS)), 6)
            clean_stats.loc[mask, "duplicate_rows"] = int(g.duplicated(subset=["station_id", "date"]).sum())
            clean_stats.loc[mask, "physical_violations"] = 0
            clean_stats.loc[mask, "notes"] = "清洗后阶段；物理越界值置空，非降水输入最多 2 日因果前向填充，离群标记保留"
        stats = pd.concat([raw_stats, clean_stats], ignore_index=True)
        write_csv(stats, stats_path)
    print(f"原始 {n_raw} 行 → 清洗后 {len(df)} 行；重复删除 {n_dups} 行")
    print(f"清洗后缺失单元格: {remaining_missing}（降水缺失 {report['precipitation_missing']}）")
    print("说明: 极端降水与统计离群值均保留；仅物理越界值被置空。")
    print_saved([clean_path, "results/cleaning_report.json", "results/data_statistics.csv"])


if __name__ == "__main__":
    main()
