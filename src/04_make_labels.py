"""04_make_labels.py — 定义极端降水标签、阈值敏感性标签与时间序列划分。

关键设计
--------
1. 主标签：站点日降水量 ≥ 该站「训练期（≤2020-12-31）」日降水量的 95% 分位数。
   阈值只由训练期估计，再固定用于验证/测试集，避免阈值选择使用未来信息。
2. 同时生成 90% 与 99% 分位标签（同样只用训练期阈值），用于阈值敏感性分析。
3. 按日期划分：训练 ≤2020-12-31；验证 2021-01-01~2022-06-30；测试 ≥2022-07-01。
   同一天三个站点总在同一集合，避免同日信息跨集合泄漏。
4. 删除每站前 7 日预热行（特征滚动窗口所需）与任何缺失行，并记录被删极端事件数。

输出:
    data/processed/modeling_dataset.csv
    results/label_statistics.csv, label_thresholds.csv, split_summary.csv,
    results/extreme_event_distribution.csv, labeling_report.json
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import (load_config, print_header, print_saved, read_csv, rel_path,
                    save_json, write_csv)
from features import CLEAN_VARS, F3_FEATURES, META_COLS


def season_of_month(month: int) -> str:
    if month in (3, 4, 5):
        return "春季"
    if month in (6, 7, 8):
        return "夏季"
    if month in (9, 10, 11):
        return "秋季"
    return "冬季"


def main() -> None:
    cfg = load_config()
    feat_path = rel_path(cfg["data"]["features_file"])
    if not feat_path.exists():
        raise FileNotFoundError(f"未找到特征数据 {feat_path}，请先运行 03_make_features.py")
    df = read_csv(feat_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "station_id"]).reset_index(drop=True)
    print_header("04 标签定义与时间序列划分")
    train_end = pd.Timestamp(cfg["split"]["train_end"])
    val_end = pd.Timestamp(cfg["split"]["val_end"])
    quantiles = [float(q) for q in cfg["labels"]["sensitivity_quantiles"]]
    primary_q = float(cfg["labels"]["primary_quantile"])
    # 1) 只用训练期估计每站阈值
    train_raw = df[df["date"] <= train_end]
    thresholds_train: dict[float, pd.Series] = {}
    for q in quantiles:
        thresholds_train[q] = train_raw.groupby("station_id")["precip"].quantile(q)
    # 全期阈值仅用于对照记录，不用于主标签
    thresholds_full = {q: df.groupby("station_id")["precip"].quantile(q) for q in quantiles}
    for q in quantiles:
        df[f"label_q{int(round(q * 100))}"] = (
            df["precip"] >= df["station_id"].map(thresholds_train[q])
        ).astype(int)
    df["label"] = df[f"label_q{int(round(primary_q * 100))}"]
    # 2) 按日期划分
    df["split"] = np.select(
        [df["date"] <= train_end, df["date"] <= val_end],
        ["train", "val"],
        default="test",
    )
    # 3) 删除预热/缺失行
    before_rows = len(df)
    before_extreme = int(df["label"].sum())
    warmup_mask = df[F3_FEATURES].isna().any(axis=1) | df["precip"].isna()
    dropped = df[warmup_mask].copy()
    model_df = df[~warmup_mask].copy().reset_index(drop=True)
    dropped_extreme = int(dropped["label"].sum()) if len(dropped) else 0
    # 再清理任何剩余缺失（除预热外不应存在）
    remaining_missing_mask = model_df[F3_FEATURES].isna().any(axis=1) | model_df["label"].isna()
    if remaining_missing_mask.any():
        dropped_extra = model_df[remaining_missing_mask]
        dropped_extreme += int(dropped_extra["label"].sum())
        model_df = model_df[~remaining_missing_mask].reset_index(drop=True)
    print(f"原始特征表 {before_rows} 行 → 建模集 {len(model_df)} 行；删除预热/缺失 {before_rows - len(model_df)} 行")
    print(f"被删除行中的极端事件: {dropped_extreme} 个（应尽量为 0；本数据为 {dropped_extreme}）")
    assert model_df[F3_FEATURES].isna().sum().sum() == 0
    assert model_df["label"].notna().all() and model_df["split"].notna().all()
    # 输出列顺序
    front = ["date", "station_id", "station", "latitude", "longitude", "elevation_m",
             "split", "label", "label_q90", "label_q99", "precip"]
    model_df = model_df[front + F3_FEATURES].copy()
    model_df["date"] = model_df["date"].dt.strftime("%Y-%m-%d")
    write_csv(model_df, cfg["data"]["modeling_file"])
    # 4) 阈值表（训练期 vs 全期对照）
    threshold_rows = []
    for station_id in sorted(df["station_id"].unique()):
        station_name = df.loc[df["station_id"] == station_id, "station"].iloc[0]
        row = {"station_id": station_id, "station": station_name,
               "train_days": int((train_raw["station_id"] == station_id).sum()),
               "train_mean_daily_precip_mm": round(float(train_raw.loc[train_raw["station_id"] == station_id, "precip"].mean()), 3),
               "full_mean_daily_precip_mm": round(float(df.loc[df["station_id"] == station_id, "precip"].mean()), 3)}
        for q in quantiles:
            tag = f"q{int(round(q * 100))}"
            row[f"{tag}_train_mm"] = round(float(thresholds_train[q][station_id]), 2)
            row[f"{tag}_full_mm"] = round(float(thresholds_full[q][station_id]), 2)
        threshold_rows.append(row)
    threshold_df = pd.DataFrame(threshold_rows)
    write_csv(threshold_df, "results/label_thresholds.csv")
    # 5) 标签统计（按分位、集合、站点）
    label_rows = []
    for q in quantiles:
        qtag = "label" if abs(q - primary_q) < 1e-12 else f"label_q{int(round(q * 100))}"
        for split in ["ALL", "train", "val", "test"]:
            sub = model_df if split == "ALL" else model_df[model_df["split"] == split]
            for station_id in sorted(model_df["station_id"].unique()):
                s = sub[sub["station_id"] == station_id]
                label_rows.append({
                    "quantile": q, "threshold_source": "train_period", "split": split,
                    "station_id": station_id, "station": s["station"].iloc[0],
                    "threshold_mm": round(float(thresholds_train[q][station_id]), 2),
                    "n_rows": int(len(s)), "n_extreme": int(s[qtag].sum()),
                    "extreme_rate": round(float(s[qtag].mean()), 5) if len(s) else np.nan,
                })
            s_all = sub
            label_rows.append({
                "quantile": q, "threshold_source": "train_period", "split": split,
                "station_id": "ALL", "station": "全部站点", "threshold_mm": np.nan,
                "n_rows": int(len(s_all)), "n_extreme": int(s_all[qtag].sum()),
                "extreme_rate": round(float(s_all[qtag].mean()), 5) if len(s_all) else np.nan,
            })
    label_stats = pd.DataFrame(label_rows)
    write_csv(label_stats, "results/label_statistics.csv")
    # 6) 划分汇总
    split_rows = []
    for split in ["train", "val", "test"]:
        s = model_df[model_df["split"] == split]
        split_rows.append({
            "split": split, "start_date": s["date"].min(), "end_date": s["date"].max(),
            "n_days": int(s["date"].nunique()), "n_rows": int(len(s)),
            "n_extreme": int(s["label"].sum()), "extreme_rate": round(float(s["label"].mean()), 5),
            "n_stations": int(s["station_id"].nunique()),
            "share_of_rows": round(len(s) / len(model_df), 5),
        })
    split_summary = pd.DataFrame(split_rows)
    write_csv(split_summary, "results/split_summary.csv")
    # 7) 极端事件时间/站点分布（主标签）
    dfm = model_df.copy()
    dfm["dt"] = pd.to_datetime(dfm["date"])
    rows = []
    for station_id, g in dfm.groupby("station_id"):
        rows.append({"period_type": "station", "period": g["station"].iloc[0],
                     "station_id": station_id, "station": g["station"].iloc[0],
                     "n_days": int(len(g)), "n_extreme": int(g["label"].sum()),
                     "extreme_rate": round(float(g["label"].mean()), 5)})
    for year, g in dfm.groupby(dfm["dt"].dt.year):
        rows.append({"period_type": "year", "period": str(year), "station_id": "ALL",
                     "station": "全部站点", "n_days": int(len(g)), "n_extreme": int(g["label"].sum()),
                     "extreme_rate": round(float(g["label"].mean()), 5)})
    for month, g in dfm.groupby(dfm["dt"].dt.month):
        rows.append({"period_type": "month", "period": f"{month:02d}", "station_id": "ALL",
                     "station": "全部站点", "n_days": int(len(g)), "n_extreme": int(g["label"].sum()),
                     "extreme_rate": round(float(g["label"].mean()), 5)})
    for season in ["春季", "夏季", "秋季", "冬季"]:
        g = dfm[dfm["dt"].dt.month.map(season_of_month) == season]
        rows.append({"period_type": "season", "period": season, "station_id": "ALL",
                     "station": "全部站点", "n_days": int(len(g)), "n_extreme": int(g["label"].sum()),
                     "extreme_rate": round(float(g["label"].mean()), 5)})
    event_dist = pd.DataFrame(rows)
    write_csv(event_dist, "results/extreme_event_distribution.csv")
    # 7b) 降水强度背景：说明 q95 标签是“相对极端”，与业务暴雨阈值不同
    context_rows = []
    for station_id, g in model_df.groupby("station_id"):
        e = g[g["label"] == 1]
        context_rows.append({
            "station_id": station_id, "station": g["station"].iloc[0],
            "n_rows": int(len(g)), "q95_threshold_mm": round(float(thresholds_train[primary_q][station_id]), 2),
            "n_extreme": int(len(e)), "extreme_rate": round(float(len(e) / len(g)), 5),
            "median_extreme_mm": round(float(e["precip"].median()), 2),
            "mean_extreme_mm": round(float(e["precip"].mean()), 2),
            "max_extreme_mm": round(float(e["precip"].max()), 2),
            "n_extreme_ge25": int((e["precip"] >= 25).sum()),
            "n_extreme_ge50": int((e["precip"] >= 50).sum()),
            "n_extreme_ge100": int((e["precip"] >= 100).sum()),
            "share_extreme_ge25": round(float((e["precip"] >= 25).mean()), 4),
            "share_extreme_ge50": round(float((e["precip"] >= 50).mean()), 4),
            "n_rows_ge25": int((g["precip"] >= 25).sum()),
            "n_rows_ge50": int((g["precip"] >= 50).sum()),
            "n_rows_ge100": int((g["precip"] >= 100).sum()),
        })
    e_all = model_df[model_df["label"] == 1]
    context_rows.append({
        "station_id": "ALL", "station": "全部站点",
        "n_rows": int(len(model_df)), "q95_threshold_mm": np.nan,
        "n_extreme": int(len(e_all)), "extreme_rate": round(float(model_df["label"].mean()), 5),
        "median_extreme_mm": round(float(e_all["precip"].median()), 2),
        "mean_extreme_mm": round(float(e_all["precip"].mean()), 2),
        "max_extreme_mm": round(float(e_all["precip"].max()), 2),
        "n_extreme_ge25": int((e_all["precip"] >= 25).sum()),
        "n_extreme_ge50": int((e_all["precip"] >= 50).sum()),
        "n_extreme_ge100": int((e_all["precip"] >= 100).sum()),
        "share_extreme_ge25": round(float((e_all["precip"] >= 25).mean()), 4),
        "share_extreme_ge50": round(float((e_all["precip"] >= 50).mean()), 4),
        "n_rows_ge25": int((model_df["precip"] >= 25).sum()),
        "n_rows_ge50": int((model_df["precip"] >= 50).sum()),
        "n_rows_ge100": int((model_df["precip"] >= 100).sum()),
    })
    context_df = pd.DataFrame(context_rows)
    write_csv(context_df, "results/precipitation_context.csv")
    ctx_all = context_rows[-1]
    # 8) 标签报告
    report = {
        "primary_quantile": primary_q,
        "sensitivity_quantiles": quantiles,
        "threshold_source": "训练期（2014-01-01 ~ 2020-12-31）各站日降水量分位数；固定后应用于全期",
        "thresholds_train_mm": {
            f"q{int(round(q*100))}": {sid: round(float(v), 2) for sid, v in thresholds_train[q].items()}
            for q in quantiles
        },
        "thresholds_full_mm_only_for_comparison": {
            f"q{int(round(q*100))}": {sid: round(float(v), 2) for sid, v in thresholds_full[q].items()}
            for q in quantiles
        },
        "rows_before_drop": int(before_rows),
        "rows_after_drop": int(len(model_df)),
        "dropped_rows": int(before_rows - len(model_df)),
        "dropped_extreme_events": int(dropped_extreme),
        "extreme_events_before_drop": before_extreme,
        "extreme_events_after_drop": int(model_df["label"].sum()),
        "precipitation_context": {
            "n_extreme": ctx_all["n_extreme"],
            "median_extreme_mm": ctx_all["median_extreme_mm"],
            "n_extreme_ge25": ctx_all["n_extreme_ge25"],
            "n_extreme_ge50": ctx_all["n_extreme_ge50"],
            "share_extreme_ge25": ctx_all["share_extreme_ge25"],
            "share_extreme_ge50": ctx_all["share_extreme_ge50"],
            "interpretation": "q95 为项目自定义相对极端口径；仅少部分事件达到 25/50 mm 业务暴雨量级，不能等同于官方极端事件标准。",
        },
        "split": {r["split"]: {"start_date": r["start_date"], "end_date": r["end_date"],
                               "n_days": int(r["n_days"]), "n_rows": int(r["n_rows"]),
                               "n_extreme": int(r["n_extreme"]), "extreme_rate": float(r["extreme_rate"])}
                  for r in split_rows},
        "notes": [
            "主标签为项目自定义的相对极端事件（站点训练期 95% 分位），不等同于气象部门业务极端事件标准。",
            "主实验严格避免阈值使用验证/测试期信息；全期阈值仅作对照，不参与建模。",
            "测试集不参与任何模型、阈值或特征选择决策，仅用于最终评价。",
        ],
    }
    save_json(report, "results/labeling_report.json")
    print("\n阈值（训练期，mm）:")
    print(threshold_df[["station", "q90_train_mm", "q95_train_mm", "q99_train_mm"]].to_string(index=False))
    print("\n数据划分:")
    print(split_summary[["split", "start_date", "end_date", "n_days", "n_rows", "n_extreme", "extreme_rate", "share_of_rows"]].to_string(index=False))
    print("\n主标签按站点:")
    print(label_stats[(label_stats["quantile"] == primary_q) & (label_stats["split"] == "ALL")][["station", "threshold_mm", "n_rows", "n_extreme", "extreme_rate"]].to_string(index=False))
    print("\n降水强度背景（q95 事件）:")
    print(context_df[["station", "n_extreme", "median_extreme_mm", "n_extreme_ge25", "n_extreme_ge50", "share_extreme_ge25", "share_extreme_ge50"]].to_string(index=False))
    print_saved([cfg["data"]["modeling_file"], "results/label_statistics.csv",
                 "results/label_thresholds.csv", "results/split_summary.csv",
                 "results/extreme_event_distribution.csv", "results/precipitation_context.csv",
                 "results/labeling_report.json"])


if __name__ == "__main__":
    main()
