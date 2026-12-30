"""03_make_features.py — 构造 F1/F2/F3 三组严格因果特征。

输入: data/processed/clean_data.csv
输出:
    data/processed/features.csv
    results/feature_summary.csv
    results/feature_dictionary.csv
    results/feature_engineering_report.json
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import (GROUP_LABELS, load_config, print_header, print_saved, read_csv,
                    rel_path, save_json, write_csv)
from features import (FEATURE_LABELS, F1_FEATURES, F2_FEATURES, F3_FEATURES,
                      build_features, feature_groups)


def main() -> None:
    cfg = load_config()
    clean_path = rel_path(cfg["data"]["clean_file"])
    if not clean_path.exists():
        raise FileNotFoundError(f"未找到清洗数据 {clean_path}，请先运行 02_clean_data.py")
    clean = read_csv(clean_path)
    clean["date"] = pd.to_datetime(clean["date"])
    print_header("03 特征工程：F1 基础 → F2 滞后 → F3 滑动/变化/交互/日历")
    feats = build_features(clean, cfg)
    groups = feature_groups()
    assert len(F1_FEATURES) == 16 and len(F2_FEATURES) == 28 and len(F3_FEATURES) == 56
    # 元数据 + 目标降水 + 特征
    meta = clean[["date", "station_id", "station", "latitude", "longitude", "elevation_m"]]
    out = meta.merge(feats, on=["date", "station_id", "station"], how="left", validate="one_to_one")
    out = out.sort_values(["date", "station_id"]).reset_index(drop=True)
    write_csv(out, cfg["data"]["features_file"])
    # 特征缺失情况（仅预热期应有缺失）
    nan_rows = out[F3_FEATURES].isna().any(axis=1)
    nan_per_feature = out[F3_FEATURES].isna().sum()
    expected_warmup_dates = sorted(out.loc[nan_rows, "date"].dt.strftime("%Y-%m-%d").unique())
    report = {
        "n_rows": int(len(out)),
        "n_feature_rows": int((~nan_rows).sum()),
        "n_warmup_rows": int(nan_rows.sum()),
        "warmup_days_per_station": int(cfg["features"]["warmup_days"]),
        "warmup_dates": expected_warmup_dates,
        "feature_counts": {g: len(cols) for g, cols in groups.items()},
        "features_with_nan": {k: int(v) for k, v in nan_per_feature.items() if v > 0},
        "feature_groups": groups,
        "causality": {
            "base": "F1 仅使用第 t-1 日观测",
            "lags": "lag2/lag3 仅使用第 t-2/t-3 日观测",
            "rolling_and_diff": "先 shift(1) 再 rolling/diff，不使用第 t 日及未来观测",
            "calendar": "月份/季节/主雨季由日期 t 确定，属于事前已知信息",
            "target": "标签 y_t 来自第 t 日降水；precipitation 仅以 lag/rolling 形式进入特征",
        },
        "interaction_notes": "交互项使用原始量纲乘积；线性模型经标准化后拟合，树模型不受量纲影响。",
    }
    save_json(report, "results/feature_engineering_report.json")
    # 特征汇总表
    summary_rows = []
    for g, cols in groups.items():
        for c in cols:
            s = out[c]
            summary_rows.append({
                "feature_group": g, "feature": c, "description_cn": FEATURE_LABELS.get(c, c),
                "n": int(s.notna().sum()), "missing": int(s.isna().sum()),
                "mean": round(float(s.mean()), 4), "std": round(float(s.std()), 4),
                "min": round(float(s.min()), 4), "median": round(float(s.median()), 4),
                "max": round(float(s.max()), 4),
            })
    write_csv(pd.DataFrame(summary_rows), "results/feature_summary.csv")
    # 特征字典：标注首次出现的特征组
    dict_rows = []
    for c in F3_FEATURES:
        memberships = [g for g, cols in groups.items() if c in cols]
        dict_rows.append({"feature": c, "description_cn": FEATURE_LABELS.get(c, c),
                          "first_group": memberships[0], "in_groups": "|".join(memberships)})
    write_csv(pd.DataFrame(dict_rows), "results/feature_dictionary.csv")
    print(f"样本 {len(out)} 行；预热期剔除标记 {int(nan_rows.sum())} 行（每日 3 站 × 前 7 日）")
    print(f"特征数量: F1={len(F1_FEATURES)}, F2={len(F2_FEATURES)}, F3={len(F3_FEATURES)}")
    print(f"预热日期: {expected_warmup_dates[0]} ~ {expected_warmup_dates[-1]}（每站 7 天）")
    print("因果性: 全部特征只使用 t-1 及更早气象观测；日历特征使用已知日期；target 降水仅进入标签。")
    print_saved([cfg["data"]["features_file"], "results/feature_summary.csv",
                 "results/feature_dictionary.csv", "results/feature_engineering_report.json"])


if __name__ == "__main__":
    main()
