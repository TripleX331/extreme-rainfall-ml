"""数据、特征因果性、标签定义与时间划分的自动化测试。

这些测试独立于建模脚本，直接重算标签/阈值/关键特征，并通过“扰动当天及未来观测”
检验特征在 t 日及之前保持不变，防止未来信息泄漏。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT, read_csv
from features import (CLEAN_RENAME, CLEAN_VARS, F1_FEATURES, F2_FEATURES,
                      F3_FEATURES, build_features, feature_groups)


# ---------------------------------------------------------------------------
# 1. 原始数据 schema 与质量
# ---------------------------------------------------------------------------
def test_raw_schema_counts_and_continuity(raw_df, cfg):
    assert raw_df.shape == (10956, 21)
    assert raw_df["station_id"].nunique() == 3
    assert set(raw_df["station_id"]) == {"beijing", "tianjin", "shijiazhuang"}
    assert raw_df["date"].min() == pd.Timestamp("2014-01-01")
    assert raw_df["date"].max() == pd.Timestamp("2023-12-31")
    expected_cols = {"date", "station_id", "station", "latitude", "longitude", "elevation_m"} | set(cfg["data"]["daily_variables"])
    assert expected_cols.issubset(set(raw_df.columns))
    assert len(cfg["data"]["daily_variables"]) == 15
    assert raw_df.duplicated(subset=["station_id", "date"]).sum() == 0
    assert raw_df[cfg["data"]["daily_variables"]].isna().sum().sum() == 0
    full = pd.date_range("2014-01-01", "2023-12-31", freq="D")
    assert len(full) == 3652
    for sid, g in raw_df.groupby("station_id"):
        assert len(g) == 3652, sid
        assert set(g["date"]) == set(full), sid
        assert g["date"].is_monotonic_increasing, sid
    # 站点名称映射
    assert set(raw_df["station"]) == {"北京", "天津", "石家庄"}


def test_raw_provenance_and_download_log(raw_df):
    log = json.loads((ROOT / "data/raw/download_log.json").read_text(encoding="utf-8"))
    sha = hashlib.sha256((ROOT / "data/raw/weather_raw.csv").read_bytes()).hexdigest()
    assert log["raw_sha256"] == sha
    assert log["raw_rows"] == len(raw_df) == 10956
    assert len(log["stations"]) == 3
    assert all(s["n_days"] == 3652 for s in log["stations"])
    for sid in ["beijing", "tianjin", "shijiazhuang"]:
        p = ROOT / "data/raw/api_responses" / f"{sid}.json"
        assert p.exists() and p.stat().st_size > 100_000
        payload = json.loads(p.read_text(encoding="utf-8"))
        assert "daily" in payload and len(payload["daily"]["time"]) == 3652
    meta = read_csv("data/raw/stations_metadata.csv")
    assert len(meta) == 3 and set(meta["station_id"]) == {"beijing", "tianjin", "shijiazhuang"}


def test_quality_reports_and_clean_statistics(raw_df, clean_df):
    quality = json.loads((ROOT / "results/data_quality.json").read_text(encoding="utf-8"))
    assert quality["data_checks_passed"] is True
    assert quality["duplicates"] == 0
    assert quality["missing_cells"] == 0
    assert sum(quality["physical_violations"].values()) == 0
    assert all(len(v["missing_dates"]) == 0 for v in quality["continuity"].values())
    stats = read_csv("results/data_statistics.csv")
    assert len(stats) == 8
    assert set(stats["stage"]) == {"raw", "clean"}
    for stage in ["raw", "clean"]:
        s = stats[stats["stage"] == stage]
        for sid in ["beijing", "tianjin", "shijiazhuang"]:
            row = s[s["station_id"] == sid].iloc[0]
            assert row["n_rows"] == 3652, f"{stage}/{sid} n_rows 应为 3652"
            assert row["n_days"] == 3652, f"{stage}/{sid} n_days 应为 3652"
            assert row["start_date"] == "2014-01-01" and row["end_date"] == "2023-12-31"
            assert row["missing_cells"] == 0 and row["duplicate_rows"] == 0
            assert row["physical_violations"] == 0
        allrow = s[s["station_id"] == "ALL"].iloc[0]
        assert allrow["n_rows"] == 10956 and allrow["n_days"] == 3652
        assert allrow["missing_cells"] == 0 and allrow["duplicate_rows"] == 0
        assert allrow["outlier_flags_iqr"] == int(s.loc[s["station_id"] != "ALL", "outlier_flags_iqr"].sum())
    clean = stats[stats["stage"] == "clean"]
    assert clean["missing_cells"].sum() == 0
    # 离群仅标记不删除：清洗前后样本量不变、离群标记数不变
    assert int(stats[stats["stage"] == "clean"]["outlier_flags_iqr"].iloc[-1]) > 0
    assert int(stats[stats["stage"] == "raw"]["outlier_flags_iqr"].iloc[-1]) == int(clean["outlier_flags_iqr"].iloc[-1])
    # 清洗报告
    rep = json.loads((ROOT / "results/cleaning_report.json").read_text(encoding="utf-8"))
    assert rep["raw_rows"] == 10956 and rep["clean_rows"] == 10956
    assert rep["duplicate_rows_removed"] == 0
    assert rep["remaining_missing_cells"] == 0
    assert rep["precipitation_missing"] == 0
    assert rep["causal_forward_fill"]["limit_days"] == 2
    assert "precip" in rep["causal_forward_fill"]["excluded_variables"]


def test_clean_schema_units_and_continuity(raw_df, clean_df):
    assert len(clean_df) == 10956
    expected = ["date", "station_id", "station", "latitude", "longitude", "elevation_m"] + CLEAN_VARS
    assert list(clean_df.columns) == expected
    assert clean_df.isna().sum().sum() == 0
    assert clean_df.duplicated(subset=["station_id", "date"]).sum() == 0
    for sid, g in clean_df.groupby("station_id"):
        assert len(g) == 3652
        assert g["date"].is_monotonic_increasing
        assert (g["date"].diff().dropna() == pd.Timedelta(days=1)).all()
    # 物理有效范围（清洗后单位：m/s、h）
    assert clean_df["wind_speed"].between(0, 42).all()
    assert clean_df["wind_gust"].between(0, 56).all()
    assert clean_df["sunshine"].between(0, 24).all()
    assert clean_df["rh_mean"].between(0, 100).all()
    assert clean_df["precip"].ge(0).all()
    assert (clean_df["temp_max"] >= clean_df["temp_min"]).all()
    # 单位换算核对（逐行对齐）
    merged = clean_df.merge(raw_df[["station_id", "date", "wind_speed_10m_mean", "wind_gusts_10m_max", "sunshine_duration"]],
                            on=["station_id", "date"], how="inner", validate="one_to_one")
    assert len(merged) == len(clean_df)
    assert np.allclose(merged["wind_speed"] * 3.6, merged["wind_speed_10m_mean"], atol=0.01)
    assert np.allclose(merged["wind_gust"] * 3.6, merged["wind_gusts_10m_max"], atol=0.01)
    assert np.allclose(merged["sunshine"] * 3600.0, merged["sunshine_duration"], atol=5.0)


# ---------------------------------------------------------------------------
# 2. 特征组、构造公式与因果性
# ---------------------------------------------------------------------------
def test_feature_groups_schema_and_nesting():
    groups = feature_groups()
    assert list(groups) == ["F1", "F2", "F3"]
    assert [len(groups[g]) for g in ["F1", "F2", "F3"]] == [16, 28, 56]
    assert len(set(F3_FEATURES)) == 56
    assert set(F1_FEATURES) < set(F2_FEATURES) < set(F3_FEATURES)
    assert groups["F1"] == F1_FEATURES and groups["F2"] == F2_FEATURES and groups["F3"] == F3_FEATURES
    # 目标及原始列不得进入特征
    forbidden = {"precip", "precipitation_sum", "label", "label_q90", "label_q99", "rain_sum"}
    assert forbidden.isdisjoint(set(F3_FEATURES))
    # 特征名不得冒充基础气象目标
    assert not any(f == "precip" for f in F3_FEATURES)
    # 所有特征有中文描述
    from features import FEATURE_LABELS
    assert set(FEATURE_LABELS) == set(F3_FEATURES)


def test_features_file_matches_causal_builder(clean_df, features_df):
    rebuilt = build_features(clean_df, {"features": {"wet_day_mm": 1.0, "rainy_months": [6, 7, 8, 9]}})
    merged = features_df.sort_values(["date", "station_id"]).reset_index(drop=True).merge(
        rebuilt[["date", "station_id"] + F3_FEATURES].sort_values(["date", "station_id"]).reset_index(drop=True),
        on=["date", "station_id"], how="inner", suffixes=("_file", "_rebuilt"), validate="one_to_one")
    assert len(merged) == len(features_df)
    for feat in F3_FEATURES:
        a = merged[f"{feat}_file"].to_numpy(dtype=float)
        b = merged[f"{feat}_rebuilt"].to_numpy(dtype=float)
        assert np.allclose(a, b, equal_nan=True, atol=1e-8, rtol=1e-9), f"特征 {feat} 与重算不一致"
    # 缺失只在预热期：每站前 7 日、共 21 行；之后 F3 无缺失
    nan_mask = features_df[F3_FEATURES].isna().any(axis=1)
    assert int(nan_mask.sum()) == 21
    for sid, g in features_df.groupby("station_id"):
        g = g.sort_values("date")
        assert int(g[F3_FEATURES].isna().any(axis=1).sum()) == 7
        assert g.loc[g[F3_FEATURES].isna().any(axis=1), "date"].max() == pd.Timestamp("2014-01-07")
        assert g.loc[g["date"] >= "2014-01-08", F3_FEATURES].notna().all().all()
    report = json.loads((ROOT / "results/feature_engineering_report.json").read_text(encoding="utf-8"))
    assert report["n_rows"] == 10956 and report["n_warmup_rows"] == 21
    assert report["feature_counts"] == {"F1": 16, "F2": 28, "F3": 56}
    assert report["warmup_dates"] == [f"2014-01-0{i}" for i in range(1, 8)]


def test_key_feature_formulas(features_df, clean_df):
    """独立按定义重算关键滞后/滚动/变化/日历特征并与结果比对。"""
    for sid in ["beijing", "tianjin", "shijiazhuang"]:
        f = features_df[features_df["station_id"] == sid].sort_values("date").reset_index(drop=True)
        c = clean_df[clean_df["station_id"] == sid].sort_values("date").reset_index(drop=True)
        assert (f["date"] == c["date"]).all()
        pr = c["precip"]
        T = c["temp_mean"]
        RH = c["rh_mean"]
        P = c["pressure"]
        WS = c["wind_speed"]
        ref = {
            "temp_mean_lag1": T.shift(1),
            "temp_range_lag1": (c["temp_max"] - c["temp_min"]).shift(1),
            "precip_lag1": pr.shift(1),
            "precip_lag2": pr.shift(2),
            "precip_lag3": pr.shift(3),
            "rh_mean_lag2": RH.shift(2),
            "pressure_lag3": P.shift(3),
            "wind_dir_sin_lag1": np.sin(np.deg2rad(c["wind_dir"])).shift(1),
            "wind_dir_cos_lag1": np.cos(np.deg2rad(c["wind_dir"])).shift(1),
            "precip_sum3": pr.shift(1).rolling(3, min_periods=3).sum(),
            "precip_sum5": pr.shift(1).rolling(5, min_periods=5).sum(),
            "precip_sum7": pr.shift(1).rolling(7, min_periods=7).sum(),
            "precip_mean3": pr.shift(1).rolling(3, min_periods=3).mean(),
            "precip_max3": pr.shift(1).rolling(3, min_periods=3).max(),
            "wet_days3": (pr.shift(1) >= 1.0).astype(float).rolling(3, min_periods=3).sum(),
            "temp_mean_ma3": T.shift(1).rolling(3, min_periods=3).mean(),
            "temp_mean_ma5": T.shift(1).rolling(5, min_periods=5).mean(),
            "rh_mean_ma3": RH.shift(1).rolling(3, min_periods=3).mean(),
            "pressure_ma3": P.shift(1).rolling(3, min_periods=3).mean(),
            "wind_speed_ma3": WS.shift(1).rolling(3, min_periods=3).mean(),
            "temp_change1": T.shift(1).diff(1),
            "pressure_change1": P.shift(1).diff(1),
            "pressure_change2": P.shift(1).diff(2),
            "precip_change1": pr.shift(1).diff(1),
            "dewpoint_depression": (T - c["dew_point"]).shift(1),
            "temp_x_rh": T.shift(1) * RH.shift(1),
            "rh_x_pressure": RH.shift(1) * P.shift(1),
            "precip_sum3_x_wind": pr.shift(1).rolling(3, min_periods=3).sum() * WS.shift(1),
            "month_sin": np.sin(2 * np.pi * c["date"].dt.month / 12.0),
            "month_cos": np.cos(2 * np.pi * c["date"].dt.month / 12.0),
            "season_spring": c["date"].dt.month.isin([3, 4, 5]).astype(float),
            "season_summer": c["date"].dt.month.isin([6, 7, 8]).astype(float),
            "season_autumn": c["date"].dt.month.isin([9, 10, 11]).astype(float),
            "is_rainy_season": c["date"].dt.month.isin([6, 7, 8, 9]).astype(float),
        }
        for name, expected in ref.items():
            got = f[name].astype(float)
            assert np.allclose(got.to_numpy(), expected.to_numpy(dtype=float), equal_nan=True, atol=1e-9, rtol=1e-9), (sid, name)
    # 风向编码单位圆恒等式（不因预热的 NaN 失效）
    f = features_df[features_df["station_id"] == "beijing"].sort_values("date").reset_index(drop=True)
    valid = f["wind_dir_sin_lag1"].notna()
    radius = np.sqrt(f.loc[valid, "wind_dir_sin_lag1"] ** 2 + f.loc[valid, "wind_dir_cos_lag1"] ** 2)
    assert np.allclose(radius, 1.0, atol=1e-10)


@pytest.mark.parametrize("scenario", ["same_day_precip", "day_and_future_all", "future_only_all"])
def test_no_current_or_future_leakage_perturbation(scenario, clean_df):
    """扰动 t 日/未来观测后，t 日及之前的特征必须完全不变。"""
    cfg = {"features": {"wet_day_mm": 1.0, "rainy_months": [6, 7, 8, 9]}}
    c = clean_df[clean_df["station_id"] == "beijing"].sort_values("date").reset_index(drop=True).iloc[:520].copy()
    cut_idx = 330
    cut_date = c.loc[cut_idx, "date"]
    base = build_features(c, cfg).set_index("date")
    perturbed = c.copy()
    offsets = {
        "temp_mean": 23.0, "temp_max": 25.0, "temp_min": 21.0, "rh_mean": 35.0,
        "dew_point": 22.0, "pressure": 90.0, "wind_speed": 21.0, "wind_gust": 28.0,
        "wind_dir": 137.0, "precip": 120.0, "shortwave": 17.0, "et0": 9.0,
        "sunshine": 7.0, "cloud_cover": 30.0, "precip_hours": 11.0,
    }
    if scenario == "same_day_precip":
        perturbed.loc[cut_idx, "precip"] += 120.0
    elif scenario == "day_and_future_all":
        for col, delta in offsets.items():
            perturbed.loc[cut_idx:, col] = perturbed.loc[cut_idx:, col] + delta
    elif scenario == "future_only_all":
        cut_idx = 331
        for col, delta in offsets.items():
            perturbed.loc[cut_idx:, col] = perturbed.loc[cut_idx:, col] + delta
        cut_date = c.loc[cut_idx, "date"]  # 扰动从 t 日开始，但 t 日特征只应看到 t-1 及以前
    got = build_features(perturbed, cfg).set_index("date")
    pd.testing.assert_frame_equal(
        base.loc[:cut_date, F3_FEATURES], got.loc[:cut_date, F3_FEATURES],
        check_exact=False, rtol=1e-10, atol=1e-10, check_names=False,
    )
    # 确认扰动确实在后一日特征中生效（否则测试无意义）
    if scenario == "same_day_precip":
        next_date = c.loc[cut_idx + 1, "date"]
        assert got.loc[next_date, "precip_lag1"] != base.loc[next_date, "precip_lag1"]
        assert got.loc[next_date, "precip_sum3"] != base.loc[next_date, "precip_sum3"]
    elif scenario == "day_and_future_all":
        next_date = c.loc[cut_idx + 1, "date"]
        assert got.loc[next_date, "temp_mean_lag1"] != base.loc[next_date, "temp_mean_lag1"]
    else:
        next_date = c.loc[cut_idx + 1, "date"]
        assert got.loc[next_date, "temp_mean_lag1"] != base.loc[next_date, "temp_mean_lag1"]


# ---------------------------------------------------------------------------
# 3. 标签定义、阈值与类别分布
# ---------------------------------------------------------------------------
def test_labels_reproduce_from_training_period_thresholds(model_df, features_df):
    """独立重算：阈值只用训练期（含原始训练期日期）站点降水估计，标签由固定阈值生成。"""
    raw_train = features_df[features_df["date"] <= "2020-12-31"]
    thresholds = {q: raw_train.groupby("station_id")["precip"].quantile(q) for q in [0.90, 0.95, 0.99]}
    # 与结果阈值表一致
    th = read_csv("results/label_thresholds.csv").set_index("station_id")
    for sid in ["beijing", "tianjin", "shijiazhuang"]:
        for q, col in [(0.90, "q90_train_mm"), (0.95, "q95_train_mm"), (0.99, "q99_train_mm")]:
            assert float(th.loc[sid, col]) == pytest.approx(float(thresholds[q][sid]), abs=0.005)
    # 主标签恰好由阈值定义
    for sid, g in model_df.groupby("station_id"):
        thr = thresholds[0.95][sid]
        assert (g["label"].to_numpy() == (g["precip"].to_numpy() >= thr).astype(int)).all(), sid
        thr90, thr99 = thresholds[0.90][sid], thresholds[0.99][sid]
        assert (g["label_q90"].to_numpy() == (g["precip"].to_numpy() >= thr90).astype(int)).all(), sid
        assert (g["label_q99"].to_numpy() == (g["precip"].to_numpy() >= thr99).astype(int)).all(), sid
        # 极端事件必须保留，且非负降水阈值比较无误
        assert g["label"].sum() > 100, sid
    # 训练期阈值由训练期估计：验证/测试期未来的极端高值未参与阈值
    assert float(thresholds[0.95]["beijing"]) == pytest.approx(8.90, abs=0.01)
    assert float(thresholds[0.95]["tianjin"]) == pytest.approx(9.20, abs=0.01)
    assert float(thresholds[0.95]["shijiazhuang"]) == pytest.approx(7.82, abs=0.01)


def test_primary_label_counts_and_splits(model_df):
    assert len(model_df) == 10935
    assert int(model_df["label"].sum()) == 588
    assert float(model_df["label"].mean()) == pytest.approx(588 / 10935, abs=1e-6)
    counts = model_df.groupby("split")["label"].agg(["sum", "count"]).to_dict("index")
    assert counts["train"]["sum"] == 388 and counts["train"]["count"] == 7650
    assert counts["val"]["sum"] == 99 and counts["val"]["count"] == 1638
    assert counts["test"]["sum"] == 101 and counts["test"]["count"] == 1647
    station_counts = model_df.groupby("station")["label"].sum().to_dict()
    assert station_counts == {"北京": 204, "石家庄": 194, "天津": 190}
    # 不同阈值下正例数单调递减，且 q99 仍保留一定样本
    n90, n95, n99 = int(model_df["label_q90"].sum()), int(model_df["label"].sum()), int(model_df["label_q99"].sum())
    assert n90 > n95 > n99 > 0
    # 主标签无缺失，为 0/1
    assert model_df["label"].notna().all()
    assert set(model_df["label"].unique()) == {0, 1}
    # 标签报告一致
    rep = json.loads((ROOT / "results/labeling_report.json").read_text(encoding="utf-8"))
    assert rep["rows_before_drop"] == 10956 and rep["rows_after_drop"] == 10935
    assert rep["dropped_rows"] == 21 and rep["dropped_extreme_events"] == 0
    assert rep["extreme_events_before_drop"] == 588 and rep["extreme_events_after_drop"] == 588
    assert rep["split"]["train"]["n_extreme"] == 388
    assert rep["split"]["val"]["n_extreme"] == 99
    assert rep["split"]["test"]["n_extreme"] == 101
    # label_statistics 汇总一致性
    ls = read_csv("results/label_statistics.csv")
    for split, n_pos in [("train", 388), ("val", 99), ("test", 101), ("ALL", 588)]:
        row = ls[(ls["quantile"] == 0.95) & (ls["split"] == split) & (ls["station_id"] == "ALL")].iloc[0]
        assert int(row["n_extreme"]) == n_pos


def test_split_is_chronological_and_no_same_day_crossing(model_df, cfg):
    train_end = pd.Timestamp(cfg["split"]["train_end"])
    val_end = pd.Timestamp(cfg["split"]["val_end"])
    tr = model_df[model_df["split"] == "train"]
    va = model_df[model_df["split"] == "val"]
    te = model_df[model_df["split"] == "test"]
    assert tr["date"].max() == train_end, "训练集最后一天应恰为 train_end"
    assert va["date"].min() > train_end and va["date"].max() == val_end
    assert te["date"].min() > val_end
    assert tr["date"].max() < va["date"].min() < te["date"].min()
    # 每个日期只属于一个集合，且同日 3 站不跨集合
    for split, g in model_df.groupby("split"):
        assert g.groupby("date")["station_id"].nunique().eq(3).all(), split
    date_sets = {s: set(g["date"]) for s, g in model_df.groupby("split")}
    assert len(date_sets["train"] & date_sets["val"]) == 0
    assert len(date_sets["train"] & date_sets["test"]) == 0
    assert len(date_sets["val"] & date_sets["test"]) == 0
    all_dates = pd.date_range("2014-01-08", "2023-12-31", freq="D")
    assert len(all_dates) == 3645
    assert date_sets["train"] | date_sets["val"] | date_sets["test"] == set(all_dates)
    # 各集合内部按日连续（无遗漏日期）
    for s, dates in date_sets.items():
        ds = pd.Series(sorted(dates))
        assert (ds.diff().dropna() == pd.Timedelta(days=1)).all(), s
    # 行数、天数、比例
    assert len(tr) == 7650 and len(va) == 1638 and len(te) == 1647
    assert tr["date"].nunique() == 2550 and va["date"].nunique() == 546 and te["date"].nunique() == 549
    assert len(model_df) / 10935 == pytest.approx(1.0)
    assert len(tr) / len(model_df) == pytest.approx(0.70, abs=0.002)
    assert len(va) / len(model_df) == pytest.approx(0.15, abs=0.002)
    assert len(te) / len(model_df) == pytest.approx(0.15, abs=0.002)
    # 预热行已从建模集删除
    assert model_df["date"].min() == pd.Timestamp("2014-01-08")
    assert (model_df.groupby("station_id")["date"].min() == pd.Timestamp("2014-01-08")).all()


def test_modeling_dataset_columns_and_no_missing(model_df):
    meta = ["date", "station_id", "station", "latitude", "longitude", "elevation_m",
            "split", "label", "label_q90", "label_q99", "precip"]
    assert list(model_df.columns) == meta + F3_FEATURES
    assert model_df[F3_FEATURES].isna().sum().sum() == 0
    assert model_df[["label", "label_q90", "label_q99", "precip"]].isna().sum().sum() == 0
    assert set(model_df["split"]) == {"train", "val", "test"}
    assert "precip" not in F3_FEATURES
    assert set(F3_FEATURES).issubset(set(model_df.columns))
    # 每站每天唯一
    assert model_df.duplicated(subset=["station_id", "date"]).sum() == 0
    assert len(model_df) == 10935
    # 与 features 文件的特征值一致（抽样全量核对关键列）
    feat = read_csv("data/processed/features.csv")
    feat["date"] = pd.to_datetime(feat["date"])
    key = ["date", "station_id"]
    merged = model_df[key + ["precip"]].merge(feat[key + ["precip"]], on=key, suffixes=("_m", "_f"), validate="one_to_one")
    assert len(merged) == len(model_df)
    assert np.allclose(merged["precip_m"], merged["precip_f"], atol=1e-12)


def test_data_source_provenance_multisource_not_pure_era5():
    """数据来源核验：Open-Meteo 默认返回多源（ERA5/ERA5-Land/IFS），不是纯 ERA5 或站点实测。"""
    quality = json.loads((ROOT / "results/data_quality.json").read_text(encoding="utf-8"))
    assert "multi-source" in quality["source"] or "多源" in quality["source"]
    assert "ERA5-Land" in quality["source"]
    log = json.loads((ROOT / "data/raw/download_log.json").read_text(encoding="utf-8"))
    # 请求未固定 models 参数（None / empty / not_fixed 均可），且日志明确多源
    models_param = log.get("request_models_param")
    mp = str(models_param).lower()
    assert models_param in (None, "") or any(k in mp for k in ["not specified", "not fixed", "default", "none", "未"]), models_param
    assert "multi-source" in log["source_name"] or "多源" in str(log.get("source_name_cn", ""))
    prov = json.loads((ROOT / "data/raw/provenance_check.json").read_text(encoding="utf-8"))
    assert prov["stored_default_precip_mm"] == prov["default_api_precip_mm"] == [26.2, 55.8, 76.6]
    assert prov["explicit_models_era5_precip_mm"] == [22.3, 79.9, 76.3]
    assert prov["stored_default_precip_mm"] != prov["explicit_models_era5_precip_mm"]
    assert "多源" in prov["conclusion"] and "纯 ERA5" in prov["conclusion"]
    # 存储的原始数据与默认 API 核验值一致（不是 models=era5 的值）
    raw = read_csv("data/raw/weather_raw.csv")
    got = raw[(raw["station_id"] == "beijing") & (raw["date"] >= "2023-07-29") & (raw["date"] <= "2023-07-31")]["precipitation_sum"].tolist()
    assert got == [26.2, 55.8, 76.6]
    readme = (ROOT / "data/README.md").read_text(encoding="utf-8")
    assert "ERA5-Land" in readme and ("多源" in readme or "最佳匹配" in readme)

