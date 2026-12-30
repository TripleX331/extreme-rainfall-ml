"""主实验 E1/E7 结果完整性、聚合一致性与重算测试。"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

from conftest import ROOT
from common import MODEL_LABELS, MODEL_ORDER
from features import feature_groups

GROUP_ORDER = ["F1", "F2", "F3"]
FEATURE_COUNTS = {"F1": 16, "F2": 28, "F3": 56}
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]


@lru_cache(maxsize=None)
def res(name: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "results" / name, encoding="utf-8-sig")


def res_json(name: str) -> dict:
    with open(ROOT / "results" / name, "r", encoding="utf-8") as f:
        return json.load(f)


def calc_metrics(y_true, y_prob, threshold: float) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "specificity": tn / (tn + fp), "fnr": fn / (fn + tp), "fpr": fp / (fp + tn),
    }


def test_e1_table_schema_counts_and_ranges(cfg):
    mc = res("model_comparison.csv")
    assert len(mc) == 60
    assert mc["run_id"].nunique() == 60
    assert (mc["experiment"] == "E1").all()
    assert set(mc["model"]) == set(MODEL_ORDER)
    assert set(mc["feature_group"]) == set(GROUP_ORDER)
    assert sorted(mc["seed"].unique().tolist()) == sorted(int(s) for s in cfg["models"]["seeds"])
    assert mc.groupby(["model", "feature_group"]).size().eq(5).all()
    assert (mc["dim_reduction"] == "none").all()
    assert (mc["selection"] == "none").all()
    assert (mc["imbalance_strategy"] == "balanced_val_f1").all()
    assert (mc["label_name"] == "label_q95").all()
    for _, row in mc.iterrows():
        assert row["feature_count"] == FEATURE_COUNTS[row["feature_group"]]
        assert int(row["seed"]) in [int(s) for s in cfg["models"]["seeds"]]
    assert (mc["n_train"] == 7650).all() and (mc["n_val"] == 1638).all() and (mc["n_test"] == 1647).all()
    assert (mc["n_train_pos"] == 388).all() and (mc["n_val_pos"] == 99).all() and (mc["n_test_pos"] == 101).all()
    assert mc["threshold"].between(0.02, 0.98).all()
    assert np.allclose((mc["threshold"] * 100).round(), mc["threshold"] * 100)
    assert (mc["train_time_sec"] > 0).all()
    for m in METRICS:
        assert mc[m].between(0, 1).all(), m
        assert mc[f"val_{m}"].between(0, 1).all(), m
        assert mc[f"train_{m}"].between(0, 1).all(), m
        # 无前缀指标 = 测试集指标
        assert np.allclose(mc[m], mc[f"test_{m}"], atol=1e-12)
    # 混淆计数一致性
    assert (mc["test_tn"] + mc["test_fp"] + mc["test_fn"] + mc["test_tp"] == 1647).all()
    assert (mc["test_tp"] + mc["test_fn"] == 101).all()
    assert (mc["test_tn"] + mc["test_fp"] == 1546).all()
    assert np.allclose(mc["train_test_f1_gap"], mc["train_f1"] - mc["test_f1"], atol=1e-12)
    assert np.allclose(mc["train_test_pr_auc_gap"], mc["train_pr_auc"] - mc["test_pr_auc"], atol=1e-12)
    # 重复运行：LR 完全确定；RF/XGB 显示明显的种子方差；SVM 因 probability=True 内部
    # Platt 校准使用 random_state，概率有极小种子差异（F1 标准差 << RF/XGB），不能假设完全为 0。
    lr = mc[mc["model"] == "logistic_regression"]
    assert lr.groupby("feature_group")["test_f1"].std().fillna(0).max() == pytest.approx(0, abs=1e-12)
    for model in ["random_forest", "xgboost"]:
        sub = mc[mc["model"] == model]
        assert sub.groupby("feature_group")["test_f1"].std().max() > 0.005
        assert sub.groupby("feature_group")["test_pr_auc"].std().max() > 0.003
    svm = mc[mc["model"] == "svm"]
    assert svm.groupby("feature_group")["test_f1"].std().fillna(0).max() < 0.02
    assert svm.groupby("feature_group")["test_f1"].std().fillna(0).max() < lr.groupby("feature_group")["test_f1"].std().fillna(0).max() + 0.02


def test_confusion_matrix_and_predictions_recompute_all_e1(model_df):
    mc = res("model_comparison.csv")
    cm = res("confusion_matrix.csv")
    pred = res("predictions_test.csv")
    assert len(cm) == 60
    assert list(pred.columns) == ["model", "feature_group", "seed", "date", "station_id", "station",
                                  "y_true", "y_prob", "y_pred", "threshold", "split"]
    assert len(pred) == 60 * 1647
    assert (pred["split"] == "test").all()
    assert pred["y_prob"].between(0, 1).all()
    assert set(pred["station_id"]) == {"beijing", "tianjin", "shijiazhuang"}
    assert pred["date"].min() >= "2022-07-01" and pred["date"].max() <= "2023-12-31"
    # 与建模集测试集标签逐行对齐
    test_true = model_df[model_df["split"] == "test"].copy()
    test_true["date"] = test_true["date"].dt.strftime("%Y-%m-%d")
    key = ["date", "station_id"]
    merged = pred.merge(test_true[key + ["label"]], on=key, how="left", validate="many_to_one")
    assert len(merged) == len(pred)
    assert merged["label"].notna().all()
    assert (merged["y_true"].to_numpy() == merged["label"].to_numpy()).all()
    # 每次运行恰好覆盖完整测试集
    counts = pred.groupby(["model", "feature_group", "seed"]).size()
    assert len(counts) == 60 and (counts == 1647).all()
    assert set(zip(pred["model"], pred["feature_group"], pred["seed"])) == set(zip(mc["model"], mc["feature_group"], mc["seed"]))
    # 按运行独立重算全部指标与混淆矩阵
    merged_cm = cm.merge(mc[["model", "feature_group", "seed", "threshold", "test_tn", "test_fp", "test_fn", "test_tp"]],
                         on=["model", "feature_group", "seed"], suffixes=("", "_mc"), validate="one_to_one")
    assert len(merged_cm) == 60
    for (model, group, seed), g in pred.groupby(["model", "feature_group", "seed"]):
        thr = float(g["threshold"].iloc[0])
        assert g["threshold"].nunique() == 1
        y_true = g["y_true"].to_numpy()
        y_prob = g["y_prob"].to_numpy()
        assert (g["y_pred"].to_numpy() == (y_prob >= thr).astype(int)).all()
        m = calc_metrics(y_true, y_prob, thr)
        row = mc[(mc["model"] == model) & (mc["feature_group"] == group) & (mc["seed"] == seed)].iloc[0]
        assert row["threshold"] == pytest.approx(thr, abs=1e-12)
        for k in METRICS:
            assert row[f"test_{k}"] == pytest.approx(m[k], abs=1e-9), (model, group, seed, k)
        for k in ["tn", "fp", "fn", "tp"]:
            assert int(row[f"test_{k}"]) == m[k], (model, group, seed, k)
        # 默认阈值 0.5 对照指标
        m50 = calc_metrics(y_true, y_prob, 0.5)
        for k in ["f1", "recall", "precision", "accuracy"]:
            assert row[f"test_{k}_default"] == pytest.approx(m50[k], abs=1e-9)
        crow = merged_cm[(merged_cm["model"] == model) & (merged_cm["feature_group"] == group) &
                         (merged_cm["seed"] == seed)].iloc[0]
        for k in ["tn", "fp", "fn", "tp"]:
            assert int(crow[k]) == m[k]
        assert crow["recall"] == pytest.approx(m["recall"], abs=1e-9)
        assert crow["precision"] == pytest.approx(m["precision"], abs=1e-9)
        assert crow["f1"] == pytest.approx(m["f1"], abs=1e-9)
        assert crow["false_negative_rate"] == pytest.approx(m["fnr"], abs=1e-9)
        assert crow["false_positive_rate"] == pytest.approx(m["fpr"], abs=1e-9)
        assert crow["specificity"] == pytest.approx(m["specificity"], abs=1e-9)
    for k in ["tn", "fp", "fn", "tp"]:
        assert (merged_cm[k] == merged_cm[f"test_{k}"]).all()


def test_feature_comparison_aggregation_and_best_config():
    mc = res("model_comparison.csv")
    fc = res("feature_comparison.csv")
    best = res_json("best_config.json")
    assert len(fc) == 12
    assert set(fc["model"]) == set(MODEL_ORDER)
    assert set(fc["feature_group"]) == set(GROUP_ORDER)
    assert (fc["n_seeds"] == 5).all()
    for _, row in fc.iterrows():
        sub = mc[(mc["model"] == row["model"]) & (mc["feature_group"] == row["feature_group"])]
        assert len(sub) == 5
        assert row["feature_count"] == FEATURE_COUNTS[row["feature_group"]]
        for c in ["test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc", "test_pr_auc",
                  "train_f1", "train_pr_auc", "val_f1", "val_pr_auc"]:
            assert row[f"{c}_mean"] == pytest.approx(sub[c].mean(), abs=1e-5), (row["model"], row["feature_group"], c)
            assert row[f"{c}_std"] == pytest.approx(sub[c].std(ddof=1), abs=1e-5), (row["model"], row["feature_group"], c)
        assert row["train_time_sec_mean"] == pytest.approx(sub["train_time_sec"].mean(), abs=1e-4)
        assert row["threshold_mean"] == pytest.approx(sub["threshold"].mean(), abs=1e-9)
        assert row["overfit_f1_gap_mean"] == pytest.approx(sub["train_test_f1_gap"].mean(), abs=1e-5)
        assert row["overfit_pr_auc_gap_mean"] == pytest.approx(sub["train_test_pr_auc_gap"].mean(), abs=1e-5)
    # 主配置选择规则：验证 PR-AUC 均值最大 → 特征数少 → 模型顺序；测试集不参与
    fc2 = fc.copy()
    fc2["_model_order"] = fc2["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    ranked = fc2.sort_values(["val_pr_auc_mean", "feature_count", "_model_order"], ascending=[False, True, True]).reset_index(drop=True)
    top = ranked.iloc[0]
    assert best["model"] == top["model"] and best["feature_group"] == top["feature_group"]
    assert best["feature_count"] == int(top["feature_count"])
    assert best["selection_metric"] == "val_pr_auc_mean"
    assert best["selection_uses_test"] is False
    for k in ["val_pr_auc", "val_f1", "test_pr_auc", "test_f1", "test_recall", "test_precision", "test_roc_auc", "test_accuracy"]:
        assert best[f"{k}_mean"] == pytest.approx(top[f"{k}_mean"], abs=1e-6), k
        assert best[f"{k}_std"] == pytest.approx(top[f"{k}_std"], abs=1e-6), k
    assert best["analysis_seed"] == 42
    # 证据：若按测试集 PR-AUC 选，结果不是主配置（说明选择未用测试指标）
    test_best = fc.loc[fc["test_pr_auc_mean"].idxmax()]
    assert (test_best["model"], test_best["feature_group"]) != (best["model"], best["feature_group"])
    # selection_candidates Top5 与验证集排序一致
    cand = res("selection_candidates.csv")
    assert len(cand) == 5
    assert cand.iloc[0]["model"] == best["model"] and cand.iloc[0]["feature_group"] == best["feature_group"]
    assert np.allclose(cand["val_pr_auc_mean"].to_numpy(), ranked["val_pr_auc_mean"].head(5).to_numpy(), atol=1e-6)
    assert (cand["model"].tolist() == ranked["model"].head(5).tolist())
    assert (cand["feature_group"].tolist() == ranked["feature_group"].head(5).tolist())


def test_feature_comparison_minmax_match_runs():
    """新增的 _min/_max 列必须与 model_comparison 逐组极值一致，均值/标准差不变。"""
    mc = res("model_comparison.csv")
    fc = res("feature_comparison.csv")
    assert len(fc.columns) == 81
    for metric in ["test_pr_auc", "test_f1", "test_recall", "test_precision", "test_roc_auc"]:
        assert f"{metric}_min" in fc.columns and f"{metric}_max" in fc.columns, metric
    for _, row in fc.iterrows():
        sub = mc[(mc["model"] == row["model"]) & (mc["feature_group"] == row["feature_group"])]
        for metric in ["test_pr_auc", "test_f1", "test_recall", "test_precision", "test_roc_auc"]:
            vals = sub[metric]
            assert row[f"{metric}_min"] == pytest.approx(vals.min(), abs=1e-9), (row["model"], row["feature_group"], metric)
            assert row[f"{metric}_max"] == pytest.approx(vals.max(), abs=1e-9), (row["model"], row["feature_group"], metric)
            # 均值/极值列保留 6 位小数，允许极小舍入误差
            assert row[f"{metric}_min"] - 1e-6 <= row[f"{metric}_mean"] <= row[f"{metric}_max"] + 1e-6
            assert row[f"{metric}_mean"] == pytest.approx(vals.mean(), abs=1e-5)
            assert row[f"{metric}_std"] == pytest.approx(vals.std(ddof=1), abs=1e-5)


def test_primary_predictions_and_station_season_recompute():
    pred = res("predictions_test.csv")
    primary = res("primary_test_predictions.csv")
    perf = res("station_season_performance.csv")
    best = res_json("best_config.json")
    mc = res("model_comparison.csv")
    assert len(primary) == 1647
    assert primary["y_true"].sum() == 101
    assert primary["y_pred"].sum() == 126
    assert primary["threshold"].nunique() == 1
    thr = float(primary["threshold"].iloc[0])
    row = mc[(mc["model"] == best["model"]) & (mc["feature_group"] == best["feature_group"]) &
             (mc["seed"] == best["analysis_seed"])].iloc[0]
    assert thr == pytest.approx(row["threshold"], abs=1e-12)
    assert row["threshold"] == 0.87
    # 与 E1 测试预测明细逐行一致
    sub = pred[(pred["model"] == best["model"]) & (pred["feature_group"] == best["feature_group"]) &
               (pred["seed"] == best["analysis_seed"])].copy()
    assert len(sub) == 1647
    merged = primary.merge(sub, on=["date", "station_id", "station"], suffixes=("_primary", "_e1"), validate="one_to_one")
    assert len(merged) == 1647
    for c in ["y_true", "y_prob", "y_pred", "threshold"]:
        assert np.allclose(merged[f"{c}_primary"].astype(float), merged[f"{c}_e1"].astype(float), atol=1e-12), c
    # 季节映射正确
    month = pd.to_datetime(primary["date"]).dt.month
    season_map = {12: "冬季", 1: "冬季", 2: "冬季", 3: "春季", 4: "春季", 5: "春季",
                  6: "夏季", 7: "夏季", 8: "夏季", 9: "秋季", 10: "秋季", 11: "秋季"}
    assert (primary["season"] == month.map(season_map)).all()
    # 分组性能表结构
    assert len(perf) == 8
    assert set(perf["grouping"]) == {"station", "season", "overall"}
    assert (perf["model"] == best["model"]).all() and (perf["feature_group"] == best["feature_group"]).all()
    assert (perf["seed"] == 42).all()
    station_rows = perf[perf["grouping"] == "station"]
    season_rows = perf[perf["grouping"] == "season"]
    overall = perf[perf["grouping"] == "overall"].iloc[0]
    assert len(station_rows) == 3 and len(season_rows) == 4
    assert station_rows["n"].sum() == 1647 and station_rows["n_positive"].sum() == 101
    assert season_rows["n"].sum() == 1647 and season_rows["n_positive"].sum() == 101
    assert overall["n"] == 1647 and overall["n_positive"] == 101
    assert season_rows.set_index("group")["n_positive"].to_dict() == {"春季": 11, "夏季": 77, "秋季": 11, "冬季": 2}
    assert station_rows.set_index("group")["n_positive"].to_dict() == {"北京": 33, "天津": 34, "石家庄": 34}
    # 逐组独立重算
    primary["date_dt"] = pd.to_datetime(primary["date"])
    groups = {
        **{("station", r["group"]): (primary["station"] == r["group"]) for _, r in station_rows.iterrows()},
        **{("season", r["group"]): (primary["season"] == r["group"]) for _, r in season_rows.iterrows()},
        ("overall", "全部"): pd.Series(True, index=primary.index),
    }
    for (grouping, group), mask in groups.items():
        sub_g = primary[mask]
        m = calc_metrics(sub_g["y_true"], sub_g["y_prob"], thr)
        prow = perf[(perf["grouping"] == grouping) & (perf["group"] == group)].iloc[0]
        assert prow["threshold"] == pytest.approx(thr, abs=1e-12)
        assert int(prow["n"]) == len(sub_g)
        assert int(prow["n_positive"]) == int(sub_g["y_true"].sum())
        assert int(prow["n_predicted_positive"]) == int(sub_g["y_pred"].sum())
        for k in ["precision", "recall", "f1", "roc_auc", "pr_auc", "accuracy", "false_negative_rate", "false_positive_rate"]:
            expected = m[k] if k in m else m["fnr" if k == "false_negative_rate" else "fpr"]
            assert prow[k] == pytest.approx(expected, abs=1e-9), (grouping, group, k)
        for k in ["tn", "fp", "fn", "tp"]:
            assert int(prow[k]) == m[k]
    # 冬季无预测正例，precision 记为 0.0（zero_division=0），不致 NaN
    winter = season_rows[season_rows["group"] == "冬季"].iloc[0]
    assert winter["n_predicted_positive"] == 0 and winter["precision"] == 0.0 and winter["recall"] == 0.0


def test_feature_importance_schema_and_primary_config():
    imp = res("feature_importance.csv")
    best = res_json("best_config.json")
    feats = feature_groups()[best["feature_group"]]
    assert len(imp) == len(feats) == best["feature_count"]
    assert list(imp.columns) == ["rank", "feature", "description_cn", "importance_mean", "importance_std",
                                "method", "scoring", "evaluation_split", "n_repeats"]
    assert set(imp["feature"]) == set(feats)
    assert imp["rank"].tolist() == list(range(1, len(imp) + 1))
    assert imp["importance_mean"].notna().all() and imp["importance_std"].notna().all()
    assert (imp["method"] == "permutation_importance").all()
    assert (imp["scoring"] == "average_precision").all()
    assert (imp["evaluation_split"] == "validation").all(), "置换重要性必须只在验证集上评估"
    assert (imp["n_repeats"] == 10).all()
    assert imp["importance_mean"].is_monotonic_decreasing
    assert imp["importance_mean"].iloc[0] > 0.1
    assert imp.iloc[0]["feature"] == "dew_point_lag1"
    assert imp.iloc[0]["importance_mean"] == pytest.approx(0.2396, abs=0.02)


def test_bootstrap_ci_independent_recompute():
    boot = res("bootstrap_ci.csv")
    primary = res("primary_test_predictions.csv")
    best = res_json("best_config.json")
    assert len(boot) == 6
    assert set(boot["metric"]) == {"pr_auc", "roc_auc", "f1", "recall", "precision", "accuracy"}
    assert (boot["n_boot"] == 1000).all() and (boot["n_valid"] <= 1000).all()
    assert (boot["method"] == "percentile_bootstrap_rows").all()
    assert (boot["model"] == best["model"]).all() and (boot["feature_group"] == best["feature_group"]).all()
    thr = float(primary["threshold"].iloc[0])
    y = primary["y_true"].to_numpy(dtype=int)
    p = primary["y_prob"].to_numpy(dtype=float)
    full = calc_metrics(y, p, thr)
    # 独立复算 bootstrap（同协议：行重采样 1000 次，跳过单一类别样本，2.5/97.5 百分位）
    rng = np.random.default_rng(42)
    vals = {m: [] for m in boot["metric"]}
    n_valid = 0
    for _ in range(1000):
        idx = rng.integers(0, len(y), size=len(y))
        yb, pb = y[idx], p[idx]
        if len(np.unique(yb)) < 2:
            continue
        n_valid += 1
        mb = calc_metrics(yb, pb, thr)
        for m in vals:
            vals[m].append(mb[m])
    for _, row in boot.iterrows():
        m = row["metric"]
        assert row["estimate"] == pytest.approx(full[m], abs=1e-10)
        assert row["n_valid"] == n_valid
        assert row["ci_low"] == pytest.approx(float(np.percentile(vals[m], 2.5)), abs=1e-9)
        assert row["ci_high"] == pytest.approx(float(np.percentile(vals[m], 97.5)), abs=1e-9)
        assert row["ci_low"] <= row["estimate"] <= row["ci_high"]
    assert n_valid == 1000


def test_precipitation_context_consistency(model_df):
    """q95 标签的降水强度背景：中位数、≥25/50/100mm 计数与份额均可从建模集复算。"""
    ctx = res("precipitation_context.csv")
    assert len(ctx) == 4
    assert list(ctx["station_id"]) == ["beijing", "shijiazhuang", "tianjin", "ALL"]
    for _, row in ctx.iterrows():
        sub = model_df if row["station_id"] == "ALL" else model_df[model_df["station_id"] == row["station_id"]]
        ev = sub[sub["label"] == 1]
        assert int(row["n_rows"]) == len(sub)
        assert int(row["n_extreme"]) == int(sub["label"].sum())
        assert row["median_extreme_mm"] == pytest.approx(ev["precip"].median(), abs=0.01)
        for thr, col in [(25, "n_extreme_ge25"), (50, "n_extreme_ge50"), (100, "n_extreme_ge100")]:
            assert int(row[col]) == int((ev["precip"] >= thr).sum()), col
            share_col = col.replace("n_extreme_", "share_extreme_")
            if share_col in row.index:
                assert row[share_col] == pytest.approx(float((ev["precip"] >= thr).mean()), abs=1e-4)
        assert int(row["n_rows_ge50"]) == int((sub["precip"] >= 50).sum())
    all_row = ctx[ctx["station_id"] == "ALL"].iloc[0]
    assert int(all_row["n_extreme"]) == 588
    assert all_row["median_extreme_mm"] == pytest.approx(15.8, abs=0.05)
    assert int(all_row["n_extreme_ge25"]) == 133
    assert int(all_row["n_extreme_ge50"]) == 39
    assert int(all_row["n_extreme_ge100"]) == 5
    assert all_row["share_extreme_ge50"] == pytest.approx(39 / 588, abs=1e-4)
    rep = res_json("labeling_report.json")
    assert rep["precipitation_context"]["n_extreme_ge50"] == 39
    assert rep["precipitation_context"]["median_extreme_mm"] == pytest.approx(15.8, abs=0.05)


def test_outlier_robustness_raw_matches_primary():
    rob = res("outlier_robustness.csv")
    mc = res("model_comparison.csv")
    best = res_json("best_config.json")
    assert len(rob) == 2
    assert list(rob["scenario"]) == ["raw", "winsorized_train_1_99"]
    raw = rob[rob["scenario"] == "raw"].iloc[0]
    win = rob[rob["scenario"] == "winsorized_train_1_99"].iloc[0]
    prow = mc[(mc["model"] == best["model"]) & (mc["feature_group"] == best["feature_group"]) &
              (mc["seed"] == best["analysis_seed"])].iloc[0]
    for k in ["test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc", "test_pr_auc"]:
        assert raw[k] == pytest.approx(prow[k], abs=1e-9), k
    assert raw["threshold"] == pytest.approx(prow["threshold"], abs=1e-12)
    assert raw["fraction_values_clipped"] == 0 and raw["clipping_rule"] == "none"
    assert win["threshold"] == pytest.approx(0.82, abs=1e-9)
    assert win["fraction_values_clipped"] > 0 and win["fraction_values_clipped"] < 0.1
    assert win["n_features_winsorized"] == best["feature_count"]
    assert "train-only" in win["clipping_rule"]
    assert win["test_pr_auc"] != pytest.approx(prow["test_pr_auc"], abs=1e-9)
    # 截断只应基于训练集分位数：两场景的验证/测试样本数不变
    assert win["test_recall"] > raw["test_recall"]  # 截断降低极端值影响，召回上升但 PR-AUC 下降，供报告讨论
