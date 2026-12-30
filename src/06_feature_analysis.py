"""06_feature_analysis.py — 高维特征、类别不平衡、阈值敏感性与稳定性等补充实验。

包含：
  E2 特征选择（SelectKBest f_classif，Top 10/20/30/全特征）
  E3 PCA 降维（95% 方差 / 10 / 20 / 30 主成分 + 无 PCA 对照）
  E4 类别不平衡策略（无权重 / balanced / 验证集阈值 / 训练集内随机过采样）
  E5 标签阈值敏感性（q90 / q95 / q99 重新训练）
  E6 训练期 4 折扩展窗口时间序列 CV
  E7 主配置解释与误差分析（置换重要性、站点/季节、bootstrap、截断稳健性）

所有选择均不接触测试集；测试集只在每次拟合结束后评价。
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler

from common import (MODEL_LABELS, MODEL_ORDER, load_config, print_header, print_saved,
                    rel_path, save_json, write_csv)
from features import F3_FEATURES, FEATURE_LABELS, feature_groups
from modeling_utils import (METRIC_KEYS, SEASON_BY_MONTH, aggregate_runs, build_pipeline,
                            build_splits, compute_metrics, find_best_threshold,
                            load_modeling_data, model_order_key, positive_proba,
                            positive_scale, run_fit, save_experiment_log, set_seed,
                            utc_now)

FEATURE_GROUP_ORDER = ["F1", "F2", "F3"]


def _ap_scorer(estimator: Any, X: np.ndarray, y: np.ndarray) -> float:
    """Permutation importance 用平均精度（PR-AUC）评分。"""
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, positive_proba(estimator, X)))


def _update_log(cfg: dict[str, Any], section: str, payload: dict[str, Any]) -> None:
    save_experiment_log(cfg, {"sections": {section: payload}})


def run_e2_feature_selection(cfg: dict[str, Any], df: pd.DataFrame, groups: dict[str, list[str]],
                             seeds: list[int], e1_fc: pd.DataFrame) -> pd.DataFrame:
    print_header("E2 特征选择：SelectKBest(f_classif) Top-k（仅训练折拟合）")
    t0 = time.perf_counter()
    cols = groups["F3"]
    splits = build_splits(df, cols, label_col="label")
    Xtr, ytr = splits["train"]["X"], splits["train"]["y"]
    # 仅用训练集计算 f_classif 得分与 p 值，用于特征清单/解释
    selector = SelectKBest(score_func=f_classif, k="all").fit(Xtr, ytr)
    score_df = pd.DataFrame({
        "feature": cols,
        "description_cn": [FEATURE_LABELS.get(c, c) for c in cols],
        "f_score": selector.scores_.astype(float),
        "p_value": selector.pvalues_.astype(float),
    }).sort_values("f_score", ascending=False).reset_index(drop=True)
    score_df["rank"] = np.arange(1, len(score_df) + 1)
    score_df["selected_top10"] = score_df["rank"] <= 10
    score_df["selected_top20"] = score_df["rank"] <= 20
    score_df["selected_top30"] = score_df["rank"] <= 30
    top20_cols = ["rank", "feature", "description_cn", "f_score", "p_value",
                  "selected_top10", "selected_top20", "selected_top30"]
    write_csv(score_df[top20_cols].head(20), "results/selected_features_top20.csv")
    by_k_rows = []
    for k in [10, 20, 30]:
        for i, row in score_df.head(k).iterrows():
            by_k_rows.append({"k": k, "rank": int(i + 1), "feature": row["feature"],
                              "f_score": float(row["f_score"])})
    write_csv(pd.DataFrame(by_k_rows), "results/selected_features_by_k.csv")
    ks = [int(k) for k in cfg["experiments"]["feature_selection_k"]] + [len(cols)]
    records: list[dict[str, Any]] = []
    total = len(ks) * len(MODEL_ORDER) * len(seeds)
    idx = 0
    for k in ks:
        for model in MODEL_ORDER:
            for seed in seeds:
                rec, _ = run_fit(
                    model, seed, cfg, splits, cols,
                    experiment="E2", feature_group="F3", selector_k=k,
                    balanced=True, oversample=False, tune_threshold=True,
                    imbalance_strategy="balanced_val_f1", label_name="label_q95",
                )
                rec["k"] = int(k)
                rec["n_features"] = int(min(k, len(cols)))
                rec["selection_method"] = "f_classif" if k < len(cols) else "all_features"
                records.append(rec)
                idx += 1
                print(f"[E2 {idx:02d}/{total}] {MODEL_LABELS[model]:4s} k={k:2d} seed={seed:4d} | "
                      f"test PR-AUC={rec['test_pr_auc']:.3f} F1={rec['test_f1']:.3f} "
                      f"fit={rec['train_time_sec']:.2f}s", flush=True)
    runs = pd.DataFrame(records)
    write_csv(runs, "results/feature_selection_runs.csv")
    summary = aggregate_runs(
        runs, ["model", "model_label", "k", "n_features", "selection_method"],
        ["test_pr_auc", "test_f1", "test_recall", "test_precision", "test_roc_auc",
         "test_accuracy", "val_pr_auc", "val_f1", "train_f1", "train_pr_auc",
         "train_test_f1_gap", "test_fnr", "test_fpr"],
        extra_mean_cols=["train_time_sec", "threshold"],
    )
    summary["_model_order"] = summary["model"].map(model_order_key)
    summary = summary.sort_values(["_model_order", "k"]).drop(columns=["_model_order"]).reset_index(drop=True)
    front = ["model", "model_label", "k", "n_features", "selection_method", "n_seeds",
             "test_pr_auc_mean", "test_pr_auc_std", "test_f1_mean", "test_f1_std",
             "test_recall_mean", "test_recall_std", "test_precision_mean", "test_precision_std",
             "test_roc_auc_mean", "test_roc_auc_std", "test_accuracy_mean", "test_accuracy_std",
             "val_pr_auc_mean", "val_pr_auc_std", "val_f1_mean", "val_f1_std",
             "train_f1_mean", "train_f1_std", "train_pr_auc_mean", "train_pr_auc_std",
             "train_test_f1_gap_mean", "train_time_sec_mean", "threshold_mean",
             "test_fnr_mean", "test_fn_mean"]
    summary = summary[[c for c in front if c in summary.columns] + [c for c in summary.columns if c not in front]]
    write_csv(summary, "results/feature_selection_comparison.csv")
    elapsed = time.perf_counter() - t0
    _update_log(cfg, "E2", {"runs": int(len(runs)), "duration_sec": round(elapsed, 2),
                            "best_k_by_model": {m: int(summary[summary["model"] == m].sort_values("test_pr_auc_mean", ascending=False).iloc[0]["k"]) for m in MODEL_ORDER}})
    print("\nE2 测试集 PR-AUC（均值）:")
    print(summary.pivot(index="model", columns="k", values="test_pr_auc_mean").reindex(MODEL_ORDER).round(3).to_string())
    print(f"E2 用时 {elapsed:.1f}s，共 {len(runs)} 次拟合。")
    return summary


def run_e3_pca(cfg: dict[str, Any], df: pd.DataFrame, groups: dict[str, list[str]],
               seeds: list[int], e1_runs: pd.DataFrame) -> pd.DataFrame:
    print_header("E3 PCA 降维：训练集拟合，95% 方差 / 10 / 20 / 30 主成分")
    t0 = time.perf_counter()
    cols = groups["F3"]
    splits = build_splits(df, cols, label_col="label")
    Xtr = splits["train"]["X"]
    # 训练集标准化后的完整 PCA 解释方差（56 个成分）
    scaler = StandardScaler().fit(Xtr)
    pca_full = PCA().fit(scaler.transform(Xtr))
    cum = np.cumsum(pca_full.explained_variance_ratio_)
    var_df = pd.DataFrame({
        "component": np.arange(1, len(cum) + 1),
        "explained_variance_ratio": pca_full.explained_variance_ratio_,
        "cumulative_explained_variance": cum,
        "explained_variance": pca_full.explained_variance_,
    })
    write_csv(var_df, "results/pca_variance.csv")
    # 特征秩与共线性诊断：F3 含多组严格线性相关特征，PCA 后若干特征值为 0。
    svd_vals = np.linalg.svd(scaler.transform(Xtr), compute_uv=False)
    feature_rank = int(np.sum(svd_vals > 1e-8))
    exact_dependencies = [
        "temp_range_lag1 = temp_max_lag1 - temp_min_lag1",
        "dewpoint_depression = temp_mean_lag1 - dew_point_lag1",
        "temp_change1 = temp_mean_lag1 - temp_mean_lag2",
        "rh_change1 = rh_mean_lag1 - rh_mean_lag2",
        "pressure_change1 = pressure_lag1 - pressure_lag2",
        "pressure_change2 = pressure_lag1 - pressure_lag3",
        "precip_change1 = precip_lag1 - precip_lag2",
        "precip_sum3 = precip_lag1 + precip_lag2 + precip_lag3",
        "precip_mean3 = precip_sum3 / 3",
        "temp_mean_ma3 = (temp_mean_lag1 + temp_mean_lag2 + temp_mean_lag3) / 3",
        "rh_mean_ma3 = (rh_mean_lag1 + rh_mean_lag2 + rh_mean_lag3) / 3",
        "pressure_ma3 = (pressure_lag1 + pressure_lag2 + pressure_lag3) / 3",
        "wind_speed_ma3 = (wind_speed_lag1 + wind_speed_lag2 + wind_speed_lag3) / 3",
    ]
    # 逐项核验上述 13 组严格线性依赖在训练集上的最大绝对残差（仅作诊断，不参与建模）
    tr_frame = splits["train"]["frame"]
    dependency_residuals = {
        "temp_range_lag1": tr_frame["temp_range_lag1"] - (tr_frame["temp_max_lag1"] - tr_frame["temp_min_lag1"]),
        "dewpoint_depression": tr_frame["dewpoint_depression"] - (tr_frame["temp_mean_lag1"] - tr_frame["dew_point_lag1"]),
        "temp_change1": tr_frame["temp_change1"] - (tr_frame["temp_mean_lag1"] - tr_frame["temp_mean_lag2"]),
        "rh_change1": tr_frame["rh_change1"] - (tr_frame["rh_mean_lag1"] - tr_frame["rh_mean_lag2"]),
        "pressure_change1": tr_frame["pressure_change1"] - (tr_frame["pressure_lag1"] - tr_frame["pressure_lag2"]),
        "pressure_change2": tr_frame["pressure_change2"] - (tr_frame["pressure_lag1"] - tr_frame["pressure_lag3"]),
        "precip_change1": tr_frame["precip_change1"] - (tr_frame["precip_lag1"] - tr_frame["precip_lag2"]),
        "precip_sum3": tr_frame["precip_sum3"] - (tr_frame["precip_lag1"] + tr_frame["precip_lag2"] + tr_frame["precip_lag3"]),
        "precip_mean3": tr_frame["precip_mean3"] - tr_frame["precip_sum3"] / 3.0,
        "temp_mean_ma3": tr_frame["temp_mean_ma3"] - (tr_frame["temp_mean_lag1"] + tr_frame["temp_mean_lag2"] + tr_frame["temp_mean_lag3"]) / 3.0,
        "rh_mean_ma3": tr_frame["rh_mean_ma3"] - (tr_frame["rh_mean_lag1"] + tr_frame["rh_mean_lag2"] + tr_frame["rh_mean_lag3"]) / 3.0,
        "pressure_ma3": tr_frame["pressure_ma3"] - (tr_frame["pressure_lag1"] + tr_frame["pressure_lag2"] + tr_frame["pressure_lag3"]) / 3.0,
        "wind_speed_ma3": tr_frame["wind_speed_ma3"] - (tr_frame["wind_speed_lag1"] + tr_frame["wind_speed_lag2"] + tr_frame["wind_speed_lag3"]) / 3.0,
    }
    max_abs_residuals = {k: float(np.max(np.abs(v.to_numpy(dtype=float)))) for k, v in dependency_residuals.items()}
    rank_info = {
        "n_features": int(len(cols)), "n_train_rows": int(Xtr.shape[0]),
        "standardized_train_rank": feature_rank,
        "nullity": int(len(cols) - feature_rank),
        "exact_linear_dependencies_count": len(exact_dependencies),
        "exact_linear_dependencies": exact_dependencies,
        "dependency_max_abs_residuals": max_abs_residuals,
        "near_zero_singular_values_tail": [float(v) for v in svd_vals[-15:]],
        "note": "F3 由基础/滞后/滑动/差分/交互/日历特征构成，其中若干滑动均值与差分是滞后变量的严格线性组合；56 维特征在训练集上的数值秩为 %d（零空间维数 %d），因此 PCA 最后若干个特征值近似 0、累计解释方差在约 43 个成分后平台化。这是特征构造的共线性结果，不是缺失或数据错误；主模型不直接使用 PCA 且 L2 正则化/树模型可容忍共线性，主结果不受影响。" % (feature_rank, len(cols) - feature_rank),
    }
    save_json(rank_info, "results/feature_rank.json")
    print(f"特征共线性诊断: F3 秩={feature_rank}/{len(cols)}，零空间维数={len(cols) - feature_rank}（存在 {len(exact_dependencies)} 组严格线性依赖）")
    threshold = float(cfg["experiments"]["pca_variance_threshold"])
    n_for_95 = int(np.searchsorted(cum, threshold) + 1)
    print(f"训练集 PCA: 解释方差≥{threshold:.0%} 需保留 {n_for_95} 个主成分（累计 {cum[n_for_95 - 1]:.4f}）")
    settings = ["pca_95"] + [f"pca_{int(c)}" for c in cfg["experiments"]["pca_fixed_components"]]
    records: list[dict[str, Any]] = []
    total = len(settings) * len(MODEL_ORDER) * len(seeds)
    idx = 0
    for setting in settings:
        for model in MODEL_ORDER:
            for seed in seeds:
                rec, _ = run_fit(
                    model, seed, cfg, splits, cols,
                    experiment="E3", feature_group="F3", pca_setting=setting,
                    balanced=True, oversample=False, tune_threshold=True,
                    imbalance_strategy="balanced_val_f1", label_name="label_q95",
                )
                rec["pca_setting"] = setting
                records.append(rec)
                idx += 1
                print(f"[E3 {idx:02d}/{total}] {MODEL_LABELS[model]:4s} {setting:7s} seed={seed:4d} | "
                      f"nPC={int(rec['n_components']):2d} cumVar={rec['cumulative_explained_variance']:.3f} | "
                      f"test PR-AUC={rec['test_pr_auc']:.3f} F1={rec['test_f1']:.3f} | fit={rec['train_time_sec']:.2f}s",
                      flush=True)
    pca_runs = pd.DataFrame(records)
    write_csv(pca_runs, "results/pca_runs.csv")
    metric_cols = [f"{split}_{m}" for split in ["train", "val", "test"] for m in METRIC_KEYS]
    pca_agg = aggregate_runs(
        pca_runs, ["model", "model_label", "pca_setting"], metric_cols,
        extra_mean_cols=["n_components", "cumulative_explained_variance", "train_time_sec", "threshold"],
    )
    pca_agg["n_components"] = pca_agg["n_components_mean"].round().astype(int)
    pca_agg["cumulative_explained_variance"] = pca_agg["cumulative_explained_variance_mean"]
    # 无 PCA 对照：复用 E1 F3 结果（相同协议）
    e1_f3 = e1_runs[e1_runs["feature_group"] == "F3"].copy()
    none_agg = aggregate_runs(
        e1_f3, ["model", "model_label"], metric_cols,
        extra_mean_cols=["train_time_sec", "threshold"],
    )
    none_agg["pca_setting"] = "none"
    none_agg["n_components"] = int(len(cols))
    none_agg["cumulative_explained_variance"] = 1.0
    none_agg["n_components_mean"] = float(len(cols))
    none_agg["cumulative_explained_variance_mean"] = 1.0
    comp = pd.concat([none_agg, pca_agg], ignore_index=True)
    setting_order = {"none": 0, "pca_10": 1, "pca_20": 2, "pca_30": 3, "pca_95": 4}
    comp["_setting_order"] = comp["pca_setting"].map(setting_order)
    comp["_model_order"] = comp["model"].map(model_order_key)
    comp = comp.sort_values(["_model_order", "_setting_order"]).drop(columns=["_setting_order", "_model_order"]).reset_index(drop=True)
    required = ["model", "model_label", "pca_setting", "n_components", "cumulative_explained_variance",
                "n_seeds", "test_accuracy_mean", "test_accuracy_std", "test_precision_mean",
                "test_precision_std", "test_recall_mean", "test_recall_std", "test_f1_mean",
                "test_f1_std", "test_roc_auc_mean", "test_roc_auc_std", "test_pr_auc_mean",
                "test_pr_auc_std", "val_f1_mean", "val_f1_std", "val_pr_auc_mean", "val_pr_auc_std",
                "train_f1_mean", "train_f1_std", "train_pr_auc_mean", "train_pr_auc_std",
                "train_test_f1_gap_mean", "train_time_sec_mean", "threshold_mean",
                "test_fnr_mean", "test_fpr_mean", "n_components_mean", "cumulative_explained_variance_mean"]
    comp = comp[[c for c in required if c in comp.columns] + [c for c in comp.columns if c not in required]]
    write_csv(comp, "results/pca_comparison.csv")
    elapsed = time.perf_counter() - t0
    _update_log(cfg, "E3", {"runs": int(len(pca_runs)), "duration_sec": round(elapsed, 2),
                            "n_components_for_95pct": n_for_95,
                            "cumulative_variance_for_95pct": round(float(cum[n_for_95 - 1]), 6),
                            "feature_rank": feature_rank, "feature_nullity": int(len(cols) - feature_rank),
                            "exact_linear_dependencies_count": len(exact_dependencies)})
    print("\nE3 测试集 PR-AUC（均值）:")
    print(comp.pivot(index="model", columns="pca_setting", values="test_pr_auc_mean").reindex(MODEL_ORDER).round(3).to_string())
    print(f"E3 用时 {elapsed:.1f}s，共 {len(pca_runs)} 次 PCA 拟合 + 复用 E1 无 PCA 对照。")
    return comp


def run_e4_imbalance(cfg: dict[str, Any], df: pd.DataFrame, groups: dict[str, list[str]],
                     seeds: list[int], e1_runs: pd.DataFrame) -> pd.DataFrame:
    print_header("E4 类别不平衡：无权重 / balanced / 过采样 / 验证集阈值")
    t0 = time.perf_counter()
    cols = groups["F3"]
    splits = build_splits(df, cols, label_col="label")
    strategies = list(cfg["experiments"]["imbalance_strategies"])
    strategy_map: dict[str, dict[str, Any]] = {
        "none_0.5": {"balanced": False, "oversample": False, "tune": False, "rule": "fixed_0.5"},
        "balanced_0.5": {"balanced": True, "oversample": False, "tune": False, "rule": "fixed_0.5"},
        "balanced_val_f1": {"balanced": True, "oversample": False, "tune": True, "rule": "val_f1"},
        "oversample_0.5": {"balanced": False, "oversample": True, "tune": False, "rule": "fixed_0.5"},
        "oversample_val_f1": {"balanced": False, "oversample": True, "tune": True, "rule": "val_f1"},
    }
    for s in strategies:
        if s not in strategy_map:
            raise ValueError(f"未知不平衡策略: {s}")
    records: list[dict[str, Any]] = []
    total = len(strategies) * len(MODEL_ORDER) * len(seeds)
    idx = 0
    for strategy in strategies:
        spec = strategy_map[strategy]
        for model in MODEL_ORDER:
            for seed in seeds:
                rec, _ = run_fit(
                    model, seed, cfg, splits, cols,
                    experiment="E4", feature_group="F3", balanced=spec["balanced"],
                    oversample=spec["oversample"], tune_threshold=spec["tune"],
                    fixed_threshold=0.5, imbalance_strategy=strategy, label_name="label_q95",
                )
                rec["strategy"] = strategy
                rec["threshold_rule"] = spec["rule"]
                rec["oversample"] = bool(spec["oversample"])
                records.append(rec)
                idx += 1
                print(f"[E4 {idx:02d}/{total}] {MODEL_LABELS[model]:4s} {strategy:16s} seed={seed:4d} | "
                      f"thr={rec['threshold']:.2f} test PR-AUC={rec['test_pr_auc']:.3f} "
                      f"F1={rec['test_f1']:.3f} Recall={rec['test_recall']:.3f} | fit={rec['train_time_sec']:.2f}s",
                      flush=True)
    runs = pd.DataFrame(records)
    write_csv(runs, "results/imbalance_runs.csv")
    summary = aggregate_runs(
        runs, ["model", "model_label", "strategy", "threshold_rule"],
        ["test_pr_auc", "test_f1", "test_recall", "test_precision", "test_roc_auc",
         "test_accuracy", "val_pr_auc", "val_f1", "train_f1", "test_fnr", "test_fpr"],
        extra_mean_cols=["threshold", "train_positives_after_sampling", "train_time_sec"],
    )
    strategy_order = {s: i for i, s in enumerate(strategies)}
    summary["_strategy_order"] = summary["strategy"].map(strategy_order)
    summary["_model_order"] = summary["model"].map(model_order_key)
    summary = summary.sort_values(["_strategy_order", "_model_order"]).drop(columns=["_strategy_order", "_model_order"]).reset_index(drop=True)
    front = ["model", "model_label", "strategy", "threshold_rule", "n_seeds", "threshold_mean",
             "test_pr_auc_mean", "test_pr_auc_std", "test_f1_mean", "test_f1_std",
             "test_recall_mean", "test_recall_std", "test_precision_mean", "test_precision_std",
             "test_roc_auc_mean", "test_roc_auc_std", "test_accuracy_mean", "test_accuracy_std",
             "train_positives_after_sampling_mean", "val_pr_auc_mean", "val_pr_auc_std",
             "val_f1_mean", "test_fnr_mean", "test_fpr_mean", "train_time_sec_mean"]
    summary = summary[[c for c in front if c in summary.columns] + [c for c in summary.columns if c not in front]]
    write_csv(summary, "results/imbalance_comparison.csv")
    # 一致性检查：E4 balanced_val_f1 应复现 E1 F3
    e1_f3 = e1_runs[e1_runs["feature_group"] == "F3"]
    check = runs[(runs["strategy"] == "balanced_val_f1")].merge(
        e1_f3[["model", "seed", "test_pr_auc", "test_f1", "threshold"]],
        on=["model", "seed"], suffixes=("_e4", "_e1"), how="inner",
    )
    if len(check):
        max_diff = float(np.max(np.abs(check["test_pr_auc_e4"] - check["test_pr_auc_e1"])))
        print(f"一致性检查: E4 balanced_val_f1 vs E1 F3 测试 PR-AUC 最大差 = {max_diff:.2e}")
    elapsed = time.perf_counter() - t0
    _update_log(cfg, "E4", {"runs": int(len(runs)), "duration_sec": round(elapsed, 2),
                            "strategies": strategies})
    print("\nE4 测试集 F1（均值）:")
    print(summary.pivot(index="model", columns="strategy", values="test_f1_mean").reindex(MODEL_ORDER)[strategies].round(3).to_string())
    print("\nE4 测试集 PR-AUC（均值）:")
    print(summary.pivot(index="model", columns="strategy", values="test_pr_auc_mean").reindex(MODEL_ORDER)[strategies].round(3).to_string())
    print(f"E4 用时 {elapsed:.1f}s，共 {len(runs)} 次拟合。")
    return summary


def run_e5_threshold_sensitivity(cfg: dict[str, Any], df: pd.DataFrame, groups: dict[str, list[str]],
                                 seeds: list[int]) -> pd.DataFrame:
    print_header("E5 标签阈值敏感性：q90 / q95 / q99（训练期阈值，重新训练）")
    t0 = time.perf_counter()
    cols = groups["F3"]
    label_specs = [("label_q90", 0.90, "q90"), ("label", 0.95, "q95"), ("label_q99", 0.99, "q99")]
    records: list[dict[str, Any]] = []
    total = len(label_specs) * len(MODEL_ORDER) * len(seeds)
    idx = 0
    for label_col, quantile, label_name in label_specs:
        splits = build_splits(df, cols, label_col=label_col)
        for model in MODEL_ORDER:
            for seed in seeds:
                rec, _ = run_fit(
                    model, seed, cfg, splits, cols,
                    experiment="E5", feature_group="F3", balanced=True, oversample=False,
                    tune_threshold=True, imbalance_strategy="balanced_val_f1",
                    label_name=label_name,
                )
                rec["quantile"] = quantile
                rec["label_name"] = label_name
                rec["label_source_col"] = label_col
                records.append(rec)
                idx += 1
                print(f"[E5 {idx:02d}/{total}] {label_name} {MODEL_LABELS[model]:4s} seed={seed:4d} | "
                      f"thr={rec['threshold']:.2f} val PR-AUC={rec['val_pr_auc']:.3f} "
                      f"test PR-AUC={rec['test_pr_auc']:.3f} F1={rec['test_f1']:.3f} | fit={rec['train_time_sec']:.2f}s",
                      flush=True)
    runs = pd.DataFrame(records)
    write_csv(runs, "results/threshold_sensitivity_runs.csv")
    summary = aggregate_runs(
        runs, ["label_name", "quantile", "model", "model_label"],
        ["val_pr_auc", "val_f1", "test_pr_auc", "test_f1", "test_recall", "test_precision",
         "test_roc_auc", "test_accuracy", "test_fnr", "test_fpr"],
        extra_mean_cols=["threshold", "train_time_sec"],
    )
    # 样本数/极端率（与种子无关）
    counts = runs.groupby(["label_name", "quantile", "model", "model_label"], as_index=False).agg(
        n_train_pos=("n_train_pos", "first"), n_val_pos=("n_val_pos", "first"), n_test_pos=("n_test_pos", "first"),
        n_train=("n_train", "first"), n_val=("n_val", "first"), n_test=("n_test", "first"),
    )
    summary = summary.merge(counts, on=["label_name", "quantile", "model", "model_label"], how="left")
    summary["train_extreme_rate"] = summary["n_train_pos"] / summary["n_train"]
    summary["val_extreme_rate"] = summary["n_val_pos"] / summary["n_val"]
    summary["test_extreme_rate"] = summary["n_test_pos"] / summary["n_test"]
    label_order = {"q90": 0, "q95": 1, "q99": 2}
    summary["_label_order"] = summary["label_name"].map(label_order)
    summary["_model_order"] = summary["model"].map(model_order_key)
    summary = summary.sort_values(["_label_order", "_model_order"]).drop(columns=["_label_order", "_model_order"]).reset_index(drop=True)
    front = ["label_name", "quantile", "model", "model_label", "n_train_pos", "n_val_pos", "n_test_pos",
             "n_train", "n_val", "n_test", "train_extreme_rate", "val_extreme_rate", "test_extreme_rate",
             "threshold_mean", "val_pr_auc_mean", "val_pr_auc_std", "val_f1_mean", "val_f1_std",
             "test_pr_auc_mean", "test_pr_auc_std", "test_f1_mean", "test_f1_std",
             "test_recall_mean", "test_recall_std", "test_precision_mean", "test_precision_std",
             "test_roc_auc_mean", "test_roc_auc_std", "test_accuracy_mean", "test_accuracy_std",
             "test_fnr_mean", "test_fnr_std", "test_fpr_mean", "test_fpr_std", "train_time_sec_mean", "n_seeds"]
    summary = summary[[c for c in front if c in summary.columns] + [c for c in summary.columns if c not in front]]
    write_csv(summary, "results/threshold_sensitivity.csv")
    elapsed = time.perf_counter() - t0
    _update_log(cfg, "E5", {"runs": int(len(runs)), "duration_sec": round(elapsed, 2),
                            "labels": ["q90", "q95", "q99"]})
    print("\nE5 测试集 PR-AUC（均值）:")
    print(summary.pivot(index="model", columns="label_name", values="test_pr_auc_mean").reindex(MODEL_ORDER)[["q90", "q95", "q99"]].round(3).to_string())
    print("\nE5 测试集 F1（均值）:")
    print(summary.pivot(index="model", columns="label_name", values="test_f1_mean").reindex(MODEL_ORDER)[["q90", "q95", "q99"]].round(3).to_string())
    print(f"E5 用时 {elapsed:.1f}s，共 {len(runs)} 次拟合。")
    return summary


def run_e6_cv(cfg: dict[str, Any], df: pd.DataFrame, groups: dict[str, list[str]]) -> pd.DataFrame:
    print_header("E6 训练期 4 折扩展窗口时间序列 CV（验证年 2017–2020）")
    t0 = time.perf_counter()
    cols = groups["F3"]
    train_pool = df[df["split"] == "train"].copy()
    cv_seeds = [int(s) for s in cfg["experiments"]["cv_seeds"]]
    val_years = [2017, 2018, 2019, 2020]
    records: list[dict[str, Any]] = []
    total = len(val_years) * len(MODEL_ORDER) * len(cv_seeds)
    idx = 0
    for fold, val_year in enumerate(val_years, start=1):
        tr = train_pool[train_pool["date"].dt.year < val_year].reset_index(drop=True)
        va = train_pool[train_pool["date"].dt.year == val_year].reset_index(drop=True)
        if len(tr) == 0 or len(va) == 0:
            raise ValueError(f"CV fold {val_year} 数据为空")
        if tr["date"].max() >= va["date"].min():
            raise AssertionError("CV 训练期与验证期时间重叠")
        Xtr = tr[cols].to_numpy(dtype=np.float64)
        ytr = tr["label"].to_numpy(dtype=np.int64)
        Xva = va[cols].to_numpy(dtype=np.float64)
        yva = va["label"].to_numpy(dtype=np.int64)
        for model in MODEL_ORDER:
            for seed in cv_seeds:
                set_seed(seed)
                spw = positive_scale(ytr) if model == "xgboost" else None
                pipe = build_pipeline(model, seed, cfg, cols, balanced=True, scale_pos_weight=spw)
                tf = time.perf_counter()
                pipe.fit(Xtr, ytr)
                fit_time = time.perf_counter() - tf
                proba = positive_proba(pipe, Xva)
                m = compute_metrics(yva, proba, 0.5)
                records.append({
                    "fold": fold, "val_year": int(val_year),
                    "train_start": str(tr["date"].min().date()), "train_end": str(tr["date"].max().date()),
                    "val_start": str(va["date"].min().date()), "val_end": str(va["date"].max().date()),
                    "model": model, "model_label": MODEL_LABELS[model], "seed": seed,
                    "n_train": int(len(tr)), "n_val": int(len(va)), "val_positives": int(yva.sum()),
                    "pr_auc": m["pr_auc"], "roc_auc": m["roc_auc"], "f1_05": m["f1"],
                    "accuracy_05": m["accuracy"], "precision_05": m["precision"],
                    "recall_05": m["recall"], "fnr_05": m["fnr"], "fpr_05": m["fpr"],
                    "train_time_sec": round(float(fit_time), 4),
                })
                idx += 1
                print(f"[E6 {idx:02d}/{total}] fold={fold} ({val_year}) {MODEL_LABELS[model]:4s} seed={seed:4d} | "
                      f"val PR-AUC={m['pr_auc']:.3f} ROC-AUC={m['roc_auc']:.3f} F1@0.5={m['f1']:.3f}", flush=True)
    runs = pd.DataFrame(records)
    write_csv(runs, "results/cv_results.csv")
    summary = aggregate_runs(
        runs, ["model", "model_label"],
        ["pr_auc", "roc_auc", "f1_05", "accuracy_05", "precision_05", "recall_05", "fnr_05", "fpr_05"],
        extra_mean_cols=["train_time_sec"],
    )
    summary["n_folds"] = int(runs["fold"].nunique())
    summary["n_runs"] = int(len(runs))
    summary["_model_order"] = summary["model"].map(model_order_key)
    summary = summary.sort_values("_model_order").drop(columns=["_model_order"]).reset_index(drop=True)
    front = ["model", "model_label", "n_folds", "n_runs", "pr_auc_mean", "pr_auc_std",
             "roc_auc_mean", "roc_auc_std", "f1_05_mean", "f1_05_std", "accuracy_05_mean",
             "accuracy_05_std", "precision_05_mean", "precision_05_std", "recall_05_mean",
             "recall_05_std", "fnr_05_mean", "fnr_05_std", "fpr_05_mean", "fpr_05_std", "train_time_sec_mean"]
    summary = summary[[c for c in front if c in summary.columns] + [c for c in summary.columns if c not in front]]
    write_csv(summary, "results/cv_summary.csv")
    fold_summary = aggregate_runs(
        runs, ["fold", "val_year", "model", "model_label"],
        ["pr_auc", "roc_auc", "f1_05"], extra_mean_cols=["train_time_sec"],
    )
    fold_summary = fold_summary.sort_values(["fold", "model"]).reset_index(drop=True)
    write_csv(fold_summary, "results/cv_fold_summary.csv")
    elapsed = time.perf_counter() - t0
    _update_log(cfg, "E6", {"runs": int(len(runs)), "duration_sec": round(elapsed, 2),
                            "folds": val_years, "seeds": cv_seeds,
                            "note": "training-period expanding-window CV only; no test data"})
    print("\nE6 扩展窗口 CV 验证集 PR-AUC（均值±标准差）:")
    print(summary[["model_label", "pr_auc_mean", "pr_auc_std", "roc_auc_mean", "f1_05_mean"]].round(3).to_string(index=False))
    print(f"E6 用时 {elapsed:.1f}s，共 {len(runs)} 次拟合。")
    return summary


def _season_of_date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series).dt.month.map(SEASON_BY_MONTH)


def run_e7_interpretation(cfg: dict[str, Any], df: pd.DataFrame, groups: dict[str, list[str]],
                          e1_runs: pd.DataFrame, e1_fc: pd.DataFrame, preds: pd.DataFrame,
                          best_config: dict[str, Any], seeds: list[int]) -> dict[str, Any]:
    print_header("E7 解释与误差分析：主配置的置换重要性、站点/季节、bootstrap 与稳健性")
    t0 = time.perf_counter()
    primary_model = str(best_config["model"])
    primary_group = str(best_config["feature_group"])
    primary_seed = int(best_config["analysis_seed"])
    cols = groups[primary_group]
    # 主配置选择审计表（验证集排序 Top 5；仅展示，不参与选择）
    cand = e1_fc.copy()
    cand["_model_order"] = cand["model"].map(model_order_key)
    cand = cand.sort_values(["val_pr_auc_mean", "feature_count", "_model_order"], ascending=[False, True, True]).head(5)
    cand = cand[["model", "model_label", "feature_group", "feature_count", "val_pr_auc_mean", "val_pr_auc_std",
                 "test_pr_auc_mean", "test_f1_mean", "test_recall_mean"]].reset_index(drop=True)
    cand.insert(0, "rank", np.arange(1, len(cand) + 1))
    write_csv(cand, "results/selection_candidates.csv")
    chosen = cand.iloc[0]
    if chosen["model"] != primary_model or chosen["feature_group"] != primary_group:
        raise AssertionError("best_config 与验证集 PR-AUC 最高配置不一致！")
    # 主配置 seed=42 的测试预测
    pred = preds[(preds["model"] == primary_model) & (preds["feature_group"] == primary_group) &
                 (preds["seed"] == primary_seed)].copy()
    if len(pred) == 0:
        raise ValueError("找不到主配置 seed=42 的测试预测")
    pred["date"] = pd.to_datetime(pred["date"])
    pred["season"] = _season_of_date(pred["date"])
    pred["month"] = pred["date"].dt.month
    thresholds = pred["threshold"].unique()
    if len(thresholds) != 1:
        raise AssertionError(f"主配置测试预测阈值不唯一: {thresholds}")
    threshold = float(thresholds[0])
    primary_e1 = e1_runs[(e1_runs["model"] == primary_model) & (e1_runs["feature_group"] == primary_group) &
                         (e1_runs["seed"] == primary_seed)].iloc[0]
    if abs(float(primary_e1["threshold"]) - threshold) > 1e-9:
        raise AssertionError("预测阈值与 E1 记录不一致")
    # 保存主配置测试预测明细（含季节），供报告/绘图
    main_pred_cols = ["date", "station_id", "station", "season", "y_true", "y_prob", "y_pred", "threshold"]
    pred_out = pred.copy()
    pred_out["date"] = pred_out["date"].dt.strftime("%Y-%m-%d")
    write_csv(pred_out[main_pred_cols], "results/primary_test_predictions.csv")
    # ---- 站点/季节分组性能 ----
    station_order = [s["id"] for s in cfg["data"]["stations"]]
    season_order = ["春季", "夏季", "秋季", "冬季"]
    group_rows: list[dict[str, Any]] = []
    def add_group(grouping: str, group: str, group_id: str, sub: pd.DataFrame) -> None:
        m = compute_metrics(sub["y_true"].to_numpy(), sub["y_prob"].to_numpy(), threshold)
        row = {
            "grouping": grouping, "group": group, "group_id": group_id,
            "model": primary_model, "feature_group": primary_group, "seed": primary_seed,
            "threshold": threshold, "n": int(len(sub)), "n_positive": int(sub["y_true"].sum()),
            "n_predicted_positive": int(sub["y_pred"].sum()),
            "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
            "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"], "false_negative_rate": m["fnr"],
            "false_positive_rate": m["fpr"], "accuracy": m["accuracy"],
            "tn": m["tn"], "fp": m["fp"], "fn": m["fn"], "tp": m["tp"],
        }
        group_rows.append(row)
    for sid in station_order:
        sub = pred[pred["station_id"] == sid]
        if len(sub):
            add_group("station", str(sub["station"].iloc[0]), sid, sub)
    for season in season_order:
        sub = pred[pred["season"] == season]
        if len(sub):
            add_group("season", season, season, sub)
    add_group("overall", "全部", "all", pred)
    group_perf = pd.DataFrame(group_rows)
    write_csv(group_perf, "results/station_season_performance.csv")
    print("\n站点/季节分组（主配置，seed=42，测试集）:")
    print(group_perf[["grouping", "group", "n", "n_positive", "precision", "recall", "f1", "pr_auc"]].round(3).to_string(index=False))
    # ---- 测试集 bootstrap 置信区间 ----
    rng = np.random.default_rng(42)
    y_true = pred["y_true"].to_numpy(dtype=int)
    y_prob = pred["y_prob"].to_numpy(dtype=float)
    n_boot = int(cfg["experiments"]["bootstrap_resamples"])
    boot_metrics = ["pr_auc", "roc_auc", "f1", "recall", "precision", "accuracy"]
    full = compute_metrics(y_true, y_prob, threshold)
    boot_values: dict[str, list[float]] = {m: [] for m in boot_metrics}
    n_valid = 0
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), size=len(y_true))
        yb, pb = y_true[idx], y_prob[idx]
        if len(np.unique(yb)) < 2:
            continue
        mb = compute_metrics(yb, pb, threshold)
        n_valid += 1
        for m in boot_metrics:
            boot_values[m].append(mb[m])
    boot_rows = []
    for m in boot_metrics:
        vals = np.asarray(boot_values[m], dtype=float)
        vals = vals[np.isfinite(vals)]
        boot_rows.append({
            "model": primary_model, "feature_group": primary_group, "seed": primary_seed,
            "threshold": threshold, "metric": m, "estimate": full[m],
            "ci_low": float(np.percentile(vals, 2.5)), "ci_high": float(np.percentile(vals, 97.5)),
            "n_boot": n_boot, "n_valid": int(n_valid), "confidence": 0.95,
            "method": "percentile_bootstrap_rows",
        })
    boot_df = pd.DataFrame(boot_rows)
    write_csv(boot_df, "results/bootstrap_ci.csv")
    print("\nBootstrap 95% 置信区间（测试集，1000 次，行重采样）:")
    print(boot_df[["metric", "estimate", "ci_low", "ci_high"]].round(3).to_string(index=False))
    # ---- 验证集置换重要性（不接触测试集） ----
    print("\n计算验证集置换重要性（average_precision，n_repeats=%d）..." % int(cfg["experiments"]["permutation_repeats"]))
    splits = build_splits(df, cols, label_col="label")
    Xtr, ytr = splits["train"]["X"], splits["train"]["y"]
    Xva, yva = splits["val"]["X"], splits["val"]["y"]
    set_seed(primary_seed)
    spw = positive_scale(ytr) if primary_model == "xgboost" else None
    pipe = build_pipeline(primary_model, primary_seed, cfg, cols, balanced=True, scale_pos_weight=spw)
    pipe.fit(Xtr, ytr)
    n_repeats = int(cfg["experiments"]["permutation_repeats"])
    perm = permutation_importance(
        pipe, Xva, yva, scoring=_ap_scorer, n_repeats=n_repeats,
        random_state=primary_seed, n_jobs=1,
    )
    imp = pd.DataFrame({
        "feature": cols,
        "description_cn": [FEATURE_LABELS.get(c, c) for c in cols],
        "importance_mean": perm.importances_mean, "importance_std": perm.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    imp.insert(0, "rank", np.arange(1, len(imp) + 1))
    imp["method"] = "permutation_importance"
    imp["scoring"] = "average_precision"
    imp["evaluation_split"] = "validation"
    imp["n_repeats"] = n_repeats
    imp = imp[["rank", "feature", "description_cn", "importance_mean", "importance_std",
               "method", "scoring", "evaluation_split", "n_repeats"]]
    write_csv(imp, "results/feature_importance.csv")
    print("\n验证集置换重要性 Top 10:")
    print(imp.head(10)[["rank", "description_cn", "importance_mean", "importance_std"]].round(4).to_string(index=False))
    # ---- 离群（训练集 1%/99% 截断）稳健性 ----
    print("\n离群稳健性：训练集 1%/99% 分位截断 vs 原始特征...")
    robust_rows = []
    for scenario in ["raw", "winsorized_train_1_99"]:
        splits_s = {
            s: {"X": splits[s]["X"].copy(), "y": splits[s]["y"], "meta": splits[s]["meta"], "frame": splits[s]["frame"]}
            for s in ["train", "val", "test"]
        }
        n_changed = 0
        frac_clipped = 0.0
        if scenario == "winsorized_train_1_99":
            Xtr_raw = splits["train"]["X"]
            lo = np.quantile(Xtr_raw, 0.01, axis=0)
            hi = np.quantile(Xtr_raw, 0.99, axis=0)
            n_changed = int(np.sum(lo < hi))
            clipped_before = 0
            total_vals = 0
            for s in ["train", "val", "test"]:
                X = splits_s[s]["X"]
                clipped_before += int(np.sum((X < lo) | (X > hi)))
                total_vals += X.size
                splits_s[s]["X"] = np.clip(X, lo, hi)
            frac_clipped = float(clipped_before / total_vals)
        rec, _ = run_fit(
            primary_model, primary_seed, cfg, splits_s, cols,
            experiment="E7_robust", feature_group=primary_group, balanced=True,
            oversample=False, tune_threshold=True, imbalance_strategy="balanced_val_f1",
            label_name="label_q95",
        )
        robust_rows.append({
            "scenario": scenario, "model": primary_model, "feature_group": primary_group,
            "seed": primary_seed, "threshold": rec["threshold"],
            "test_accuracy": rec["test_accuracy"], "test_precision": rec["test_precision"],
            "test_recall": rec["test_recall"], "test_f1": rec["test_f1"],
            "test_roc_auc": rec["test_roc_auc"], "test_pr_auc": rec["test_pr_auc"],
            "val_pr_auc": rec["val_pr_auc"], "val_f1": rec["val_f1"],
            "n_features_winsorized": n_changed, "fraction_values_clipped": round(frac_clipped, 6),
            "clipping_rule": "none" if scenario == "raw" else "train-only 1st/99th percentile clipping",
        })
    robust = pd.DataFrame(robust_rows)
    write_csv(robust, "results/outlier_robustness.csv")
    raw_pr = float(robust.loc[robust["scenario"] == "raw", "test_pr_auc"].iloc[0])
    diff = abs(raw_pr - float(primary_e1["test_pr_auc"]))
    print(f"原始场景复现 E1 主配置测试 PR-AUC 差异 = {diff:.2e}")
    print(robust[["scenario", "threshold", "test_f1", "test_recall", "test_pr_auc", "fraction_values_clipped"]].round(3).to_string(index=False))
    elapsed = time.perf_counter() - t0
    summary = {
        "primary_model": primary_model, "primary_group": primary_group, "seed": primary_seed,
        "threshold": threshold, "n_features": len(cols),
        "duration_sec": round(elapsed, 2),
        "top_features": imp.head(10)[["feature", "description_cn", "importance_mean"]].to_dict(orient="records"),
        "station_season_rows": int(len(group_perf)),
        "boot_ci_rows": int(len(boot_df)),
        "raw_reproduction_pr_auc_diff": diff,
    }
    _update_log(cfg, "E7", summary)
    print(f"E7 用时 {elapsed:.1f}s。")
    return summary


def main() -> None:
    t_start = time.perf_counter()
    cfg = load_config()
    df = load_modeling_data(cfg)
    groups = feature_groups()
    seeds = [int(s) for s in cfg["models"]["seeds"]]
    required_files = ["results/model_comparison.csv", "results/feature_comparison.csv",
                      "results/confusion_matrix.csv", "results/predictions_test.csv",
                      "results/best_config.json"]
    missing = [f for f in required_files if not rel_path(f).exists()]
    if missing:
        raise FileNotFoundError(f"缺少 05 输出: {missing}；请先运行 05_train_models.py")
    e1_runs = pd.read_csv(rel_path("results/model_comparison.csv"), encoding="utf-8-sig")
    e1_fc = pd.read_csv(rel_path("results/feature_comparison.csv"), encoding="utf-8-sig")
    preds = pd.read_csv(rel_path("results/predictions_test.csv"), encoding="utf-8-sig")
    import json
    with open(rel_path("results/best_config.json"), "r", encoding="utf-8") as f:
        best_config = json.load(f)
    print_header("06 高维特征与误差分析（E2–E7）")
    print(f"主配置（来自验证集 PR-AUC 选择）: {best_config['model_label']} + {best_config['feature_group']} "
          f"| seed={best_config['analysis_seed']} | val PR-AUC={best_config['val_pr_auc_mean']:.3f} | "
          f"test PR-AUC={best_config['test_pr_auc_mean']:.3f}")
    t_e2 = time.perf_counter()
    run_e2_feature_selection(cfg, df, groups, seeds, e1_fc)
    t_e3 = time.perf_counter()
    run_e3_pca(cfg, df, groups, seeds, e1_runs)
    t_e4 = time.perf_counter()
    run_e4_imbalance(cfg, df, groups, seeds, e1_runs)
    t_e5 = time.perf_counter()
    run_e5_threshold_sensitivity(cfg, df, groups, seeds)
    t_e6 = time.perf_counter()
    run_e6_cv(cfg, df, groups)
    t_e7 = time.perf_counter()
    run_e7_interpretation(cfg, df, groups, e1_runs, e1_fc, preds, best_config, seeds)
    elapsed = time.perf_counter() - t_start
    save_experiment_log(cfg, {
        "E2_E7_duration_sec": round(elapsed, 2),
        "E2_E7_stage_sec": {
            "E2": round(t_e3 - t_e2, 2), "E3": round(t_e4 - t_e3, 2),
            "E4": round(t_e5 - t_e4, 2), "E5": round(t_e6 - t_e5, 2),
            "E6": round(t_e7 - t_e6, 2), "E7": round(elapsed - (t_e7 - t_start), 2),
        },
        "finished_at_utc": utc_now(),
        "all_key_results_generated": True,
    })
    print("\n" + "=" * 78)
    print(f"06 全部补充实验完成，用时 {elapsed:.1f}s。")
    print("=" * 78)
    print_saved([
        "results/feature_selection_comparison.csv", "results/pca_comparison.csv",
        "results/pca_variance.csv", "results/imbalance_comparison.csv",
        "results/threshold_sensitivity.csv", "results/cv_results.csv", "results/cv_summary.csv",
        "results/feature_importance.csv", "results/station_season_performance.csv",
        "results/bootstrap_ci.csv", "results/outlier_robustness.csv",
        "results/selected_features_top20.csv", "results/experiment_log.json",
    ])


if __name__ == "__main__":
    main()
