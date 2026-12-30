"""05_train_models.py — 实验 1：四种模型 × 三组特征的重复时间序列实验。

采用时间序列划分（train 2014–2020 / val 2021–2022H1 / test 2022H2–2023）。
主设置：类别权重 balanced；验证集 F1 最优阈值；测试集仅用于最终评价。
输出：results/model_comparison.csv, feature_comparison.csv, confusion_matrix.csv,
      predictions_test.csv, best_config.json, experiment_log.json。
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from common import (MODEL_LABELS, MODEL_ORDER, load_config, print_header, print_saved,
                    rel_path, save_json, write_csv)
from features import feature_groups
from modeling_utils import (METRIC_KEYS, aggregate_runs, build_splits, load_modeling_data,
                            model_order_key, run_fit, save_experiment_log, utc_now)

FEATURE_GROUP_ORDER = ["F1", "F2", "F3"]


def main() -> None:
    t_start = time.perf_counter()
    cfg = load_config()
    df = load_modeling_data(cfg)
    seeds = [int(s) for s in cfg["models"]["seeds"]]
    groups = feature_groups()
    print_header("05 主实验 E1：4 模型 × 3 特征组 × 5 seeds（时间序列划分）")
    n_train = int((df["split"] == "train").sum())
    n_val = int((df["split"] == "val").sum())
    n_test = int((df["split"] == "test").sum())
    print(f"数据: {cfg['data']['modeling_file']} | rows={len(df)} | train={n_train}, val={n_val}, test={n_test}")
    print(f"特征组: F1={len(groups['F1'])}, F2={len(groups['F2'])}, F3={len(groups['F3'])} | seeds={seeds}")
    print("测试集仅用于最终评价；阈值只在验证集上按 F1 网格搜索选择。")
    records: list[dict[str, Any]] = []
    pred_frames: list[pd.DataFrame] = []
    total = len(MODEL_ORDER) * len(FEATURE_GROUP_ORDER) * len(seeds)
    k = 0
    for group in FEATURE_GROUP_ORDER:
        cols = groups[group]
        splits = build_splits(df, cols, label_col="label")
        for model_key in MODEL_ORDER:
            for seed in seeds:
                rec, out = run_fit(
                    model_key, seed, cfg, splits, cols,
                    experiment="E1", feature_group=group,
                    balanced=True, oversample=False, tune_threshold=True,
                    imbalance_strategy="balanced_val_f1", label_name="label_q95",
                    collect_test_predictions=True,
                )
                records.append(rec)
                pred_frames.append(out["test_pred"])
                k += 1
                print(f"[E1 {k:02d}/{total}] {MODEL_LABELS[model_key]:4s} {group} seed={seed:4d} | "
                      f"thr={rec['threshold']:.2f} | val PR-AUC={rec['val_pr_auc']:.3f} | "
                      f"test PR-AUC={rec['test_pr_auc']:.3f} F1={rec['test_f1']:.3f} "
                      f"Recall={rec['test_recall']:.3f} | fit={rec['train_time_sec']:.2f}s",
                      flush=True)
    runs = pd.DataFrame(records)
    preds = pd.concat(pred_frames, ignore_index=True)
    # ---------- 保存逐次结果 ----------
    front_cols = [
        "run_id", "experiment", "model", "model_label", "feature_group", "feature_count",
        "dim_reduction", "selection", "imbalance_strategy", "seed", "threshold", "train_time_sec",
        "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
        "balanced_accuracy", "fnr", "fpr", "specificity",
        "test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc", "test_pr_auc",
        "test_balanced_accuracy", "test_fnr", "test_fpr", "test_specificity",
        "test_f1_default", "test_recall_default", "test_precision_default", "test_accuracy_default",
        "test_tn", "test_fp", "test_fn", "test_tp",
        "val_accuracy", "val_precision", "val_recall", "val_f1", "val_roc_auc", "val_pr_auc",
        "val_balanced_accuracy", "val_fnr", "val_fpr", "val_specificity",
        "train_accuracy", "train_precision", "train_recall", "train_f1", "train_roc_auc", "train_pr_auc",
        "train_balanced_accuracy", "train_fnr", "train_fpr", "train_specificity",
        "train_test_f1_gap", "train_test_pr_auc_gap",
        "n_train", "n_val", "n_test", "n_train_pos", "n_val_pos", "n_test_pos",
        "predict_time_sec", "n_components", "cumulative_explained_variance",
        "selection_k", "label_name", "train_positives_after_sampling",
    ]
    remaining = [c for c in runs.columns if c not in front_cols]
    runs = runs[front_cols + remaining]
    write_csv(runs, "results/model_comparison.csv")
    pred_cols = ["model", "feature_group", "seed", "date", "station_id", "station",
                 "y_true", "y_prob", "y_pred", "threshold", "split"]
    preds = preds[pred_cols].sort_values(["model", "feature_group", "seed", "date", "station_id"]).reset_index(drop=True)
    write_csv(preds, "results/predictions_test.csv")
    # ---------- 混淆矩阵 ----------
    cm = pd.DataFrame({
        "model": runs["model"], "model_label": runs["model_label"],
        "feature_group": runs["feature_group"], "seed": runs["seed"],
        "threshold": runs["threshold"],
        "tn": runs["test_tn"], "fp": runs["test_fp"], "fn": runs["test_fn"], "tp": runs["test_tp"],
        "recall": runs["test_recall"], "precision": runs["test_precision"], "f1": runs["test_f1"],
        "false_negative_rate": runs["test_fnr"], "false_positive_rate": runs["test_fpr"],
        "specificity": runs["test_specificity"],
    })
    write_csv(cm, "results/confusion_matrix.csv")
    # ---------- 特征组聚合 ----------
    metric_cols = [f"{split}_{m}" for split in ["train", "val", "test"] for m in METRIC_KEYS]
    feature_comp = aggregate_runs(
        runs, ["model", "model_label", "feature_group", "feature_count"], metric_cols,
        extra_mean_cols=["train_test_f1_gap", "train_test_pr_auc_gap", "train_time_sec", "threshold"],
    )
    feature_comp["overfit_f1_gap_mean"] = feature_comp["train_test_f1_gap_mean"]
    feature_comp["overfit_pr_auc_gap_mean"] = feature_comp["train_test_pr_auc_gap_mean"]
    # 重复实验的最佳/最差结果（跨 5 个种子）：满足“均值、标准差、最好、最差”的记录要求
    for metric in ["test_pr_auc", "test_f1", "test_recall", "test_precision", "test_roc_auc"]:
        mm = runs.groupby(["model", "feature_group"])[metric].agg(["min", "max"]).reset_index()
        mm.columns = ["model", "feature_group", f"{metric}_min", f"{metric}_max"]
        feature_comp = feature_comp.merge(mm, on=["model", "feature_group"], how="left", validate="one_to_one")
    feature_comp["_model_order"] = feature_comp["model"].map(model_order_key)
    feature_comp["_group_order"] = feature_comp["feature_group"].map({"F1": 0, "F2": 1, "F3": 2})
    feature_comp = feature_comp.sort_values(["_group_order", "_model_order"]).drop(columns=["_model_order", "_group_order"]).reset_index(drop=True)
    write_csv(feature_comp, "results/feature_comparison.csv")
    # ---------- 主配置选择：仅验证集 PR-AUC ----------
    best = feature_comp.copy()
    best["_model_order"] = best["model"].map(model_order_key)
    best = best.sort_values(["val_pr_auc_mean", "feature_count", "_model_order"], ascending=[False, True, True]).reset_index(drop=True)
    b = best.iloc[0]
    best_config = {
        "selection_metric": "val_pr_auc_mean",
        "selection_rule": "max mean validation PR-AUC across 5 seeds; ties -> fewer features -> model order (LR, RF, SVM, XGB); test set never used",
        "model": str(b["model"]), "model_label": str(b["model_label"]),
        "feature_group": str(b["feature_group"]), "feature_count": int(b["feature_count"]),
        "analysis_seed": int(cfg["models"]["primary_seed"]),
        "val_pr_auc_mean": float(b["val_pr_auc_mean"]), "val_pr_auc_std": float(b["val_pr_auc_std"]),
        "val_f1_mean": float(b["val_f1_mean"]), "val_f1_std": float(b["val_f1_std"]),
        "test_pr_auc_mean": float(b["test_pr_auc_mean"]), "test_pr_auc_std": float(b["test_pr_auc_std"]),
        "test_f1_mean": float(b["test_f1_mean"]), "test_f1_std": float(b["test_f1_std"]),
        "test_recall_mean": float(b["test_recall_mean"]), "test_recall_std": float(b["test_recall_std"]),
        "test_precision_mean": float(b["test_precision_mean"]), "test_precision_std": float(b["test_precision_std"]),
        "test_roc_auc_mean": float(b["test_roc_auc_mean"]), "test_roc_auc_std": float(b["test_roc_auc_std"]),
        "test_accuracy_mean": float(b["test_accuracy_mean"]), "test_accuracy_std": float(b["test_accuracy_std"]),
        "overfit_f1_gap_mean": float(b["overfit_f1_gap_mean"]),
        "selection_uses_test": False,
        "selected_at_utc": utc_now(),
    }
    save_json(best_config, "results/best_config.json")
    elapsed = time.perf_counter() - t_start
    save_experiment_log(cfg, {
        "sections": {"E1": {
            "name": "模型 × 特征组",
            "runs": int(len(runs)),
            "duration_sec": round(elapsed, 2),
            "setting": "balanced + validation-F1 threshold; 5 seeds; temporal split",
            "selection": "max mean validation PR-AUC (no test use)",
            "best_config": best_config,
        }},
        "E1_duration_sec": round(elapsed, 2),
    })
    # ---------- 终端摘要 ----------
    print("\n" + "=" * 78)
    print("E1 汇总（测试集，5 seeds 均值；阈值由验证集选择）")
    print("=" * 78)
    for metric, label in [("test_pr_auc_mean", "PR-AUC"), ("test_f1_mean", "F1"), ("test_recall_mean", "Recall"), ("val_pr_auc_mean", "Val PR-AUC")]:
        piv = feature_comp.pivot(index="model", columns="feature_group", values=metric).reindex(MODEL_ORDER)[FEATURE_GROUP_ORDER]
        print(f"\n{label}:")
        print(piv.round(3).to_string())
    print(f"\n主配置（验证集 PR-AUC 最高）: {best_config['model_label']} + {best_config['feature_group']} | val PR-AUC={best_config['val_pr_auc_mean']:.3f}±{best_config['val_pr_auc_std']:.3f} | test PR-AUC={best_config['test_pr_auc_mean']:.3f}±{best_config['test_pr_auc_std']:.3f} | test F1={best_config['test_f1_mean']:.3f}")
    print(f"E1 用时 {elapsed:.1f}s；共 {len(runs)} 次拟合。")
    print_saved(["results/model_comparison.csv", "results/feature_comparison.csv",
                 "results/confusion_matrix.csv", "results/predictions_test.csv",
                 "results/best_config.json", "results/experiment_log.json"])


if __name__ == "__main__":
    main()
