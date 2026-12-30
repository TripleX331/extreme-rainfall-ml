"""E2–E6 高维特征、降维、不平衡、阈值敏感性与时间序列 CV 的结果审计。"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT
from common import MODEL_ORDER
from features import F3_FEATURES, feature_groups

METRIC_COLS = ["test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc", "test_pr_auc"]


@lru_cache(maxsize=None)
def res(name: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "results" / name, encoding="utf-8-sig")


def res_json(name: str) -> dict:
    with open(ROOT / "results" / name, "r", encoding="utf-8") as f:
        return json.load(f)


def test_e2_feature_selection_schema_and_full_feature_consistency():
    fs = res("feature_selection_comparison.csv")
    runs = res("feature_selection_runs.csv")
    fc = res("feature_comparison.csv")
    top20 = res("selected_features_top20.csv")
    by_k = res("selected_features_by_k.csv")
    assert len(fs) == 16
    assert set(fs["model"]) == set(MODEL_ORDER)
    assert set(fs["k"]) == {10, 20, 30, 56}
    assert (fs["n_seeds"] == 5).all()
    assert fs.groupby(["model", "k"]).size().eq(1).all()
    for _, row in fs.iterrows():
        assert row["n_features"] == min(int(row["k"]), 56)
        assert row["selection_method"] == ("all_features" if int(row["k"]) == 56 else "f_classif")
        for c in METRIC_COLS + ["val_pr_auc", "val_f1", "train_f1", "train_pr_auc"]:
            assert np.isfinite(row[f"{c}_mean"]), (row["model"], row["k"], c)
            assert 0 <= row[f"{c}_mean"] <= 1, (row["model"], row["k"], c)
        assert row["test_pr_auc_mean"] >= 0.1, "测试 PR-AUC 即使弱模型也不应接近随机基线"
    # 逐次运行表
    assert len(runs) == 80
    assert set(runs["model"]) == set(MODEL_ORDER)
    assert set(runs["k"]) == {10, 20, 30, 56}
    assert sorted(runs["seed"].unique().tolist()) == [7, 42, 123, 2024, 2025]
    assert runs.groupby(["model", "k"]).size().eq(5).all()
    assert (runs["n_train"] == 7650).all() and (runs["n_val"] == 1638).all() and (runs["n_test"] == 1647).all()
    assert runs["test_pr_auc"].between(0, 1).all() and runs["test_f1"].between(0, 1).all()
    assert runs["threshold"].between(0.02, 0.98).all()
    # 与汇总表核对
    for (model, k), g in runs.groupby(["model", "k"]):
        row = fs[(fs["model"] == model) & (fs["k"] == k)].iloc[0]
        assert row["test_pr_auc_mean"] == pytest.approx(g["test_pr_auc"].mean(), abs=1e-6)
        assert row["test_pr_auc_std"] == pytest.approx(g["test_pr_auc"].std(ddof=1), abs=1e-6)
        assert row["test_f1_mean"] == pytest.approx(g["test_f1"].mean(), abs=1e-6)
        assert row["test_recall_mean"] == pytest.approx(g["test_recall"].mean(), abs=1e-6)
    # k=56 应复现 E1 F3 全特征结果（相同协议、相同种子）
    fs_all = fs[fs["k"] == 56].set_index("model")
    e1_f3 = fc[fc["feature_group"] == "F3"].set_index("model")
    for m in MODEL_ORDER:
        for metric in ["test_pr_auc", "test_f1", "test_recall", "test_roc_auc", "val_pr_auc"]:
            assert fs_all.loc[m, f"{metric}_mean"] == pytest.approx(e1_f3.loc[m, f"{metric}_mean"], abs=1e-5), (m, metric)
            assert fs_all.loc[m, f"{metric}_std"] == pytest.approx(e1_f3.loc[m, f"{metric}_std"], abs=1e-5), (m, metric)
    # 被选特征清单
    assert len(top20) == 20
    assert top20["rank"].tolist() == list(range(1, 21))
    assert top20["f_score"].is_monotonic_decreasing
    assert top20["p_value"].notna().all()
    assert len(by_k) == 10 + 20 + 30
    for k in [10, 20]:
        sub = by_k[by_k["k"] == k].sort_values("rank")
        assert len(sub) == k
        assert sub["feature"].tolist() == top20["feature"].head(k).tolist(), k
    sub30 = by_k[by_k["k"] == 30].sort_values("rank")
    assert len(sub30) == 30 and sub30["feature"].nunique() == 30
    assert set(top20["feature"]).issubset(set(sub30["feature"]))
    assert sub30["f_score"].is_monotonic_decreasing


def test_feature_rank_diagnostics_and_pca_rank(model_df):
    """F3 精确线性依赖诊断：秩=43、零空间=13、后 13 个 PCA 特征值≈0，独立 SVD 复算。"""
    fr = res_json("feature_rank.json")
    assert fr["n_features"] == 56 and fr["n_train_rows"] == 7650
    assert fr["standardized_train_rank"] == 43
    assert fr["nullity"] == 13
    assert fr["exact_linear_dependencies_count"] == 13
    assert len(fr["exact_linear_dependencies"]) == 13
    assert max(fr["dependency_max_abs_residuals"].values()) < 1e-10
    near_zero = [v for v in fr["near_zero_singular_values_tail"] if v < 1e-10]
    assert len(near_zero) == 13
    assert any("precip_mean3 = precip_sum3 / 3" in d for d in fr["exact_linear_dependencies"])
    # 独立 SVD 复算：仅用训练集 F3 标准化矩阵
    train = model_df[model_df["split"] == "train"]
    X = train[F3_FEATURES].to_numpy(dtype=float)
    Xs = (X - X.mean(axis=0)) / X.std(axis=0, ddof=0)
    s = np.linalg.svd(Xs, compute_uv=False)
    rank = int((s > 1e-8).sum())
    assert rank == 43, f"独立 SVD 训练矩阵秩={rank}，期望 43"
    assert int((s < 1e-10).sum()) == 13, "独立 SVD 应有 13 个近零奇异值"
    # PCA 方差表的尾部平台与有效秩一致
    var = res("pca_variance.csv")
    assert int((var["explained_variance_ratio"] <= 1e-10).sum()) == 13
    assert int((var["explained_variance_ratio"] > 1e-10).sum()) == 43
    # 第 43 个成分仍有极小但非零方差（累计≈1）；第 44–56 个成分方差为 0。
    # CSV 保留 6 位小数，故累计方差在 42/43 处都显示 1.000000，应与特征值诊断结合解读。
    assert var.loc[var["component"] == 42, "cumulative_explained_variance"].iloc[0] < 1.0
    assert var.loc[var["component"] == 43, "cumulative_explained_variance"].iloc[0] == pytest.approx(1.0, abs=1e-6)
    assert int((var["explained_variance"] <= 1e-12).sum()) == 13
    # experiment_log/E3 诊断字段一致
    log = res_json("experiment_log.json")
    e3 = log["sections"]["E3"]
    assert e3["feature_rank"] == 43 and e3["feature_nullity"] == 13
    assert e3["exact_linear_dependencies_count"] == 13
    assert e3["n_components_for_95pct"] == 19
    assert e3["cumulative_variance_for_95pct"] == pytest.approx(0.9502306, abs=1e-6)


def test_e3_pca_schema_and_none_consistency():
    var = res("pca_variance.csv")
    comp = res("pca_comparison.csv")
    runs = res("pca_runs.csv")
    fc = res("feature_comparison.csv")
    assert len(var) == 56
    assert len(comp) == 20
    assert set(comp["pca_setting"]) == {"none", "pca_95", "pca_10", "pca_20", "pca_30"}
    assert set(comp["model"]) == set(MODEL_ORDER)
    assert comp.groupby(["model", "pca_setting"]).size().eq(1).all()
    assert (comp["n_seeds"] == 5).all()
    assert len(runs) == 80
    assert set(runs["pca_setting"]) == {"pca_95", "pca_10", "pca_20", "pca_30"}
    assert runs.groupby(["model", "pca_setting"]).size().eq(5).all()
    cum = var["cumulative_explained_variance"].to_numpy()
    n95 = int(np.searchsorted(cum, 0.95) + 1)
    # PCA 运行表的保留成分数与累计方差
    for setting, n_expected in [("pca_10", 10), ("pca_20", 20), ("pca_30", 30), ("pca_95", n95)]:
        sub = runs[runs["pca_setting"] == setting]
        assert (sub["n_components"] == n_expected).all(), setting
        assert np.allclose(sub["cumulative_explained_variance"].to_numpy(), cum[n_expected - 1], atol=1e-8), setting
    # 比较表字段
    for setting, n_expected in [("pca_10", 10), ("pca_20", 20), ("pca_30", 30), ("pca_95", n95)]:
        sub = comp[comp["pca_setting"] == setting]
        assert (sub["n_components"] == n_expected).all(), setting
        assert np.allclose(sub["cumulative_explained_variance"].to_numpy(), cum[n_expected - 1], atol=2e-6)
        if setting == "pca_95":
            assert (sub["cumulative_explained_variance"] >= 0.95).all()
            if n95 > 1:
                assert (cum[n95 - 2] < 0.95)
    none = comp[comp["pca_setting"] == "none"].set_index("model")
    assert (none["n_components"] == 56).all() and (none["cumulative_explained_variance"] == 1.0).all()
    e1_f3 = fc[fc["feature_group"] == "F3"].set_index("model")
    for m in MODEL_ORDER:
        for metric in ["test_pr_auc", "test_f1", "val_pr_auc", "test_recall"]:
            assert none.loc[m, f"{metric}_mean"] == pytest.approx(e1_f3.loc[m, f"{metric}_mean"], abs=1e-5), (m, metric)
    for c in METRIC_COLS + ["val_pr_auc"]:
        assert comp[f"{c}_mean"].between(0, 1).all(), c
        assert comp[f"{c}_std"].notna().all(), c
    assert runs["threshold"].between(0.02, 0.98).all()
    # PCA 后各模型测试指标应与汇总一致
    for (model, setting), g in runs.groupby(["model", "pca_setting"]):
        row = comp[(comp["model"] == model) & (comp["pca_setting"] == setting)].iloc[0]
        assert row["test_pr_auc_mean"] == pytest.approx(g["test_pr_auc"].mean(), abs=1e-6)
        assert row["test_f1_mean"] == pytest.approx(g["test_f1"].mean(), abs=1e-6)
        assert row["test_recall_mean"] == pytest.approx(g["test_recall"].mean(), abs=1e-6)


def test_e4_imbalance_schema_counts_and_consistency():
    comp = res("imbalance_comparison.csv")
    runs = res("imbalance_runs.csv")
    fc = res("feature_comparison.csv")
    strategies = ["none_0.5", "balanced_0.5", "balanced_val_f1", "oversample_0.5", "oversample_val_f1"]
    assert len(comp) == 20
    assert set(comp["model"]) == set(MODEL_ORDER)
    assert list(dict.fromkeys(comp["strategy"])) == strategies
    assert comp.groupby(["model", "strategy"]).size().eq(1).all()
    assert (comp["n_seeds"] == 5).all()
    assert len(runs) == 100
    assert runs.groupby(["model", "strategy"]).size().eq(5).all()
    rule_map = {"none_0.5": "fixed_0.5", "balanced_0.5": "fixed_0.5", "balanced_val_f1": "val_f1",
                "oversample_0.5": "fixed_0.5", "oversample_val_f1": "val_f1"}
    assert runs.groupby("strategy")["threshold_rule"].nunique().eq(1).all()
    for s, rule in rule_map.items():
        sub = runs[runs["strategy"] == s]
        row = comp[comp["strategy"] == s].iloc[0]
        assert (sub["threshold_rule"] == rule).all(), s
        assert row["threshold_rule"] == rule
        if rule == "fixed_0.5":
            assert np.allclose(sub["threshold"], 0.5, atol=1e-12), s
            assert row["threshold_mean"] == pytest.approx(0.5, abs=1e-12)
        else:
            assert sub["threshold"].between(0.02, 0.98).all()
    # 过采样只在训练集：采样后正例数=训练负例数 7262；其余策略保持 388
    n_neg = 7650 - 388
    for s in ["oversample_0.5", "oversample_val_f1"]:
        assert (runs[runs["strategy"] == s]["train_positives_after_sampling"] == n_neg).all(), s
        assert comp[comp["strategy"] == s]["train_positives_after_sampling_mean"].eq(n_neg).all(), s
    for s in ["none_0.5", "balanced_0.5", "balanced_val_f1"]:
        assert (runs[runs["strategy"] == s]["train_positives_after_sampling"] == 388).all(), s
    # 所有策略均不改变验证/测试样本量与正例数
    assert (runs["n_train"] == 7650).all() and (runs["n_val"] == 1638).all() and (runs["n_test"] == 1647).all()
    assert (runs["n_train_pos"] == 388).all() and (runs["n_val_pos"] == 99).all() and (runs["n_test_pos"] == 101).all()
    # balanced_val_f1 应复现 E1 F3 的测试指标
    e1_f3 = fc[fc["feature_group"] == "F3"].set_index("model")
    bal = comp[comp["strategy"] == "balanced_val_f1"].set_index("model")
    for m in MODEL_ORDER:
        for metric in ["test_pr_auc", "test_f1", "test_recall", "test_precision", "test_roc_auc"]:
            assert bal.loc[m, f"{metric}_mean"] == pytest.approx(e1_f3.loc[m, f"{metric}_mean"], abs=1e-5), (m, metric)
            assert bal.loc[m, f"{metric}_std"] == pytest.approx(e1_f3.loc[m, f"{metric}_std"], abs=1e-5), (m, metric)
    # 汇总表与逐次表一致
    for (m, s), g in runs.groupby(["model", "strategy"]):
        row = comp[(comp["model"] == m) & (comp["strategy"] == s)].iloc[0]
        for metric in ["test_pr_auc", "test_f1", "test_recall", "test_precision", "test_roc_auc", "test_accuracy"]:
            assert row[f"{metric}_mean"] == pytest.approx(g[metric].mean(), abs=1e-6), (m, s, metric)
    # 过采样模型无类别权重、验证 F1 调阈值策略有效
    over = comp[comp["strategy"].isin(["oversample_0.5", "oversample_val_f1"])]
    assert over["test_pr_auc_mean"].between(0, 1).all()
    # 至少有一个策略的测试 F1 与 balanced_val_f1 不同（否则实验无意义）
    assert comp.pivot(index="model", columns="strategy", values="test_f1_mean").nunique(axis=1).max() > 1


def test_e5_threshold_sensitivity_counts_and_q95_consistency(model_df):
    ts = res("threshold_sensitivity.csv")
    runs = res("threshold_sensitivity_runs.csv")
    fc = res("feature_comparison.csv")
    assert len(ts) == 12
    assert set(ts["label_name"]) == {"q90", "q95", "q99"}
    assert set(ts["model"]) == set(MODEL_ORDER)
    assert ts.groupby(["label_name", "model"]).size().eq(1).all()
    assert (ts["n_seeds"] == 5).all()
    assert len(runs) == 60
    assert runs.groupby(["label_name", "model"]).size().eq(5).all()
    label_col_map = {"q90": "label_q90", "q95": "label", "q99": "label_q99"}
    for label_name, col in label_col_map.items():
        sub = ts[ts["label_name"] == label_name]
        expected = model_df.groupby("split")[col].agg(["sum", "size"])
        n_train, n_val, n_test = int(expected.loc["train", "sum"]), int(expected.loc["val", "sum"]), int(expected.loc["test", "sum"])
        assert (sub["n_train_pos"] == n_train).all() and (sub["n_val_pos"] == n_val).all() and (sub["n_test_pos"] == n_test).all()
        assert np.allclose(sub["train_extreme_rate"], n_train / 7650, atol=1e-6)
        assert np.allclose(sub["val_extreme_rate"], n_val / 1638, atol=1e-6)
        assert np.allclose(sub["test_extreme_rate"], n_test / 1647, atol=1e-6)
        # 与逐次运行表的正例数一致
        rsub = runs[runs["label_name"] == label_name]
        assert (rsub["n_train_pos"] == n_train).all() and (rsub["n_val_pos"] == n_val).all() and (rsub["n_test_pos"] == n_test).all()
    counts = ts.drop_duplicates("label_name").set_index("label_name")[["n_train_pos", "n_val_pos", "n_test_pos"]]
    assert counts.loc["q90"].sum() > counts.loc["q95"].sum() > counts.loc["q99"].sum()
    assert counts.loc["q99", "n_test_pos"] >= 10, "q99 测试正例过少会使指标极不稳定，报告需说明"
    # q95 情景应复现 E1 F3（相同协议与种子）
    e1_f3 = fc[fc["feature_group"] == "F3"].set_index("model")
    q95 = ts[ts["label_name"] == "q95"].set_index("model")
    for m in MODEL_ORDER:
        for metric in ["test_pr_auc", "test_f1", "test_recall", "test_precision", "test_roc_auc", "val_pr_auc"]:
            assert q95.loc[m, f"{metric}_mean"] == pytest.approx(e1_f3.loc[m, f"{metric}_mean"], abs=1e-5), (m, metric)
    assert ts["threshold_mean"].between(0.02, 0.98).all()
    for c in ["test_pr_auc", "test_f1", "test_recall", "test_precision", "test_roc_auc"]:
        assert ts[f"{c}_mean"].between(0, 1).all(), c
    # q99 的训练正例少：报告需谨慎说明估计方差
    assert counts.loc["q99", "n_train_pos"] < counts.loc["q95", "n_train_pos"] / 2


def test_e6_cv_schema_temporal_integrity_and_summary(model_df):
    cv = res("cv_results.csv")
    summ = res("cv_summary.csv")
    fold_sum = res("cv_fold_summary.csv")
    assert len(cv) == 48
    assert len(summ) == 4
    assert len(fold_sum) == 16
    assert set(cv["model"]) == set(MODEL_ORDER)
    assert sorted(cv["val_year"].unique().tolist()) == [2017, 2018, 2019, 2020]
    assert sorted(cv["seed"].unique().tolist()) == sorted([42, 2024, 7])
    assert cv.groupby(["val_year", "model"]).size().eq(3).all()
    assert cv.groupby(["val_year", "model"]).size().sum() == 48
    assert (cv["train_end"] < cv["val_start"]).all(), "CV 训练期必须严格早于验证期"
    assert (cv["val_start"] <= cv["val_end"]).all()
    assert cv["val_end"].max() <= "2020-12-31", "CV 不得使用训练期之后（验证/测试）的数据"
    assert cv["train_start"].min() == "2014-01-08"
    assert cv["val_year"].astype(str).eq(cv["val_start"].str[:4]).all()
    # 每个折叠的训练/验证规模与正例数均应与建模集训练部分吻合
    pool = model_df[model_df["split"] == "train"].copy()
    pool["year"] = pool["date"].dt.year
    for val_year in [2017, 2018, 2019, 2020]:
        tr = pool[pool["year"] < val_year]
        va = pool[pool["year"] == val_year]
        sub = cv[cv["val_year"] == val_year]
        assert (sub["n_train"] == len(tr)).all() and (sub["n_val"] == len(va)).all()
        assert (sub["val_positives"] == int(va["label"].sum())).all()
        assert (sub["train_start"] == str(tr["date"].min().date())).all()
        assert (sub["train_end"] == str(tr["date"].max().date())).all()
        assert (sub["val_start"] == str(va["date"].min().date())).all()
        assert (sub["val_end"] == str(va["date"].max().date())).all()
        # 折叠 1 训练 2014–2016；扩展窗口训练天数严格增加
        assert (sub["fold"] == {2017: 1, 2018: 2, 2019: 3, 2020: 4}[val_year]).all()
    assert cv.groupby("fold")["n_train"].nunique().eq(1).all()
    assert cv.groupby("fold")["n_train"].first().is_monotonic_increasing
    # 指标范围与汇总一致
    for c in ["pr_auc", "roc_auc", "f1_05", "accuracy_05", "precision_05", "recall_05"]:
        assert cv[c].between(0, 1).all(), c
    for m, g in cv.groupby("model"):
        row = summ[summ["model"] == m].iloc[0]
        # n_folds/n_runs 记录的是整个 E6 的折数(4)与总运行数(48)，不是单模型运行数
        assert int(row["n_folds"]) == 4 and int(row["n_runs"]) == 48
        for c in ["pr_auc", "roc_auc", "f1_05", "accuracy_05", "precision_05", "recall_05"]:
            assert row[f"{c}_mean"] == pytest.approx(g[c].mean(), abs=1e-6), (m, c)
            assert row[f"{c}_std"] == pytest.approx(g[c].std(ddof=1), abs=1e-6), (m, c)
    # 逐折汇总结构
    assert set(fold_sum["val_year"]) == {2017, 2018, 2019, 2020}
    assert len(fold_sum) == 16
    for (fold, year, m), g in cv.groupby(["fold", "val_year", "model"]):
        row = fold_sum[(fold_sum["fold"] == fold) & (fold_sum["model"] == m)].iloc[0]
        assert row["pr_auc_mean"] == pytest.approx(g["pr_auc"].mean(), abs=1e-6)
        assert row["pr_auc_std"] == pytest.approx(g["pr_auc"].std(ddof=1), abs=1e-6)
