"""独立复算：不调用项目建模工具，直接按协议用 scikit-learn 重训关键配置。

覆盖：主配置（E1）、特征选择 LR+Top20（E2）、PCA LR+20PC（E3）、
训练期 CV 的一个折叠（E6）、训练集 1%/99% 截断稳健性（E7）。
与 results/ 中保存的指标、预测概率和阈值对照，独立验证训练/调参/降维没有使用测试集。
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from conftest import ROOT
from common import MODEL_ORDER, load_config
from features import F3_FEATURES, feature_groups


@lru_cache(maxsize=None)
def res(name: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "results" / name, encoding="utf-8-sig")


def res_json(name: str) -> dict:
    with open(ROOT / "results" / name, "r", encoding="utf-8") as f:
        return json.load(f)


def metrics(y_true, y_prob, threshold: float) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def best_threshold_independent(y_true, y_prob) -> float:
    grid = np.round(np.arange(0.02, 0.981, 0.01), 2)
    f1s = np.array([f1_score(y_true, (y_prob >= t).astype(int), zero_division=0) for t in grid])
    max_f1 = f1s.max()
    cand = grid[np.isclose(f1s, max_f1, atol=1e-12, rtol=0.0)]
    return float(cand[np.argmin(np.abs(cand - 0.5))])


def make_independent_model(model_key: str, cfg: dict, seed: int, feature_cols: list[str],
                           selector_k: int | None = None, pca_components: int | None = None):
    """完全独立于 modeling_utils 的 Pipeline 构造（照 config 参数重写）。"""
    steps = []
    if model_key in ("logistic_regression", "svm") or pca_components is not None:
        steps.append(("scaler", StandardScaler()))
    if selector_k is not None and selector_k < len(feature_cols):
        steps.append(("selector", SelectKBest(score_func=f_classif, k=selector_k)))
    if pca_components is not None:
        steps.append(("pca", PCA(n_components=pca_components, random_state=seed)))
    mcfg = cfg["models"]
    if model_key == "logistic_regression":
        p = mcfg["logistic_regression"]
        clf = LogisticRegression(C=float(p["C"]), max_iter=int(p["max_iter"]), solver=str(p["solver"]),
                                 class_weight="balanced", random_state=seed)
    elif model_key == "random_forest":
        p = mcfg["random_forest"]
        clf = RandomForestClassifier(n_estimators=int(p["n_estimators"]),
                                     min_samples_leaf=int(p["min_samples_leaf"]),
                                     max_features=p["max_features"], class_weight="balanced_subsample",
                                     n_jobs=int(p.get("n_jobs", -1)), random_state=seed)
    elif model_key == "svm":
        p = mcfg["svm"]
        clf = SVC(C=float(p["C"]), kernel=str(p["kernel"]), gamma=p["gamma"],
                  probability=bool(p["probability"]), class_weight="balanced", random_state=seed)
    elif model_key == "xgboost":
        p = mcfg["xgboost"]
        clf = XGBClassifier(objective="binary:logistic", n_estimators=int(p["n_estimators"]),
                            learning_rate=float(p["learning_rate"]), max_depth=int(p["max_depth"]),
                            min_child_weight=float(p["min_child_weight"]), subsample=float(p["subsample"]),
                            colsample_bytree=float(p["colsample_bytree"]), reg_lambda=float(p["reg_lambda"]),
                            eval_metric=str(p["eval_metric"]), tree_method=str(p["tree_method"]),
                            n_jobs=int(p.get("n_jobs", -1)), random_state=seed, verbosity=0)
    else:
        raise ValueError(model_key)
    steps.append(("model", clf))
    return Pipeline(steps)


def split_xy(df: pd.DataFrame, cols: list[str], split: str):
    part = df[df["split"] == split].sort_values(["date", "station_id"]).reset_index(drop=True)
    return part[cols].to_numpy(float), part["label"].to_numpy(int), part


def test_primary_config_independent_refit(cfg, model_df):
    """独立重训主配置，复算验证集阈值与测试指标；测试集仅最终预测。"""
    best = res_json("best_config.json")
    mc = res("model_comparison.csv")
    pred = res("predictions_test.csv")
    model_key, group, seed = best["model"], best["feature_group"], int(best["analysis_seed"])
    cols = feature_groups()[group]
    Xtr, ytr, _ = split_xy(model_df, cols, "train")
    Xva, yva, _ = split_xy(model_df, cols, "val")
    Xte, yte, test_meta = split_xy(model_df, cols, "test")
    pipe = make_independent_model(model_key, cfg, seed, cols)
    if model_key == "xgboost":
        pipe.named_steps["model"].set_params(scale_pos_weight=float((ytr == 0).sum() / (ytr == 1).sum()))
    pipe.fit(Xtr, ytr)
    p_val = pipe.predict_proba(Xva)[:, 1]
    p_test = pipe.predict_proba(Xte)[:, 1]
    thr = best_threshold_independent(yva, p_val)
    m = metrics(yte, p_test, thr)
    row = mc[(mc["model"] == model_key) & (mc["feature_group"] == group) & (mc["seed"] == seed)].iloc[0]
    assert thr == pytest.approx(float(row["threshold"]), abs=1e-9), "独立复算阈值应与结果一致"
    for k in ["pr_auc", "roc_auc", "f1", "recall", "precision", "accuracy"]:
        assert m[k] == pytest.approx(float(row[f"test_{k}"]), abs=1e-6), k
    for k in ["tn", "fp", "fn", "tp"]:
        assert m[k] == int(row[f"test_{k}"])
    # 与保存的测试集概率逐行比对
    saved = pred[(pred["model"] == model_key) & (pred["feature_group"] == group) & (pred["seed"] == seed)].copy()
    saved["date"] = pd.to_datetime(saved["date"])
    merged = test_meta[["date", "station_id", "label"]].merge(
        saved[["date", "station_id", "y_prob", "threshold"]], on=["date", "station_id"], validate="one_to_one")
    assert len(merged) == len(saved) == 1647
    assert np.allclose(merged["y_prob"].to_numpy(), p_test, atol=1e-5), "独立重训测试概率与保存概率不一致"
    assert np.allclose(merged["threshold"].to_numpy(), np.full(len(merged), thr), atol=1e-12)
    # 主配置 5 seeds 均值 = model_comparison 对应 5 行均值
    sub5 = mc[(mc["model"] == model_key) & (mc["feature_group"] == group)]
    assert len(sub5) == 5
    for metric in ["pr_auc", "roc_auc", "f1", "recall", "precision", "accuracy"]:
        assert best[f"test_{metric}_mean"] == pytest.approx(sub5[f"test_{metric}"].mean(), abs=1e-6)
        assert best[f"test_{metric}_std"] == pytest.approx(sub5[f"test_{metric}"].std(ddof=1), abs=1e-6)
    assert best["val_pr_auc_mean"] == pytest.approx(sub5["val_pr_auc"].mean(), abs=1e-6)


def test_e2_feature_selection_independent_refit(cfg, model_df):
    """独立计算训练集 f_classif 排名，并重训 LR + Top20 复现 E2 指标。"""
    runs = res("feature_selection_runs.csv")
    top20 = res("selected_features_top20.csv")
    by_k = res("selected_features_by_k.csv")
    cols = F3_FEATURES
    Xtr, ytr, _ = split_xy(model_df, cols, "train")
    Xva, yva, _ = split_xy(model_df, cols, "val")
    Xte, yte, _ = split_xy(model_df, cols, "test")
    scores, pvalues = f_classif(Xtr, ytr)
    indep = pd.DataFrame({"feature": cols, "f_score": scores, "p_value": pvalues})
    indep = indep.sort_values("f_score", ascending=False).reset_index(drop=True)
    indep["rank"] = np.arange(1, len(indep) + 1)
    # 仅用训练集计算的排名与结果文件一致
    assert indep["feature"].head(20).tolist() == top20["feature"].tolist()
    assert np.allclose(indep["f_score"].head(20).to_numpy(), top20["f_score"].to_numpy(), rtol=1e-8, atol=1e-8)
    for k in [10, 20, 30]:
        expected = indep["feature"].head(k).tolist()
        got = by_k[by_k["k"] == k].sort_values("rank")["feature"].tolist()
        assert got == expected, k
    # 独立重训 LR + Top20
    pipe = make_independent_model("logistic_regression", cfg, 42, cols, selector_k=20)
    pipe.fit(Xtr, ytr)
    p_val = pipe.predict_proba(Xva)[:, 1]
    p_test = pipe.predict_proba(Xte)[:, 1]
    thr = best_threshold_independent(yva, p_val)
    m = metrics(yte, p_test, thr)
    row = runs[(runs["model"] == "logistic_regression") & (runs["k"] == 20) & (runs["seed"] == 42)].iloc[0]
    assert thr == pytest.approx(float(row["threshold"]), abs=1e-9)
    for k in ["pr_auc", "roc_auc", "f1", "recall", "precision", "accuracy"]:
        assert m[k] == pytest.approx(float(row[f"test_{k}"]), abs=1e-7), k
    # 检查 Top20 与 LR+Top10/30 也使用同一训练集排名（仅核对特征集）
    sel = pipe.named_steps["selector"].get_support(indices=True)
    # get_support 按原始列顺序返回，不按 f_score 排名顺序；应比较集合而非列表顺序
    assert {cols[i] for i in sel} == set(indep["feature"].head(20).tolist())


def test_e3_pca_variance_and_independent_refit(cfg, model_df):
    """独立在训练集做 PCA，核对解释方差、95% 主成分数与 LR+20PC 运行。"""
    var = res("pca_variance.csv")
    pca_runs = res("pca_runs.csv")
    pca_comp = res("pca_comparison.csv")
    cols = F3_FEATURES
    Xtr, ytr, _ = split_xy(model_df, cols, "train")
    Xva, yva, _ = split_xy(model_df, cols, "val")
    Xte, yte, _ = split_xy(model_df, cols, "test")
    scaler = StandardScaler().fit(Xtr)
    pca_full = PCA().fit(scaler.transform(Xtr))
    assert len(var) == 56
    assert var["component"].tolist() == list(range(1, 57))
    assert np.allclose(var["explained_variance_ratio"].to_numpy(), pca_full.explained_variance_ratio_, atol=1e-10)
    cum = np.cumsum(pca_full.explained_variance_ratio_)
    assert np.allclose(var["cumulative_explained_variance"].to_numpy(), cum, atol=1e-10)
    assert cum[-1] == pytest.approx(1.0, abs=1e-10)
    # 部分衍生特征存在精确线性相关（如 precip_mean3 = precip_sum3 / 3），
    # PCA 末尾存在零特征值；因此累计方差单调不减、尾部可持平，而非严格递增。
    assert (np.diff(var["cumulative_explained_variance"].to_numpy()) >= -1e-12).all()
    assert (var["explained_variance_ratio"].to_numpy() >= 0).all()
    assert (var["explained_variance_ratio"].to_numpy() > 1e-10).sum() == 43, "训练集 F3 标准化矩阵有效秩应为 43"
    assert (var["explained_variance_ratio"].to_numpy() <= 1e-10).sum() == 13
    n95 = int(np.searchsorted(cum, 0.95) + 1)
    # 与 PCA 运行及比较表一致
    p95 = pca_runs[pca_runs["pca_setting"] == "pca_95"]
    assert p95["n_components"].eq(n95).all()
    assert p95["cumulative_explained_variance"].sub(cum[n95 - 1]).abs().max() < 1e-8
    comp95 = pca_comp[pca_comp["pca_setting"] == "pca_95"]
    assert (comp95["n_components"] == n95).all()
    assert (comp95["cumulative_explained_variance"] >= 0.95).all()
    assert (pca_runs[pca_runs["pca_setting"] == "pca_10"]["n_components"] == 10).all()
    assert (pca_runs[pca_runs["pca_setting"] == "pca_20"]["n_components"] == 20).all()
    assert (pca_runs[pca_runs["pca_setting"] == "pca_30"]["n_components"] == 30).all()
    # 独立重训 LR + 20PC
    pipe = make_independent_model("logistic_regression", cfg, 42, cols, pca_components=20)
    pipe.fit(Xtr, ytr)
    p_val = pipe.predict_proba(Xva)[:, 1]
    p_test = pipe.predict_proba(Xte)[:, 1]
    thr = best_threshold_independent(yva, p_val)
    m = metrics(yte, p_test, thr)
    row = pca_runs[(pca_runs["model"] == "logistic_regression") & (pca_runs["pca_setting"] == "pca_20") &
                   (pca_runs["seed"] == 42)].iloc[0]
    assert thr == pytest.approx(float(row["threshold"]), abs=1e-9)
    for k in ["pr_auc", "roc_auc", "f1", "recall", "precision", "accuracy"]:
        assert m[k] == pytest.approx(float(row[f"test_{k}"]), abs=1e-7), k
    assert pipe.named_steps["pca"].n_components_ == 20


def test_e6_one_cv_fold_independent_refit(cfg, model_df):
    """独立重训扩展窗口 CV 的第 1 折（验证年 2017）LR，核对无测试期数据参与。"""
    cv = res("cv_results.csv")
    train_pool = model_df[model_df["split"] == "train"].copy()
    train_pool["year"] = train_pool["date"].dt.year
    tr = train_pool[train_pool["year"] < 2017].sort_values(["date", "station_id"]).reset_index(drop=True)
    va = train_pool[train_pool["year"] == 2017].sort_values(["date", "station_id"]).reset_index(drop=True)
    cols = F3_FEATURES
    pipe = make_independent_model("logistic_regression", cfg, 42, cols)
    pipe.fit(tr[cols].to_numpy(float), tr["label"].to_numpy(int))
    p = pipe.predict_proba(va[cols].to_numpy(float))[:, 1]
    m = metrics(va["label"].to_numpy(int), p, 0.5)
    row = cv[(cv["val_year"] == 2017) & (cv["model"] == "logistic_regression") & (cv["seed"] == 42)].iloc[0]
    assert int(row["n_train"]) == len(tr) and int(row["n_val"]) == len(va)
    assert int(row["val_positives"]) == int(va["label"].sum())
    assert row["train_end"] == str(tr["date"].max().date()) < row["val_start"]
    assert str(va["date"].min().date()) == row["val_start"] and str(va["date"].max().date()) == row["val_end"]
    assert m["pr_auc"] == pytest.approx(float(row["pr_auc"]), abs=1e-7)
    assert m["roc_auc"] == pytest.approx(float(row["roc_auc"]), abs=1e-7)
    assert m["f1"] == pytest.approx(float(row["f1_05"]), abs=1e-7)
    assert m["accuracy"] == pytest.approx(float(row["accuracy_05"]), abs=1e-7)
    # 所有 CV 训练/验证日期均不超过训练期截止日 2020-12-31，且验证年不含测试年
    assert set(cv["val_year"]) == {2017, 2018, 2019, 2020}
    assert cv["val_end"].max() <= "2020-12-31"
    assert (cv["train_end"] < cv["val_start"]).all()


def test_e7_winsorized_independent_refit(cfg, model_df):
    """独立复算训练集 1%/99% 截断稳健性场景（仅用训练集分位数）。"""
    best = res_json("best_config.json")
    rob = res("outlier_robustness.csv")
    cols = feature_groups()[best["feature_group"]]
    model_key, seed = best["model"], int(best["analysis_seed"])
    Xtr, ytr, _ = split_xy(model_df, cols, "train")
    Xva, yva, _ = split_xy(model_df, cols, "val")
    Xte, yte, _ = split_xy(model_df, cols, "test")
    lo = np.quantile(Xtr, 0.01, axis=0)
    hi = np.quantile(Xtr, 0.99, axis=0)
    Xtr_c = np.clip(Xtr, lo, hi)
    Xva_c = np.clip(Xva, lo, hi)
    Xte_c = np.clip(Xte, lo, hi)
    pipe = make_independent_model(model_key, cfg, seed, cols)
    if model_key == "xgboost":
        pipe.named_steps["model"].set_params(scale_pos_weight=float((ytr == 0).sum() / (ytr == 1).sum()))
    pipe.fit(Xtr_c, ytr)
    p_val = pipe.predict_proba(Xva_c)[:, 1]
    p_test = pipe.predict_proba(Xte_c)[:, 1]
    thr = best_threshold_independent(yva, p_val)
    m = metrics(yte, p_test, thr)
    row = rob[rob["scenario"] == "winsorized_train_1_99"].iloc[0]
    assert thr == pytest.approx(float(row["threshold"]), abs=1e-9)
    for k in ["pr_auc", "roc_auc", "f1", "recall", "precision", "accuracy"]:
        assert m[k] == pytest.approx(float(row[f"test_{k}"]), abs=1e-6), k
    # 截断比例由独立计算得到
    frac = (np.sum((Xtr < lo) | (Xtr > hi)) + np.sum((Xva < lo) | (Xva > hi)) +
            np.sum((Xte < lo) | (Xte > hi))) / (Xtr.size + Xva.size + Xte.size)
    assert row["fraction_values_clipped"] == pytest.approx(frac, abs=1e-5)
