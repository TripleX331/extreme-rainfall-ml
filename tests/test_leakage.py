"""可执行的泄漏审计：通过篡改测试集/验证集数据观察训练与阈值是否变化。

这些测试直接调用项目建模工具 `run_fit`，不依赖 results/ 是否已生成；
用于补充代码审计，确保测试集只参与最终评价、阈值只由验证集决定。
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from conftest import ROOT
from common import load_config
from features import feature_groups
from modeling_utils import (build_splits, find_best_threshold, load_modeling_data,
                            run_fit)


@pytest.fixture(scope="module")
def cfgsplits():
    cfg = load_config()
    df = load_modeling_data(cfg)
    cols = feature_groups()["F1"]
    splits = build_splits(df, cols, label_col="label")
    return cfg, cols, splits


def _copy_splits(splits):
    return {
        s: {"X": splits[s]["X"].copy(), "y": splits[s]["y"].copy(),
            "meta": splits[s]["meta"].copy(), "frame": splits[s]["frame"].copy()}
        for s in ["train", "val", "test"]
    }


def test_threshold_grid_rule():
    """验证集阈值规则独立复算：0.02–0.98 步长 0.01，F1 最大，并列取最接近 0.5。"""
    rng = np.random.default_rng(0)
    for n_pos, n_total in [(80, 1200), (15, 300), (200, 800)]:
        y = np.zeros(n_total, dtype=int)
        y[rng.choice(n_total, size=n_pos, replace=False)] = 1
        p = np.clip(0.15 * y + rng.beta(2, 5, size=n_total), 0, 1)
        got = find_best_threshold(y, p)
        grid = np.round(np.arange(0.02, 0.981, 0.01), 2)
        f1s = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
        best = float(np.max(f1s))
        cands = grid[np.isclose(f1s, best, atol=1e-12, rtol=0.0)]
        expected = float(cands[np.argmin(np.abs(cands - 0.5))])
        assert got == pytest.approx(expected, abs=1e-12)


def test_run_fit_test_set_does_not_affect_training_or_threshold(cfgsplits):
    """篡改测试集特征与标签：模型、验证集概率和阈值必须完全不变。"""
    cfg, cols, splits = cfgsplits
    kwargs = dict(experiment="VERIFY", feature_group="F1", balanced=True,
                  oversample=False, tune_threshold=True, imbalance_strategy="balanced_val_f1")
    rec1, out1 = run_fit("logistic_regression", 42, cfg, splits, cols, **kwargs)

    bad = _copy_splits(splits)
    bad["test"]["X"] = -5.0 * bad["test"]["X"] + 137.0
    bad["test"]["y"] = 1 - bad["test"]["y"]
    rec2, out2 = run_fit("logistic_regression", 42, cfg, bad, cols, **kwargs)

    assert rec1["threshold"] == rec2["threshold"], "测试集变化不应改变验证集选择的阈值"
    np.testing.assert_allclose(out1["proba_train"], out2["proba_train"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(out1["proba_val"], out2["proba_val"], atol=1e-8, rtol=0)
    for k in ["train_f1", "train_pr_auc", "val_f1", "val_pr_auc", "val_recall", "val_precision"]:
        assert rec1[k] == pytest.approx(rec2[k], abs=1e-8), k
    # 测试集指标确实发生变化（证明篡改生效）
    assert rec1["test_f1"] != pytest.approx(rec2["test_f1"], abs=1e-9)


def test_oversampling_only_touches_training_data(cfgsplits):
    """训练集内过采样：测试集被篡改后阈值与验证集结果仍不变，且训练正例被平衡。"""
    cfg, cols, splits = cfgsplits
    kwargs = dict(experiment="VERIFY", feature_group="F1", balanced=False,
                  oversample=True, tune_threshold=True, imbalance_strategy="oversample_val_f1")
    rec1, out1 = run_fit("logistic_regression", 7, cfg, splits, cols, **kwargs)
    bad = _copy_splits(splits)
    bad["test"]["X"] = -2.0 * bad["test"]["X"] + 5.0
    bad["test"]["y"] = 1 - bad["test"]["y"]
    rec2, out2 = run_fit("logistic_regression", 7, cfg, bad, cols, **kwargs)

    assert rec1["threshold"] == rec2["threshold"]
    np.testing.assert_allclose(out1["proba_val"], out2["proba_val"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(out1["proba_train"], out2["proba_train"], atol=1e-8, rtol=0)
    assert rec1["val_f1"] == pytest.approx(rec2["val_f1"], abs=1e-8)
    n_neg = int((splits["train"]["y"] == 0).sum())
    n_pos_orig = int((splits["train"]["y"] == 1).sum())
    assert rec1["train_positives_after_sampling"] == n_neg
    assert rec1["train_positives_after_sampling"] > n_pos_orig
    # 验证/测试样本数不因过采样改变
    assert rec1["n_val"] == len(splits["val"]["y"]) and rec1["n_test"] == len(splits["test"]["y"])
    assert rec1["n_val_pos"] == int(splits["val"]["y"].sum())


def test_validation_labels_drive_threshold_not_test_labels(cfgsplits):
    """改变验证集标签/特征会改变阈值或验证指标；测试标签不参与阈值选择。"""
    cfg, cols, splits = cfgsplits
    kwargs = dict(experiment="VERIFY", feature_group="F1", balanced=True,
                  oversample=False, tune_threshold=True, imbalance_strategy="balanced_val_f1")
    rec_base, _ = run_fit("logistic_regression", 42, cfg, splits, cols, **kwargs)
    bad_test = _copy_splits(splits)
    bad_test["test"]["y"] = 1 - bad_test["test"]["y"]
    rec_test, _ = run_fit("logistic_regression", 42, cfg, bad_test, cols, **kwargs)
    assert rec_base["threshold"] == rec_test["threshold"]
    assert rec_base["val_pr_auc"] == pytest.approx(rec_test["val_pr_auc"], abs=1e-8)
    # 颠倒验证集标签后，模型未变，但验证集概率不变、最优阈值应改变（至少验证指标变化）
    bad_val = _copy_splits(splits)
    bad_val["val"]["y"] = 1 - bad_val["val"]["y"]
    rec_val, out_val = run_fit("logistic_regression", 42, cfg, bad_val, cols, **kwargs)
    # 阈值由验证集选；翻转标签后阈值通常变为另一值，且验证指标一定变化
    assert rec_val["val_f1"] != pytest.approx(rec_base["val_f1"], abs=1e-9) or rec_val["threshold"] != rec_base["threshold"]
    # 训练数据与模型未受验证标签影响：验证集原始概率应与基准相同
    np.testing.assert_allclose(out_val["proba_val"], _get_val_proba(cfg, splits, cols), atol=1e-8)


def _get_val_proba(cfg, splits, cols):
    _, out = run_fit("logistic_regression", 42, cfg, splits, cols, experiment="VERIFY",
                     feature_group="F1", balanced=True, oversample=False, tune_threshold=True,
                     imbalance_strategy="balanced_val_f1")
    return out["proba_val"]


def test_script_audit_no_test_usage_in_selection_and_tuning():
    """静态审计：关键选择只读验证集/训练集相关文件，不把测试指标用于选择。"""
    src05 = (ROOT / "src/05_train_models.py").read_text(encoding="utf-8")
    src06 = (ROOT / "src/06_feature_analysis.py").read_text(encoding="utf-8")
    mu = (ROOT / "src/modeling_utils.py").read_text(encoding="utf-8")
    # 主配置只按 val_pr_auc_mean 排序，且不使用测试指标
    assert "val_pr_auc_mean" in src05 and '"selection_uses_test": False' in src05
    selection_block = src05.split("best = feature_comp.copy()")[1].split("best_config = {")[0]
    assert "test_" not in selection_block, "主配置选择区不应出现测试集字段"
    # 阈值函数只接收验证集
    assert "find_best_threshold(yva, p_val)" in mu
    assert "find_best_threshold(yte" not in mu and "find_best_threshold(y_test" not in mu
    # 过采样仅接收训练数组
    assert "_oversample_training(Xtr_p, ytr" in mu
    # CV 仅用训练期数据
    assert 'train_pool = df[df["split"] == "train"]' in src06
    # 特征选择/PCA 在 pipeline 内，由 fit 只接收训练数据
    assert "SelectKBest(score_func=f_classif" in mu and "PCA(n_components=n_components" in mu
    # 置换重要性在验证集上
    assert "pipe, Xva, yva, scoring=_ap_scorer" in src06
