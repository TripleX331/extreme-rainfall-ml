"""共享建模与评价工具（05_train_models.py 与 06_feature_analysis.py 共用）。

严格约定：
- 预处理、SelectKBest、PCA 全部封装在 sklearn Pipeline 中，仅在训练数据上 fit。
- 阈值只在验证集上选择（F1 网格搜索），测试集只在拟合结束后评价。
- 过采样只在训练集内部进行，验证/测试保持原始分布。
"""
from __future__ import annotations

import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from typing import Any, Iterable

# scikit-learn 1.9 对 SVC(probability=True) 给出弃用提示；本项目固定使用该接口（见 config），
# 仅屏蔽这一条已知 FutureWarning，其他警告保持可见。
warnings.filterwarnings(
    "ignore",
    message="The `probability` parameter was deprecated.*",
    category=FutureWarning,
)

import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from common import (MODEL_LABELS, MODEL_ORDER, MODEL_SHORT_LABELS, ROOT, load_config,
                    load_json, read_csv, rel_path, save_json, set_seed, write_csv)
from features import F3_FEATURES, FEATURE_LABELS, feature_groups

THRESHOLD_GRID = np.round(np.arange(0.02, 0.981, 0.01), 2)
SEASON_BY_MONTH = {
    12: "冬季", 1: "冬季", 2: "冬季",
    3: "春季", 4: "春季", 5: "春季",
    6: "夏季", 7: "夏季", 8: "夏季",
    9: "秋季", 10: "秋季", 11: "秋季",
}

METRIC_KEYS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
               "balanced_accuracy", "fnr", "fpr", "specificity"]
CONFUSION_KEYS = ["tn", "fp", "fn", "tp"]


def load_modeling_data(cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """读取 04 产出的建模集并做基本完整性断言。"""
    cfg = cfg or load_config()
    df = read_csv(cfg["data"]["modeling_file"])
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "station_id"]).reset_index(drop=True)
    missing = [c for c in F3_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"建模集缺少特征列: {missing}")
    if df[F3_FEATURES].isna().any().any():
        raise ValueError("建模集 F3 特征存在缺失，请检查 04_make_labels.py")
    if df["split"].isna().any():
        raise ValueError("建模集 split 存在缺失")
    for split in ["train", "val", "test"]:
        if (df["split"] == split).sum() == 0:
            raise ValueError(f"建模集缺少 {split} 集")
    return df


def build_splits(df: pd.DataFrame, feature_cols: list[str], label_col: str = "label") -> dict[str, dict[str, Any]]:
    """按 split 列构造 numpy 数组；保留用于结果追踪的元数据。"""
    out: dict[str, dict[str, Any]] = {}
    for split in ["train", "val", "test"]:
        part = df.loc[df["split"] == split].reset_index(drop=True)
        X = part[feature_cols].to_numpy(dtype=np.float64)
        y = part[label_col].to_numpy(dtype=np.int64)
        if np.isnan(X).any():
            raise ValueError(f"{split} X 含 NaN")
        if len(np.unique(y)) < 2:
            raise ValueError(f"{split} 标签只有一个类别")
        out[split] = {
            "X": X, "y": y,
            "meta": part[["date", "station_id", "station"]].copy(),
            "frame": part,
        }
    return out


def positive_scale(y: np.ndarray) -> float:
    """XGBoost scale_pos_weight = 负例数/正例数（仅用训练标签计算）。"""
    y = np.asarray(y)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    return float(n_neg / n_pos) if n_pos > 0 else 1.0


def build_model(model_key: str, seed: int, cfg: dict[str, Any], balanced: bool = True,
                scale_pos_weight: float | None = None):
    """按 config 构造未拟合的模型实例。"""
    mcfg = cfg["models"]
    if model_key == "logistic_regression":
        p = mcfg["logistic_regression"]
        return LogisticRegression(
            C=float(p["C"]), max_iter=int(p["max_iter"]), solver=str(p["solver"]),
            class_weight="balanced" if balanced else None, random_state=seed,
        )
    if model_key == "random_forest":
        p = mcfg["random_forest"]
        return RandomForestClassifier(
            n_estimators=int(p["n_estimators"]), min_samples_leaf=int(p["min_samples_leaf"]),
            max_features=p["max_features"],
            class_weight="balanced_subsample" if balanced else None,
            n_jobs=int(p.get("n_jobs", -1)), random_state=seed,
        )
    if model_key == "svm":
        p = mcfg["svm"]
        return SVC(
            C=float(p["C"]), kernel=str(p["kernel"]), gamma=p["gamma"],
            probability=bool(p["probability"]),
            class_weight="balanced" if balanced else None, random_state=seed,
        )
    if model_key == "xgboost":
        p = mcfg["xgboost"]
        return XGBClassifier(
            objective="binary:logistic",
            n_estimators=int(p["n_estimators"]), learning_rate=float(p["learning_rate"]),
            max_depth=int(p["max_depth"]), min_child_weight=float(p["min_child_weight"]),
            subsample=float(p["subsample"]), colsample_bytree=float(p["colsample_bytree"]),
            reg_lambda=float(p["reg_lambda"]), eval_metric=str(p["eval_metric"]),
            tree_method=str(p["tree_method"]), n_jobs=int(p.get("n_jobs", -1)),
            random_state=seed,
            scale_pos_weight=float(scale_pos_weight if scale_pos_weight is not None else 1.0),
            verbosity=0,
        )
    raise ValueError(f"未知模型: {model_key}")


def build_pipeline(model_key: str, seed: int, cfg: dict[str, Any], feature_cols: list[str],
                   selector_k: int | None = None, pca_setting: str | None = None,
                   balanced: bool = True, scale_pos_weight: float | None = None) -> Pipeline:
    """构造预处理+模型 Pipeline；所有拟合步骤只发生在训练数据上。

    - LR/SVM 默认 StandardScaler；树模型不缩放。
    - PCA 对所有模型先标准化（PCA 基于方差，必须统一量纲）。
    - selector_k 仅用于 E2；PCA 仅用于 E3，两者不叠加。
    """
    steps: list[tuple[str, Any]] = []
    needs_scaler = model_key in ("logistic_regression", "svm") or pca_setting not in (None, "none")
    if needs_scaler:
        steps.append(("scaler", StandardScaler()))
    if selector_k is not None and int(selector_k) < len(feature_cols):
        steps.append(("selector", SelectKBest(score_func=f_classif, k=int(selector_k))))
    if pca_setting not in (None, "none"):
        if pca_setting == "pca_95":
            n_components: int | float = float(cfg["experiments"]["pca_variance_threshold"])
        elif str(pca_setting).startswith("pca_"):
            n_components = int(str(pca_setting).split("_")[1])
        else:
            raise ValueError(f"未知 PCA 设置: {pca_setting}")
        steps.append(("pca", PCA(n_components=n_components, random_state=seed)))
    steps.append(("model", build_model(model_key, seed, cfg, balanced=balanced,
                                       scale_pos_weight=scale_pos_weight)))
    return Pipeline(steps)


def positive_proba(estimator: Any, X: np.ndarray) -> np.ndarray:
    """返回正类概率，兼容不同模型输出维度。"""
    proba = np.asarray(estimator.predict_proba(X))
    if proba.ndim == 2 and proba.shape[1] == 2:
        return proba[:, 1].astype(float)
    raise ValueError(f"无法从概率矩阵提取正类概率，形状为 {proba.shape}")


def compute_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, Any]:
    """按给定阈值计算分类与排序指标（缺失类别时 AUC 记为 NaN）。"""
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba).astype(float)
    y_pred = (proba >= float(threshold)).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    accuracy = float(accuracy_score(y_true, y_pred))
    balanced_acc = float(balanced_accuracy_score(y_true, y_pred))
    both_classes = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, proba)) if both_classes else float("nan")
    pr_auc = float(average_precision_score(y_true, proba)) if (y_true == 1).any() else float("nan")
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else float("nan")
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else float("nan")
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    return {
        "accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1,
        "roc_auc": roc_auc, "pr_auc": pr_auc, "balanced_accuracy": balanced_acc,
        "fnr": fnr, "fpr": fpr, "specificity": specificity,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def find_best_threshold(y_true: np.ndarray, proba: np.ndarray,
                        grid: np.ndarray = THRESHOLD_GRID) -> float:
    """在验证集上按 F1 最大选择阈值；并列时取最接近 0.5 的候选。"""
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba).astype(float)
    if len(y_true) == 0 or len(proba) == 0:
        return 0.5
    f1s = np.array([
        f1_score(y_true, (proba >= float(t)).astype(int), zero_division=0)
        for t in grid
    ])
    max_f1 = float(np.nanmax(f1s))
    candidates = grid[np.isclose(f1s, max_f1, atol=1e-12, rtol=0.0)]
    if len(candidates) == 0:
        return 0.5
    return float(candidates[np.argmin(np.abs(candidates - 0.5))])


def _oversample_training(X: np.ndarray, y: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, int]:
    """仅对训练数组随机过采样正类至与负类 1:1。返回 (X_res, y_res, 采样后正例数)。"""
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return X, y, int((y == 1).sum())
    if len(pos_idx) < len(neg_idx):
        n_extra = len(neg_idx) - len(pos_idx)
        extra = rng.choice(pos_idx, size=n_extra, replace=True)
        idx = np.concatenate([np.arange(len(y)), extra])
        rng.shuffle(idx)
        X_res, y_res = X[idx], y[idx]
    else:
        # 若正类更多，则对负类过采样，保持 1:1
        n_extra = len(pos_idx) - len(neg_idx)
        extra = rng.choice(neg_idx, size=n_extra, replace=True)
        idx = np.concatenate([np.arange(len(y)), extra])
        rng.shuffle(idx)
        X_res, y_res = X[idx], y[idx]
    return X_res, y_res, int((y_res == 1).sum())


def run_fit(model_key: str, seed: int, cfg: dict[str, Any], splits: dict[str, dict[str, Any]],
            feature_cols: list[str], *, experiment: str, feature_group: str,
            selector_k: int | None = None, pca_setting: str | None = None,
            balanced: bool = True, oversample: bool = False, tune_threshold: bool = True,
            fixed_threshold: float = 0.5, imbalance_strategy: str = "balanced_val_f1",
            label_name: str = "label_q95", collect_test_predictions: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """完成一次拟合、阈值选择与三集合评价。

    返回 (record, outputs)。outputs 含 test_pred、proba_val、proba_test、threshold。
    只在 `oversample=True` 时重采样训练集；验证/测试分布不变。
    """
    set_seed(int(seed))
    Xtr, ytr = splits["train"]["X"], splits["train"]["y"]
    Xva, yva = splits["val"]["X"], splits["val"]["y"]
    Xte, yte = splits["test"]["X"], splits["test"]["y"]
    t0 = time.perf_counter()
    pca_n_components: int | None = None
    pca_cum_var: float | None = None
    if oversample:
        # 训练集内部预处理 + 重采样；验证/测试仅做 transform
        use_scaler = model_key in ("logistic_regression", "svm")
        if use_scaler:
            scaler = StandardScaler().fit(Xtr)
            Xtr_p = scaler.transform(Xtr)
            Xva_p = scaler.transform(Xva)
            Xte_p = scaler.transform(Xte)
        else:
            Xtr_p, Xva_p, Xte_p = Xtr, Xva, Xte
        Xfit, yfit, pos_after = _oversample_training(Xtr_p, ytr, seed=int(seed))
        model = build_model(model_key, seed=int(seed), cfg=cfg, balanced=False, scale_pos_weight=None)
        model.fit(Xfit, yfit)
        train_time = time.perf_counter() - t0
        t1 = time.perf_counter()
        p_train = positive_proba(model, Xtr_p)
        p_val = positive_proba(model, Xva_p)
        p_test = positive_proba(model, Xte_p)
        predict_time = time.perf_counter() - t1
    else:
        spw = positive_scale(ytr) if (balanced and model_key == "xgboost") else 1.0
        pipe = build_pipeline(model_key, seed=int(seed), cfg=cfg, feature_cols=feature_cols,
                              selector_k=selector_k, pca_setting=pca_setting,
                              balanced=balanced, scale_pos_weight=spw)
        pipe.fit(Xtr, ytr)
        train_time = time.perf_counter() - t0
        t1 = time.perf_counter()
        p_train = positive_proba(pipe, Xtr)
        p_val = positive_proba(pipe, Xva)
        p_test = positive_proba(pipe, Xte)
        predict_time = time.perf_counter() - t1
        pos_after = int((ytr == 1).sum())
        if "pca" in pipe.named_steps:
            pca_step = pipe.named_steps["pca"]
            pca_n_components = int(pca_step.n_components_)
            pca_cum_var = float(np.sum(pca_step.explained_variance_ratio_))
    threshold = find_best_threshold(yva, p_val) if tune_threshold else float(fixed_threshold)
    m_train = compute_metrics(ytr, p_train, threshold)
    m_val = compute_metrics(yva, p_val, threshold)
    m_test = compute_metrics(yte, p_test, threshold)
    m_test_default = compute_metrics(yte, p_test, 0.5)
    record: dict[str, Any] = {
        "experiment": experiment,
        "run_id": f"{experiment}-{MODEL_SHORT_LABELS[model_key]}-{feature_group}-s{seed}",
        "model": model_key, "model_label": MODEL_LABELS[model_key],
        "feature_group": feature_group, "feature_count": int(len(feature_cols)),
        "dim_reduction": pca_setting if pca_setting not in (None, "none") else "none",
        "selection": (f"f_classif_top{selector_k}" if selector_k is not None and int(selector_k) < len(feature_cols) else "none"),
        "selection_k": int(selector_k) if selector_k is not None else np.nan,
        "imbalance_strategy": imbalance_strategy,
        "label_name": label_name,
        "seed": int(seed),
        "threshold": float(threshold),
        "train_time_sec": round(float(train_time), 4),
        "predict_time_sec": round(float(predict_time), 4),
        "n_train": int(len(ytr)), "n_val": int(len(yva)), "n_test": int(len(yte)),
        "n_train_pos": int((ytr == 1).sum()), "n_val_pos": int((yva == 1).sum()),
        "n_test_pos": int((yte == 1).sum()),
        "train_positives_after_sampling": int(pos_after),
        "n_components": pca_n_components if pca_n_components is not None else (int(len(feature_cols)) if pca_setting in (None, "none") else np.nan),
        "cumulative_explained_variance": pca_cum_var if pca_cum_var is not None else (1.0 if pca_setting in (None, "none") else np.nan),
        "train_test_f1_gap": float(m_train["f1"] - m_test["f1"]),
        "train_test_pr_auc_gap": float(m_train["pr_auc"] - m_test["pr_auc"]),
    }
    for split_name, m in [("train", m_train), ("val", m_val), ("test", m_test)]:
        for k in METRIC_KEYS + CONFUSION_KEYS:
            record[f"{split_name}_{k}"] = m[k]
    # 主表无前缀列 = 测试集指标，便于直接阅读
    for k in METRIC_KEYS:
        record[k] = m_test[k]
    for k in ["f1", "recall", "precision", "accuracy"]:
        record[f"test_{k}_default"] = m_test_default[k]
    outputs: dict[str, Any] = {
        "threshold": float(threshold),
        "proba_train": p_train, "proba_val": p_val, "proba_test": p_test,
        "y_train": ytr, "y_val": yva, "y_test": yte,
    }
    if collect_test_predictions:
        pred = splits["test"]["meta"].copy()
        pred.insert(0, "model", model_key)
        pred.insert(1, "feature_group", feature_group)
        pred.insert(2, "seed", int(seed))
        pred["y_true"] = yte
        pred["y_prob"] = p_test
        pred["y_pred"] = (p_test >= float(threshold)).astype(int)
        pred["threshold"] = float(threshold)
        pred["split"] = "test"
        pred["date"] = pd.to_datetime(pred["date"]).dt.strftime("%Y-%m-%d")
        outputs["test_pred"] = pred
    return record, outputs


def aggregate_runs(df: pd.DataFrame, group_cols: list[str], metric_cols: Iterable[str],
                   extra_mean_cols: Iterable[str] = (), extra_sum_cols: Iterable[str] = ()) -> pd.DataFrame:
    """按 group_cols 聚合：指标给出 _mean/_std，附加列给出均值/和。"""
    rows: list[dict[str, Any]] = []
    for key, g in df.groupby(group_cols, sort=False):
        if not isinstance(key, tuple):
            key = (key,)
        row: dict[str, Any] = dict(zip(group_cols, key))
        row["n_seeds"] = int(g["seed"].nunique()) if "seed" in g.columns else int(len(g))
        for c in metric_cols:
            if c not in g.columns:
                continue
            row[f"{c}_mean"] = round(float(g[c].mean()), 6) if g[c].notna().any() else np.nan
            row[f"{c}_std"] = round(float(g[c].std(ddof=1)), 6) if g[c].notna().sum() > 1 else 0.0
        for c in extra_mean_cols:
            if c in g.columns:
                row[f"{c}_mean"] = round(float(g[c].mean()), 6) if g[c].notna().any() else np.nan
        for c in extra_sum_cols:
            if c in g.columns:
                row[c] = int(g[c].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def model_order_key(model_key: str) -> int:
    return MODEL_ORDER.index(model_key) if model_key in MODEL_ORDER else 99


def environment_info() -> dict[str, Any]:
    """记录复现所需的软件版本。"""
    import matplotlib
    import scipy
    import yaml
    from xgboost import __version__ as xgb_version
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "xgboost": xgb_version,
        "matplotlib": matplotlib.__version__,
        "pyyaml": yaml.__version__,
    }


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_experiment_log(cfg: dict[str, Any], extra: dict[str, Any] | None = None) -> None:
    """合并写入 experiment_log.json，保留 05/06 的运行信息。"""
    path = rel_path("results/experiment_log.json")
    log: dict[str, Any] = {}
    if path.exists():
        try:
            log = load_json(path)
        except Exception:
            log = {}
    log.update({
        "updated_at_utc": utc_now(),
        "project": cfg["project"]["name"],
        "project_version": cfg["project"]["version"],
        "protocol": "docs/experiment_protocol.md (v1.0)",
        "seeds": cfg["models"]["seeds"],
        "primary_seed": cfg["models"]["primary_seed"],
        "environment": environment_info(),
    })
    if extra:
        for k, v in extra.items():
            if k == "sections" and isinstance(v, dict) and isinstance(log.get("sections"), dict):
                log["sections"].update(v)
            else:
                log[k] = v
    save_json(log, path)
