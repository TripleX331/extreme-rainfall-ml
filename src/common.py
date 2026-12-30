"""项目公共工具：配置、路径、随机种子、JSON/CSV 读写。

所有脚本从项目根目录运行，或通过 `python src/xx.py` 调用；
路径一律相对 config.yaml 所在的项目根目录解析，避免工作目录差异。
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.yaml"

MODEL_ORDER = ["logistic_regression", "random_forest", "svm", "xgboost"]
MODEL_LABELS = {
    "logistic_regression": "逻辑回归",
    "random_forest": "随机森林",
    "svm": "SVM",
    "xgboost": "XGBoost",
}
MODEL_SHORT_LABELS = {
    "logistic_regression": "LR",
    "random_forest": "RF",
    "svm": "SVM",
    "xgboost": "XGB",
}
GROUP_LABELS = {
    "F1": "F1 基础",
    "F2": "F2 基础+滞后",
    "F3": "F3 全特征",
}
SPLIT_ORDER = ["train", "val", "test"]
SPLIT_LABELS = {"train": "训练集", "val": "验证集", "test": "测试集"}


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """读取 YAML 配置并返回字典。"""
    cfg_path = Path(path) if path is not None else CONFIG_PATH
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def rel_path(path: str | Path) -> Path:
    """把配置中的相对路径解析为项目根目录下的绝对路径。"""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def ensure_dir(path: str | Path) -> Path:
    p = Path(path) if Path(path).is_absolute() else ROOT / path
    p.mkdir(parents=True, exist_ok=True)
    return p


def station_label(cfg: dict[str, Any], station_id: str) -> str:
    return str(cfg["data"].get("station_label_map", {}).get(station_id, station_id))


def set_seed(seed: int) -> None:
    """固定 Python / NumPy 随机种子。模型自身的 random_state 另行传入。"""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def save_json(obj: Any, path: str | Path, indent: int = 2) -> None:
    p = rel_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent, default=_json_default)


def load_json(path: str | Path) -> Any:
    p = rel_path(path)
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def write_csv(df: pd.DataFrame, path: str | Path, **kwargs: Any) -> None:
    """统一写出 UTF-8-SIG CSV，便于中文用户在 Excel 中直接打开。"""
    p = rel_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False, encoding="utf-8-sig", **kwargs)


def read_csv(path: str | Path, **kwargs: Any) -> pd.DataFrame:
    p = rel_path(path)
    return pd.read_csv(p, encoding="utf-8-sig", **kwargs)


def print_header(title: str) -> None:
    print("=" * 78)
    print(title)
    print("=" * 78)


def print_saved(paths: list[str | Path]) -> None:
    print("-" * 78)
    for p in paths:
        print(f"[saved] {rel_path(p).relative_to(ROOT) if rel_path(p).is_relative_to(ROOT) else p}")
    print("=" * 78)


if __name__ == "__main__":
    cfg = load_config()
    print(f"Project root: {ROOT}")
    print(f"Config: {CONFIG_PATH}")
    print(f"Stations: {[s['name'] for s in cfg['data']['stations']]}")
