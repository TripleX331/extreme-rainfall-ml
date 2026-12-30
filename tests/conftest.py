"""pytest 公共配置：把项目 src 加入导入路径，并提供只读数据夹具。"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(scope="session")
def project_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def cfg() -> dict:
    with open(ROOT / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_csv(rel: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / rel, encoding="utf-8-sig")


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    df = read_csv("data/raw/weather_raw.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df


@pytest.fixture(scope="session")
def clean_df() -> pd.DataFrame:
    df = read_csv("data/processed/clean_data.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df


@pytest.fixture(scope="session")
def features_df() -> pd.DataFrame:
    df = read_csv("data/processed/features.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df


@pytest.fixture(scope="session")
def model_df() -> pd.DataFrame:
    df = read_csv("data/processed/modeling_dataset.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df
