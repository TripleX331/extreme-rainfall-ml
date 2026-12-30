"""统一绘图风格、配色与保存工具（所有图表共用）。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.figure import Figure

from common import MODEL_ORDER, rel_path
from features import FEATURE_LABELS

MODEL_COLORS = {
    "logistic_regression": "#4C78A8",
    "random_forest": "#59A14F",
    "svm": "#F28E2B",
    "xgboost": "#B07AA1",
}
GROUP_COLORS = {"F1": "#9ECAE1", "F2": "#6BAED6", "F3": "#2171B5"}
STATION_COLORS = {"beijing": "#4E79A7", "tianjin": "#F28E2B", "shijiazhuang": "#59A14F"}
STATION_LABELS = {"beijing": "北京", "tianjin": "天津", "shijiazhuang": "石家庄"}
ACCENT = "#C0392B"
NEUTRAL = "#7F8C8D"


def setup_style() -> str:
    """设置中文字体与统一坐标轴风格，返回实际使用的中文字体名。"""
    candidates = ["Microsoft YaHei", "Noto Sans SC", "SimHei", "DengXian", "SimSun"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((c for c in candidates if c in available), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [chosen, "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 110,
        "savefig.dpi": 190,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#4D4D4D",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#E5E5E5",
        "grid.linewidth": 0.7,
        "grid.alpha": 0.8,
        "axes.axisbelow": True,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.3,
        "legend.fontsize": 9.0,
        "legend.frameon": False,
        "lines.linewidth": 1.8,
        "lines.markersize": 5.5,
        "figure.titlesize": 15,
        "figure.titleweight": "bold",
    })
    return chosen


def savefig(fig: Figure, path: str | Path, transparent: bool = False) -> Path:
    p = rel_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, bbox_inches="tight", facecolor="white", transparent=transparent)
    plt.close(fig)
    return p


def feature_display(name: str) -> str:
    """把内部特征名转为中文展示名（图例/坐标轴）。"""
    return FEATURE_LABELS.get(name, name)


def annotate_panel(ax: Any, text: str, x: float = -0.08, y: float = 1.06) -> None:
    ax.text(x, y, text, transform=ax.transAxes, fontsize=12, fontweight="bold",
            va="bottom", ha="left", color="#222222")
