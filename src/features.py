"""特征工程：严格只使用 t-1 及更早的气象信息。

设计原则
--------
1. 标签 y_t 由第 t 日降水定义；任何输入特征都不得使用第 t 日及以后的降水/气象观测。
2. 基础特征全部是第 t-1 日观测；滞后特征为 lag1/2/3；
   滚动统计先 shift(1) 再 rolling，变化量先 shift(1) 再 diff；
   日历特征（月份、季节）由日期 t 确定，属于事先已知信息，不构成泄漏。
3. 风向做 sin/cos 编码，避免 0°/360° 断裂。

公开接口：
    build_features(clean_df, cfg) -> DataFrame（含 feature 列与目标降水列，保留 NaN 预热行）
    feature_groups() -> {"F1": [...], "F2": [...], "F3": [...]}
    FEATURE_LABELS -> 特征中文名映射（用于图表和报告）
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

CLEAN_RENAME = {
    "temperature_2m_mean": "temp_mean",
    "temperature_2m_max": "temp_max",
    "temperature_2m_min": "temp_min",
    "relative_humidity_2m_mean": "rh_mean",
    "dew_point_2m_mean": "dew_point",
    "surface_pressure_mean": "pressure",
    "wind_speed_10m_mean": "wind_speed",
    "wind_gusts_10m_max": "wind_gust",
    "wind_direction_10m_dominant": "wind_dir",
    "precipitation_sum": "precip",
    "shortwave_radiation_sum": "shortwave",
    "et0_fao_evapotranspiration": "et0",
    "sunshine_duration": "sunshine",
    "cloud_cover_mean": "cloud_cover",
    "precipitation_hours": "precip_hours",
}
CLEAN_VARS = list(CLEAN_RENAME.values())
META_COLS = ["date", "station_id", "station", "latitude", "longitude", "elevation_m"]

F1_FEATURES = [
    "temp_mean_lag1", "temp_max_lag1", "temp_min_lag1", "temp_range_lag1",
    "rh_mean_lag1", "dew_point_lag1", "pressure_lag1",
    "wind_speed_lag1", "wind_gust_lag1", "wind_dir_sin_lag1", "wind_dir_cos_lag1",
    "precip_lag1", "shortwave_lag1", "et0_lag1", "sunshine_lag1", "cloud_cover_lag1",
]
F2_EXTRA = [
    "temp_mean_lag2", "temp_mean_lag3", "rh_mean_lag2", "rh_mean_lag3",
    "pressure_lag2", "pressure_lag3", "wind_speed_lag2", "wind_speed_lag3",
    "precip_lag2", "precip_lag3", "cloud_cover_lag2", "cloud_cover_lag3",
]
F3_EXTRA = [
    "precip_sum3", "precip_sum5", "precip_sum7", "precip_max3", "precip_mean3", "wet_days3",
    "temp_mean_ma3", "temp_mean_ma5", "temp_range_ma3", "rh_mean_ma3", "rh_mean_ma5",
    "pressure_ma3", "wind_speed_ma3",
    "temp_change1", "rh_change1", "pressure_change1", "pressure_change2",
    "precip_change1", "dewpoint_depression",
    "temp_x_rh", "rh_x_pressure", "precip_sum3_x_wind",
    "month_sin", "month_cos", "season_spring", "season_summer", "season_autumn",
    "is_rainy_season",
]
F2_FEATURES = F1_FEATURES + F2_EXTRA
F3_FEATURES = F1_FEATURES + F2_EXTRA + F3_EXTRA

FEATURE_LABELS: dict[str, str] = {
    "temp_mean_lag1": "前1日均温", "temp_max_lag1": "前1日最高温",
    "temp_min_lag1": "前1日最低温", "temp_range_lag1": "前1日昼夜温差",
    "rh_mean_lag1": "前1日平均湿度", "dew_point_lag1": "前1日露点温度",
    "pressure_lag1": "前1日海平面气压", "wind_speed_lag1": "前1日平均风速",
    "wind_gust_lag1": "前1日最大阵风", "wind_dir_sin_lag1": "前1日风向sin",
    "wind_dir_cos_lag1": "前1日风向cos", "precip_lag1": "前1日降水量",
    "shortwave_lag1": "前1日短波辐射", "et0_lag1": "前1日参考蒸散",
    "sunshine_lag1": "前1日日照时数", "cloud_cover_lag1": "前1日平均云量",
    "temp_mean_lag2": "前2日均温", "temp_mean_lag3": "前3日均温",
    "rh_mean_lag2": "前2日平均湿度", "rh_mean_lag3": "前3日平均湿度",
    "pressure_lag2": "前2日气压", "pressure_lag3": "前3日气压",
    "wind_speed_lag2": "前2日风速", "wind_speed_lag3": "前3日风速",
    "precip_lag2": "前2日降水量", "precip_lag3": "前3日降水量",
    "cloud_cover_lag2": "前2日云量", "cloud_cover_lag3": "前3日云量",
    "precip_sum3": "前3日累计降水", "precip_sum5": "前5日累计降水",
    "precip_sum7": "前7日累计降水", "precip_max3": "前3日最大日降水",
    "precip_mean3": "前3日平均降水", "wet_days3": "前3日降水日数",
    "temp_mean_ma3": "前3日均温滑动均值", "temp_mean_ma5": "前5日均温滑动均值",
    "temp_range_ma3": "前3日温差滑动均值", "rh_mean_ma3": "前3日湿度滑动均值",
    "rh_mean_ma5": "前5日湿度滑动均值", "pressure_ma3": "前3日气压滑动均值",
    "wind_speed_ma3": "前3日风速滑动均值", "temp_change1": "前1日较前2日降温/升温",
    "rh_change1": "前1日较前2日湿度变化", "pressure_change1": "前1日较前2日气压变化",
    "pressure_change2": "前1日较前3日气压变化", "precip_change1": "前1日较前2日降水变化",
    "dewpoint_depression": "前1日温度露点差", "temp_x_rh": "前1日温度×湿度",
    "rh_x_pressure": "前1日湿度×气压", "precip_sum3_x_wind": "前3日累计降水×前1日风速",
    "month_sin": "月份sin", "month_cos": "月份cos",
    "season_spring": "春季", "season_summer": "夏季", "season_autumn": "秋季",
    "is_rainy_season": "是否主雨季(6–9月)",
}


def feature_groups() -> dict[str, list[str]]:
    """返回三组嵌套特征列表。F1 ⊂ F2 ⊂ F3。"""
    return {"F1": list(F1_FEATURES), "F2": list(F2_FEATURES), "F3": list(F3_FEATURES)}


def build_features(clean_df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """按站点构造严格因果的时序特征。

    输入 clean_df 需包含 META_COLS + CLEAN_VARS，且每个站点时间连续、无重复。
    输出保留预热期的 NaN 行，由 04_make_labels.py 统一删除并记录。
    """
    required = set(META_COLS + CLEAN_VARS)
    missing = required - set(clean_df.columns)
    if missing:
        raise ValueError(f"clean_df 缺少字段: {sorted(missing)}")
    wet_mm = float(cfg["features"].get("wet_day_mm", 1.0))
    rainy_months = set(int(m) for m in cfg["features"].get("rainy_months", [6, 7, 8, 9]))
    out_parts: list[pd.DataFrame] = []
    for station_id, g in clean_df.groupby("station_id", sort=False):
        g = g.sort_values("date").reset_index(drop=True).copy()
        g["date"] = pd.to_datetime(g["date"])
        f = pd.DataFrame({"date": g["date"], "station_id": g["station_id"]})
        # ---- F1：前 1 日观测 ----
        T, Tmax, Tmin = g["temp_mean"], g["temp_max"], g["temp_min"]
        RH, Td, P = g["rh_mean"], g["dew_point"], g["pressure"]
        WS, WG, WD = g["wind_speed"], g["wind_gust"], g["wind_dir"]
        PR, SW, ET = g["precip"], g["shortwave"], g["et0"]
        SUN, CC = g["sunshine"], g["cloud_cover"]
        f["temp_mean_lag1"] = T.shift(1)
        f["temp_max_lag1"] = Tmax.shift(1)
        f["temp_min_lag1"] = Tmin.shift(1)
        f["temp_range_lag1"] = (Tmax - Tmin).shift(1)
        f["rh_mean_lag1"] = RH.shift(1)
        f["dew_point_lag1"] = Td.shift(1)
        f["pressure_lag1"] = P.shift(1)
        f["wind_speed_lag1"] = WS.shift(1)
        f["wind_gust_lag1"] = WG.shift(1)
        f["wind_dir_sin_lag1"] = np.sin(np.deg2rad(WD)).shift(1)
        f["wind_dir_cos_lag1"] = np.cos(np.deg2rad(WD)).shift(1)
        f["precip_lag1"] = PR.shift(1)
        f["shortwave_lag1"] = SW.shift(1)
        f["et0_lag1"] = ET.shift(1)
        f["sunshine_lag1"] = SUN.shift(1)
        f["cloud_cover_lag1"] = CC.shift(1)
        # ---- F2：关键变量 lag2 / lag3 ----
        series_map = {
            "temp_mean": T, "rh_mean": RH, "pressure": P,
            "wind_speed": WS, "precip": PR, "cloud_cover": CC,
        }
        for name, s in series_map.items():
            for lag in (2, 3):
                f[f"{name}_lag{lag}"] = s.shift(lag)
        # ---- F3：先 shift(1) 再做滚动/差分，确保只看到 t-1 及以前 ----
        pr_prev = PR.shift(1)
        f["precip_sum3"] = pr_prev.rolling(3, min_periods=3).sum()
        f["precip_sum5"] = pr_prev.rolling(5, min_periods=5).sum()
        f["precip_sum7"] = pr_prev.rolling(7, min_periods=7).sum()
        f["precip_max3"] = pr_prev.rolling(3, min_periods=3).max()
        f["precip_mean3"] = pr_prev.rolling(3, min_periods=3).mean()
        f["wet_days3"] = (pr_prev >= wet_mm).astype(float).rolling(3, min_periods=3).sum()
        f["temp_mean_ma3"] = T.shift(1).rolling(3, min_periods=3).mean()
        f["temp_mean_ma5"] = T.shift(1).rolling(5, min_periods=5).mean()
        f["temp_range_ma3"] = (Tmax - Tmin).shift(1).rolling(3, min_periods=3).mean()
        f["rh_mean_ma3"] = RH.shift(1).rolling(3, min_periods=3).mean()
        f["rh_mean_ma5"] = RH.shift(1).rolling(5, min_periods=5).mean()
        f["pressure_ma3"] = P.shift(1).rolling(3, min_periods=3).mean()
        f["wind_speed_ma3"] = WS.shift(1).rolling(3, min_periods=3).mean()
        f["temp_change1"] = T.shift(1).diff(1)
        f["rh_change1"] = RH.shift(1).diff(1)
        f["pressure_change1"] = P.shift(1).diff(1)
        f["pressure_change2"] = P.shift(1).diff(2)
        f["precip_change1"] = PR.shift(1).diff(1)
        f["dewpoint_depression"] = (T - Td).shift(1)
        f["temp_x_rh"] = f["temp_mean_lag1"] * f["rh_mean_lag1"]
        f["rh_x_pressure"] = f["rh_mean_lag1"] * f["pressure_lag1"]
        f["precip_sum3_x_wind"] = f["precip_sum3"] * f["wind_speed_lag1"]
        month = g["date"].dt.month.astype(float)
        f["month_sin"] = np.sin(2 * np.pi * month / 12.0)
        f["month_cos"] = np.cos(2 * np.pi * month / 12.0)
        f["season_spring"] = month.isin([3, 4, 5]).astype(int)
        f["season_summer"] = month.isin([6, 7, 8]).astype(int)
        f["season_autumn"] = month.isin([9, 10, 11]).astype(int)
        f["is_rainy_season"] = month.isin(rainy_months).astype(int)
        # 元数据、目标当日降水（仅用于 04 生成标签，不进入特征）
        f["station"] = g["station"]
        f["precip"] = PR
        out_parts.append(f)
    result = pd.concat(out_parts, ignore_index=True)
    # 校验特征列完整且与声明的组一致
    expected = set(F3_FEATURES)
    actual = set(result.columns) - {"date", "station_id", "station", "precip"}
    if expected != actual:
        raise AssertionError(f"特征列不一致: missing={sorted(expected - actual)}, extra={sorted(actual - expected)}")
    result = result.sort_values(["date", "station_id"]).reset_index(drop=True)
    return result
