# 数据说明

## 来源与获取

- **数据源**：Open-Meteo Historical Weather API（`https://archive-api.open-meteo.com/v1/archive`）。官方文档说明默认历史数据综合 ERA5（0.25°，1940 起）、ERA5-Land（0.1°，1950 起）与 ECMWF IFS（9 km，2017 起）等多源产品；本次请求**未指定 `models` 参数**，使用 API 默认最佳匹配，因此应表述为“多源历史日尺度数据”，不能逐日归因于单一 ERA5。
- **来源核验**：实测北京 2023-07-29~31 默认/存储降水为 `[26.2, 55.8, 76.6] mm`，显式 `models=era5` 返回 `[22.3, 79.9, 76.3] mm`，二者不一致；详见 `data/raw/provenance_check.json`。所有文档均已按“默认多源最佳匹配”口径表述。
- **获取脚本**：`src/00_download_data.py`；原始 API 响应保存在 `data/raw/api_responses/{station}.json`，合并后的表格为 `data/raw/weather_raw.csv`。
- **时间范围**：2014-01-01 至 2023-12-31（10 年，含闰年，共 3652 天/站）。
- **空间范围**：北京（39.9042°N, 116.4074°E）、天津（39.0842°N, 117.2009°E）、石家庄（38.0428°N, 114.5149°E）三个请求点；API 实际返回最近 ERA5 网格点，详见 `data/raw/download_log.json` 与 `stations_metadata.csv`。
- **时区**：Asia/Shanghai；日尺度聚合。
- **重新下载**：`python src/00_download_data.py --force`（若遇 API 限流 429，脚本会等待并重试；原始响应已随仓库提供，可直接复现）。由于 API 默认最佳匹配可能随上游产品更新而变化，重新下载不保证逐值一致；本仓库保存的原始响应与 SHA256 是本报告结果的固定数据版本。
- **计量单位（原始响应）**：气温 °C、相对湿度 %、露点 °C、气压 hPa、风速/阵风 km/h、风向 °、降水 mm、短波辐射 MJ/m²、参考蒸散 mm、日照 s、云量 %、降水时数 h。清洗阶段将风速统一为 m/s、日照统一为 h。

## 文件

| 路径 | 内容 | 生成脚本 |
|---|---|---|
| `data/raw/weather_raw.csv` | 原始合并表：10,956 行 × 21 列（3 站 × 3652 天，15 个逐日变量 + 元数据） | `00_download_data.py` |
| `data/raw/api_responses/*.json` | API 原始响应，保留完整溯源与校验 | `00_download_data.py` |
| `data/raw/stations_metadata.csv` | 站点坐标、API 网格点、海拔、时区、缺失统计 | `00_download_data.py` |
| `data/raw/download_log.json` | 下载时间、请求参数、SHA256、单位与溯源备注 | `00_download_data.py` |
| `data/raw/provenance_check.json` | 默认返回 vs 显式 `models=era5` 的少量日期核验，证明数据为默认多源而非纯 ERA5 | 人工核验（2026-12-30） |
| `data/processed/clean_data.csv` | 清洗后日数据：单位统一、连续日网格、无重复；10,956 行 | `02_clean_data.py` |
| `data/processed/features.csv` | 加入 56 个因果特征后的全表（含预热期 NaN 行） | `03_make_features.py` |
| `data/processed/modeling_dataset.csv` | 建模数据：10,935 行 × 67 列（元数据、划分、标签、当日降水、56 特征），无缺失 | `04_make_labels.py` |

## 标签与防泄漏约定

- 输入特征仅使用第 t-1 日及更早的气象观测，或日期 t 本身已知的日历信息；**第 t 日降水量只用于定义标签，不进入任何特征**。
- 主标签：站点日降水 ≥ 该站训练期（2014-01-01 至 2020-12-31）日降水的 95% 分位；阈值仅用训练期估计并固定应用到全期。
- `label_q90`、`label`（q95）、`label_q99` 为三种标签阈值，用于敏感性分析；`q95` 阈值均值为 8.64 mm，属于**项目自定义的相对极端**，不是气象业务极端事件标准。
- 完整字段定义见 `results/data_dictionary.csv`、`results/feature_dictionary.csv`、`results/label_thresholds.csv`。

## 使用限制

- 数据为再分析/模式格点产品，不等于站点实测；网格平滑可能低估局地短时强降水。
- 使用 API 默认最佳匹配且未固定 `models`，底层产品组合不可逐日追溯；不同时间下载可能得到略有差异的值。本仓库保存的原始响应、SHA256 与 `provenance_check.json` 固定了本次分析的数据版本。
- 三个站点位于华北平原，结论不应外推到其他气候区。
- 原始响应与加工数据可自由用于课程/研究复现，但再分发时请遵循 Open-Meteo 与 Copernicus/ERA5 的署名与使用条款。
