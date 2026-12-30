"""00_download_data.py — 从 Open-Meteo Historical API 下载默认多源历史日尺度数据。

数据来源：Open-Meteo Historical Weather API（默认多源最佳匹配：ERA5 / ERA5-Land / ECMWF IFS 等，未固定 models 参数），
免费、公开、无需 API Key。脚本保存原始响应 JSON 与合并后的 CSV，并记录下载元数据与校验和。

用法：
    python src/00_download_data.py            # 若原始数据已存在则跳过
    python src/00_download_data.py --force    # 强制重新下载
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from common import ROOT, ensure_dir, load_config, rel_path, save_json, write_csv


def fetch_station(cfg: dict[str, Any], station: dict[str, Any], force: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    dcfg = cfg["data"]
    resp_dir = ensure_dir(dcfg["api_response_dir"])
    resp_path = resp_dir / f"{station['id']}.json"
    params = {
        "latitude": station["latitude"],
        "longitude": station["longitude"],
        "start_date": dcfg["start_date"],
        "end_date": dcfg["end_date"],
        "daily": ",".join(dcfg["daily_variables"]),
        "timezone": dcfg["timezone"],
    }
    if force or not resp_path.exists():
        last_err: Exception | None = None
        for attempt in range(1, 6):
            try:
                print(f"[download] {station['name']} ({station['id']}) 尝试 {attempt}/5 ...")
                r = requests.get(
                    dcfg["api_url"], params=params,
                    timeout=int(dcfg.get("request_timeout_sec", 60)),
                    headers={"User-Agent": "extreme-rainfall-ml/1.0 (academic project)"},
                )
                r.raise_for_status()
                payload = r.json()
                if "daily" not in payload or "time" not in payload["daily"]:
                    raise ValueError(f"API 响应缺少 daily/time: {str(payload)[:300]}")
                with open(resp_path, "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False, indent=2)
                last_err = None
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                print(f"[warn] 下载失败: {exc}")
                if attempt < 5:
                    wait_sec = 30 if getattr(exc, 'response', None) is not None and getattr(exc.response, 'status_code', None) == 429 else 5 * attempt
                    print(f"[retry] {wait_sec}s 后重试 ...")
                    time.sleep(wait_sec)
        if last_err is not None:
            raise RuntimeError(f"{station['id']} 下载失败: {last_err}") from last_err
    else:
        print(f"[cache] 复用已有原始响应 {resp_path.relative_to(ROOT)}")
    with open(resp_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    daily = payload["daily"]
    dates = pd.to_datetime(daily["time"])
    n = len(dates)
    frame = pd.DataFrame({"date": dates})
    for var in dcfg["daily_variables"]:
        if var not in daily:
            raise ValueError(f"{station['id']} 响应缺少变量 {var}")
        vals = daily[var]
        if len(vals) != n:
            raise ValueError(f"{station['id']} 变量 {var} 长度不一致")
        frame[var] = vals
    frame.insert(0, "station_id", station["id"])
    frame.insert(1, "station", station["name"])
    frame["latitude"] = float(station["latitude"])
    frame["longitude"] = float(station["longitude"])
    frame["elevation_m"] = float(payload.get("elevation", float("nan")))
    meta = {
        "station_id": station["id"],
        "station": station["name"],
        "requested_latitude": station["latitude"],
        "requested_longitude": station["longitude"],
        "api_latitude": payload.get("latitude"),
        "api_longitude": payload.get("longitude"),
        "elevation_m": payload.get("elevation"),
        "timezone": payload.get("timezone"),
        "utc_offset_seconds": payload.get("utc_offset_seconds"),
        "n_days": int(n),
        "start_date": str(dates.min().date()),
        "end_date": str(dates.max().date()),
        "missing_by_variable": {k: int(frame[k].isna().sum()) for k in dcfg["daily_variables"]},
        "daily_units": payload.get("daily_units", {}),
        "request_params": params,
    }
    return frame, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="下载 Open-Meteo 默认多源历史日尺度气象数据")
    parser.add_argument("--force", action="store_true", help="忽略缓存并重新请求 API")
    args = parser.parse_args()
    cfg = load_config()
    raw_path = rel_path(cfg["data"]["raw_file"])
    meta_path = rel_path(cfg["data"]["metadata_file"])
    log_path = rel_path(cfg["data"]["download_log"])
    if raw_path.exists() and meta_path.exists() and not args.force:
        print(f"[skip] 原始数据已存在: {raw_path.relative_to(ROOT)}（使用 --force 重新下载）")
        return
    frames: list[pd.DataFrame] = []
    metas: list[dict[str, Any]] = []
    for station in cfg["data"]["stations"]:
        frame, meta = fetch_station(cfg, station, force=args.force)
        frames.append(frame)
        metas.append(meta)
        print(f"  -> {meta['n_days']} 天, {meta['start_date']} ~ {meta['end_date']}, 缺测 {sum(meta['missing_by_variable'].values())} 个单元")
    raw = pd.concat(frames, ignore_index=True)
    raw = raw.sort_values(["station_id", "date"]).reset_index(drop=True)
    expected_days = (pd.Timestamp(cfg["data"]["end_date"]) - pd.Timestamp(cfg["data"]["start_date"])).days + 1
    for station_id, g in raw.groupby("station_id"):
        if len(g) != expected_days:
            print(f"[warn] {station_id}: 预期 {expected_days} 天，实际 {len(g)} 天")
    write_csv(raw, raw_path)
    meta_df = pd.DataFrame(metas).drop(columns=["missing_by_variable", "daily_units", "request_params"], errors="ignore")
    write_csv(meta_df, meta_path)
    sha256 = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    log = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_name": cfg["data"]["source_name"],
        "source_name_cn": cfg["data"].get("source_name_cn", cfg["data"]["source_name"]),
        "source_url": cfg["data"]["source_url"],
        "api_url": cfg["data"]["api_url"],
        "request_models_param": "not specified (uses API default best-match multi-source archive)",
        "requested_period": {"start": cfg["data"]["start_date"], "end": cfg["data"]["end_date"]},
        "timezone": cfg["data"]["timezone"],
        "stations": metas,
        "raw_file": cfg["data"]["raw_file"],
        "raw_rows": int(len(raw)),
        "raw_columns": list(raw.columns),
        "raw_sha256": sha256,
        "notes": [
            "Open-Meteo Historical Weather API 免费公开接口。官方文档说明默认历史数据综合 ERA5 (0.25°, 1940起)、ERA5-Land (0.1°, 1950起) 与 ECMWF IFS (9 km, 2017起) 等多源数据；本次请求未指定 models 参数，使用 API 默认最佳匹配，不能逐日归因于单一产品。",
            "来源核验（2026-12-30）：北京 2023-07-29~31 默认/存储降水 [26.2, 55.8, 76.6] mm，显式 models=era5 为 [22.3, 79.9, 76.3] mm，证明存储序列并非纯 ERA5；详见 data/README.md 与 data/raw/provenance_check.json。",
            "原始响应按返回单位保存：风速 km/h、日照 s；清洗阶段转换为 m/s 与小时。",
            "数据为网格再分析/模式产品，并非气象站实测；站点坐标为请求点坐标，API 返回最近网格点坐标。",
        ],
    }
    save_json(log, log_path)
    print("=" * 78)
    print(f"已保存原始数据: {raw_path.relative_to(ROOT)} ({len(raw)} 行 × {len(raw.columns)} 列)")
    print(f"站点元数据: {meta_path.relative_to(ROOT)}")
    print(f"下载日志: {log_path.relative_to(ROOT)}")
    print(f"SHA256: {sha256}")
    print("=" * 78)


if __name__ == "__main__":
    main()
