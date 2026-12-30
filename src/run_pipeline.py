"""run_pipeline.py — 端到端复现驱动（由 run_all.ps1 调用，亦可直接运行）。

设计目的：避免 Windows PowerShell 5.1 在管道中按系统 ANSI 代码页解码 Python 中文
输出导致日志乱码。本驱动由 Python 直接以 UTF-8 捕获每个脚本输出并写入
`docs/run_log.txt`，保证日志、README 与截图一致。

流程：00→08 → 09（先生成一次截图）→ pytest → 写结束行 → 09（刷新截图，纳入 pytest 结果）。
用法：
    python src/run_pipeline.py [--force-download]
开发调试（只运行部分步骤且不跑测试/刷新截图）：
    python src/run_pipeline.py --only 01,04
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "docs" / "run_log.txt"
PY_EXE = sys.executable

SCRIPT_STEPS = [
    ("00", "00_download_data.py"),
    ("01", "01_check_data.py"),
    ("02", "02_clean_data.py"),
    ("03", "03_make_features.py"),
    ("04", "04_make_labels.py"),
    ("05", "05_train_models.py"),
    ("06", "06_feature_analysis.py"),
    ("07", "07_make_figures.py"),
    ("08", "08_make_report.py"),
    ("09", "09_make_run_screenshot.py"),
]


def iso_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def append_log(text: str) -> None:
    """逐行追加 UTF-8 日志（每次打开/关闭，便于 09 在运行中读取）。"""
    with open(LOG_PATH, "a", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")
    print(text, flush=True)


def run_command(cmd: list[str], display: str, log: bool = True, allow_fail: bool = False) -> int:
    if log:
        append_log("[run_all] >>> " + display)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    proc = subprocess.Popen(
        cmd, cwd=str(ROOT), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.rstrip("\r\n")
        if log:
            append_log(line)
        else:
            print(line, flush=True)
    code = proc.wait()
    if code != 0 and not allow_fail:
        raise RuntimeError(f"Command failed (exit={code}): {display}")
    return code


def refresh_screenshot() -> int:
    """在 pytest 后刷新截图，使其包含真实的 pytest 通过行与结束行；不追加日志。"""
    try:
        return run_command([PY_EXE, "src/09_make_run_screenshot.py"],
                           "python src/09_make_run_screenshot.py (refresh)", log=False, allow_fail=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] screenshot refresh failed: {exc}", flush=True)
        return 1


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end reproduction driver")
    parser.add_argument("--force-download", action="store_true", help="pass --force to 00_download_data.py")
    parser.add_argument("--only", default="", help="developer option: comma-separated step codes, e.g. 01,04; skips pytest")
    args = parser.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    os.chdir(ROOT)
    (ROOT / "docs").mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    only = {s.strip().zfill(2) for s in args.only.split(",") if s.strip()}
    LOG_PATH.write_text("", encoding="utf-8")
    append_log(f"[run_all] start {iso_now()}")
    for code, script in SCRIPT_STEPS:
        if only and code not in only:
            continue
        cmd = [PY_EXE, f"src/{script}"]
        display = f"python src/{script}"
        if code == "00" and args.force_download:
            cmd.append("--force")
            display += " --force"
        run_command(cmd, display)
    if only:
        append_log(f"[run_all] partial run ({args.only}) finished in {time.perf_counter() - t0:.1f} s")
        return
    # pytest: initial screenshot already exists from 09 step above
    run_command([PY_EXE, "-m", "pytest", "-q", "tests"], "python -m pytest -q tests")
    elapsed = time.perf_counter() - t0
    append_log(f"[run_all] all steps + tests finished in {elapsed:.1f} s at {iso_now()}")
    refresh_screenshot()
    print("[run_all] log: docs/run_log.txt", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        try:
            append_log(f"[run_all] FAILED: {exc}")
        except Exception:
            pass
        print(f"[run_all] FAILED: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
