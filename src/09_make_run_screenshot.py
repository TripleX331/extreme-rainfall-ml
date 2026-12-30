"""09_make_run_screenshot.py — 把真实运行日志节选渲染为终端风格截图（可选）。

背景：本机桌面终端自动化未获授权，因此不伪造“桌面截屏”，而是读取最终
`docs/run_log.txt` 中的真实输出，节选关键片段后用 Chrome 无头模式渲染为 PNG。
图片底部与 README 都会明确标注“真实运行日志渲染，非桌面截屏”。

用法：
    python src/09_make_run_screenshot.py
"""
from __future__ import annotations

import html
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "docs" / "run_log.txt"
HTML_PATH = ROOT / "docs" / "run_screenshot.html"
IMG_PATH = ROOT / "docs" / "run_screenshot.png"
CHROME_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]


def read_log(path: Path) -> str:
    for enc in ("utf-8-sig", "utf-16", "utf-8", "gbk"):
        try:
            text = path.read_text(encoding=enc)
            if "\x00" in text:
                continue
            return text
        except (UnicodeError, LookupError):
            continue
    raw = path.read_bytes()
    return raw.decode("utf-8", errors="replace")


def clean(text: str) -> str:
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    return text.replace("\ufeff", "").replace("\x00", "").replace("\r", "").rstrip()


def parse_sections(text: str) -> tuple[dict[str, list[str]], list[str]]:
    sections: dict[str, list[str]] = {"__banner__": [], "__tail__": []}
    current = "__banner__"
    commands: list[str] = []
    for raw in text.splitlines():
        line = clean(raw)
        if not line.strip():
            continue
        m = re.search(r"\[run_all\] >>> (.*)", line)
        if m:
            current = m.group(1).strip()
            commands.append(current)
            sections[current] = []
            continue
        if line.startswith("[run_all] all steps"):
            sections["__tail__"].append(line)
        elif line.startswith("[run_all] start"):
            sections["__banner__"].append(line)
        else:
            sections.setdefault(current, []).append(line)
    return sections, commands


def find_section(sections: dict[str, list[str]], needle: str) -> list[str]:
    for key, lines in sections.items():
        if needle in key:
            return lines
    return []


def table_after(lines: list[str], heading: str, n_rows: int) -> list[str]:
    for i, line in enumerate(lines):
        if heading in line:
            out = [line]
            for nxt in lines[i + 1:]:
                if not nxt.strip():
                    break
                out.append(nxt)
                if len(out) >= n_rows:
                    break
            return out
    return []


def pick_lines(lines: list[str], patterns: list[str], limit: int | None = None) -> list[str]:
    out = []
    for line in lines:
        if any(re.search(p, line) for p in patterns):
            out.append(line)
            if limit is not None and len(out) >= limit:
                break
    return out


def build_transcript(sections: dict[str, list[str]], commands: list[str]) -> list[tuple[str, str]]:
    """返回 [(kind, text)]；kind ∈ {cmd, out, head, ok, dim, note}。"""
    rows: list[tuple[str, str]] = []
    banner = sections.get("__banner__", [])
    rows.append(("cmd", "powershell -ExecutionPolicy Bypass -File run_all.ps1"))
    rows.extend(("out", x) for x in banner[:1])
    # 01
    s01 = find_section(sections, "01_check_data.py")
    rows.append(("cmd", "python src/01_check_data.py"))
    rows.extend(("head", x) for x in pick_lines(s01, [r"^01 数据检查"])[:1])
    rows.extend(("out", x) for x in pick_lines(s01, [r"^数据来源", r"^时间范围", r"^站点数量", r"^样本数量", r"^重复记录", r"^物理范围违规"]))
    # 04
    s04 = find_section(sections, "04_make_labels.py")
    rows.append(("cmd", "python src/04_make_labels.py"))
    rows.extend(("head", x) for x in pick_lines(s04, [r"^04 标签定义"])[:1])
    rows.extend(("out", x) for x in table_after(s04, "数据划分:", 5))
    rows.extend(("out", x) for x in table_after(s04, "主标签按站点:", 6))
    # 05
    s05 = find_section(sections, "05_train_models.py")
    rows.append(("cmd", "python src/05_train_models.py"))
    rows.extend(("head", x) for x in pick_lines(s05, [r"^05 主实验 E1"])[:1])
    e1_last = pick_lines(s05, [r"^\[E1 60/60\]"])[:1] or pick_lines(s05, [r"^\[E1 "])[-1:]
    rows.extend(("dim", x) for x in e1_last)
    rows.extend(("ok", x) for x in pick_lines(s05, [r"^主配置（验证集 PR-AUC 最高）"], limit=1))
    rows.extend(("out", x) for x in pick_lines(s05, [r"^E1 用时"], limit=1))
    # 06
    s06 = find_section(sections, "06_feature_analysis.py")
    rows.append(("cmd", "python src/06_feature_analysis.py"))
    rows.extend(("head", x) for x in pick_lines(s06, [r"^06 高维特征与误差分析"])[:1])
    rows.extend(("out", x) for x in table_after(s06, "E6 扩展窗口 CV 验证集 PR-AUC", 6))
    rows.extend(("out", x) for x in pick_lines(s06, [r"^E6 用时"], limit=1))
    rows.extend(("ok", x) for x in pick_lines(s06, [r"^06 全部补充实验完成"], limit=1))
    # pytest
    sp = find_section(sections, "pytest")
    rows.append(("cmd", "python -m pytest -q tests"))
    passed = [x for x in sp if re.search(r"\d+ passed", x)]
    if passed:
        rows.extend(("dim", x) for x in sp if x.strip().endswith("%]") and "[" in x)
        rows.append(("ok", passed[-1]))
    else:
        rows.extend(("out", x) for x in sp[-2:])
    # tail
    rows.extend(("ok", x) for x in sections.get("__tail__", [])[:1])
    return rows


def render_html(rows: list[tuple[str, str]]) -> str:
    css = """
    * { box-sizing: border-box; }
    html, body { margin: 0; padding: 0; background: #0b0e14; }
    body { font-family: "Cascadia Mono", "Consolas", "Microsoft YaHei", monospace; }
    .window { width: 1500px; min-height: 1000px; background: #0d1117; color: #d7dde8; }
    .titlebar { height: 42px; background: #20242c; display: flex; align-items: center; padding: 0 16px; border-bottom: 1px solid #30363d; }
    .dots { display: flex; gap: 8px; margin-right: 16px; }
    .dot { width: 11px; height: 11px; border-radius: 50%; }
    .title { color: #aab2bf; font-size: 14px; font-family: "Microsoft YaHei", "Segoe UI", sans-serif; letter-spacing: .2px; }
    .badge { margin-left: auto; font-size: 12px; color: #9fb6cd; border: 1px solid #34495e; border-radius: 12px; padding: 3px 10px; font-family: "Microsoft YaHei", sans-serif; }
    .terminal { padding: 18px 26px 14px 26px; font-size: 13.1px; line-height: 1.63; white-space: pre-wrap; word-break: break-all; }
    .row { display: flex; gap: 8px; }
    .prompt { color: #58d68d; font-weight: 700; flex: 0 0 auto; }
    .cmd { color: #f7dc6f; }
    .out { color: #c9d3df; }
    .head { color: #7fb3ff; font-weight: 700; }
    .ok { color: #7ee787; font-weight: 700; }
    .dim { color: #7d8794; }
    .note { color: #7d8794; font-size: 11.5px; padding: 8px 26px 14px 26px; border-top: 1px solid #21262d; margin-top: 8px; font-family: "Microsoft YaHei", "Segoe UI", sans-serif; }
    .note b { color: #aab2bf; }
    .cursor { display: inline-block; width: 8px; height: 15px; background: #58d68d; vertical-align: -2px; margin-left: 2px; }
    """
    body = []
    for kind, text in rows:
        cls = kind if kind in {"cmd", "out", "head", "ok", "dim"} else "out"
        prefix = '<span class="prompt">PS&gt;</span> ' if kind == "cmd" else ""
        body.append(f'<div class="row">{prefix}<span class="{cls}">{html.escape(text)}</span></div>')
    body.append('<div class="row"><span class="prompt">PS&gt;</span> <span class="cursor"></span></div>')
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><style>{css}</style></head>
<body><div class="window">
  <div class="titlebar"><div class="dots"><div class="dot" style="background:#ff5f57"></div><div class="dot" style="background:#febc2e"></div><div class="dot" style="background:#28c840"></div></div>
    <div class="title">Windows PowerShell — extreme-rainfall-ml</div>
    <div class="badge">真实运行日志渲染</div></div>
  <div class="terminal">{"".join(body)}</div>
  <div class="note"><b>说明：</b>本图由真实运行日志 <b>docs/run_log.txt</b> 节选渲染（非桌面截屏；为便于阅读省略了中间输出与部分表格）。完整命令、日志与结果文件见仓库；报告与 README 中的数字均来自同一次端到端复跑。</div>
</div></body></html>"""


def main() -> None:
    if not LOG_PATH.exists():
        raise FileNotFoundError(f"未找到 {LOG_PATH}；请先运行 run_all.ps1 或依次运行 00–08 与 pytest")
    text = read_log(LOG_PATH)
    sections, _ = parse_sections(text)
    rows = build_transcript(sections, [])
    if len(rows) < 10:
        return_main = None
        raise RuntimeError("未能从日志解析出足够内容")
    HTML_PATH.write_text(render_html(rows), encoding="utf-8")
    chrome = next((p for p in CHROME_CANDIDATES if p.exists()), None)
    if chrome is None:
        raise FileNotFoundError("未找到 Chrome/Edge，无法渲染 PNG")
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [str(chrome), "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-sandbox",
               f"--user-data-dir={tmp}", "--force-device-scale-factor=1",
               "--window-size=1500,1160", f"--screenshot={IMG_PATH}", HTML_PATH.as_uri()]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    if not IMG_PATH.exists():
        raise RuntimeError(f"Chrome 截图失败: {proc.stderr[-1000:]}")
    print(f"[saved] {IMG_PATH.relative_to(ROOT)} ({IMG_PATH.stat().st_size/1024:.0f} KB, {len(rows)} 行真实日志节选)")
    print(f"[saved] {HTML_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
