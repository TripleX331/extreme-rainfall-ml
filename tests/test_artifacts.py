"""交付产物测试：图表、README、报告 PDF、notebook 与仓库卫生。"""
from __future__ import annotations

import json
import re
from pathlib import Path

import nbformat
import pytest
import yaml
from PIL import Image

from conftest import ROOT

REQUIRED_FIGURES = [
    "variable_distribution.png", "extreme_count.png", "correlation_heatmap.png",
    "model_metrics_comparison.png", "feature_count_performance.png",
    "pca_explained_variance.png", "roc_curve.png", "pr_curve.png",
    "confusion_matrix.png", "feature_importance.png", "error_bars.png",
]
RECOMMENDED_FIGURES = [
    "feature_selection_comparison.png", "imbalance_comparison.png",
    "threshold_sensitivity.png", "station_season_performance.png", "cv_stability.png",
]
REQUIRED_RESULTS = [
    "model_comparison.csv", "feature_comparison.csv", "pca_comparison.csv", "confusion_matrix.csv",
    "predictions_test.csv", "best_config.json", "selection_candidates.csv",
    "feature_selection_comparison.csv", "feature_selection_runs.csv", "pca_variance.csv", "pca_runs.csv",
    "feature_rank.json",
    "imbalance_comparison.csv", "imbalance_runs.csv", "threshold_sensitivity.csv",
    "threshold_sensitivity_runs.csv", "cv_results.csv", "cv_summary.csv", "cv_fold_summary.csv",
    "feature_importance.csv", "station_season_performance.csv", "bootstrap_ci.csv",
    "outlier_robustness.csv", "experiment_log.json", "primary_test_predictions.csv",
    "selected_features_top20.csv", "selected_features_by_k.csv", "precipitation_context.csv",
]


def _has_number(text: str, value: float, pct: bool = True, tol: float = 0.0006) -> bool:
    """检查文本中是否出现给定数值（支持 0.xxx / xx.x% 两种常见写法，按四舍五入容差）。"""
    for m in re.finditer(r"(?<![\d.])(\d+\.\d+)(?![\d.])", text):
        v = float(m.group(1))
        if abs(v - value) <= tol:
            return True
        if pct and abs(v - value * 100) <= tol * 100:
            return True
    # 允许整数百分比（如 44%）或整数计数（单独处理）
    if pct:
        for m in re.finditer(r"(\d+)%", text):
            if abs(int(m.group(1)) - value * 100) <= 0.6:
                return True
    return False


def test_required_figures_exist_and_are_valid():
    manifest = json.loads((ROOT / "figures/figure_manifest.json").read_text(encoding="utf-8"))
    assert isinstance(manifest, list) and len(manifest) >= 11
    manifest_files = {Path(item["file"]).name for item in manifest}
    for item in manifest:
        assert set(["file", "title", "source"]).issubset(item.keys())
        assert item["title"].strip() and item["source"].strip()
    for name in REQUIRED_FIGURES:
        p = ROOT / "figures" / name
        assert p.exists(), f"缺少必需图表 {name}"
        assert p.stat().st_size > 30_000, f"{name} 过小，可能为空白或占位图"
        with Image.open(p) as im:
            assert im.format == "PNG", name
            w, h = im.size
            im.verify()
        assert w >= 900 and h >= 450, f"{name} 尺寸过小: {w}x{h}"
        assert name in manifest_files, f"{name} 未登记在 figure_manifest.json"
    for name in RECOMMENDED_FIGURES:
        p = ROOT / "figures" / name
        if p.exists():
            assert p.stat().st_size > 20_000
            with Image.open(p) as im:
                im.verify()
            assert name in manifest_files, f"{name} 未登记在 manifest"
    # 根目录与 docs/report 不应残留临时预览/草稿文件
    for junk in ["nb_preview", "extreme_rainfall_ipython", "audit_preview"]:
        assert not (ROOT / junk).exists(), f"残留临时目录 {junk}"
    for pat in ["_draft*", "html_test*", "font_test*", "_draft_p*.png"]:
        assert not list((ROOT / "docs").glob(pat)), f"docs/ 残留临时文件 {pat}"
    for pat in ["_draft*", "*.tmp"]:
        assert not list((ROOT / "report").glob(pat)), f"report/ 残留临时文件 {pat}"


def test_all_required_results_exist_and_parse():
    import pandas as pd
    for name in REQUIRED_RESULTS:
        p = ROOT / "results" / name
        assert p.exists(), f"缺少结果文件 {name}"
        assert p.stat().st_size > 100, f"{name} 为空"
        if name.endswith(".csv"):
            df = pd.read_csv(p, encoding="utf-8-sig")
            assert len(df) > 0, name
            assert len(df.columns) > 0, name
        else:
            obj = json.loads(p.read_text(encoding="utf-8"))
            assert isinstance(obj, dict) and len(obj) > 0, name


def test_experiment_log_completeness():
    log = json.loads((ROOT / "results/experiment_log.json").read_text(encoding="utf-8"))
    assert log["project"] == "extreme-rainfall-ml"
    assert log["seeds"] == [42, 2024, 7, 123, 2025]
    assert log["primary_seed"] == 42
    assert log["all_key_results_generated"] is True
    assert "finished_at_utc" in log
    env = log["environment"]
    for k in ["python", "numpy", "pandas", "scikit_learn", "xgboost"]:
        assert k in env and env[k], k
    sections = log["sections"]
    for s in ["E1", "E2", "E3", "E4", "E5", "E6", "E7"]:
        assert s in sections, f"experiment_log 缺少 {s}"
    assert sections["E1"]["runs"] == 60
    assert sections["E2"]["runs"] == 80
    assert sections["E3"]["runs"] == 80
    assert sections["E4"]["runs"] == 100
    assert sections["E5"]["runs"] == 60
    assert sections["E6"]["runs"] == 48
    assert sections["E7"]["primary_model"] == "logistic_regression"
    assert sections["E7"]["primary_group"] == "F2"
    assert sections["E7"]["raw_reproduction_pr_auc_diff"] <= 1e-9
    best = json.loads((ROOT / "results/best_config.json").read_text(encoding="utf-8"))
    assert sections["E1"]["best_config"]["model"] == best["model"]
    assert sections["E1"]["best_config"]["feature_group"] == best["feature_group"]
    assert log["E2_E7_duration_sec"] > 0


def test_requirements_and_environment_config():
    text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    for pkg in ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "matplotlib",
                "PyYAML", "pytest", "nbformat", "nbclient", "ipykernel", "PyMuPDF"]:
        assert re.search(rf"^{re.escape(pkg)}==", text, flags=re.M), f"requirements.txt 缺少固定版本 {pkg}"
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["project"]["name"] == "extreme-rainfall-ml"
    assert cfg["models"]["seeds"] == [42, 2024, 7, 123, 2025]
    assert cfg["labels"]["primary_quantile"] == 0.95
    assert cfg["split"]["train_end"] == "2020-12-31"
    assert cfg["split"]["val_end"] == "2022-06-30"
    # 必要脚本齐备
    for s in ["00_download_data.py", "01_check_data.py", "02_clean_data.py", "03_make_features.py",
              "04_make_labels.py", "05_train_models.py", "06_feature_analysis.py", "07_make_figures.py",
              "08_make_report.py"]:
        assert (ROOT / "src" / s).exists(), f"缺少脚本 {s}"
    assert (ROOT / "run_all.ps1").exists()
    assert (ROOT / "LICENSE").exists()
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for token in [".venv/", "__pycache__/", ".pytest_cache/", ".ipynb_checkpoints/"]:
        assert token in gitignore


def test_readme_sections_commands_and_key_numbers():
    p = ROOT / "README.md"
    assert p.exists() and p.stat().st_size > 8_000
    text = p.read_text(encoding="utf-8")
    for kw in ["项目目标", "数据来源", "运行环境", "安装", "运行顺序", "主要结果",
               "个人贡献", "项目不足", "后续计划", "参考资料", "运行截图", "pytest",
               "docs/run_screenshot.png", "docs/project_report.pdf"]:
        assert kw in text, f"README 缺少 {kw}"
    for cmd in ["python src/00_download_data.py", "python src/01_check_data.py",
                "python src/02_clean_data.py", "python src/03_make_features.py",
                "python src/04_make_labels.py", "python src/05_train_models.py",
                "python src/06_feature_analysis.py", "python src/07_make_figures.py"]:
        assert cmd in text, f"README 缺少运行命令 {cmd}"
    # 不允许残留未完成占位符（作者姓名占位除外）
    for bad in ["结果待", "待 E2", "待补全", "TODO", "TBD", "待生成"]:
        assert bad not in text, f"README 残留占位符: {bad}"
    # 关键结果数字（来自 results/，允许 0.375/37.5% 两种格式）
    for val, name in [(0.375, "主配置 test PR-AUC"), (0.441, "主配置 test F1"),
                      (0.495, "主配置 test Recall"), (0.899, "主配置 test ROC-AUC"),
                      (0.357, "主配置 val PR-AUC")]:
        assert _has_number(text, val), f"README 未出现 {name}≈{val}"
    assert "588" in text and ("10,935" in text or "10935" in text), "README 缺少样本量/事件数"
    for token in ["8.90", "9.20", "7.82"]:
        assert token in text, f"README 缺少关键阈值 {token}"
    # 诚实性关键词与数据来源/许可
    for kw in ["95%", "自定义", "再分析", "CC BY 4.0", "2022-07-01", "2023-12-31", "bootstrap", "ERA5-Land"]:
        assert kw in text, f"README 缺少诚实性/数据说明关键词 {kw}"
    assert any(k in text for k in ["多源", "最佳匹配", "multi-source"]), "README 需说明默认多源数据口径"
    assert "纯 ERA5" not in text, "README 不应将数据表述为纯 ERA5"
    assert "有效秩" in text and "43" in text, "README 需说明 F3 有效秩 43 / 共线性"
    assert "E6_PENDING" not in text and "PENDING" not in text, "README 残留 E6/其他占位符"
    assert "不具统计显著性" not in text, "未做正式显著性检验，不应断言不具统计显著性"
    # 不能使用不存在的 venv powershell.exe 路径
    assert r".venv\Scripts\powershell.exe" not in text
    # 建模表尺寸描述不能写成 58 列
    assert "58 个工艺特征列" not in text and "58个工艺特征列" not in text


def test_report_pdf_structure_content_and_consistency():
    import pymupdf
    pdf_path = ROOT / "docs/project_report.pdf"
    assert pdf_path.exists(), "缺少 docs/project_report.pdf"
    assert pdf_path.stat().st_size > 500_000, "PDF 过小，可能未嵌入图表"
    doc = pymupdf.open(pdf_path)
    try:
        n_pages = len(doc)
        assert 8 <= n_pages <= 16, f"报告页数 {n_pages} 不在 8–16 页范围（压缩版目标 12–15，最多 16）"
        text = "\n".join(page.get_text() for page in doc)
        assert len(text) > 12_000, "报告文本量过少"
        assert "\ufffd" not in text
        for kw in ["研究背景", "研究问题", "数据来源", "标签定义", "数据清洗", "特征工程",
                   "数据划分", "评价指标", "实验结果", "高维", "过拟合", "误差",
                   "项目不足", "后续", "个人贡献", "参考资料"]:
            assert kw in text, f"报告缺少章节/主题: {kw}"
        # 第 1 节通常是摘要/背景，不强制标题字面，但“不足/改进/贡献/参考”必须在
        for kw in ["Open-Meteo", "ERA5", "Hersbach", "PR-AUC", "F1", "Recall",
                   "95%", "588", "8.90", "9.20", "7.82", "2022-07-01", "2023-12-31",
                   "个人贡献", "参考资料", "ERA5-Land"]:
            assert kw in text, f"报告缺少关键内容: {kw}"
        assert any(k in text for k in ["多源", "最佳匹配", "multi-source"]), "报告需说明默认多源数据口径"
        for val, name in [(0.375, "主配置 test PR-AUC"), (0.441, "主配置 test F1"),
                          (0.495, "主配置 test Recall"), (0.899, "主配置 test ROC-AUC"),
                          (0.357, "主配置 val PR-AUC")]:
            assert _has_number(text, val), f"报告未出现 {name}≈{val}"
        assert ("10,935" in text or "10935" in text), "报告缺少建模样本量 10,935"
        for token in ["19"]:
            assert token in text, f"报告缺少关键数字/说明: {token}"
        assert "有效秩" in text and "43" in text, "报告需说明 F3 有效秩 43 / 共线性"
        # 多数类基线准确率与 bootstrap 置信区间（允许小数或百分数写法）
        assert _has_number(text, 0.939) or _has_number(text, 0.9387), "报告需给出多数类基线准确率"
        assert _has_number(text, 0.290) and _has_number(text, 0.475), "报告需给出主配置 PR-AUC bootstrap 95% CI"
        # 必须明确承认 Accuracy 陷阱/多数类基线或类别不平衡
        assert any(k in text for k in ["多数类", "类别不平衡", "不平衡"]), "报告需讨论类别不平衡/多数类基线"
        assert any(k in text for k in ["自定义", "不等同", "并非官方", "不是官方"]), "报告需说明 q95 为自定义口径"
        # 占位符检查（允许作者姓名“请填写”）
        for bad in ["待补", "待生成", "TODO", "TBD", "结果待", "XXX", "【待"]:
            assert bad not in text, f"报告残留占位符: {bad}"
        # 嵌入图片数量与分布
        img_pages = sum(1 for page in doc if page.get_images(full=True))
        assert img_pages >= 7, f"报告仅 {img_pages} 页含图，至少应嵌入 8 张核心图表"
        assert n_pages - img_pages >= 3, "报告应有足够文字/表格页，不应全是图"
        # 书签/大纲（08 脚本应写入）可选检查：若存在应 >=8 条
        toc = doc.get_toc()
        if toc:
            assert len(toc) >= 8
    finally:
        doc.close()
    html_path = ROOT / "docs/project_report.html"
    assert html_path.exists() and html_path.stat().st_size > 20_000
    html_text = html_path.read_text(encoding="utf-8")
    assert "个人贡献" in html_text and "参考资料" in html_text


def test_notebook_executed_with_eda_and_results_sections():
    p = ROOT / "notebooks/exploratory_analysis.ipynb"
    assert p.exists()
    nb = nbformat.read(p, as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 7
    assert all(c.execution_count is not None for c in code_cells), "notebook 存在未执行代码单元"
    errors = [o for c in code_cells for o in c.get("outputs", []) if o.output_type == "error"]
    assert not errors, f"notebook 有未修复错误: {[e.ename for e in errors]}"
    stderr = [o for c in code_cells for o in c.get("outputs", []) if o.output_type == "stream" and o.name == "stderr"]
    assert not stderr, f"notebook 存在 stderr 警告: {[s.text[:120] for s in stderr]}"
    images = [o for c in code_cells for o in c.get("outputs", []) if "image/png" in o.get("data", {})]
    assert len(images) >= 7, f"notebook 仅 {len(images)} 张图，应包含 EDA 图与结果图"
    text_out = "\n".join(o.get("text", "") for c in code_cells for o in c.get("outputs", [])
                          if o.output_type == "stream")
    assert "结果文件状态: 已生成" in text_out, "notebook 结果节尚未在结果生成后重跑"
    assert "E1 测试集 PR-AUC" in text_out
    assert "E2 特征选择" in text_out and "E3 PCA" in text_out
    assert "E4 类别不平衡" in text_out and "E5 标签阈值敏感性" in text_out
    assert "E6 训练期扩展窗口时间序列 CV" in text_out
    assert "E7 主配置验证集置换重要性" in text_out
    sources = "\n".join(c.source for c in nb.cells)
    for kw in ["数据概览", "标签定义", "极端事件的时间与站点分布", "特征相关结构", "建模结果概览", "高维特征分析"]:
        assert kw in sources, f"notebook 缺少章节 {kw}"
    assert (ROOT / "notebooks/build_notebook.py").exists()


def test_run_screenshot_and_log_and_verification_docs():
    shot = ROOT / "docs/run_screenshot.png"
    assert shot.exists(), "缺少 docs/run_screenshot.png"
    assert shot.stat().st_size > 20_000
    with Image.open(shot) as im:
        assert im.format == "PNG"
        assert im.width >= 800 and im.height >= 450
        im.verify()
    log = ROOT / "docs/run_log.txt"
    assert log.exists() and log.stat().st_size > 500
    lt = log.read_text(encoding="utf-8", errors="ignore")
    assert any(k in lt for k in ["run_all", "05_train_models", "E1", "pytest", "all steps finished"])
    ver = ROOT / "docs/verification.md"
    assert ver.exists() and ver.stat().st_size > 2_000
    vt = ver.read_text(encoding="utf-8")
    for kw in ["pytest", "独立复算", "泄漏", "发现", "结论", "pass"]:
        assert kw.lower() in vt.lower() or kw in vt, f"verification.md 缺少 {kw}"
    # README 引用的验证文档必须存在
    assert "docs/verification.md" in (ROOT / "README.md").read_text(encoding="utf-8")
