#!/usr/bin/env python3
"""08_make_report.py — 读取 results/ 与 figures/，生成中文 HTML 报告并打印为 PDF。

用法：
    python src/08_make_report.py            # 生成 docs/project_report.html 与 .pdf
    python src/08_make_report.py --draft    # 仅用于排版调试（结果未齐时）

流程：
1. 从 results/*.csv|json 读取真实实验数字，组装 HTML（report/report.css 控制版式）。
2. 第一遍 Chrome/Edge 无头打印 → 读取每节所在 PDF 页码 → 回填目录页码。
3. 第二遍打印最终 PDF → PyMuPDF 写入页眉、页脚、页码、书签与元数据。
"""
from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from common import MODEL_LABELS, MODEL_ORDER  # noqa: E402
RESULTS = ROOT / 'results'
FIGURES = ROOT / 'figures'
DOCS = ROOT / 'docs'
REPORT_DIR = ROOT / 'report'
CSS_FILE = REPORT_DIR / 'report.css'
HTML_PATH = DOCS / 'project_report.html'
PDF_PATH = DOCS / 'project_report.pdf'

CHROME_CANDIDATES = [
    Path(r'C:\Program Files\Google\Chrome\Application\chrome.exe'),
    Path(r'C:\Program Files (x86)\Google\Chrome\Application\chrome.exe'),
    Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'),
    Path(r'C:\Program Files\Microsoft\Edge\Application\msedge.exe'),
]

REPORT_DATE = '2026 年 12 月'

SECTIONS = [
    ('sec1', '1', '研究背景', '研究背景'),
    ('sec2', '2', '研究问题', '研究问题'),
    ('sec3', '3', '数据来源', '数据来源'),
    ('sec4', '4', '标签定义', '标签定义'),
    ('sec5', '5', '数据清洗', '数据清洗'),
    ('sec6', '6', '特征工程', '特征工程'),
    ('sec7', '7', '数据划分', '数据划分'),
    ('sec8', '8', '模型与参数', '模型与参数'),
    ('sec9', '9', '评价指标', '评价指标'),
    ('sec10', '10', '实验结果', '实验结果'),
    ('sec11', '11', '高维特征分析', '高维特征分析'),
    ('sec12', '12', '过拟合与误差分析', '过拟合与误差分析'),
    ('sec13', '13', '项目不足', '项目不足'),
    ('sec14', '14', '后续改进', '后续改进'),
    ('sec15', '15', '个人贡献', '个人贡献'),
    ('sec16', '16', '参考资料', '参考资料'),
]

_figmap: dict[str, int] = {}
_tabmap: dict[str, int] = {}
_fig_seq = [0]
_tab_seq = [0]


def esc(value: Any) -> str:
    return html.escape(str(value), quote=False)


def fnum(value: Any, digits: int = 3) -> str:
    if value is None:
        return '—'
    try:
        v = float(value)
    except (TypeError, ValueError):
        return esc(value)
    if pd.isna(v):
        return '—'
    return f'{v:.{digits}f}'


def pct(value: Any, digits: int = 2) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return '—'
    if pd.isna(v):
        return '—'
    return f'{v * 100:.{digits}f}%'


def pm(mean: Any, std: Any, digits: int = 3) -> str:
    try:
        m, s = float(mean), float(std)
    except (TypeError, ValueError):
        return '—'
    if pd.isna(m):
        return '—'
    if pd.isna(s):
        return f'{m:.{digits}f}'
    return f'{m:.{digits}f} ± {s:.{digits}f}'


def read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / name, encoding='utf-8-sig')


def read_json(name: str) -> dict[str, Any]:
    with open(RESULTS / name, encoding='utf-8') as f:
        return json.load(f)


def add_figure(key: str, filename: str, caption: str, source: str = '', cls: str = 'fig-md') -> str:
    _fig_seq[0] += 1
    n = _fig_seq[0]
    _figmap[key] = n
    src = f'<span class="fsrc">数据来源：{source}</span>' if source else ''
    path = FIGURES / filename
    cls_extra = '' if path.exists() else ' missing-fig'
    return (f'<figure class="figure {cls}{cls_extra}" id="fig-{esc(key)}">'
            f'<img src="../figures/{esc(filename)}" alt="{esc(caption)}">'
            f'<figcaption><b>图 {n}</b>　{caption}{src}</figcaption></figure>')


def add_figure_grid(items: list[tuple[str, str, str, str]], layout_cls: str = '') -> str:
    """两列并排图；每个 tuple = (key, filename, caption, source)。"""
    blocks = []
    for key, filename, caption, source in items:
        _fig_seq[0] += 1
        n = _fig_seq[0]
        _figmap[key] = n
        src = f'<span class="fsrc">数据来源：{source}</span>' if source else ''
        blocks.append(f'<figure class="figure" id="fig-{esc(key)}">'
                      f'<img src="../figures/{esc(filename)}" alt="{esc(caption)}">'
                      f'<figcaption><b>图 {n}</b>　{caption}{src}</figcaption></figure>')
    return f'<div class="figure-grid {layout_cls}">' + ''.join(blocks) + '</div>'


def add_table(key: str, title: str, headers: list[str], rows: list[Any],
              aligns: list[str] | None = None, widths: list[int] | None = None,
              note: str = '', highlight_rows: set[int] | None = None,
              cls: str = '', header_html: bool = False) -> str:
    _tab_seq[0] += 1
    n = _tab_seq[0]
    _tabmap[key] = n
    aligns = aligns or ['c'] * len(headers)
    highlight_rows = highlight_rows or set()
    align_cls = {'l': 'left', 'r': 'right', 'c': ''}
    cols = ''
    if widths:
        cols = '<colgroup>' + ''.join(f'<col style="width:{w}%">' for w in widths) + '</colgroup>'
    th = ''.join(f'<th class="{align_cls[a]}">{h}</th>' for h, a in zip(headers, aligns))
    body = []
    for i, row in enumerate(rows):
        if isinstance(row, tuple) and row and row[0] == '__SUB__':
            body.append(f'<tr class="subhead"><td colspan="{len(headers)}">{row[1]}</td></tr>')
            continue
        cells = []
        for j, (cell, a) in enumerate(zip(row, aligns)):
            cells.append(f'<td class="{align_cls[a]}">{cell}</td>')
        klass = ' class="best"' if i in highlight_rows else ''
        body.append(f'<tr{klass}>{"".join(cells)}</tr>')
    note_html = f'<div class="table-note">{note}</div>' if note else ''
    return (f'<div class="table-wrap {cls}"><div class="table-title"><b>表 {n}</b>　{title}</div>'
            f'<table>{cols}<thead><tr>{th}</tr></thead><tbody>{"".join(body)}</tbody></table>{note_html}</div>')


def resolve_refs(html_text: str) -> str:
    def repl_fig(m: re.Match[str]) -> str:
        key = m.group(1)
        return f'图 {_figmap[key]}' if key in _figmap else m.group(0)
    def repl_tab(m: re.Match[str]) -> str:
        key = m.group(1)
        return f'表 {_tabmap[key]}' if key in _tabmap else m.group(0)
    def repl_sec(m: re.Match[str]) -> str:
        return f'第 {m.group(1)} 章'
    html_text = re.sub(r'@@FIG:([a-zA-Z0-9_]+)@@', repl_fig, html_text)
    html_text = re.sub(r'@@TAB:([a-zA-Z0-9_]+)@@', repl_tab, html_text)
    html_text = re.sub(r'@@SEC:([0-9]+)@@', repl_sec, html_text)
    return html_text


def load_data() -> dict[str, Any]:
    data: dict[str, Any] = {}
    data['labeling'] = read_json('labeling_report.json')
    data['cleaning'] = read_json('cleaning_report.json')
    data['quality'] = read_json('data_quality.json')
    data['feature_report'] = read_json('feature_engineering_report.json')
    data['thresholds'] = read_csv('label_thresholds.csv')
    data['label_stats'] = read_csv('label_statistics.csv')
    data['splits'] = read_csv('split_summary.csv')
    data['event_dist'] = read_csv('extreme_event_distribution.csv')
    data['data_stats'] = read_csv('data_statistics.csv')
    data['modeling'] = pd.read_csv(ROOT / 'config.yaml', nrows=0) if False else None
    data['n_model_rows'] = int(data['labeling']['rows_after_drop'])
    data['n_events'] = int(data['labeling']['extreme_events_after_drop'])
    data['event_rate'] = data['n_events'] / data['n_model_rows']
    return data


def load_results() -> dict[str, Any]:
    required = [
        'best_config.json', 'feature_comparison.csv', 'model_comparison.csv',
        'confusion_matrix.csv', 'feature_selection_comparison.csv', 'pca_comparison.csv',
        'pca_variance.csv', 'imbalance_comparison.csv', 'threshold_sensitivity.csv',
        'cv_results.csv', 'cv_summary.csv', 'feature_importance.csv',
        'station_season_performance.csv', 'bootstrap_ci.csv', 'outlier_robustness.csv',
        'predictions_test.csv', 'primary_test_predictions.csv', 'experiment_log.json',
    ]
    missing = [name for name in required if not (RESULTS / name).exists()]
    if missing:
        raise FileNotFoundError('缺少结果文件: ' + ', '.join(missing))
    out: dict[str, Any] = {}
    for name in required:
        if name.endswith('.json'):
            out[name[:-5]] = read_json(name)
        else:
            out[name[:-4]] = read_csv(name)
    return out


# ============================================================
# 静态数据事实（供多个章节复用）
# ============================================================
def fmt_date_range(row: Any) -> str:
    return f"{row['start_date']} 至 {row['end_date']}"


def cover_html(data: dict[str, Any], results: dict[str, Any] | None) -> str:
    lab = data['labeling']
    splits = data['splits'].set_index('split')
    test_rate = float(splits.loc['test', 'extreme_rate'])
    finding = (
        '<b>核心发现</b>'
        '本报告围绕四个问题展开：前期气象条件是否具有识别力、滞后特征是否带来增益、'
        '高维特征是否造成过拟合，以及特征选择与 PCA 能否提升稳定性。'
        '所有结论均基于严格时间划分、固定随机种子与 5 次重复实验；测试集只用于最终评价。'
    )
    if results is not None:
        best = results['best_config']
        finding = (
            '<b>核心发现</b>'
            f"在严格按时间划分的测试集上，验证集选出的 {esc(best['model_label'])} + {esc(best['feature_group'])}"
            f" 的 PR-AUC 为 {fnum(best['test_pr_auc_mean'])}（事件率基线 {fnum(test_rate)} 的 {best['test_pr_auc_mean'] / test_rate:.1f} 倍）、"
            f"F1 = {fnum(best['test_f1_mean'])}、Recall = {fnum(best['test_recall_mean'])}；但 56 维 F3 特征未超过任何模型的 F1，"
            f"SelectKBest 与 PCA 也未超过简洁基线，且整体指标高度依赖夏季样本与 2023 年“23·7”过程。前期气象条件有信号，但精确率、阈值口径与分布漂移仍是主要瓶颈。"
        )
    return f'''<section class="cover">
  <div class="cover-top"><span><span class="dot"></span>MACHINE LEARNING · COMPUTER EXPERIMENT</span><span>2014 — 2023 · 京津冀三站</span></div>
  <div class="cover-main">
    <div class="cover-kicker">机器学习项目报告 / 极端降水识别</div>
    <h1>基于多变量与滞后特征的<br><span class="accent">极端降水识别</span>及高维特征对比分析</h1>
    <div class="cover-sub">京津冀三站 Open-Meteo 多源日尺度数据的时序机器学习实验（2014–2023）</div>
    <div class="cover-rule"></div>
    <div class="cover-desc">用前期气象条件识别当天是否发生极端降水，系统比较四类模型、三组严格因果特征、特征选择与 PCA 降维的表现、稳定性与可解释性。以规范的计算机实验回答“能不能识别、滞后有没有用、高维是否过拟合、降维能否更稳定”四个问题。</div>
  </div>
  <div class="cover-stats">
    <div class="stat"><b>3</b><span>京津冀站点</span></div>
    <div class="stat"><b>10</b><span>年日尺度数据</span></div>
    <div class="stat"><b>{data['n_model_rows']:,}</b><span>建模样本 · 站点-日</span></div>
    <div class="stat"><b>{data['n_events']}</b><span>极端事件 · {pct(data['event_rate'])}</span></div>
    <div class="stat"><b>56</b><span>F3 维特征</span></div>
    <div class="stat"><b>4</b><span>类模型</span></div>
  </div>
  <div class="cover-flow">
    <div class="flow-step"><b>01</b>数据检查</div><div class="flow-arrow">→</div>
    <div class="flow-step"><b>02</b>标签定义</div><div class="flow-arrow">→</div>
    <div class="flow-step"><b>03</b>因果特征</div><div class="flow-arrow">→</div>
    <div class="flow-step"><b>04</b>时序验证</div><div class="flow-arrow">→</div>
    <div class="flow-step"><b>05</b>高维对比</div><div class="flow-arrow">→</div>
    <div class="flow-step"><b>06</b>误差分析</div>
  </div>
  <div class="cover-finding">{finding}</div>
  <div class="cover-foot">
    <div class="who">作者：________（请填写）<small>课程项目 / 计算机实验报告</small></div>
    <div class="meta">{REPORT_DATE}<br>代码、数据与完整结果：extreme-rainfall-ml<small>数据来源：Open-Meteo Historical Weather API（多源：ERA5 / ERA5-Land / IFS）</small></div>
  </div>
</section>'''


def abstract_html(data: dict[str, Any], results: dict[str, Any] | None) -> str:
    if results is None:
        return ('<div class="abstract"><div class="abstract-title">摘 要<small>ABSTRACT</small></div>'
                '<p>【草稿模式】结果摘要将在建模、图表与验证完成后由脚本根据 results/ 自动生成。</p></div>')
    best = results['best_config']
    fc = results['feature_comparison']
    lr_f1 = fc[(fc['model'] == 'logistic_regression') & (fc['feature_group'] == 'F1')].iloc[0]
    lr_f2 = fc[(fc['model'] == 'logistic_regression') & (fc['feature_group'] == 'F2')].iloc[0]
    lr_f3 = fc[(fc['model'] == 'logistic_regression') & (fc['feature_group'] == 'F3')].iloc[0]
    pca = results['pca_comparison']
    pca_rf_none = pca[(pca['model'] == 'random_forest') & (pca['pca_setting'] == 'none')].iloc[0]
    pca_rf_30 = pca[(pca['model'] == 'random_forest') & (pca['pca_setting'] == 'pca_30')].iloc[0]
    boot = results['bootstrap_ci']
    br = boot[boot['metric'] == 'pr_auc'].iloc[0]
    splits = data['splits'].set_index('split')
    test_rate = float(splits.loc['test', 'extreme_rate'])
    return f'''<div class="abstract"><div class="abstract-title">摘 要<small>ABSTRACT</small></div>
<p>极端降水识别受类别极端不平衡、强季节性与高维相关特征困扰。本项目基于 Open-Meteo Historical Weather API 默认多源日尺度数据（ERA5/ERA5-Land/ECMWF IFS 等，未固定 models；网格数据而非站点实测）的京津冀三站 2014–2023 年数据（10,956 个站点-日），以站点训练期日降水 95% 分位定义极端事件（588 个，5.38%），构造仅用前 1–3 日信息的 F1/F2/F3 因果特征（16/28/56 维），在按日期 70/15/15 划分上比较逻辑回归、随机森林、RBF-SVM 与 XGBoost，并完成特征选择、PCA、类别不平衡、阈值敏感性、扩展窗口 CV、置换重要性与分组误差分析。</p>
<p>按验证集选出的逻辑回归 + F2 测试 PR-AUC 为 {fnum(best['test_pr_auc_mean'])}（测试事件率基线 {fnum(test_rate)} 的 {best['test_pr_auc_mean']/test_rate:.1f} 倍）、F1 {fnum(best['test_f1_mean'])}、Recall {fnum(best['test_recall_mean'])}、ROC-AUC {fnum(best['test_roc_auc_mean'])}，但漏报率 {pct(1 - best['test_recall_mean'], 1)}，Accuracy {pct(best['test_accuracy_mean'])} 低于多数类基线 {pct(1-test_rate)}；LR+F1 的测试 PR-AUC（{fnum(lr_f1['test_pr_auc_mean'])}）与 F1（{fnum(lr_f1['test_f1_mean'])}）略高，差异处于噪声量级。增加滞后特征没有跨模型稳定增益；F3 未超过各模型的 F1，相对 F2 也仅在 XGBoost 上微升约 0.003，LR 的测试 PR-AUC 由 {fnum(lr_f2['test_pr_auc_mean'])} 降至 {fnum(lr_f3['test_pr_auc_mean'])}；树模型在低维即严重过拟合。SelectKBest 仅对 LR 相对 F3 略有帮助；PCA 使 RF 从 {fnum(pca_rf_none['test_pr_auc_mean'])} 升至 {fnum(pca_rf_30['test_pr_auc_mean'])}、LR 升至 0.336，但均未超过 LR+F1/F2；阈值从 q95 改到 q90 时 XGBoost 反超 LR，q99 仅 25 个测试正例而不稳定。类别加权 + 验证集阈值优于过采样；整体指标高度依赖夏季与 2023 年“23·7”过程（贡献 10/50 个 TP），PR-AUC 的 bootstrap 95% CI 为 [{fnum(br['ci_low'])}, {fnum(br['ci_high'])}]。在日尺度、仅用前期信息的设定下，应优先采用低方差线性模型与简洁特征，把 PR-AUC、召回率、漏报率与分布漂移作为核心评价，当前结果尚不足以支撑业务预警。</p>
<p class="keywords"><b>关键词：</b>极端降水；滞后特征；高维特征；特征选择；PCA；时间序列验证；类别不平衡；XGBoost</p></div>'''

def toc_html(page_map: dict[str, Any]) -> str:
    rows = []
    for sec_id, num, title, full_title in SECTIONS:
        page = page_map.get(sec_id, '--')
        rows.append(f'<div class="toc-row"><span class="toc-num">{num}</span><span class="toc-title">{full_title if sec_id == "appendix" else title}</span><span class="toc-dots"></span><span class="toc-page">{page}</span></div>')
    return '<div class="toc">' + ''.join(rows) + '</div>'


def frontmatter_html(data: dict[str, Any], results: dict[str, Any] | None, page_map: dict[str, Any]) -> str:
    return f'''<section class="frontmatter">
  <div class="fm-kicker">摘要与目录 / ABSTRACT &amp; CONTENTS</div>
  {abstract_html(data, results)}
  <div class="toc-head"><span>目 录</span><small>CONTENTS</small></div>
  {toc_html(page_map)}
  <div class="fm-note">阅读提示：第 1–9 章说明问题、数据、标签、特征、划分、模型与指标；第 10–12 章给出主实验、高维对比与误差分析；第 13–16 章讨论不足、改进、个人贡献与参考资料。图表编号全文连续，全部数字与图形由 <span class="mono">results/</span>、<span class="mono">figures/</span> 的脚本产物生成。</div>
</section>'''




# ============================================================
# 第 1–9 章：背景、数据、标签、特征、划分、模型与指标（紧凑版）
# ============================================================

def sec1_html() -> str:
    return '''<section class="section" id="sec1">
<h2 id="h-sec1"><span class="sec-no">1</span>研究背景</h2>
<p>极端降水是京津冀地区最主要的致灾气象因子之一，可引发城市内涝、山洪与地质灾害。若能从前期气温、湿度、气压、风场和降水演变中提取信号，对当天极端降水风险进行识别，既具防灾价值，也构成一个典型的类别不平衡、强季节性与高维共线性并存的机器学习问题。与常规分类不同，日尺度极端事件稀少（测试集正例率约 6%），高准确率可能只是“全部预测为非极端”的假象；气象变量高度相关且受季节循环支配，冗余特征容易让模型记住季节而非前兆；时间序列若随机划分，相邻日期跨集合还会造成信息泄漏。</p>
<p>本项目以规范的计算机实验比较四类模型、三组严格因果特征、特征选择与 PCA 降维，并系统检查阈值口径、类别不平衡、时间稳定性、站点/季节差异与可解释性。需要强调：气象业务上的“极端降水”有明确量级标准（如 24 小时 ≥50 mm 为暴雨），而本项目采用<strong>站点训练期日降水量 95% 分位</strong>作为<strong>项目自定义</strong>的相对极端口径（阈值约 7.82–9.20 mm）。它能在三站 10 年数据中提供数百个正例，但不等于官方极端事件认定；相关局限贯穿全文。</p>
</section>'''


def sec2_html() -> str:
    return '''<section class="section" id="sec2">
<h2 id="h-sec2"><span class="sec-no">2</span>研究问题</h2>
<p>项目围绕四个问题组织实验，并用三个补充分析检查结论边界：</p>
<ul class="compact">
<li><strong>RQ1 前期气象特征能否识别极端降水？</strong>以 4 模型 × 3 特征组（E1）检验测试 PR-AUC、F1、Recall、ROC-AUC 是否明显高于事件率基线（0.061），并分析漏报与误报结构（@@TAB:main@@、@@FIG:model_metrics@@）。</li>
<li><strong>RQ2 增加滞后特征是否真的有帮助？</strong>比较 F1（16 维）与 F2（28 维，增加 lag2/lag3）的 PR-AUC/F1 提升是否跨模型一致、是否超过种子间波动（@@FIG:feature_count@@）。</li>
<li><strong>RQ3 高维特征是否造成过拟合或稳定性下降？</strong>比较 F2 → F3（56 维）的测试表现、训练–测试差距、种子标准差与有效秩（§10.3、§11.6）。</li>
<li><strong>RQ4 特征选择或 PCA 降维能否提高稳定性？</strong>用 SelectKBest（Top-10/20/30）与 PCA（95% 方差 / 10 / 20 / 30 个主成分）做对照，检查性能、方差与验证–测试一致性（@@TAB:highdim@@、@@FIG:pca@@）。</li>
</ul>
<p>补充分析：E4 比较类别权重、训练集内随机过采样与阈值调整；E5 用 q90/q95/q99 三档标签重新训练，检验阈值口径是否改变模型排名；E6 在训练期内做 4 折扩展窗口 CV 检验时间稳定性；E7 给出验证集置换重要性、站点/季节分组误差、bootstrap 置信区间与截断稳健性。所有模型、特征与阈值选择只看训练/验证集，测试集只在最终评价时读取。</p>
</section>'''


def sec3_html(data: dict[str, Any]) -> str:
    return '''<section class="section" id="sec3">
<h2 id="h-sec3"><span class="sec-no">3</span>数据来源</h2>
<p>数据来自 <strong>Open-Meteo Historical Weather API</strong>（公开免费、无需 API Key），由 <span class="mono">src/00_download_data.py</span> 于 2026-12-30 下载并保存原始 JSON 响应与合并 CSV。按官方文档，Historical API 默认采用多源再分析/模式产品的最佳匹配，可能包括 ERA5（0.25°，再分析）、ERA5-Land（0.1°，再分析）与 ECMWF IFS（9 km，2017 年起，模式产品）等；本项目请求<strong>未固定 <span class="mono">models</span> 参数</strong>，因此获得的是 API 默认多源日尺度数据，<strong>不能称为“纯 ERA5”，也不能把逐日数值归因于单一产品</strong>；所有来源均为网格产品而非站点实测。</p>
<p>研究区为京津冀平原三站：北京（39.9042°N, 116.4074°E；API 网格点高程 47 m）、天津（39.0842°N, 117.2009°E；2 m）、石家庄（38.0428°N, 114.5149°E；75 m）；时间 2014-01-01 至 2023-12-31，每站 3,652 天，共 10,956 个站点-日。原始数据含 15 个逐日变量：平均/最高/最低气温、平均相对湿度、露点温度、海平面气压、平均风速、最大阵风、主导风向、日降水量、短波辐射总量、参考蒸散量、日照时数、平均云量、降水时数。清洗阶段将风速/阵风由 km/h 换算为 m/s、日照由 s 换算为 h，其余保持 °C、%、hPa、mm、MJ/m²。字段、单位、站点元数据与校验和见 <span class="mono">data/README.md</span>、<span class="mono">data/raw/download_log.json</span>；变量分布见 <span class="mono">figures/variable_distribution.png</span>。</p>
<p><strong>数据性质与边界：</strong>多源网格数据会平滑或扰动局地强对流与地形效应，默认匹配规则也可能随 API 更新而变化。项目复核发现，北京 2023-07-29 至 07-31 的默认日降水为 26.2、55.8、76.6 mm，而显式指定 <span class="mono">models=era5</span> 时为 22.3、79.9、76.3 mm，ERA5-Land 则无降水——这直接说明默认数据并非纯 ERA5，换用来源会改变关键日值。因此结果应与仓库保存的原始快照绑定理解，不将阈值或模型结果外推为业务预警标准。</p>
</section>'''


def sec4_html(data: dict[str, Any]) -> str:
    thresholds = data['thresholds'].set_index('station_id')
    stats95 = data['label_stats']
    allq = stats95[(stats95['quantile'] == 0.95) & (stats95['split'] == 'ALL')].set_index('station_id')
    rows = []
    for sid, name in [('beijing', '北京'), ('tianjin', '天津'), ('shijiazhuang', '石家庄')]:
        tr = thresholds.loc[sid]
        a = allq.loc[sid]
        rows.append([name, fnum(tr['q90_train_mm'], 2), fnum(tr['q95_train_mm'], 2), fnum(tr['q99_train_mm'], 2),
                     fnum(tr['q95_full_mm'], 2), str(int(a['n_extreme'])), pct(a['extreme_rate'])])
    t = add_table('thresholds', '主标签与敏感性标签的站点阈值（仅用训练期估计，单位：mm）',
                  ['站点', 'q90 阈值', 'q95 阈值（主）', 'q99 阈值', 'q95 全期阈值（对照）', 'q95 事件数', 'q95 事件率'],
                  rows, aligns=['c'] * 7, widths=[10, 13, 17, 14, 19, 13, 14],
                  note='注：阈值由 2014-01-01 至 2020-12-31 训练期日降水量按站估计，固定用于全期；全期阈值仅作对照。事件数覆盖 10,935 个建模样本（三站合计 588 个，5.38%）；阈值均明显低于 24 小时 50 mm 的暴雨标准。')
    fig = add_figure('extreme', 'extreme_count.png',
                     '极端降水的年际变化、季节集中与站点差异（训练期 p95 标签；样本单位为站点-日）',
                     'data/processed/modeling_dataset.csv；results/extreme_event_distribution.csv', cls='fig-wide')
    return f'''<section class="section" id="sec4">
<h2 id="h-sec4"><span class="sec-no">4</span>标签定义</h2>
<p>对每个站点，将第 t 日降水量与该站阈值比较：<span class="mono">label_t = 1[precip_t ≥ threshold_s]</span>；输入特征只使用 t-1 及更早信息，标签来自当天降水，二者严格分离。主实验采用训练期日降水量的 <strong>95% 分位</strong>（北京 8.90、天津 9.20、石家庄 7.82 mm）；为避免阈值估计使用验证/测试期信息，阈值只由训练期（2,557 天/站，含用于估计阈值的前 7 天）计算，再固定用于全期。q90/q99 标签同样只用训练期阈值，用于 E5 敏感性分析；全期 q95 阈值（9.80/9.50/8.34 mm，较训练期高 0.30–0.90 mm）仅作对照。@@TAB:thresholds@@ 汇总阈值与主标签事件数。</p>
{t}
<p>主标签共 <strong>588 个极端事件（5.38%）</strong>：训练集 388（5.07%）、验证集 99（6.04%）、测试集 101（6.13%）；按站点为北京 204（5.60%）、天津 190（5.21%）、石家庄 194（5.32%）。q90 共 1,154 个正例（测试 189，11.48%），q99 仅 130 个（测试 25，1.52%）。事件高度集中于夏季：6–8 月 395 个（占 67.2%），7+8 月占 58.3%；冬季仅 9 个（0.34%）。2021 年最多（84 个，7.67%），2022 年下半年也偏多（43/552，7.8%），2023 年全年 58 个（约 5.3%），但 2023-07-29 至 08-01 的“23·7”过程集中贡献 11 个测试极端站点-日（占测试极端的 10.9%）。</p>
{fig}
<div class="callout warn"><span class="label">口径说明</span><p>本项目的“极端降水”是<strong>统计相对概念</strong>（站点历史前 5% 的日降水），不是气象业务标准：q95 阈值仅 7.82–9.20 mm；588 个事件的中位降水量 15.8 mm，≥25 mm 的 133 个（22.6%），达到 24 小时 50 mm 暴雨量级的仅 39 个（6.6%）。即使 q99 阈值（22.11–29.24 mm）也低于 50 mm。其价值在于提供足够正例比较模型与高维方法，而非声称识别了气象学意义上的极端暴雨；q90/q99 对比见 §11.5。</p></div>
</section>'''


def sec5_html(data: dict[str, Any]) -> str:
    clean = data['cleaning']
    q = data['quality']
    iqr = q.get('iqr_outlier_counts', {})
    iqr_total = int(sum(int(v) for v in iqr.values()))
    return f'''<section class="section" id="sec5">
<h2 id="h-sec5"><span class="sec-no">5</span>数据清洗</h2>
<p>清洗流程：按 <span class="mono">(station_id, date)</span> 去重（0 条）；按站重建连续日网格（无缺失日期）；统一单位；对 15 个变量做物理范围校验（含最高温不低于最低温），越界值置空（0 个）；对非目标变量做最多 2 日<strong>因果前向填充</strong>（实际填补 0 个单元格）；对非降水连续变量做 1.5×IQR 离群标记（变量级共 {iqr_total:,} 个：日照 1,095、平均风速 311、最大阵风 216、参考蒸散 19，涉及 1,459 个站点-日），仅标记、不删除、不截断。原始与清洗后均为 10,956 行、0 缺失、0 重复；多源再分析产品完整性很高，因此清洗阶段未改变任何数值。</p>
<p>这里有一个刻意的选择：<strong>没有使用双向时间插值</strong>。若用 t+1 日观测填补 t 日气象变量，经 lag 或滑动统计后会进入 t 日特征，构成未来泄漏；因此只允许“用过去最多 2 天前向填充”，且<strong>降水作为标签来源不做任何填补</strong>。数据完整时，最终删除的 21 行全部是每站前 7 日预热行（用于构造 lag 与 7 日窗口），其中不含极端事件（588 → 588）。降水极值（如北京 2016-07-20 的 180.2 mm、石家庄 2023-07-30 的 116.7 mm）是研究目标，必须保留；风速、阵风、日照的 IQR 标记主要反映自然尾部。§12.5 用训练集 1%/99% 截断做了稳健性检查：主结论不变，但阈值工作点对极端值处理敏感。</p>
</section>'''


def sec6_html() -> str:
    fig = add_figure('corr', 'correlation_heatmap.png',
                     '训练集 20 个代表特征与极端降水标签的 Spearman 相关结构（仅作描述，不用于特征选择）',
                     'data/processed/modeling_dataset.csv（split=train）；results/feature_summary.csv', cls='fig-md')
    return f'''<section class="section" id="sec6">
<h2 id="h-sec6"><span class="sec-no">6</span>特征工程</h2>
<p>特征工程遵循三条原则：<strong>（1）严格因果</strong>：所有气象输入只使用 t-1 及更早观测；<strong>（2）标签隔离</strong>：当天降水 <span class="mono">precip</span> 只用于定义标签，不作为输入；<strong>（3）可解释可复现</strong>：每个特征由代码统一生成，并用单元测试验证“扰动未来不改变过去”。F1 基础组 16 维，全部为前 1 日观测（均/高/低气温、温差、湿度、露点、气压、风速、阵风、风向 sin/cos、降水、短波辐射、参考蒸散、日照、云量）；F2 在均温、湿度、气压、风速、降水、云量 6 个变量上增加 lag2/lag3（+12 维，共 28 维）；F3 再增加 6 项降水滚动统计（前 3/5/7 日累计、3 日最大/平均、3 日湿日数）、7 项滑动均值、6 项变化/温度露点差、3 项物理交互与 6 项日历特征（月份 sin/cos、季节哑变量、主雨季 6–9 月），共 56 维。所有滚动统计先 <span class="mono">shift(1)</span> 再 <span class="mono">rolling</span>，变化量先 <span class="mono">shift(1)</span> 再 <span class="mono">diff</span>，日历只由日期 t 决定。</p>
<p>需要特别说明“维数”：F3 名义 56 维、训练样本 7,650 行，并非 p≫n；而且 F3 存在多组<strong>精确线性依赖</strong>（如 <span class="mono">precip_mean3 = precip_sum3/3</span>、<span class="mono">temp_change1 = temp_mean_lag1 − temp_mean_lag2</span>、<span class="mono">wind_speed_ma3 = mean(wind_speed lag1..3)</span> 等，共 13 组；见 <span class="mono">results/feature_rank.json</span>）。训练集标准化矩阵的有效秩为 <strong>43/56</strong>，因此 PCA 只有 43 个非零特征值，95% 方差保留 19 个主成分（§11.3）。这里的高维是相对于 F1/F2 与信噪比的“相对高维”，主要风险是冗余与季节混淆，而不是矩阵不可逆；零特征值平台来自特征设计导致的共线性，不是数据错误。</p>
{fig}
<p>@@FIG:corr@@ 展示了训练集上 20 个代表特征的 Spearman 相关。与标签单变量关联最强的是前 1 日降水（ρ≈0.28）、露点（0.27）、3 日湿日数（0.24）、平均湿度与 3 日累计降水（≈0.23）、前 1 日均温（0.21）；气压（−0.19）和温度露点差（−0.21）为负。同时特征间高度共线：3/5/7 日累计降水相关 0.72–0.88，温度与露点 0.90，露点与温度露点差 −0.99，降水历史与湿度/云量/季节也相互关联。这种“弱单变量信号 + 强共线性 + 季节共同驱动”的结构，说明线性模型需要标准化与正则化，树模型可能受益于特征选择或降维，但降维也可能损失局部极端信号。</p>
</section>'''


def sec7_html(data: dict[str, Any]) -> str:
    sp = data['splits']
    s = {r['split']: r for _, r in sp.iterrows()}
    return f'''<section class="section" id="sec7">
<h2 id="h-sec7"><span class="sec-no">7</span>数据划分</h2>
<p>日尺度气象序列具有强时间自相关与季节周期，随机打乱会让相邻日期同时进入训练与测试，造成严重信息泄漏。因此按日期先后划分：<strong>训练集</strong> {s['train']['start_date']} 至 {s['train']['end_date']}（{int(s['train']['n_days']):,} 天；{int(s['train']['n_rows']):,} 行；{int(s['train']['n_extreme'])} 个极端事件，事件率 {pct(s['train']['extreme_rate'])}）；<strong>验证集</strong> {s['val']['start_date']} 至 {s['val']['end_date']}（{int(s['val']['n_days']):,} 天；{int(s['val']['n_rows']):,} 行；{int(s['val']['n_extreme'])} 个事件，{pct(s['val']['extreme_rate'])}）；<strong>测试集</strong> {s['test']['start_date']} 至 {s['test']['end_date']}（{int(s['test']['n_days']):,} 天；{int(s['test']['n_rows']):,} 行；{int(s['test']['n_extreme'])} 个事件，{pct(s['test']['extreme_rate'])}）。样本占比约为 70.0%/15.0%/15.1%，同一天三站总在同一集合，避免同日空间信息跨集合泄漏。</p>
<p>验证集负责两件事：为 E1–E5 的每个模型选择 F1 最优阈值，以及 E7 的验证集置换重要性；测试集不参与任何模型、特征、阈值、PCA 或超参数选择。主配置按<strong>验证集 PR-AUC 均值</strong>预先选出。为检查单次划分是否偶然，E1–E4 对每个配置用 5 个固定种子重复；E6 仅在训练期内做 4 折扩展窗口 CV（验证年 2017–2020）。验证/测试正例率高于训练集，反映真实的分布漂移；2023 年“23·7”又集中在测试期，因此整体测试指标需要结合 §12 的误差分析审慎解读。</p>
</section>'''


def sec8_html() -> str:
    return '''<section class="section" id="sec8">
<h2 id="h-sec8"><span class="sec-no">8</span>模型与参数</h2>
<p>项目比较四类模型：<strong>逻辑回归（LR）</strong>（C=1.0，lbfgs，max_iter=3000，StandardScaler，class_weight=balanced）作为线性、可解释基线；<strong>随机森林（RF）</strong>（n_estimators=300，min_samples_leaf=5，max_features=sqrt，class_weight=balanced_subsample，不缩放）处理非线性与交互；<strong>RBF-SVM</strong>（C=1.0，gamma=scale，probability=True，class_weight=balanced，StandardScaler）在小样本中等维度下具有非线性边界能力；<strong>XGBoost</strong>（n_estimators=300，learning_rate=0.05，max_depth=4，subsample=0.9，colsample_bytree=0.9，reg_lambda=1.0，tree_method=hist，scale_pos_weight=n_neg/n_pos 仅在训练集计算）通过梯度提升树拟合复杂前兆。</p>
<p>参数取常用稳健默认值，不做大规模超参数搜索，也不为每个特征组单独调参；这样比较的差异主要来自模型族与特征表示。主实验统一采用类别加权，让模型在极端不平衡下关注少数类；不平衡策略本身在 E4 中比较。每次拟合流程为：训练集拟合预处理与模型 → 验证集预测概率 → 在 0.02–0.98 阈值网格（步长 0.01）上选验证集 F1 最大者，并列时取更接近 0.5 的阈值 → 用该固定阈值计算训练/验证/测试混淆矩阵与指标。测试集只在最后评价；同时保留 0.5 默认阈值下的测试指标作对照。训练时间由 <span class="mono">perf_counter</span> 记录，含流水线内缩放/选择/PCA 与拟合；随机种子为 42/2024/7/123/2025。</p>
</section>'''


def sec9_html(data: dict[str, Any]) -> str:
    sp = data['splits'].set_index('split')
    test_rate = float(sp.loc['test', 'extreme_rate'])
    return f'''<section class="section" id="sec9">
<h2 id="h-sec9"><span class="sec-no">9</span>评价指标</h2>
<p>极端事件只占测试集 {pct(test_rate)}，准确率会被大量真阴性主导：把所有样本都预测为非极端，测试 Accuracy 仍达 <strong>{pct(1 - test_rate)}</strong>，但 Recall 为 0。因此项目以<strong>PR-AUC（average precision）</strong>为主指标（随机基线≈测试正例率 {fnum(test_rate, 3)}），辅以 F1、Recall、Precision、ROC-AUC（随机基线 0.5），并始终报告 FNR（漏报率）与 FPR（误报率）。PR-AUC 衡量全阈值排序能力；F1/Recall/Precision 依赖所选阈值；二者需同时报告，避免被高 ROC-AUC 或高 Accuracy 误导。</p>
<p>类别加权模型的输出概率并非严格校准的事件概率，0.5 未必是业务最优截断；主实验在验证集上按 F1 最大化选阈值，再将同一阈值用于训练、验证与测试（训练集指标用于过拟合诊断，测试集用于最终报告），不用测试集“挑阈值”。E4、E5 分别考察阈值/重采样与标签分位口径；E7 用 1,000 次 bootstrap 重采样给出测试指标的 95% 置信区间，提醒读者测试集只有 101 个极端事件，指标存在不可忽略的抽样不确定性。对防灾应用而言，漏报（FN）通常比误报代价更高，后续可依成本曲线选择更偏向 Recall 的工作点，而非唯 F1 论。</p>
</section>'''

def sec10_html(data: dict[str, Any], results: dict[str, Any]) -> str:
    fc = results['feature_comparison']
    best = results['best_config']
    splits = data['splits'].set_index('split')
    test_rate = float(splits.loc['test', 'extreme_rate'])
    base_acc = 1.0 - test_rate
    best_model, best_group = best['model'], best['feature_group']
    rows = []
    highlights = set()
    for model in MODEL_ORDER:
        for group in ['F1', 'F2', 'F3']:
            r = fc[(fc['model'] == model) & (fc['feature_group'] == group)].iloc[0]
            if model == best_model and group == best_group:
                highlights.add(len(rows))
            rows.append([
                MODEL_LABELS.get(model, str(r['model_label'])), f"{group}（{int(r['feature_count'])}）",
                pm(r['val_pr_auc_mean'], r['val_pr_auc_std']),
                pm(r['test_pr_auc_mean'], r['test_pr_auc_std']),
                pm(r['test_f1_mean'], r['test_f1_std']),
                pm(r['test_recall_mean'], r['test_recall_std']),
                pm(r['test_precision_mean'], r['test_precision_std']),
                pm(r['test_roc_auc_mean'], r['test_roc_auc_std']),
                fnum(r['overfit_pr_auc_gap_mean'], 3),
            ])
    t = add_table('main', 'E1 主实验：4 模型 × 3 特征组在测试集上的表现（5 seeds，均值 ± 标准差）',
                  ['模型', '特征组（维）', '验证 PR-AUC', '测试 PR-AUC', '测试 F1', 'Recall', 'Precision', 'ROC-AUC', '训练−测试 PR-AUC 差'],
                  rows, aligns=['l', 'c'] + ['c'] * 7, widths=[13, 10, 12, 12, 11, 11, 11, 11, 12],
                  highlight_rows=highlights, cls='small',
                  note='注：绿色底纹为按预注册规则（验证集 PR-AUC 均值最高）选出的主配置；LR 为确定性算法，SVM 仅 Platt 概率校准有极小种子差异（四舍五入为 0.000），RF/XGB 的标准差已有体现。训练−测试差为负表示训练集表现反而低于测试集。阈值由验证集 F1 网格搜索确定，测试集未参与选择；完整逐次结果、训练时间与最好/最差值见 results/model_comparison.csv 与 feature_comparison.csv。')
    lr = {g: fc[(fc['model'] == 'logistic_regression') & (fc['feature_group'] == g)].iloc[0] for g in ['F1', 'F2', 'F3']}
    rf = {g: fc[(fc['model'] == 'random_forest') & (fc['feature_group'] == g)].iloc[0] for g in ['F1', 'F2', 'F3']}
    svm = {g: fc[(fc['model'] == 'svm') & (fc['feature_group'] == g)].iloc[0] for g in ['F1', 'F2', 'F3']}
    xgb = {g: fc[(fc['model'] == 'xgboost') & (fc['feature_group'] == g)].iloc[0] for g in ['F1', 'F2', 'F3']}
    cm = results['confusion_matrix']
    cbest = cm[(cm['model'] == best_model) & (cm['feature_group'] == best_group) & (cm['seed'] == 42)].iloc[0]
    mc = results['model_comparison']
    mbest = mc[(mc['model'] == best_model) & (mc['feature_group'] == best_group) & (mc['seed'] == 42)].iloc[0]
    acc_min, acc_max = float(fc['test_accuracy_mean'].min()), float(fc['test_accuracy_mean'].max())
    top2 = fc.sort_values('val_pr_auc_mean', ascending=False).reset_index(drop=True)
    runner = top2.iloc[1]
    fig_metrics = add_figure('model_metrics', 'model_metrics_comparison.png',
                             '不同模型与特征组的测试集 PR-AUC、F1、Recall、ROC-AUC（5 seeds 均值 ± 1 SD）',
                             'results/feature_comparison.csv；results/model_comparison.csv', cls='fig-wide')
    fig_count = add_figure('feature_count', 'feature_count_performance.png',
                           '特征数量与模型表现：F1→F2→F3 的测试 PR-AUC、F1 与训练–测试 PR-AUC 差',
                           'results/feature_comparison.csv；results/model_comparison.csv', cls='fig-wide')
    return f'''<section class="section page-break" id="sec10">
<h2 id="h-sec10"><span class="sec-no">10</span>实验结果</h2>
<p>E1 完成 4 模型 × 3 特征组 × 5 seeds = 60 次独立拟合：每次只用训练集训练，在验证集按 F1 选阈值，再固定用于训练/验证/测试；测试集仅在最终评价时读取。主配置按验证集 PR-AUC 均值选择（不参考测试集），结果见 @@TAB:main@@ 与 @@FIG:model_metrics@@。12 个配置的测试 PR-AUC 为 0.267–0.382，约为测试事件率基线 {fnum(test_rate, 3)} 的 4.4–6.2 倍；ROC-AUC 为 0.861–0.899；但训练时间差异很大（LR 0.03–0.07 s、RF 0.71–0.75 s、SVM 3.9–4.5 s、XGB 0.22–0.38 s/次，含预处理），且训练集指标显示 RF/XGB 的 PR-AUC 高达 0.83–0.99。</p>
{t}
{fig_metrics}
<p><strong>RQ1：信号存在，但精确率有限。</strong>按预注册规则选出的主配置为<strong>逻辑回归 + F2</strong>：验证 PR-AUC {fnum(best['val_pr_auc_mean'])}，测试 PR-AUC {fnum(best['test_pr_auc_mean'])} ± {fnum(best['test_pr_auc_std'])}、F1 {fnum(best['test_f1_mean'])}、Recall {fnum(best['test_recall_mean'])}、Precision {fnum(best['test_precision_mean'])}、ROC-AUC {fnum(best['test_roc_auc_mean'])}。阈值 {fnum(cbest['threshold'], 2)} 下 TN={int(cbest['tn'])}、FP={int(cbest['fp'])}、FN={int(cbest['fn'])}、TP={int(cbest['tp'])}：识别出 101 个极端事件中的 {int(cbest['tp'])} 个（漏报率 {pct(cbest['false_negative_rate'], 1)}），同时有 {int(cbest['fp'])} 个误报（误报率 {pct(cbest['false_positive_rate'], 1)}）。它远高于随机基线（未做正式显著性检验），但大约每两个极端事件仍漏掉一个，预测为极端的样本中约六成为误报。另一个必须强调的结果是：<strong>所有 12 个配置的 5-seed 均值测试 Accuracy（{pct(acc_min)}–{pct(acc_max)}）都低于“全预测为非极端”的多数类基线 {pct(base_acc)}</strong>；模型价值在 PR-AUC/F1/Recall，而不在 Accuracy。LR 是唯一在 PR-AUC 与 F1 上同时占优的模型族（F1/F2 测试 PR-AUC 0.382/0.375，高于 RF 的 0.305/0.308、SVM 的 0.297/0.296、XGB 的 0.324/0.309）；RF/XGB 训练 PR-AUC 接近 0.99、测试仅约 0.29–0.32，容量与 388 个训练正例不匹配。</p>
<h3>10.2 RQ2：滞后特征没有稳定增益</h3>
<p>F1 → F2（增加 6 个关键变量的 lag2/lag3）的结果<strong>不支持“滞后特征普遍有效”</strong>：LR 的验证 PR-AUC 从 {fnum(lr['F1']['val_pr_auc_mean'])} 升至 {fnum(lr['F2']['val_pr_auc_mean'])}，但测试 PR-AUC 从 {fnum(lr['F1']['test_pr_auc_mean'])} 降至 {fnum(lr['F2']['test_pr_auc_mean'])}、F1 从 {fnum(lr['F1']['test_f1_mean'])} 降至 {fnum(lr['F2']['test_f1_mean'])}；RF 测试 PR-AUC 仅从 {fnum(rf['F1']['test_pr_auc_mean'])} 升至 {fnum(rf['F2']['test_pr_auc_mean'])}（+{fnum(rf['F2']['test_pr_auc_mean'] - rf['F1']['test_pr_auc_mean'])}），小于其种子标准差；SVM 基本持平（{fnum(svm['F1']['test_pr_auc_mean'])} → {fnum(svm['F2']['test_pr_auc_mean'])}），XGB 下降（{fnum(xgb['F1']['test_pr_auc_mean'])} → {fnum(xgb['F2']['test_pr_auc_mean'])}）。增益既不稳定，也不跨模型一致。@@FIG:feature_count@@ 直观展示了这一模式。</p>
{fig_count}
<h3>10.3 RQ3：F3 普遍变差，但过拟合证据因模型而异</h3>
<p>F2 → F3（增加 28 个滚动、变化、交互与日历特征）在 3/4 模型上导致测试 PR-AUC 下降：LR {fnum(lr['F2']['test_pr_auc_mean'])} → {fnum(lr['F3']['test_pr_auc_mean'])}（F1 {fnum(lr['F2']['test_f1_mean'])} → {fnum(lr['F3']['test_f1_mean'])}），RF {fnum(rf['F2']['test_pr_auc_mean'])} → {fnum(rf['F3']['test_pr_auc_mean'])}，SVM {fnum(svm['F2']['test_pr_auc_mean'])} → {fnum(svm['F3']['test_pr_auc_mean'])}；XGB 唯一微升（{fnum(xgb['F2']['test_pr_auc_mean'])} → {fnum(xgb['F3']['test_pr_auc_mean'])}，+{fnum(xgb['F3']['test_pr_auc_mean'] - xgb['F2']['test_pr_auc_mean'])}），但 F3 在四个模型上均未超过各自 F1 的测试 PR-AUC。LR 的训练–测试 PR-AUC 差由负转正（F2 {fnum(lr['F2']['overfit_pr_auc_gap_mean'])} → F3 {fnum(lr['F3']['overfit_pr_auc_gap_mean'])}），出现高维过拟合迹象；而 RF/XGB 在 F1 时就已有很大训练–测试差距（{fnum(rf['F1']['overfit_pr_auc_gap_mean'])}、{fnum(xgb['F1']['overfit_pr_auc_gap_mean'])}），F3 并未本质改变。种子标准差也没有随维度单调上升：RF 为 {fnum(rf['F1']['test_pr_auc_std'])}/{fnum(rf['F2']['test_pr_auc_std'])}/{fnum(rf['F3']['test_pr_auc_std'])}，XGB 为 {fnum(xgb['F1']['test_pr_auc_std'])}/{fnum(xgb['F2']['test_pr_auc_std'])}/{fnum(xgb['F3']['test_pr_auc_std'])}。因此高维在本实验中的主要后果是性能下降，而不是简单的种子波动更大；F3 的 56 维还有效秩只有 43（§6）。</p>
<h3>10.4 主配置选择与验证–测试不一致</h3>
<p>按预注册规则，主配置取验证集 PR-AUC 均值最高者：LR+F2 的验证 PR-AUC 为 {fnum(best['val_pr_auc_mean'])}，与第二名 {runner['model_label']}+{runner['feature_group']} 的 {fnum(runner['val_pr_auc_mean'])}（种子标准差约 {fnum(runner['val_pr_auc_std'])}）仅差 {fnum(best['val_pr_auc_mean'] - runner['val_pr_auc_mean'])}，几乎并列；按“并列取特征更少者”选择 LR+F2。与此同时，LR+F1 的测试 PR-AUC {fnum(lr['F1']['test_pr_auc_mean'])}、F1 {fnum(lr['F1']['test_f1_mean'])} 略高于 LR+F2 的 {fnum(lr['F2']['test_pr_auc_mean'])}/{fnum(lr['F2']['test_f1_mean'])}，差值约 0.007，远小于 bootstrap 区间宽度。我们<strong>不根据测试结果事后改选 F1</strong>，而是保留按验证集选出的 F2 作为主配置，并同时报告两者；这也说明验证集只有 99 个正例，模型选择本身有不可忽视的不确定性，不能宣称“F2 或 LR 显著最优”。</p>
</section>'''

def sec11_html(data: dict[str, Any], results: dict[str, Any]) -> str:
    fs = results['feature_selection_comparison']
    pca = results['pca_comparison']
    var = results['pca_variance']
    sens = results['threshold_sensitivity']
    cv = results['cv_summary']
    best = results['best_config']
    fc = results['feature_comparison']
    n95 = int(pca[pca['pca_setting'] == 'pca_95']['n_components'].iloc[0])
    cum95 = float(pca[pca['pca_setting'] == 'pca_95']['cumulative_explained_variance'].iloc[0])
    cum10 = float(var.loc[var['component'] == 10, 'cumulative_explained_variance'].iloc[0])
    cum20 = float(var.loc[var['component'] == 20, 'cumulative_explained_variance'].iloc[0])
    cum30 = float(var.loc[var['component'] == 30, 'cumulative_explained_variance'].iloc[0])
    nonzero = int((var['explained_variance_ratio'] > 1e-12).sum())
    # E2 / E3 / E4 / E6 摘要表
    strat_labels = {'none_0.5': '无权重 0.5', 'balanced_0.5': '加权 0.5', 'balanced_val_f1': '加权+验证阈值', 'oversample_0.5': '过采样 0.5', 'oversample_val_f1': '过采样+验证阈值'}
    zorder = {'none': 0, 'pca_95': 4, 'pca_10': 1, 'pca_20': 2, 'pca_30': 3}
    setting_names = {'none': '原始 F3', 'pca_95': 'PCA-95%', 'pca_10': 'PCA-10', 'pca_20': 'PCA-20', 'pca_30': 'PCA-30'}
    rows = []
    for model in MODEL_ORDER:
        s2 = fs[fs['model'] == model].sort_values('test_pr_auc_mean', ascending=False).iloc[0]
        e2_lab = '全特征' if int(s2['k']) == 56 else f"Top-{int(s2['k'])}"
        s3 = pca[pca['model'] == model].sort_values('test_pr_auc_mean', ascending=False).iloc[0]
        s4 = results['imbalance_comparison']
        s4 = s4[s4['model'] == model].sort_values('test_f1_mean', ascending=False).iloc[0]
        s6 = cv[cv['model'] == model].iloc[0]
        rows.append([MODEL_LABELS[model],
                     f"{e2_lab}（{fnum(s2['test_pr_auc_mean'])} / {fnum(s2['test_f1_mean']) }）",
                     f"{setting_names[str(s3['pca_setting'])]}（{fnum(s3['test_pr_auc_mean'])} / {fnum(s3['test_f1_mean']) }）",
                     f"{fnum(s4['test_f1_mean'])}（{strat_labels[str(s4['strategy'])]}）",
                     pm(s6['pr_auc_mean'], s6['pr_auc_std'])])
    t_hd = add_table('highdim', 'E2–E6 高维与稳健性结果摘要（每模型最佳测试 PR-AUC 的设置；完整结果见 results/）',
                     ['模型', 'E2 最佳（PR-AUC / F1）', 'E3 最佳（PR-AUC / F1）', 'E4 最佳 F1（策略）', 'E6 CV PR-AUC'],
                     rows, aligns=['l', 'l', 'l', 'l', 'c'], widths=[12, 22, 23, 24, 19],
                     cls='small', note='注：E2/E3 的“最佳”按测试 PR-AUC 仅用于报告展示，并非模型选择规则；验证集选择会得到不同结果（见 11.3）。E4 最佳 F1 均为类别权重 + 验证阈值；E6 仅在训练期做 4 折扩展窗口 CV（阈值固定 0.5），不参与选择。')
    # E5 阈值敏感性表
    labels = ['q90', 'q95', 'q99']
    counts = {}
    for lab in labels:
        r = sens[sens['label_name'] == lab].iloc[0]
        counts[lab] = (int(r['n_train_pos']), int(r['n_val_pos']), int(r['n_test_pos']), float(r['test_extreme_rate']))
    best_by_lab = {lab: float(sens[sens['label_name'] == lab]['test_pr_auc_mean'].max()) for lab in labels}
    rows_s = []
    for model in MODEL_ORDER:
        cells = [MODEL_LABELS[model]]
        for lab in labels:
            r = sens[(sens['label_name'] == lab) & (sens['model'] == model)].iloc[0]
            txt_s = f"{fnum(r['test_pr_auc_mean'])} / {fnum(r['test_f1_mean'])} / {fnum(r['test_recall_mean'])}"
            if abs(float(r['test_pr_auc_mean']) - best_by_lab[lab]) < 1e-12:
                txt_s = f'<strong>{txt_s}</strong>'
            cells.append(txt_s)
        rows_s.append(cells)
    headers_s = ['模型'] + [f"{lab}<br>（测试正例 {counts[lab][2]}）" for lab in labels]
    t_sens = add_table('sensitivity', 'E5 标签阈值敏感性：q90 / q95 / q99 下的测试 PR-AUC / F1 / Recall（F3，5 seeds 均值）',
                       headers_s, rows_s, aligns=['l', 'c', 'c', 'c'], widths=[14, 29, 29, 28],
                       cls='small', note=f'注：每格为测试 PR-AUC / F1 / Recall，加粗为该标签下最高测试 PR-AUC。训练正例 q90/q95/q99 = {counts["q90"][0]}/{counts["q95"][0]}/{counts["q99"][0]}，验证集 = {counts["q90"][1]}/{counts["q95"][1]}/{counts["q99"][1]}，测试集 = {counts["q90"][2]}/{counts["q95"][2]}/{counts["q99"][2]}（测试正例率 {pct(counts["q90"][3])}/{pct(counts["q95"][3])}/{pct(counts["q99"][3])}）。PR-AUC 随机基线近似等于正例率（约 0.115/0.061/0.015），故不同口径的绝对值不可直接比较；q99 测试仅 25 个正例，方差大。')
    fig_grid = add_figure_grid([
        ('roc', 'roc_curve.png', 'F3 全特征下四类模型的测试 ROC（5 seeds，阴影 ±1 SD）', 'results/predictions_test.csv'),
        ('pr', 'pr_curve.png', 'F3 全特征下四类模型的测试 PR 曲线（AP 为 PR-AUC）', 'results/predictions_test.csv'),
    ])
    fig_pca = add_figure('pca', 'pca_explained_variance.png',
                         'F3 的 PCA 累计解释方差与碎石图（训练集拟合；95% 方差保留 19 个主成分）',
                         'results/pca_variance.csv；仅在训练集拟合', cls='fig-wide')
    fig_imb = add_figure('imbalance', 'imbalance_comparison.png',
                         'E4 类别不平衡策略：测试 PR-AUC 与 F1（F3，5 seeds 均值 ± SD；阈值/过采样规则见正文）',
                         'results/imbalance_comparison.csv', cls='fig-wide')
    lr_f1 = fc[(fc['model'] == 'logistic_regression') & (fc['feature_group'] == 'F1')].iloc[0]
    lr_f2 = fc[(fc['model'] == 'logistic_regression') & (fc['feature_group'] == 'F2')].iloc[0]
    pca_rf_none = pca[(pca['model'] == 'random_forest') & (pca['pca_setting'] == 'none')].iloc[0]
    pca_rf_30 = pca[(pca['model'] == 'random_forest') & (pca['pca_setting'] == 'pca_30')].iloc[0]
    pca_rf_10 = pca[(pca['model'] == 'random_forest') & (pca['pca_setting'] == 'pca_10')].iloc[0]
    pca_lr_95 = pca[(pca['model'] == 'logistic_regression') & (pca['pca_setting'] == 'pca_95')].iloc[0]
    pca_lr_30 = pca[(pca['model'] == 'logistic_regression') & (pca['pca_setting'] == 'pca_30')].iloc[0]
    pca_xgb_95 = pca[(pca['model'] == 'xgboost') & (pca['pca_setting'] == 'pca_95')].iloc[0]
    cv_lr = cv[cv['model'] == 'logistic_regression'].iloc[0]
    cv_xgb = cv[cv['model'] == 'xgboost'].iloc[0]
    cv_rf = cv[cv['model'] == 'random_forest'].iloc[0]
    cv_svm = cv[cv['model'] == 'svm'].iloc[0]
    return f'''<section class="section" id="sec11">
<h2 id="h-sec11"><span class="sec-no">11</span>高维特征分析</h2>
<p>本节回答 RQ4，并检查阈值口径与时间稳定性：E2 特征选择、E3 PCA、E4 类别不平衡、E5 标签阈值敏感性、E6 训练期扩展窗口 CV。所有实验仍只在训练集拟合预处理/选择器/PCA、只在验证集选阈值，测试集仅最终评价。</p>
<h3>11.1 F3 下的 ROC 与 PR：AUC 接近，PR 区分更清楚</h3>
<p>@@FIG:roc@@ 与 @@FIG:pr@@ 给出 F3 全特征下四类模型的测试 ROC/PR 曲线（5 seeds 平均，阴影 ±1 SD）。PR-AUC 排序为 LR 0.319 > XGB 0.312 > RF 0.294 > SVM 0.267；ROC-AUC 却集中在 0.861–0.886，曲线彼此贴近。PR 曲线显示当 Recall 超过约 0.5 后精确率迅速跌至 0.3 以下，不同模型的差异主要在中低召回区。类别不平衡下 PR 曲线比 ROC 更能反映少数类识别质量（Saito & Rehmsmeier, 2015），因此本项目以 PR-AUC 为主指标，不被高 ROC-AUC 或高 Accuracy 误导。</p>
{fig_grid}
<h3>11.2 E2 特征选择：LR 相对 F3 略升，树模型/SVM 无益</h3>
<p>在 F3 的 56 维上用 <span class="mono">SelectKBest(f_classif)</span> 选 Top-10/20/30，全特征为对照。 LR 的测试 PR-AUC 为 Top-10 0.330、Top-20 0.332、Top-30 0.294，较 F3 的 0.319 仅小幅改善，F1 为 0.365/0.373/0.373（F3 0.384），仍低于 LR+F1/F2（0.382/0.375，F1 0.466/0.441）。RF 的 Top-10 为 0.297（F1 0.382），略高于 F3 的 0.294，但 Top-20/30 降至 0.290/0.271；SVM 从 F3 的 0.267 降至 0.211/0.204/0.223；XGB 从 0.312 降至 0.281/0.269/0.247。验证集上 LR 提升更明显（Top-10/20/30 验证 PR-AUC 0.410/0.413/0.411 vs F3 0.347），但测试只到 0.332，说明 f_classif 排名未稳定迁移。Top-10 特征为温度×湿度、露点、3 日湿日数、前 1 日降水、最低温、湿度、湿度×气压、夏季、云量、5 日均温；5 个来自 F1、5 个来自 F3，<strong>没有 F2 独有滞后特征</strong>。单变量筛选偏向季节/热力—水汽背景，与 §12.3 多变量置换重要性（露点、云量、滞后湿度等）不同，两种“重要性”不可混用。</p>
<h3>11.3 E3 PCA：对 LR/RF 有局部帮助，但不超越简洁基线</h3>
<p>@@FIG:pca@@ 显示第 1 主成分解释 {pct(float(var.iloc[0]['explained_variance_ratio']))} 方差，前 10/20/30 个主成分累计解释 {pct(cum10)}/{pct(cum20)}/{pct(cum30)}；95% 方差保留 <strong>{n95} 个主成分</strong>（实际 {pct(cum95)}）。由于 F3 存在 13 组精确线性依赖，有效秩仅 {nonzero}，后 {56 - nonzero} 个主成分方差为 0，故 19 PCs 是相对 43 个有效维度的降维；零特征值平台来自特征设计，不是数据错误。</p>
{fig_pca}
<p>PCA 对随机森林提升最大：原始 F3 测试 PR-AUC {fnum(pca_rf_none['test_pr_auc_mean'])}（F1 {fnum(pca_rf_none['test_f1_mean'])}），PCA-30 升至 {fnum(pca_rf_30['test_pr_auc_mean'])}（F1 {fnum(pca_rf_30['test_f1_mean'])}），PCA-20 为 0.349；PCA-10 的 PR-AUC 标准差降至 {fnum(pca_rf_10['test_pr_auc_std'])}（原始 F3 {fnum(pca_rf_none['test_pr_auc_std'])}），显示去相关可降低随机性。但 RF+PCA30 的验证 PR-AUC 仅 0.324，低于原始 F3 的 0.357，按验证集规则不会选它；其训练 PR-AUC 仍约 0.99，过拟合并未消除。对 LR，PCA-95 将测试 PR-AUC 从 0.319 提至 {fnum(pca_lr_95['test_pr_auc_mean'])}、F1 从 0.384 提至 {fnum(pca_lr_95['test_f1_mean'])}；PCA-30 验证 PR-AUC 0.367 甚至高于主配置 0.357，但测试仅 {fnum(pca_lr_30['test_pr_auc_mean'])}，仍低于 LR+F2 的 0.375。SVM 基本持平（0.264–0.268 vs 0.267），XGB 仅 PCA-30 微升至 0.316、PCA-95 降至 {fnum(pca_xgb_95['test_pr_auc_mean'])}。没有任何 PCA 配置的测试 PR-AUC 超过 LR+F1（{fnum(lr_f1['test_pr_auc_mean'])}）或 LR+F2（{fnum(lr_f2['test_pr_auc_mean'])}）；验证–测试排序不一致再次出现。</p>
<h3>11.4 E4 类别不平衡：阈值与校准比过采样更关键</h3>
<p>E4 固定 F3，比较无权重、类别权重、训练集内随机过采样（正例 388 → 7,262，验证/测试不变）以及是否使用验证集阈值，共 100 次拟合。@@FIG:imbalance@@ 显示：无权重 + 阈值 0.5 时 Accuracy 高达 93.2–93.8%，但 Recall 仅 6.3–12.1%、F1 仅 0.112–0.178——模型几乎不预测极端，是“准确率陷阱”的最直接例证。类别权重 + 0.5 时，LR Recall 87.1%、Precision 19.6%、F1 32.1%；XGB Recall 58.6%、Precision 28.5%、F1 38.3%；RF Recall 26.3%、F1 30.2%；SVM 因 Platt 概率尺度与 0.5 不适配，Recall 3.0%、F1 5.3%。</p>
{fig_imb}
<p>使用验证集 F1 阈值后，四模型 F1 均达各自五种策略最高：LR 0.384、RF 0.374、SVM 0.364、XGB 0.391；阈值为 0.13–0.84，Recall 46.5–62.4%、Precision 25.7–32.6%。过采样没有显示优势：固定 0.5 时 F1 为 LR 0.323、RF 0.321、SVM 0.352、XGB 0.386；加验证阈值后为 LR 0.383、RF 0.369、SVM 0.353、XGB 0.371，均未超过类别权重 + 验证阈值，且 XGB 的 PR-AUC 从 0.312 降至 0.300、训练成本大增。SVM 在“过采样 + 0.5”下 F1 回升至 0.352，主要因为过采样把概率推过 0.5，其 PR-AUC 反而从 0.267 降至 0.261，并非排序能力提升。因此本项目推荐<strong>类别权重 + 验证集阈值</strong>：不改变数据分布、计算成本低，并在四类模型上取得最高 F1；若更重视 Recall，可在此基础上降低阈值，而非盲目过采样。</p>
<h3>11.5 E5 标签阈值敏感性：最佳模型随口径改变</h3>
<p>用 q90、q95、q99 三档训练期阈值重新生成标签，在 F3 上重新训练 4 模型 × 5 seeds（60 次）。三档测试正例分别为 {counts['q90'][2]}、{counts['q95'][2]}、{counts['q99'][2]}（正例率 {pct(counts['q90'][3])}、{pct(counts['q95'][3])}、{pct(counts['q99'][3])}）。@@TAB:sensitivity@@ 给出测试 PR-AUC/F1/Recall。</p>
{t_sens}
<p>q90 口径更宽，XGBoost 测试 PR-AUC 达 0.461、F1 0.448、Recall 0.728，略高于 LR 的 0.447/0.444/0.476，即 <strong>q95 下 LR 优于 XGB 的排序在 q90 下反转</strong>；但 q90 阈值仅 2.7–3.2 mm，包含大量常规降水日，PR-AUC 基线也升至 0.115，绝对值的可比性下降。q95 下（F3）LR 0.319/0.384 领先，XGB 0.312/0.391、RF 0.294/0.374、SVM 0.267/0.364。q99 仅 25 个测试正例，PR-AUC 0.101–0.139、F1 0.124–0.165，排序变为 SVM > XGB > RF > LR；LR 的 Recall 0.68 是靠 Precision 0.068 换来的，25 个正例下差异抽样误差很大，不能据此下“SVM 最好”的强结论。结论：<strong>模型优劣必须与事件口径同时声明</strong>；q90/q95/q99 改变正例率、PR-AUC 基线与排名，主结论仅适用于 q95 自定义口径；若换成业务暴雨标准，正例更少，方差会进一步增大。</p>
<h3>11.6 E6 训练期扩展窗口 CV 与 RQ4 总结</h3>
<p>E6 仅在训练期（2014–2020）做 4 折扩展窗口验证（2017–2020），F3、类别权重 balanced、阈值固定 0.5，4 模型 × 4 折 × 3 seeds = 48 次拟合。PR-AUC 均值为 LR {fnum(cv_lr['pr_auc_mean'])} ± {fnum(cv_lr['pr_auc_std'])}、RF {fnum(cv_rf['pr_auc_mean'])} ± {fnum(cv_rf['pr_auc_std'])}、SVM {fnum(cv_svm['pr_auc_mean'])} ± {fnum(cv_svm['pr_auc_std'])}、XGB {fnum(cv_xgb['pr_auc_mean'])} ± {fnum(cv_xgb['pr_auc_std'])}；LR 均值最高，但四折均值在 0.265–0.408 间波动，标准差反而是四者最大；XGB 的 PR-AUC 方差最小。固定阈值 0.5 的 F1：XGB {fnum(cv_xgb['f1_05_mean'])}、LR {fnum(cv_lr['f1_05_mean'])}、RF {fnum(cv_rf['f1_05_mean'])}、SVM 仅 {fnum(cv_svm['f1_05_mean'])}（0.5 对 SVM 再次失配）；四模型在 2020 折均明显变难。@@TAB:highdim@@ 汇总了 E2–E6 的每模型最佳结果。</p>
{t_hd}
<p><strong>RQ4 综合回答：</strong>特征选择与 PCA 能在部分模型上缓解 F3 的冗余（SelectKBest 使 LR 相对 F3 略升；PCA 使 RF 从 0.294 升至 0.351、LR 从 0.319 升至 0.336，并降低部分随机模型的种子方差），但这些改进<strong>均未超过简洁的 LR+F1/F2</strong>（0.382/0.375），对 SVM/XGB 甚至有害或不稳定，且验证集优势不能稳定迁移到测试集。E4 说明阈值/校准比过采样更关键，E5 说明口径会改变最佳模型，E6 说明时间折间波动与模型差异同量级。因此对“特征选择或降维能否提高稳定性”的诚实回答是：<strong>能改善部分模型在 F3 内部的相对表现，但没有证据表明它们比简洁基线更稳定或更优</strong>；默认方案仍是低方差线性模型 + 少而可解释的特征（LR+F1/F2），并把阈值选择、概率校准与分布漂移单独处理。</p>
</section>'''

def sec12_html(data: dict[str, Any], results: dict[str, Any]) -> str:
    best = results['best_config']
    cm = results['confusion_matrix']
    cbest = cm[(cm['model'] == best['model']) & (cm['feature_group'] == best['feature_group']) & (cm['seed'] == 42)].iloc[0]
    mc = results['model_comparison']
    mbest = mc[(mc['model'] == best['model']) & (mc['feature_group'] == best['feature_group']) & (mc['seed'] == 42)].iloc[0]
    ssp = results['station_season_performance']
    boot = results['bootstrap_ci']
    imp = results['feature_importance'].sort_values('rank')
    robust = results['outlier_robustness'].set_index('scenario')
    pred = results['primary_test_predictions'].copy()
    pred['date'] = pd.to_datetime(pred['date'])
    model_df = pd.read_csv(ROOT / 'data' / 'processed' / 'modeling_dataset.csv', parse_dates=['date'], usecols=['date', 'station_id', 'precip', 'label'])
    merged = pred.merge(model_df[['date', 'station_id', 'precip']], on=['date', 'station_id'], how='left')
    fn = merged[(merged['y_true'] == 1) & (merged['y_pred'] == 0)]
    tp = merged[(merged['y_true'] == 1) & (merged['y_pred'] == 1)]
    fp = merged[(merged['y_true'] == 0) & (merged['y_pred'] == 1)]
    ev = merged[(merged['y_true'] == 1)]
    ev_50 = ev[ev['precip'] >= 50]
    case = merged[(merged['date'] >= '2023-07-29') & (merged['date'] <= '2023-08-01')]
    case_ev = case[case['y_true'] == 1]
    case_tp = int(case_ev['y_pred'].sum())
    case_fn = int(len(case_ev) - case_tp)
    case_fp = int(((case['y_true'] == 0) & (case['y_pred'] == 1)).sum())
    case_tp_share = case_tp / max(int(cbest['tp']), 1)
    top = imp.head(5)
    top_txt = '、'.join(f"{r['description_cn']}（{fnum(r['importance_mean'])}）" for _, r in top.iterrows())
    def ss(grp: str, g: str, col: str) -> float:
        return float(ssp[(ssp['grouping'] == grp) & (ssp['group'] == g)].iloc[0][col])
    def ssint(grp: str, g: str, col: str) -> int:
        return int(ssp[(ssp['grouping'] == grp) & (ssp['group'] == g)].iloc[0][col])
    boot_pr = boot[boot['metric'] == 'pr_auc'].iloc[0]
    boot_rec = boot[boot['metric'] == 'recall'].iloc[0]
    boot_f1 = boot[boot['metric'] == 'f1'].iloc[0]
    raw_rob = robust.loc['raw']; win_rob = robust.loc['winsorized_train_1_99']
    fig_cm = add_figure('confusion', 'confusion_matrix.png',
                        '主配置（LR + F2，seed=42）在测试集上的混淆矩阵与错误结构',
                        'results/confusion_matrix.csv；阈值 0.87 由验证集确定', cls='fig-wide')
    fig_imp = add_figure('importance', 'feature_importance.png',
                         '主配置的验证集置换重要性 Top 15（打乱特征后验证集 PR-AUC 的下降量）',
                         'results/feature_importance.csv；验证集评估，不触碰测试集', cls='fig-wide')
    return f'''<section class="section" id="sec12">
<h2 id="h-sec12"><span class="sec-no">12</span>过拟合与误差分析</h2>
<h3>12.1 错分结构与阈值工作点</h3>
<p>§10.3 的过拟合证据表明：RF/XGB 在训练集上 PR-AUC 接近 0.99，LR 在 F3 上训练–测试差转正；但过拟合并不等于“无用”——需要看错分结构。@@FIG:confusion@@ 给出主配置（{esc(best['model_label'])} + {best['feature_group']}）的测试混淆矩阵。阈值 0.87 下命中 {int(cbest['tp'])} 个极端事件、漏报 {int(cbest['fn'])} 个、误报 {int(cbest['fp'])} 个；Recall={fnum(cbest['recall'])}、Precision={fnum(cbest['precision'])}、F1={fnum(cbest['f1'])}、FNR={pct(cbest['false_negative_rate'], 1)}、FPR={pct(cbest['false_positive_rate'], 1)}。与 0.5 默认阈值相比（Recall={fnum(mbest['test_recall_default'])}、Precision={fnum(mbest['test_precision_default'])}、F1={fnum(mbest['test_f1_default'])}、Accuracy={fnum(mbest['test_accuracy_default'])}），验证集阈值把模型从“高召回、低精确”的保守预警模式推向更平衡的工作点：Recall 从 0.891 降至 0.495，但 Precision 从 0.192 升至 0.397，Accuracy 从 0.764 升至 0.923；两种工作点没有绝对优劣，取决于漏报/误报成本。</p>
{fig_cm}
<p>从降水量看，TP 中位 {fnum(tp['precip'].median(), 1)} mm、FN {fnum(fn['precip'].median(), 1)} mm，而 FP 仅 {fnum(fp['precip'].median(), 1)} mm——误报多发生在“闷热高湿但未达阈值”的日期，模型把水汽条件误读为极端降水；漏报集中在接近阈值的偏强降水日（FN 的 25%–75% 分位约 {fnum(fn['precip'].quantile(0.25), 1)}–{fnum(fn['precip'].quantile(0.75), 1)} mm）。测试集 ≥50 mm 的强降水共 {int(len(ev_50))} 个站点-日，模型只命中 {int((ev_50['y_pred'] == 1).sum())} 个、漏报 {int((ev_50['y_pred'] == 0).sum())} 个（如 2022-08-18 天津 66.7 mm、2023-09-09 北京 64.5 mm、2022-07-27 石家庄 62.4 mm）。模型对暴雨量级事件没有稳定识别能力，整体 Recall 的主要来源是 2023 年“23·7”过程。</p>
<h3>12.2 站点与季节差异：整体指标主要由夏季驱动</h3>
<p>三个站点 Recall 为 0.35–0.62、F1 为 0.32–0.51：石家庄最弱（Recall {fnum(ss('station', '石家庄', 'recall'))}、F1 {fnum(ss('station', '石家庄', 'f1'))}，TP/FN={ssint('station', '石家庄', 'tp')}/{ssint('station', '石家庄', 'fn')}），北京 Precision 最高（{fnum(ss('station', '北京', 'precision'))}），天津 Recall 最高（{fnum(ss('station', '天津', 'recall'))}）；三站正例数接近（33–34），差异更多来自局地降水—环流关系与阈值附近样本分布。季节差异更显著：夏季 77 个正例（占测试极端事件 76.2%），Recall={fnum(ss('season', '夏季', 'recall'))}、F1={fnum(ss('season', '夏季', 'f1'))}；春季和秋季各 11 个正例，Recall 均约 {fnum(ss('season', '春季', 'recall'))}；冬季仅 2 个正例且全部漏报。整体 F1/Recall 实际是“夏季表现”的加权结果。主配置 F2 不含月份/季节哑变量，模型仍通过温度、露点、湿度的季节水平间接学到“夏季更可能极端”的先验；这帮助了夏季识别，却不代表掌握了非夏季触发机制，也解释了为何 F3 加入日历特征后反而放大季节捷径与分布漂移。</p>
<h3>12.3 2023 年“23·7”过程：测试指标的放大效应</h3>
<p>2023-07-29 至 2023-08-01，三站共有 {int(len(case))} 个测试样本，其中 {int(len(case_ev))} 个为极端站点-日；主配置命中 {case_tp} 个、漏报 {case_fn} 个（石家庄 7 月 29 日 28.3 mm，概率 0.834 &lt; 0.87），窗口内误报 {case_fp} 个。该过程贡献了主配置全部 {int(cbest['tp'])} 个 TP 中的 {case_tp} 个（{pct(case_tp_share, 1)}），占测试集全部 101 个极端事件的 {pct(len(case_ev) / int(ev['y_true'].sum()), 1)}。若暂时移除该窗口，剩余 90 个极端事件仅命中 40 个，Recall 降至约 44.4%，≥50 mm 事件只剩 1 个被检出（测试集其余 8 个 ≥50 mm 事件中 7 个漏报）。有两面性：一方面，模型在过程前一日已观测到高湿、高露点、降水与气压变化，说明前期条件确实包含连续性强降水信号；另一方面，整体指标对该单一过程依赖过强，不能把 0.495 的 Recall 理解为对任意极端过程的稳定识别率。</p>
<h3>12.4 模型依赖哪些特征？</h3>
<p>@@FIG:importance@@ 给出主配置在验证集上的置换重要性（仅 F2 的 28 个特征参与，勿与 E2 的 F3 f_classif 排名混用）。前五位为：{top_txt}；随后是前 1 日降水 0.051、前 3 日气压 0.047 等。水汽（露点、湿度）、云量、前期降水、气压下降与日照偏少共同构成“高湿、低日照、低压、已有降水”的前兆组合，与暴雨形成的水汽与动力条件在定性上一致；滞后特征 rh_mean_lag2、temp_mean_lag2、pressure_lag3 进入前 10，说明前期演变被模型使用。但置换重要性在相关特征间会互相替代（露点、湿度、温度露点差高度相关），且是验证集上的模型依赖，不是因果效应；不能据此声称某个气象变量“导致”极端降水，也不等于 F2 泛化优于 F1。</p>
{fig_imp}
<h3>12.5 统计不确定性与极值稳健性</h3>
<p>测试集只有 101 个正例，bootstrap 95% 置信区间为：PR-AUC [{fnum(boot_pr['ci_low'])}, {fnum(boot_pr['ci_high'])}]，Recall [{fnum(boot_rec['ci_low'])}, {fnum(boot_rec['ci_high'])}]，F1 [{fnum(boot_f1['ci_low'])}, {fnum(boot_f1['ci_high'])}]；0.375 的 PR-AUC 与 0.29–0.47 之间的许多值统计上相容，LR+F1 与 LR+F2 的 0.007 差异完全落在抽样噪声内。极值稳健性方面，仅用训练集估计 F2 各特征的 1%/99% 分位，再据此对训练/验证/测试特征做截断（三集合合计 {fnum(win_rob['fraction_values_clipped'] * 100, 2)}% 特征值被截断；分位数仅由训练集确定，不构成泄漏），再用同样流程选阈值：测试 PR-AUC 从 {fnum(raw_rob['test_pr_auc'])} 变为 {fnum(win_rob['test_pr_auc'])}，ROC-AUC {fnum(raw_rob['test_roc_auc'])} → {fnum(win_rob['test_roc_auc'])}，F1 {fnum(raw_rob['test_f1'])} → {fnum(win_rob['test_f1'])}，Recall {fnum(raw_rob['test_recall'])} → {fnum(win_rob['test_recall'])}，Precision {fnum(raw_rob['test_precision'])} → {fnum(win_rob['test_precision'])}，阈值 0.87 → 0.82。截断使 Recall 升高但 Precision/PR-AUC 略降，主结论并非由少数极值单独驱动，但工作点对极端值处理敏感。</p>
<p>误差主要来自：① 标签处于分布陡峭段（接近阈值的 8–15 mm 日对微小观测差异敏感）；② 仅有 t-1 及更早的日尺度信息，缺少当天早晨探空、雷达、卫星、数值预报及水汽通量辐合/CAPE 等触发条件；③ 夏季样本占绝对多数，模型学到的季节先验在春秋失效，单次时间划分对 2021 年与 2023 年“23·7”等过程敏感；④ RF/XGB 容量与 388 个训练正例不匹配，LR 在 F3 上出现高维过拟合；⑤ 同一天气过程使多站多日样本相关，有效样本量小于名义 1,647。</p>
</section>'''

def sec13_html(data: dict[str, Any], results: dict[str, Any]) -> str:
    return '''<section class="section" id="sec13">
<h2 id="h-sec13"><span class="sec-no">13</span>项目不足</h2>
<ul class="compact">
<li><strong>标签是统计相对极端，不是业务标准。</strong>q95 阈值仅 7.82–9.20 mm；588 个事件中位日降水 15.8 mm，≥25 mm 仅 133 个（22.6%），达到 24 小时 50 mm 暴雨标准的仅 39 个（6.6%）；q99 虽更接近强降水，但全期仅 130 个正例、测试 25 个。模型识别的是“历史前 5% 的偏强降水日”，不能直接外推为官方极端事件或业务预警；E5 也表明模型排名会随口径改变。</li>
<li><strong>多源网格数据、信息集受限。</strong>默认组合 ERA5/ERA5-Land/ECMWF IFS 等且未固定 models，不能称为纯 ERA5，也不能逐日归因；默认匹配规则可能随 API 更新，精确复现依赖仓库快照。日尺度、三站平原城市、非站点实测，缺少小时级雨强、地形与对流细节；输入严格截止 t-1，无当天早晨探空、雷达、卫星或数值预报，不能直接解释为当天早晨可发布的业务预警能力。</li>
<li><strong>验证与统计推断有限。</strong>单次时间划分（验证 99、测试 101 个正例）；5 个种子只重复模型随机性，不重复时间划分；无嵌套 CV、正式配对显著性检验或多重比较校正；PR-AUC 的 bootstrap 95% CI 为 [0.290, 0.475]，跨度约 0.18。2021 年与 2022 下半年事件偏多，“23·7”贡献 10/50 个 TP，同过程跨日跨站样本相关，有效样本量小于名义值。</li>
<li><strong>模型、不平衡与可解释性范围有限。</strong>固定超参数，未嵌套调参；只比较随机过采样，未尝试 SMOTE、Focal Loss、概率校准或 cost-loss 分析；类别加权概率未校准，模型阈值差异达 0.13–0.84。验证集置换重要性在相关特征间会互相替代，不是因果效应；未做 SHAP、部分依赖或典型过程逐日复盘；站点/季节子群正例少（春/秋各 11、冬 2），不能作强季节结论。</li>
<li><strong>工程与复现。</strong>报告依赖本机 Chrome/Edge 与中文字体；未配置 CI、Docker 或数据版本管理；Open-Meteo 上游可能更新，重跑 <span class="mono">--force</span> 不保证逐值一致；作者身份信息需本人填写。F3 是“名义 56 维、有效秩 43”的相对高维，并非 p≫n，结论不能直接推广到超高维场景。</li>
</ul>
</section>'''


def sec14_html(data: dict[str, Any], results: dict[str, Any]) -> str:
    return '''<section class="section" id="sec14">
<h2 id="h-sec14"><span class="sec-no">14</span>后续改进</h2>
<ul class="compact">
<li><strong>数据与标签：</strong>扩展到京津冀山区、沿海及全国更多站点，使用雨量站、雷达与卫星降水并交叉验证；引入小时级、当天早晨观测与数值预报，构建真正的即时预警特征；同时报告 q95/q99、24h ≥50 mm、返回期与区域标准化阈值，对持续性强降水去簇化；固定 <span class="mono">models</span> 或保存可追溯快照。</li>
<li><strong>验证与校准：</strong>用嵌套滚动原点 CV 把模型、特征与阈值选择全部放入训练/验证内；用 Platt/isotonic 校准、可靠性图、Brier score 与 cost-loss 曲线评价概率与决策价值；按事件/年份分块 bootstrap；与业务人员定义漏报/误报成本，选择偏 Recall 的工作点而非唯 F1。</li>
<li><strong>模型与高维：</strong>比较 L1/L2/Elastic Net、bootstrap 稳定特征选择与嵌套超参数搜索；尝试 SMOTE、Focal Loss、类别成本、轻量集成与概率校准；用 SHAP/ALE/部分依赖检查物理一致性；数据量允许时尝试 ConvLSTM/Transformer 时空模型，并用同一时间划分严格比较。</li>
<li><strong>应用落地：</strong>复盘 2016-07-20、2023-07-29 至 08-01 等过程及漏报/误报成因；按年监测特征与事件率漂移、设置再训练触发；在独立年份/站点做前瞻性验证，形成“模型概率 + 阈值 + 人工会商”的闭环。当前结果更适合定位为“前期条件提供约 6 倍于随机基线的排序信号”，尚不足以自动化预警。</li>
</ul>
</section>'''


def sec15_html(data: dict[str, Any], results: dict[str, Any]) -> str:
    return '''<section class="section" id="sec15">
<h2 id="h-sec15"><span class="sec-no">15</span>个人贡献</h2>
<div class="callout key"><span class="label">作者声明</span><p><strong>作者：________（请填写姓名 / 学号 / 班级）</strong>。本报告与代码仓库是可复现的项目交付物；提交前请作者核对下列分工并补全个人信息。本版本在 AI 编程助手（DeepSeek Harness）协助下完成数据下载、代码实现、实验运行、图表生成与初稿整理，并由独立验证者完成测试与泄漏审计；作者对研究设计、结果解释、报告定稿与最终提交内容负责。</p></div>
<ul class="compact">
<li><strong>研究设计与问题定义：</strong>确定“仅用前期条件识别当天极端降水”的任务边界，提出 RQ1–RQ4 及阈值、不平衡、站点/季节差异等补充问题；预注册时间划分、验证集选阈值与不使用当天降水作为输入的规则。</li>
<li><strong>数据与标签：</strong>选择 Open-Meteo 三站 10 年多源日尺度数据，完成下载、原始响应存档、质量检查、单位统一、连续网格与因果缺失处理；实现站点训练期 q90/q95/q99 标签与阈值。</li>
<li><strong>特征、实验与报告：</strong>构造 F1/F2/F3 因果特征，实现四模型、5 seeds、SelectKBest、PCA、不平衡、阈值敏感性、扩展窗口 CV、置换重要性、分组误差与 bootstrap 分析；生成图表、报告与 README，并核对数字一致性。</li>
<li><strong>验证与复核：</strong>编写测试与 EDA notebook，独立复算主配置并审计数据泄漏、测试集使用边界与产物完整性。</li>
</ul>
<p class="small">如为小组项目，请补充成员姓名、学号、各模块分工与贡献比例，并说明 AI 工具使用范围；请勿在未实际参与的部分虚报个人贡献。复现命令与结果索引见 <span class="mono">README.md</span>。</p>
</section>'''


def sec16_html(data: dict[str, Any], results: dict[str, Any]) -> str:
    refs = [
        'Open-Meteo. Historical Weather API documentation[EB/OL]. https://open-meteo.com/en/docs/historical-weather-api（访问日期：2026-12-30）.',
        'Open-Meteo. Licence[EB/OL]. https://open-meteo.com/en/licence（访问日期：2026-12-30）.',
        'Hersbach, H., Bell, B., Berrisford, P., et al. The ERA5 global reanalysis[J]. Quarterly Journal of the Royal Meteorological Society, 2020, 146(730): 1999–2049. https://doi.org/10.1002/qj.3803',
        'Pedregosa, F., Varoquaux, G., Gramfort, A., et al. Scikit-learn: Machine learning in Python[J]. Journal of Machine Learning Research, 2011, 12: 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html',
        'Breiman, L. Random forests[J]. Machine Learning, 2001, 45(1): 5–32. https://doi.org/10.1023/A:1010933404324',
        'Cortes, C., Vapnik, V. Support-vector networks[J]. Machine Learning, 1995, 20(3): 273–297. https://doi.org/10.1007/BF00994018',
        'Chen, T., Guestrin, C. XGBoost: A scalable tree boosting system[C]//Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. 2016: 785–794. https://doi.org/10.1145/2939672.2939785',
        'Saito, T., Rehmsmeier, M. The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets[J]. PLoS ONE, 2015, 10(3): e0118432. https://doi.org/10.1371/journal.pone.0118432',
        '中国气象局. 降水量等级：GB/T 28592—2012[S]. 北京：中国标准出版社，2012.',
        'Lundberg, S. M., Lee, S. I. A unified approach to interpreting model predictions[C]//Advances in Neural Information Processing Systems 30. 2017: 4765–4774. https://arxiv.org/abs/1705.07874',
    ]
    ref_html = ''.join(f'<div class="ref"><span class="rn">[{i+1}]</span>{r}</div>' for i, r in enumerate(refs))
    return f'''<section class="section" id="sec16">
<h2 id="h-sec16"><span class="sec-no">16</span>参考资料</h2>
<div class="refs">{ref_html}</div>
<p class="small" style="margin-top: 6px;">说明：数据下载日期为 2026-12-30（UTC 见 <span class="mono">data/raw/download_log.json</span>）；Open-Meteo Licence 页面说明 API 数据采用 CC BY 4.0 许可、免费用于非商业用途，其底层 ERA5/ERA5-Land 等数据同时应遵循 Copernicus 与 ECMWF 的署名要求。复现命令、结果文件索引与完整实验协议见 <span class="mono">README.md</span>、<span class="mono">docs/experiment_protocol.md</span>、<span class="mono">docs/verification.md</span>。</p>
</section>'''


def sec10_16_html(data: dict[str, Any], results: dict[str, Any]) -> str:
    return '\n'.join([sec10_html(data, results), sec11_html(data, results), sec12_html(data, results),
                       sec13_html(data, results), sec14_html(data, results), sec15_html(data, results),
                       sec16_html(data, results)])



def build_report(draft: bool = False) -> str:
    _fig_seq[0] = 0; _tab_seq[0] = 0; _figmap.clear(); _tabmap.clear()
    data = load_data()
    results: dict[str, Any] | None = None
    if not draft:
        results = load_results()
    css = CSS_FILE.read_text(encoding='utf-8')
    cover = cover_html(data, results)
    # 第一遍使用页码占位；后续回填
    front = frontmatter_html(data, results, {sid: '--' for sid, *_ in SECTIONS})
    sections = [sec1_html(), sec2_html(), sec3_html(data), sec4_html(data), sec5_html(data),
                sec6_html(), sec7_html(data), sec8_html(), sec9_html(data)]
    if not draft:
        sections.append(sec10_16_html(data, results))
    main = '\n'.join(sections)
    body = cover + '\n' + front + '\n' + main
    body = resolve_refs(body)
    return ('<!doctype html>\n<html lang="zh-CN"><head><meta charset="utf-8">'
            '<title>基于多变量与滞后特征的极端降水识别及高维特征对比分析</title>'
            '<meta name="author" content="________（请填写）">'
            '<meta name="description" content="京津冀三站 Open-Meteo 多源日尺度数据的极端降水识别与高维特征对比实验报告">'
            '<style>' + css + '</style></head><body>' + body + '</body></html>')


def render_html(html_text: str, html_path: Path, pdf_path: Path) -> None:
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(html_text, encoding='utf-8')
    chrome = next((p for p in CHROME_CANDIDATES if p.exists()), None)
    if chrome is None:
        raise RuntimeError('未找到 Chrome/Edge；请安装浏览器或使用其他 HTML→PDF 工具')
    with tempfile.TemporaryDirectory(prefix='er_report_') as tmp:
        profile = Path(tmp) / 'profile'
        cmd = [str(chrome), '--headless=new', '--disable-gpu', '--no-sandbox', '--disable-extensions',
               '--no-pdf-header-footer', '--allow-file-access-from-files', '--virtual-time-budget=8000',
               f'--user-data-dir={profile}', f'--print-to-pdf={pdf_path}', html_path.resolve().as_uri()]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0 or not pdf_path.exists():
            raise RuntimeError(f'Chrome 打印失败: {proc.stderr[-1200:]}\n{proc.stdout[-600:]}')


def map_sections_to_pages(pdf_path: Path) -> dict[str, int]:
    doc = pymupdf.open(pdf_path)
    try:
        pages = [re.sub(r'\s+', '', doc[i].get_text('text')) for i in range(doc.page_count)]
        mapping: dict[str, int] = {}
        for sec_id, num, title, full_title in SECTIONS:
            key = re.sub(r'\s+', '', (num + title) if sec_id != 'appendix' else '附录')
            if sec_id == 'appendix':
                key = '附录'
            found = None
            for i in range(2, len(pages)):
                if key in pages[i]:
                    found = i + 1
                    break
            if found is not None:
                mapping[sec_id] = found
        return mapping
    finally:
        doc.close()


def stamp_pdf(src_pdf: Path, dst_pdf: Path, page_map: dict[str, Any]) -> int:
    doc = pymupdf.open(src_pdf)
    n = doc.page_count
    header_left = '基于多变量与滞后特征的极端降水识别及高维特征对比分析'
    header_right = '机器学习项目报告 · 2026'
    footer_left = '数据：Open-Meteo 历史 API 多源数据（2014–2023）· 北京 / 天津 / 石家庄'
    gray = (0.42, 0.47, 0.52)
    light = (0.80, 0.84, 0.88)
    for i in range(1, n):
        page = doc[i]
        w, h = page.rect.width, page.rect.height
        left = 45.4
        right = w - 45.4
        page.insert_text((left, 31), header_left, fontname='china-s', fontsize=6.8, color=gray)
        tw = pymupdf.get_text_length(header_right, fontname='china-s', fontsize=6.8)
        page.insert_text((right - tw, 31), header_right, fontname='china-s', fontsize=6.8, color=gray)
        page.draw_line((left, 40), (right, 40), color=light, width=0.5)
        page.draw_line((left, h - 42), (right, h - 42), color=light, width=0.5)
        page.insert_text((left, h - 28), footer_left, fontname='china-s', fontsize=6.5, color=gray)
        foot = f'第 {i + 1} 页 / 共 {n} 页'
        tw = pymupdf.get_text_length(foot, fontname='china-s', fontsize=6.7)
        page.insert_text((right - tw, h - 28), foot, fontname='china-s', fontsize=6.7, color=gray)
    toc = []
    for sec_id, num, title, full_title in SECTIONS:
        if sec_id in page_map:
            label = '附录：复现说明与结果索引' if sec_id == 'appendix' else f'{num}　{full_title}'
            toc.append([1, label, int(page_map[sec_id])])
    doc.set_toc(toc)
    doc.set_metadata({
        'title': '基于多变量与滞后特征的极端降水识别及高维特征对比分析',
        'author': '________（请填写）',
        'subject': '京津冀三站 Open-Meteo 多源日尺度数据 · 时序机器学习实验报告',
        'keywords': '极端降水; 滞后特征; 高维特征; 特征选择; PCA; 时间序列验证; XGBoost',
        'creator': 'extreme-rainfall-ml / src/08_make_report.py',
        'producer': 'Chrome Headless + PyMuPDF',
    })
    doc.save(dst_pdf, garbage=4, deflate=True)
    doc.close()
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description='生成极端降水项目中文报告 PDF')
    parser.add_argument('--draft', action='store_true', help='仅渲染已有静态章节（排版调试）')
    args = parser.parse_args()
    DOCS.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    if args.draft:
        html_text = build_report(draft=True)
        tmp_html = REPORT_DIR / '_draft_report.html'
        tmp_pdf = REPORT_DIR / '_draft_report.pdf'
        render_html(html_text, tmp_html, tmp_pdf)
        print(f'[draft] {tmp_pdf} pages={pymupdf.open(tmp_pdf).page_count}')
        return
    print('[1/4] 读取结果并组装 HTML ...')
    html_text = build_report(draft=False)
    assert '@@FIG:' not in html_text and '@@TAB:' not in html_text, '存在未解析的图表引用'
    tmp_html = REPORT_DIR / '_pass1.html'
    tmp_pdf = REPORT_DIR / '_pass1.pdf'
    print('[2/4] 第一遍打印并提取章节页码 ...')
    render_html(html_text, tmp_html, tmp_pdf)
    page_map = map_sections_to_pages(tmp_pdf)
    missing = [sid for sid, *_ in SECTIONS if sid not in page_map]
    if missing:
        print('[warn] 未定位到章节:', missing)
    # 回填目录页码后第二遍
    # 只替换目录中的页面占位：重建 frontmatter 更稳妥
    data = load_data(); results = load_results()
    # 重新构建时用真实页码，但需保持图表计数一致，因此重新完整构建
    _fig_seq[0] = 0; _tab_seq[0] = 0; _figmap.clear(); _tabmap.clear()
    cover = cover_html(data, results)
    front = frontmatter_html(data, results, page_map)
    sections = [sec1_html(), sec2_html(), sec3_html(data), sec4_html(data), sec5_html(data),
                sec6_html(), sec7_html(data), sec8_html(), sec9_html(data),
                sec10_16_html(data, results)]
    body = resolve_refs(cover + '\n' + front + '\n' + '\n'.join(sections))
    css = CSS_FILE.read_text(encoding='utf-8')
    final_html = ('<!doctype html>\n<html lang="zh-CN"><head><meta charset="utf-8">'
                  '<title>基于多变量与滞后特征的极端降水识别及高维特征对比分析</title>'
                  '<style>' + css + '</style></head><body>' + body + '</body></html>')
    final_html = final_html.replace('@@FIG:', '@@FIG:')
    HTML_PATH.write_text(final_html, encoding='utf-8')
    tmp_pdf2 = REPORT_DIR / '_pass2.pdf'
    print('[3/4] 第二遍打印带页码目录 ...')
    render_html(final_html, REPORT_DIR / '_pass2.html', tmp_pdf2)
    page_map2 = map_sections_to_pages(tmp_pdf2)
    if page_map2 != page_map:
        print('[warn] 目录页码在第二遍发生变化，使用第二遍结果重排 ...')
        page_map = page_map2
        _fig_seq[0] = 0; _tab_seq[0] = 0; _figmap.clear(); _tabmap.clear()
        cover = cover_html(data, results); front = frontmatter_html(data, results, page_map)
        sections = [sec1_html(), sec2_html(), sec3_html(data), sec4_html(data), sec5_html(data),
                    sec6_html(), sec7_html(data), sec8_html(), sec9_html(data),
                    sec10_16_html(data, results)]
        body = resolve_refs(cover + '\n' + front + '\n' + '\n'.join(sections))
        final_html = ('<!doctype html>\n<html lang="zh-CN"><head><meta charset="utf-8">'
                      '<title>基于多变量与滞后特征的极端降水识别及高维特征对比分析</title>'
                      '<style>' + css + '</style></head><body>' + body + '</body></html>')
        HTML_PATH.write_text(final_html, encoding='utf-8')
        render_html(final_html, REPORT_DIR / '_pass2.html', tmp_pdf2)
        page_map = map_sections_to_pages(tmp_pdf2)
    print('[4/4] 写入页眉页脚、书签与元数据 ...')
    n = stamp_pdf(tmp_pdf2, PDF_PATH, page_map)
    for p in [tmp_html, tmp_pdf, tmp_pdf2, REPORT_DIR / '_pass2.html']:
        try:
            p.unlink()
        except FileNotFoundError:
            pass
    print(f'[done] {PDF_PATH} | {n} 页 | 目录页码 {page_map}')


if __name__ == '__main__':
    main()
