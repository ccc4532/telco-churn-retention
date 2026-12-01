"""Render a self-contained HTML report from the exported analysis tables."""

from html import escape

import pandas as pd

CSS = """
:root { color-scheme: light; --ink: #142b32; --quiet: #466168; --accent: #006653;
  --line: #d4e1dd; --paper: #fff; --canvas: #f1f5f3; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--canvas); color: var(--ink);
  font: 16px/1.65 "Microsoft YaHei", "PingFang SC", system-ui, sans-serif; }
main { width: min(1080px, calc(100% - 32px)); margin: 38px auto 56px; }
header { padding: clamp(24px, 5vw, 52px); background: #123a37; color: white; border-radius: 16px; }
h1, h2, p { margin: 0; }
h1 { font-size: clamp(30px, 5vw, 48px); line-height: 1.2; letter-spacing: -.03em; }
header p { color: #cee2dc; margin-top: 14px; }
nav { display: flex; flex-wrap: wrap; gap: 8px 24px; margin-top: 24px; }
nav a { color: #dcf3e9; text-underline-offset: 4px; }
.cards { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 16px 0; }
.card, section { background: var(--paper); border: 1px solid var(--line); border-radius: 12px; }
.card { padding: 16px; }
.card strong { display: block; color: var(--accent); font-size: clamp(24px, 3vw, 34px); line-height: 1.2; }
.card span { display: block; color: var(--quiet); font-size: .88rem; margin-top: 5px; }
section { padding: clamp(16px, 3vw, 28px); margin: 16px 0; scroll-margin-top: 10px; }
h2 { font-size: 1.45rem; margin-bottom: 8px; }
section p { color: var(--quiet); margin-bottom: 14px; }
.scroll { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; text-align: right; }
th, td { padding: .6rem .75rem; border-bottom: 1px solid var(--line); white-space: nowrap; }
th { color: var(--quiet); background: #edf4f0; }
th:first-child, td:first-child { text-align: left; }
tbody tr:last-child td { border-bottom: 0; }
.bars { list-style: none; padding: 0; margin: 12px 0 18px; }
.bars li { display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(50px, 2fr) 68px;
  align-items: center; gap: 10px; margin: 9px 0; font-variant-numeric: tabular-nums; }
.bars li strong { text-align: right; }
meter { width: 100%; height: 18px; }
meter::-webkit-meter-bar { background: #e3efea; border: 0; }
meter::-webkit-meter-optimum-value { background: #2e8970; }
summary { cursor: pointer; color: var(--accent); margin: 16px 0 8px; }
footer { color: var(--quiet); margin-top: 24px; font-size: .9rem; }
@media (max-width: 620px) { main { margin: 16px auto 32px; } .cards { grid-template-columns: 1fr 1fr; } }
"""


def pct(value):
    return f"{value:.1%}"


def number(value):
    return f"{value:,.0f}"


def decimal(value):
    return f"{value:.4f}"


def table(frame, labels, formatters=None):
    shown = frame[list(labels)].rename(columns=labels)
    rendered = shown.to_html(index=False, escape=True, formatters=formatters, na_rep="—", border=0)
    return f'<div class="scroll" tabindex="0">{rendered}</div>'


def bars(labels, values):
    items = []
    for name, value in zip(labels, values, strict=True):
        items.append(f'<li><span>{escape(str(name))}</span><meter min="0" max="1" '
                     f'value="{value}" aria-hidden="true"></meter><strong>{pct(value)}</strong></li>')
    return '<ul class="bars">' + "".join(items) + "</ul>"


def write_report(path, stats, segments, risk, targeting, profit, importance, calibration):
    winner = stats["display_model"]
    best_auc = max(row["roc_auc"] for row in stats["model_metrics"])
    focus = targeting.loc[targeting["model"].eq(winner) & targeting["budget"].eq(0.20)].iloc[0]
    kpis = [
        (number(stats["rows"]), "样例客户"),
        (pct(stats["churn_rate"]), "样例流失率"),
        (decimal(best_auc), f"{winner} 验证 ROC-AUC"),
        (pct(focus["recall"]), "触达前 20% 的召回率"),
    ]
    cards = "".join(f'<article class="card"><strong>{value}</strong><span>{label}</span></article>'
                    for value, label in kpis)
    contracts = segments.loc[segments["dimension"].eq("合同类型")]
    segment_table = table(segments, {
        "dimension": "分群维度", "segment": "客户组", "customers": "人数",
        "churners": "已流失", "churn_rate": "流失率",
    }, {"流失率": pct})
    model_table = table(pd.DataFrame(stats["model_metrics"]), {
        "model": "模型", "roc_auc": "ROC-AUC", "average_precision": "Average Precision", "brier": "Brier",
    }, {"ROC-AUC": decimal, "Average Precision": decimal, "Brier": decimal})
    risk_table = table(risk.assign(risk_group=risk["risk_group"].map({
        1: "最高", 2: "较高", 3: "中等", 4: "较低", 5: "最低",
    })), {
        "risk_group": "风险组", "customers": "人数", "mean_score": "平均预测概率", "observed_rate": "实际流失率",
    }, {"平均预测概率": pct, "实际流失率": pct})
    top_table = table(targeting, {
        "model": "模型", "budget": "触达比例", "contacts": "触达数", "captured": "覆盖流失数",
        "precision": "命中率", "recall": "召回率", "lift": "Lift",
        "random_captured": "随机预期覆盖数", "break_even": "盈亏平衡挽回率",
    }, {"触达比例": pct, "命中率": pct, "召回率": pct, "Lift": "{:.2f}×".format,
        "随机预期覆盖数": "{:.1f}".format, "盈亏平衡挽回率": pct})
    scenario_table = table(profit.assign(delta=profit["ranked_net"] - profit["random_net"]), {
        "model": "模型", "budget": "触达比例", "success_rate": "假设挽回率",
        "ranked_net": "排序净收益", "random_net": "随机净收益", "delta": "相对随机增量",
    }, {"触达比例": pct, "假设挽回率": pct, "排序净收益": number, "随机净收益": number, "相对随机增量": number})
    calibration_table = table(calibration, {
        "model": "模型", "mean_score": "平均预测概率", "observed_rate": "实际流失率",
    }, {"平均预测概率": pct, "实际流失率": pct})
    gain_table = table(importance.head(6), {"feature": "字段", "gain": "累计分裂增益"}, {"累计分裂增益": number})
    dataset = escape(stats["dataset"])
    path.write_text(f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>电信客户流失分析与留存决策</title><style>{CSS}</style></head>
<body><main>
<header><h1>电信客户流失分析与留存决策</h1>
<p>{dataset} · 分层验证集 {number(stats["validation_rows"])} 人 · 基准流失率 {pct(stats["validation_churn_rate"])}</p>
<nav aria-label="报告目录"><a href="#segments">客户分群</a><a href="#models">模型比较</a>
<a href="#targeting">触达效果</a><a href="#retention">留存测算</a></nav></header>
<div class="cards">{cards}</div>
<section id="segments"><h2>不同合同的流失率</h2>
<p>按全量样例统计。合同、在网时长与流失之间的关系属于样本中的统计关联。</p>
{bars(contracts["segment"], contracts["churn_rate"])}
<details><summary>查看四个分群维度</summary>{segment_table}</details></section>
<section id="models"><h2>同一验证集上的模型表现</h2>
<p>ROC-AUC 和 Average Precision 越高越好，Brier 越低越好。</p>
{model_table}
<details><summary>查看概率校准分箱</summary>{calibration_table}</details>
<details><summary>查看 LightGBM 特征增益</summary>{gain_table}</details></section>
<section id="targeting"><h2>风险分层与触达效果</h2>
<p>{winner} 将验证客户按风险从高到低分为五组。触达效果在相同预算下对比两种模型及随机基线。</p>
{risk_table}<div style="height:14px"></div>{top_table}</section>
<section id="retention"><h2>留存活动的情景测算</h2>
<p>每次触达成本 {stats["contact_cost"]:g}，每位成功挽回客户价值 {stats["retention_value"]:g}，单位为元。
挽回率是情景假设，表中金额为模拟值。排序净收益使用验证集实际流失人数进行回测。</p>
{scenario_table}</section>
<footer>数据来源 {dataset} · 随机种子 {stats["seed"]} · 客户 ID 不参与训练</footer>
</main></body></html>
""", encoding="utf-8")
