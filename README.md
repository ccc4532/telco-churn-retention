# 电信客户流失分析与留存决策

如果一轮留存活动只能联系 20% 的客户，按流失风险排序能多覆盖多少会流失的人？项目用电信客户样例回答这个问题，并比较不同触达成本和挽回率下的模拟净收益。

[数据说明](data/README.md) · [查看 CSV](data/ibm-telco.csv) · [HTML 报告文件](reports/ibm-demo.html)

若在 GitHub 查看，可打开报告文件后选择 **Download raw file**，下载后用浏览器查看交互式报告。

## 样例结果

在 IBM 的 7,043 条客户记录中，整体流失率为 26.54%。月付合同客户的流失率为 42.71%，两年期合同为 2.83%。这两个数字用于描述各群体的流失差异。

| 模型 | 验证 ROC-AUC | Average Precision | Brier |
| --- | ---: | ---: | ---: |
| 逻辑回归 | **0.8419** | **0.6334** | **0.1381** |
| LightGBM | 0.8310 | 0.6330 | 0.1431 |

在 1,409 人的验证集上，按逻辑回归的风险分数触达前 20%（282 人），覆盖 374 名流失者中的 186 人，召回率为 **49.73%**，Lift 为 **2.48×**。相同预算下随机触达预计覆盖约 75 人。按默认成本和价值假设，该策略的盈亏平衡挽回率为 **7.58%**。

## 本地运行

需要 Python 3.12。在项目目录打开 PowerShell。仓库已包含 `data/ibm-telco.csv`，安装依赖后可直接复跑。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe churn.py --train data/ibm-telco.csv --dataset "IBM Telco Customer Churn" --output reports/local/ibm
Start-Process reports/local/ibm/index.html
```

有 Kaggle 原赛题文件时，使用相同入口。先从 [Predict Customer Churn 竞赛页](https://www.kaggle.com/competitions/playground-series-s6e3/data) 下载并解压。命令按样例提交文件中的 ID 顺序生成 `submission.csv`。

```powershell
.\.venv\Scripts\python.exe churn.py --train data/train.csv --test data/test.csv --sample-submission data/sample_submission.csv --dataset "Kaggle Playground S6E3" --output reports/local/kaggle
```

## 分析方法

1. **SQL 分群**。用 SQLite 统计合同类型、网络服务、支付方式和在网月数分组的客户数、流失人数和流失率。SQL 位于 [segment_churn.sql](segment_churn.sql)。
2. **模型验证**。按流失标签做固定种子的 80/20 分层切分，排除客户 ID。逻辑回归使用训练集拟合的数值填补、标准化与独热编码。LightGBM 使用训练集确定的类别集合。两个模型在同一验证集报告 ROC-AUC、Average Precision 与 Brier 分数。
3. **预算回测**。按预测分数从高到低分为五组。分别在 10%、20%、30% 触达预算下，统计命中率、召回率、Lift，和相同触达人数下的随机基线比较。主报告的五组风险分层按验证 ROC-AUC 较高的模型生成。
4. **留存测算**。净收益 = 覆盖的实际流失人数 × 假设挽回率 × 单人挽回价值 − 触达人数 × 单次触达成本。随机策略用验证集流失率计算预期覆盖人数。默认假设成本 10 元、价值 200 元、挽回率 10% / 20% / 30%，可用 `--contact-cost`、`--retention-value`、`--success-rates` 调整。

一次运行会输出 HTML 报告、带数据校验值的指标 JSON，以及分群、风险分层、验证排序、概率校准、特征增益、Top-K 和情景测算 CSV。生成结果保存在 `reports/local/`。随仓库提供的 HTML 含汇总数据。

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| [data/](data/) | IBM 样例、数据字典和上游许可 |
| [churn.py](churn.py) | 数据清洗、训练验证、触达回测与预测导出 |
| [segment_churn.sql](segment_churn.sql) | SQLite 分群聚合 |
| [report.py](report.py) | HTML 报告生成 |
| [reports/](reports/) | 已生成的示例报告 |
| [test_churn.py](test_churn.py) | Top-K、类别处理和提交文件顺序检查 |

## 结果适用范围

IBM 数据是示例数据。随机留出验证适合离线模型与策略比较，未来月份表现需要有时间戳的数据另做验证。模型分数衡量流失风险，挽回率需要在真实触达实验中估计。报告中的收益均为按假设回测得到的模拟值。

项目设计参考 [tj-xin/customer-churn-analytics](https://github.com/tj-xin/customer-churn-analytics)，使用独立实现。演示采用 [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) 的官方样例，指标来自本项目的本地运行。
