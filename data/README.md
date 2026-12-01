# 数据来源

`ibm-telco.csv` 是 IBM 发布的电信客户样例，包含 7,043 条记录和 21 列。此处保留原始 CSV 内容，仅调整文件名。随附 [Apache 2.0 许可证](LICENSE)。[IBM 上游仓库](https://github.com/IBM/telco-customer-churn-on-icp4d) · [上游数据文件](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv)

| 字段 | 用途 |
| --- | --- |
| `customerID` | 客户标识，用于输出和排序 |
| `Churn` | 标签，`Yes` 代表流失，`No` 代表留存 |
| `tenure`、`Contract` | 在网月数、合同类型 |
| `MonthlyCharges`、`TotalCharges` | 月费、累计费用 |
| `InternetService`、`TechSupport` 等 | 服务类型与开通状态 |

`TotalCharges` 有 11 条空值。逻辑回归使用训练子集的中位数填补，LightGBM 处理数值缺失。数据来自 IBM 示例业务场景。

SHA-256

```text
16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91
```
