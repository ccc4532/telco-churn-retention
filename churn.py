"""Train and evaluate telecom churn models, then export a retention analysis."""

import argparse
import hashlib
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from report import write_report

NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "Churn"
SEED = 42
BUDGET_PERCENTAGES = (10, 20, 30)


def read_csv(path):
    return pd.read_csv(path, dtype="string", keep_default_na=False)


def customer_ids(frame, path):
    id_column = next((column for column in ("id", "customerID") if column in frame), None)
    if id_column is None:
        raise ValueError(f"{path} 缺少 id 或 customerID 列")
    ids = frame[id_column].str.strip()
    if ids.empty or ids.eq("").any() or ids.duplicated().any():
        raise ValueError(f"{path} 的客户 ID 必须非空且唯一")
    return id_column, ids


def load_data(path, labeled):
    frame = read_csv(path)
    id_column, ids = customer_ids(frame, path)
    required = FEATURES + ([TARGET] if labeled else [])
    missing = set(required).difference(frame.columns)
    if missing:
        raise ValueError(f"{path} 缺少所需字段 {', '.join(sorted(missing))}")

    features = frame[FEATURES].copy()
    for column in NUMERIC:
        values = features[column].str.strip()
        numeric = pd.to_numeric(values.mask(values.eq("")), errors="coerce").astype(float)
        if (values.ne("") & ~np.isfinite(numeric)).any():
            raise ValueError(f"{path} 的 {column} 包含无效数值")
        features[column] = numeric
    for column in CATEGORICAL:
        values = features[column].str.strip()
        features[column] = values.mask(values.eq("")).to_numpy(dtype=object, na_value=np.nan)

    if not labeled:
        return id_column, ids, features, None
    labels = frame[TARGET].str.strip().str.lower().map({"yes": 1, "no": 0, "1": 1, "0": 0})
    if labels.isna().any():
        raise ValueError(f"{path} 的 {TARGET} 只接受 Yes/No 或 1/0")
    if labels.value_counts().reindex([0, 1], fill_value=0).min() < 5:
        raise ValueError(f"{path} 的两个类别各需至少 5 个样本，才能进行 80/20 分层验证")
    return id_column, ids, features, labels.astype(int)


def sql_segments(features, labels):
    sql = Path(__file__).with_name("segment_churn.sql").read_text(encoding="utf-8")
    columns = ["Contract", "InternetService", "PaymentMethod", "tenure"]
    with closing(sqlite3.connect(":memory:")) as db:
        features[columns].assign(churned=labels).to_sql("customers", db, index=False)
        return pd.read_sql_query(sql, db)


def logistic_model():
    preprocessing = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                  StandardScaler()), NUMERIC),
        ("category", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return make_pipeline(preprocessing, LogisticRegression(max_iter=1000, random_state=SEED))


def lightgbm_model():
    return LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=SEED,
        importance_type="gain", deterministic=True, force_col_wise=True, n_jobs=4, verbosity=-1,
    )


def tree_features(training, scoring):
    training = training.copy()
    scoring = scoring.copy()
    for column in CATEGORICAL:
        training[column] = training[column].astype("category")
        scoring[column] = scoring[column].astype(training[column].dtype)
    return training, scoring


def rank_customers(ids, scores, labels):
    ranked = pd.DataFrame({
        "customer_id": ids.to_numpy(),
        "score": scores,
        "churned": labels.to_numpy(),
    }).sort_values(["score", "customer_id"], ascending=[False, True], ignore_index=True)
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
    ranked["risk_group"] = ((ranked["rank"] - 1) * 5 // len(ranked) + 1).astype(int)
    return ranked


def evaluate_targeting(ranked, cost, value, success_rates):
    count = len(ranked)
    positives = int(ranked["churned"].sum())
    base_rate = positives / count
    targeting, scenarios = [], []
    for percentage in BUDGET_PERCENTAGES:
        budget = percentage / 100
        contacts = (count * percentage + 99) // 100
        captured = int(ranked.head(contacts)["churned"].sum())
        precision = captured / contacts
        random_captured = contacts * base_rate
        targeting.append({
            "budget": budget, "contacts": contacts, "captured": captured,
            "precision": precision, "recall": captured / positives, "lift": precision / base_rate,
            "random_captured": random_captured,
            "break_even": contacts * cost / (captured * value) if captured else None,
        })
        for rate in success_rates:
            spend = contacts * cost
            scenarios.append({
                "budget": budget, "success_rate": rate, "cost": spend,
                "ranked_net": captured * rate * value - spend,
                "random_net": random_captured * rate * value - spend,
            })
    return pd.DataFrame(targeting), pd.DataFrame(scenarios)


def submission(path, identifiers, scores, sample):
    id_column, ids = identifiers
    predictions = pd.Series(scores, index=ids)
    if sample is not None:
        sample_id_column, sample_ids = customer_ids(read_csv(sample), sample)
        if sample_id_column != id_column or set(sample_ids) != set(ids):
            raise ValueError("样例提交文件与测试集的 ID 列名及 ID 集合必须一致")
        ids = sample_ids
    pd.DataFrame({id_column: ids.to_numpy(), TARGET: predictions.loc[ids].to_numpy()}).to_csv(path, index=False)


def run(args):
    id_column, ids, features, labels = load_data(args.train, labeled=True)
    test = load_data(args.test, labeled=False) if args.test else None
    if test and test[0] != id_column:
        raise ValueError("训练集与测试集使用的 ID 列名必须一致")

    training, validation = train_test_split(
        features.index, test_size=0.2, random_state=SEED, stratify=labels,
    )
    x_train, x_valid = features.loc[training], features.loc[validation]
    y_train, y_valid = labels.loc[training], labels.loc[validation]

    baseline = logistic_model().fit(x_train, y_train)
    baseline_scores = baseline.predict_proba(x_valid)[:, 1]
    tree_train, tree_valid = tree_features(x_train, x_valid)
    boosted = lightgbm_model().fit(tree_train, y_train)
    boosted_scores = boosted.predict_proba(tree_valid)[:, 1]

    metrics, rankings, targeting, scenarios, calibration = [], {}, [], [], []
    for name, scores in (("逻辑回归", baseline_scores), ("LightGBM", boosted_scores)):
        metrics.append({
            "model": name,
            "roc_auc": roc_auc_score(y_valid, scores),
            "average_precision": average_precision_score(y_valid, scores),
            "brier": brier_score_loss(y_valid, scores),
        })
        ranked = rank_customers(ids.loc[validation], scores, y_valid)
        rankings[name] = ranked
        top, profit = evaluate_targeting(ranked, args.contact_cost, args.retention_value, args.success_rates)
        targeting.append(top.assign(model=name))
        scenarios.append(profit.assign(model=name))
        observed, predicted = calibration_curve(y_valid, scores, n_bins=5, strategy="quantile")
        calibration.append(pd.DataFrame({"model": name, "mean_score": predicted, "observed_rate": observed}))

    top = pd.concat(targeting, ignore_index=True)
    profit = pd.concat(scenarios, ignore_index=True)
    winner = max(metrics, key=lambda metric: metric["roc_auc"])["model"]
    ranked = rankings[winner]
    risk = ranked.groupby("risk_group").agg(
        customers=("score", "size"), mean_score=("score", "mean"), observed_rate=("churned", "mean"),
    ).reset_index()
    segments = sql_segments(features, labels)
    importance = pd.DataFrame({"feature": FEATURES, "gain": boosted.feature_importances_}).sort_values(
        "gain", ascending=False, ignore_index=True,
    )
    calibration = pd.concat(calibration, ignore_index=True)
    with args.train.open("rb") as data_file:
        checksum = hashlib.file_digest(data_file, "sha256").hexdigest()
    stats = {
        "dataset": args.dataset,
        "sha256": checksum,
        "rows": len(features),
        "training_rows": len(training),
        "validation_rows": len(validation),
        "churn_rate": labels.mean(),
        "validation_churn_rate": y_valid.mean(),
        "missing_values": {col: int(count) for col, count in features.isna().sum().items() if count},
        "seed": SEED,
        "display_model": winner,
        "model_metrics": metrics,
        "contact_cost": args.contact_cost,
        "retention_value": args.retention_value,
    }
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if test:
        test_id, test_ids, test_features, _ = test
        if winner == "LightGBM":
            full_train, test_features = tree_features(features, test_features)
            final_model = lightgbm_model().fit(full_train, labels)
        else:
            final_model = logistic_model().fit(features, labels)
        submission(output / "submission.csv", (test_id, test_ids), final_model.predict_proba(test_features)[:, 1],
                   args.sample_submission)

    for filename, frame in {
        "segments": segments, "risk_groups": risk, "top_k": top, "retention_scenarios": profit,
        "lightgbm_importance": importance, "calibration": calibration, "validation_ranking": ranked,
    }.items():
        frame.to_csv(output / f"{filename}.csv", index=False, encoding="utf-8-sig")
    (output / "metrics.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(output / "index.html", stats, segments, risk, top, profit, importance, calibration)
    print(f"报告已生成 {output / 'index.html'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, help="含 Churn 标签的 CSV")
    parser.add_argument("--dataset", required=True, help="报告中显示的数据来源名称")
    parser.add_argument("--test", type=Path, help="可选的无标签测试集 CSV")
    parser.add_argument("--sample-submission", type=Path, help="用样例提交文件的 ID 顺序生成预测")
    parser.add_argument("--output", type=Path, default=Path("reports/local"))
    parser.add_argument("--contact-cost", type=float, default=10.0)
    parser.add_argument("--retention-value", type=float, default=200.0)
    parser.add_argument("--success-rates", type=float, nargs="+", default=[0.10, 0.20, 0.30])
    args = parser.parse_args()
    if args.sample_submission and not args.test:
        parser.error("--sample-submission 需要同时提供 --test")
    if not (math.isfinite(args.contact_cost) and args.contact_cost >= 0
            and math.isfinite(args.retention_value) and args.retention_value > 0):
        parser.error("触达成本需要是非负有限数值，挽回价值需要是正有限数值")
    if any(not 0 <= rate <= 1 for rate in args.success_rates):
        parser.error("挽回成功率需要在 0 到 1 之间")
    try:
        run(args)
    except (ValueError, OSError) as error:
        parser.exit(2, f"错误 {error}\n")


if __name__ == "__main__":
    main()
