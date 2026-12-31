"""Train the income model.   python train/train.py   (about a minute)

Data: UCI "Adult" (Becker and Kohavi, 1996), 48,842 people from the 1994 US census survey, CC BY 4.0.
"""
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend.features import GROUPS, JOBS, NUMBERS  # noqa: E402

URL = "https://archive.ics.uci.edu/static/public/2/adult.zip"
COLUMNS = ["age", "workclass", "fnlwgt", "degree", "education", "marital", "occupation", "relationship", "race", "sex",
           "capital_gain", "capital_loss", "hours", "country", "income"]


def load():
    path = ROOT / "data" / "raw" / "uci_2.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    with zipfile.ZipFile(path) as files:
        return [pd.read_csv(io.BytesIO(files.read(name)), names=COLUMNS, skiprows=skip, skipinitialspace=True, na_values="?")
                for name, skip in (("adult.data", 0), ("adult.test", 1))]


def prepare(raw):
    """Working people only. Sex, race and country are left out on purpose; `relationship` too (it says husband or wife)."""
    raw = raw.dropna(subset=["occupation", "workclass"])
    raw = raw[raw.occupation.isin(JOBS)]
    x = pd.DataFrame({
        "age": raw.age, "education": raw.education, "hours": raw.hours.clip(5, 80), "gains": raw.capital_gain,
        "job": raw.occupation,
        "employer": raw.workclass.map({"Private": "Private", "Self-emp-inc": "Own company", "Self-emp-not-inc": "Self-employed"})
        .fillna("Government"),
        "family": raw.marital.map({"Married-civ-spouse": "Married", "Married-AF-spouse": "Married",
                                   "Never-married": "Never married"}).fillna("Divorced or widowed"),
    })
    return x, raw.income.str.startswith(">50K").astype(int)


def build():
    """Three different models vote; a small logistic regression learns how much to trust each vote."""
    one_hot = lambda: OneHotEncoder(handle_unknown="ignore", sparse_output=False)  # noqa: E731
    bends = SplineTransformer(5, degree=1, knots="quantile")
    linear = make_pipeline(make_column_transformer(
        (make_pipeline(bends, StandardScaler()), ["age", "hours"]), (StandardScaler(), ["education", "gains"]),
        (one_hot(), GROUPS)), LogisticRegression(max_iter=2000))
    trees = lambda model: make_pipeline(make_column_transformer(("passthrough", NUMBERS), (one_hot(), GROUPS)), model)  # noqa: E731
    return StackingClassifier([
        ("linear", linear),
        ("forest", trees(RandomForestClassifier(200, min_samples_leaf=8, max_leaf_nodes=300, max_features=0.4, n_jobs=4, random_state=42))),
        ("boosting", trees(LGBMClassifier(n_estimators=220, learning_rate=0.05, num_leaves=15, min_child_samples=40, n_jobs=4,
                                          random_state=42, verbosity=-1))),
    ], LogisticRegression(), cv=5, stack_method="predict_proba")


def schooling_rule(x_train, y_train, x_test):
    """Baseline: the share of high earners at each level of education."""
    return x_test.education.map(y_train.groupby(x_train.education).mean())


def evaluate(y, score, base):
    return {"auc": roc_auc_score(y, score) * 100, "base_auc": roc_auc_score(y, base) * 100,
            "acc": accuracy_score(y, score > 0.5) * 100, "base_acc": max(y.mean(), 1 - y.mean()) * 100,
            "schooling_acc": accuracy_score(y, base > 0.5) * 100, "test": len(y), "rate": y.mean() * 100,
            "caught": float(((score > 0.5) & (y == 1)).sum() / y.sum() * 100)}


def main():
    (x_train, y_train), (x_test, y_test) = map(prepare, load())
    model = build().fit(x_train, y_train)
    facts = evaluate(y_test, model.predict_proba(x_test)[:, 1], schooling_rule(x_train, y_train, x_test))
    for name, part in model.named_estimators_.items():
        facts["auc_" + name] = roc_auc_score(y_test, part.predict_proba(x_test)[:, 1]) * 100
    facts |= {"train": len(x_train), "people": len(x_train) + len(x_test)}
    (ROOT / "model").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "model" / "model.joblib", compress=("xz", 6))
    weights = dict(zip(model.named_estimators_, model.final_estimator_.coef_[0].round(2).tolist()))
    (ROOT / "model" / "report.json").write_text(json.dumps({"facts": facts, "weights": weights}, indent=1))
    print(json.dumps(facts | weights, indent=1))


if __name__ == "__main__":
    main()
