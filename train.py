
import argparse, json, joblib, os, warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from utils import load_data, split_data, infer_feature_types, DEFAULT_TARGET

warnings.filterwarnings("ignore")

def build_preprocessor(X: pd.DataFrame, schema_json: str = None):
    if schema_json:
        schema = json.loads(schema_json)
        cat = schema.get("categorical", [])
        num = schema.get("numerical", [])
    else:
        types = infer_feature_types(X)
        cat = types["categorical"]
        num = types["numerical"]
    pre = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])
    return pre, cat, num

def try_import_xgb():
    try:
        import xgboost as xgb
        return xgb
    except Exception:
        return None

def train_models(X_train, y_train, preprocessor):
    xgb = try_import_xgb()
    models = {}
    # Logistic Regression as baseline
    lr = Pipeline([("pre", preprocessor),
                   ("clf", LogisticRegression(max_iter=200))])
    lr.fit(X_train, y_train)
    models["logreg"] = lr
    # XGBoost if available
    if xgb:
        from xgboost import XGBClassifier
        xgb_clf = Pipeline([("pre", preprocessor),
                            ("clf", XGBClassifier(
                                n_estimators=200,
                                max_depth=4,
                                learning_rate=0.08,
                                subsample=0.9,
                                colsample_bytree=0.9,
                                objective="binary:logistic",
                                eval_metric="logloss",
                                tree_method="hist"
                            ))])
        xgb_clf.fit(X_train, y_train)
        models["xgb"] = xgb_clf
    return models

def evaluate(model, X_test, y_test):
    prob = model.predict_proba(X_test)[:,1]
    pred = (prob >= 0.5).astype(int)
    auc = roc_auc_score(y_test, prob)
    cm = confusion_matrix(y_test, pred)
    report = classification_report(y_test, pred, digits=3)
    return auc, cm, report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Path to CSV dataset")
    parser.add_argument("--target", type=str, default=DEFAULT_TARGET)
    parser.add_argument("--model_dir", type=str, default="models")
    parser.add_argument("--schema", type=str, default=None, help='Optional JSON string with keys "categorical" and "numerical"')
    args = parser.parse_args()

    X, y = load_data(args.data, target=args.target)
    pre, cat, num = build_preprocessor(X, schema_json=args.schema)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    models = train_models(X_train, y_train, pre)

    os.makedirs(args.model_dir, exist_ok=True)
    best_name, best_auc, best_model = None, -1, None
    results = {}

    for name, mdl in models.items():
        auc, cm, rep = evaluate(mdl, X_test, y_test)
        results[name] = {"auc": float(auc), "confusion_matrix": cm.tolist(), "classification_report": rep}
        if auc > best_auc:
            best_auc, best_name, best_model = auc, name, mdl

    # Persist best model and its preprocessor (already inside Pipeline)
    joblib.dump(best_model, os.path.join(args.model_dir, "model_best.pkl"))
    # Save meta
    meta = {
        "best_model": best_name,
        "auc": best_auc,
        "timestamp": pd.Timestamp.now().isoformat(),
        "categorical": cat,
        "numerical": num
    }
    with open(os.path.join(args.model_dir, "training_results.json"), "w") as f:
        json.dump({"results": results, "meta": meta}, f, indent=2)

    print("Training complete.")
    print("Best model:", best_name)
    print("AUC:", best_auc)
    print("Results JSON saved at:", os.path.join(args.model_dir, "training_results.json"))

if __name__ == "__main__":
    main()
