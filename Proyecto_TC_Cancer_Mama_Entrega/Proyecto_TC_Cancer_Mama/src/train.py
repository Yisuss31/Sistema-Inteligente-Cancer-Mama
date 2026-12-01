"""Entrenamiento reproducible: Breast Cancer Wisconsin (Diagnostic)."""
from pathlib import Path
import json, joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report)
from genetic_selection import genetic_feature_selection

ROOT = Path(__file__).resolve().parents[1]
(ROOT/"models").mkdir(exist_ok=True)
(ROOT/"results").mkdir(exist_ok=True)

def main():
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data.copy()
    # En el dataset original 0=maligno y 1=benigno. Se transforma para que
    # la clase positiva (1) represente malignidad.
    y = (dataset.target == 0).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = {
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=42),
        "SVM": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SVC(C=1.0, kernel="rbf", class_weight="balanced",
                          probability=True, random_state=42))
        ])
    }
    summary = {}
    fitted = {}
    for name, model in candidates.items():
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv,
                                    scoring="f1", n_jobs=-1)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]
        summary[name] = {
            "cv_f1_mean": float(cv_scores.mean()),
            "cv_f1_std": float(cv_scores.std()),
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred)),
            "recall": float(recall_score(y_test, pred)),
            "f1": float(f1_score(y_test, pred)),
            "roc_auc": float(roc_auc_score(y_test, prob)),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist()
        }
        fitted[name] = model

    # Optimización de subconjunto usando exclusivamente el conjunto de entrenamiento.
    mask, history, ga_fitness = genetic_feature_selection(
        X_train, y_train, population_size=12, generations=8, random_state=42)
    selected_columns = X.columns[mask].tolist()
    optimized_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", SVC(C=1.0, kernel="rbf", class_weight="balanced",
                      probability=True, random_state=42))
    ])
    optimized_model.fit(X_train[selected_columns], y_train)
    pred = optimized_model.predict(X_test[selected_columns])
    prob = optimized_model.predict_proba(X_test[selected_columns])[:, 1]
    summary["SVM + Algoritmo Genético"] = {
        "selected_feature_count": len(selected_columns),
        "selected_features": selected_columns,
        "ga_fitness": float(ga_fitness),
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred)),
        "recall": float(recall_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred)),
        "roc_auc": float(roc_auc_score(y_test, prob)),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist()
    }
    joblib.dump({"model": optimized_model, "features": selected_columns},
                ROOT/"models"/"optimized_model.joblib")
    (ROOT/"results"/"metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (ROOT/"results"/"ga_history.json").write_text(
        json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame({"feature": selected_columns}).to_csv(
        ROOT/"results"/"selected_features.csv", index=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\nEntrenamiento finalizado. Modelo guardado en models/.")

if __name__ == "__main__":
    main()
