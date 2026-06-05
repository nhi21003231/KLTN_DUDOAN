"""
Script kiem thu mo hinh (Model Evaluation)
==========================================
Khop voi noi dung Chuong 3 cua KLTN:
 - Bang 3.7: 6 thuat toan, khong SMOTE, 10 lan chay
 - Bang 3.8: 6 thuat toan, co SMOTE, 10 lan chay
 - Bang 3.9: Kiem dinh Wilcoxon + paired t-test
 - Hinh 3.2: Confusion matrix XGBoost
 - Hinh 3.3: Feature importance XGBoost
 - Hinh 3.4: LIME giai thich cuc bo

Chay:  python evaluate_models.py
Output: thu muc evaluation/
"""

import os
import re
import json
import time
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight

from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Cau hinh
# ----------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SPLITS_DIR = os.path.join(SCRIPT_DIR, "splits")
OUT_DIR = os.path.join(SCRIPT_DIR, "evaluation")
os.makedirs(OUT_DIR, exist_ok=True)

N_RUNS = 10                  # so lan lap (khop KLTN)
TEST_SIZE = 0.2              # ti le tap kiem tra (khop KLTN)
ALPHA = 0.05                 # muc y nghia kiem dinh
PRIMARY_SPLIT = "ki10.csv"   # dung ki10 (du lieu day du nhat) cho phan tich chuyen sau
EXCLUDE_COLS = ["Xếp loại", "Trạng thái", "Loai_tot_nghiep", "nhan"]

# Nhan goc (Vietnamese)
LABEL_MAP_VN = {
    1: "EXC",       # Da tot nghiep - Gioi
    2: "GOOD",      # Da tot nghiep - Kha
    3: "AVG",       # Da tot nghiep - Trung binh
    4: "TOEIC_D",   # Vuot thoi han do TOEIC
    5: "COURSE_D",  # Vuot thoi han do mon hoc
}


# ----------------------------------------------------------------------------
# Tien xu ly
# ----------------------------------------------------------------------------
def load_split(csv_path: str) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    try:
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
    except Exception:
        df = pd.read_csv(csv_path)

    subject_cols = [c for c in df.columns if c not in EXCLUDE_COLS]
    if "nhan" in df.columns:
        y = df["nhan"]
    elif "Loai_tot_nghiep" in df.columns:
        y = df["Loai_tot_nghiep"]
    else:
        raise ValueError(f"Khong tim thay cot nhan trong {csv_path}")

    X = df[subject_cols]
    return X, y, subject_cols


def apply_smote(X_train, y_train, k_neighbors: int = 3, seed: int = 42):
    counts = pd.Series(y_train).value_counts()
    if counts.min() < 2:
        return X_train, y_train
    k = min(k_neighbors, int(counts.min()) - 1)
    sm = SMOTE(random_state=seed, k_neighbors=k)
    return sm.fit_resample(X_train, y_train)


# ----------------------------------------------------------------------------
# Khoi tao mo hinh
# ----------------------------------------------------------------------------
def build_models(seed: int) -> Dict[str, object]:
    return {
        "XGBoost": XGBClassifier(
            n_estimators=100,
            random_state=seed,
            use_label_encoder=False,
            eval_metric="mlogloss",
            verbosity=0,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=seed
        ),
        "SVM": SVC(kernel="rbf", probability=True, random_state=seed),
        "CatBoost": CatBoostClassifier(
            iterations=100, random_state=seed, verbose=False
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=2000, random_state=seed
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=seed),
    }


# ----------------------------------------------------------------------------
# Vong danh gia 1 lan
# ----------------------------------------------------------------------------
def evaluate_once(
    X, y_enc, seed: int, use_smote: bool
) -> Dict[str, Dict[str, float]]:

    strat = y_enc if len(np.unique(y_enc)) > 1 else None
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y_enc, test_size=TEST_SIZE, random_state=seed, stratify=strat
    )

    if use_smote:
        X_tr, y_tr = apply_smote(X_tr, y_tr, seed=seed)

    sample_weight = compute_sample_weight(class_weight="balanced", y=y_tr)

    results = {}
    for name, model in build_models(seed).items():
        t0 = time.time()
        try:
            if name in ("XGBoost", "Random Forest"):
                model.fit(X_tr, y_tr, sample_weight=sample_weight)
            else:
                model.fit(X_tr, y_tr)
        except TypeError:
            # SVM/CatBoost/LR khong nhan sample_weight trong ham fit cua mot so version
            model.fit(X_tr, y_tr)
        elapsed = time.time() - t0

        y_pred = model.predict(X_te)
        results[name] = {
            "accuracy":  accuracy_score(y_te, y_pred),
            "precision": precision_score(y_te, y_pred, average="weighted", zero_division=0),
            "recall":    recall_score(y_te, y_pred, average="weighted", zero_division=0),
            "f1":        f1_score(y_te, y_pred, average="weighted", zero_division=0),
            "f1_macro":  f1_score(y_te, y_pred, average="macro",    zero_division=0),
            "time":      elapsed,
        }
    return results


def run_table(X, y_enc, use_smote: bool) -> pd.DataFrame:
    print(f"\n>>> Bat dau danh gia ({'CO' if use_smote else 'KHONG'} SMOTE) - {N_RUNS} lan chay...")
    all_runs = []
    for run_i in range(N_RUNS):
        seed = 42 + run_i
        res = evaluate_once(X, y_enc, seed=seed, use_smote=use_smote)
        for model_name, m in res.items():
            row = {"run": run_i + 1, "model": model_name, **m}
            all_runs.append(row)
        print(f"  Lan {run_i+1}/{N_RUNS} (seed={seed}) - xong")

    df_runs = pd.DataFrame(all_runs)

    # Tong hop: mean +/- std
    agg = df_runs.groupby("model").agg(
        Accuracy=("accuracy", lambda s: f"{s.mean():.4f} ± {s.std():.4f}"),
        Precision=("precision", lambda s: f"{s.mean():.4f} ± {s.std():.4f}"),
        F1=("f1", lambda s: f"{s.mean():.4f} ± {s.std():.4f}"),
        Recall=("recall", lambda s: f"{s.mean():.4f} ± {s.std():.4f}"),
        Time_s=("time", lambda s: f"{s.mean():.4f}"),
    ).reset_index()
    return df_runs, agg


# ----------------------------------------------------------------------------
# Kiem dinh thong ke (Bang 3.9)
# ----------------------------------------------------------------------------
def statistical_tests(df_runs_no_smote: pd.DataFrame) -> pd.DataFrame:
    pivot = df_runs_no_smote.pivot(index="run", columns="model", values="accuracy")
    if "XGBoost" not in pivot.columns:
        return pd.DataFrame()

    xgb = pivot["XGBoost"]
    rows = []
    for other in pivot.columns:
        if other == "XGBoost":
            continue
        diff_mean = (xgb - pivot[other]).mean()
        try:
            w_stat, w_p = stats.wilcoxon(xgb, pivot[other])
        except ValueError:
            w_stat, w_p = float("nan"), float("nan")
        t_stat, t_p = stats.ttest_rel(xgb, pivot[other])
        sig = "Khac biet co y nghia" if (w_p < ALPHA or t_p < ALPHA) else "Khong co y nghia thong ke"
        rows.append({
            "So sanh": f"XGBoost vs {other}",
            "Mean diff": round(diff_mean, 4),
            "Wilcoxon p-value": round(w_p, 4),
            "t-test p-value": round(t_p, 4),
            "Ket luan": sig,
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Confusion matrix + Feature importance (Hinh 3.2, 3.3)
# ----------------------------------------------------------------------------
def plot_confusion_matrix(X, y_enc, label_encoder, out_path: str):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y_enc, test_size=TEST_SIZE, random_state=42, stratify=y_enc
    )
    X_tr_s, y_tr_s = apply_smote(X_tr, y_tr, seed=42)
    sw = compute_sample_weight(class_weight="balanced", y=y_tr_s)

    model = XGBClassifier(
        n_estimators=100, random_state=42, use_label_encoder=False,
        eval_metric="mlogloss", verbosity=0,
    )
    model.fit(X_tr_s, y_tr_s, sample_weight=sw)
    y_pred = model.predict(X_te)

    cm = confusion_matrix(y_te, y_pred)
    labels = [label_encoder.inverse_transform([i])[0] for i in range(len(label_encoder.classes_))]

    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels, cbar=False,
    )
    plt.title("Ma tran nham lan - XGBoost")
    plt.xlabel("Du doan")
    plt.ylabel("Thuc te")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

    # Bao cao chi tiet
    report = classification_report(
        y_te, y_pred, target_names=[str(l) for l in labels], digits=4, zero_division=0
    )
    return model, report


def plot_feature_importance(model, feature_names: List[str], out_path: str, top_k: int = 10):
    importances = model.feature_importances_
    idx = np.argsort(importances)[-top_k:]
    plt.figure(figsize=(8, 6))
    plt.barh(np.array(feature_names)[idx], importances[idx])
    plt.title(f"Top {top_k} dac trung quan trong - XGBoost")
    plt.xlabel("Do quan trong")
    plt.ylabel("Dac trung")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# ----------------------------------------------------------------------------
# LIME giai thich cuc bo (Hinh 3.4)
# ----------------------------------------------------------------------------
def lime_explain(model, X_train, X_test, feature_names, class_names, out_html: str, out_png: str):
    try:
        from lime.lime_tabular import LimeTabularExplainer
    except ImportError:
        print("  [BO QUA] LIME chua duoc cai dat.")
        return

    explainer = LimeTabularExplainer(
        training_data=np.asarray(X_train),
        feature_names=list(feature_names),
        class_names=[str(c) for c in class_names],
        mode="classification",
        discretize_continuous=True,
    )
    instance = np.asarray(X_test.iloc[0])
    exp = explainer.explain_instance(
        instance, model.predict_proba, num_features=10
    )
    exp.save_to_file(out_html)

    # Anh PNG cho phan tich nhanh
    fig = exp.as_pyplot_figure()
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("KIEM THU MO HINH - DU DOAN KET QUA TOT NGHIEP")
    print("=" * 70)

    csv_path = os.path.join(SPLITS_DIR, PRIMARY_SPLIT)
    if not os.path.exists(csv_path):
        # fallback: dung file lon nhat
        candidates = sorted(
            [f for f in os.listdir(SPLITS_DIR) if f.endswith(".csv")],
            key=lambda f: os.path.getsize(os.path.join(SPLITS_DIR, f)),
            reverse=True,
        )
        csv_path = os.path.join(SPLITS_DIR, candidates[0])

    print(f"Du lieu su dung: {csv_path}")
    X, y, feature_names = load_split(csv_path)
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    print(f"Tong so mau: {len(X)}, So dac trung: {len(feature_names)}, So lop: {len(le.classes_)}")
    print(f"Phan bo lop: {dict(pd.Series(y).value_counts())}")

    # --- Bang 3.7: khong SMOTE ---
    df_runs_nosmote, agg_nosmote = run_table(X, y_enc, use_smote=False)
    df_runs_nosmote.to_csv(os.path.join(OUT_DIR, "runs_no_smote.csv"), index=False, encoding="utf-8-sig")
    agg_nosmote.to_csv(os.path.join(OUT_DIR, "table_3_7_no_smote.csv"), index=False, encoding="utf-8-sig")
    print("\n[Bang 3.7] Ket qua KHONG SMOTE:")
    print(agg_nosmote.to_string(index=False))

    # --- Bang 3.8: co SMOTE ---
    df_runs_smote, agg_smote = run_table(X, y_enc, use_smote=True)
    df_runs_smote.to_csv(os.path.join(OUT_DIR, "runs_smote.csv"), index=False, encoding="utf-8-sig")
    agg_smote.to_csv(os.path.join(OUT_DIR, "table_3_8_smote.csv"), index=False, encoding="utf-8-sig")
    print("\n[Bang 3.8] Ket qua CO SMOTE:")
    print(agg_smote.to_string(index=False))

    # --- Bang 3.9: kiem dinh thong ke ---
    tests = statistical_tests(df_runs_nosmote)
    if not tests.empty:
        tests.to_csv(os.path.join(OUT_DIR, "table_3_9_statistical_tests.csv"), index=False, encoding="utf-8-sig")
        print("\n[Bang 3.9] Kiem dinh thong ke (XGBoost vs cac mo hinh):")
        print(tests.to_string(index=False))

    # --- Hinh 3.2 + 3.3 + classification report ---
    print("\nVe Confusion Matrix va Feature Importance...")
    xgb_model, report = plot_confusion_matrix(
        X, y_enc, le,
        out_path=os.path.join(OUT_DIR, "fig_3_2_confusion_matrix.png"),
    )
    with open(os.path.join(OUT_DIR, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write("Classification report - XGBoost (test set, seed=42, with SMOTE)\n")
        f.write("=" * 70 + "\n")
        f.write(report)
    print("[Classification report]:")
    print(report)

    plot_feature_importance(
        xgb_model, feature_names,
        out_path=os.path.join(OUT_DIR, "fig_3_3_feature_importance.png"),
    )

    # --- Hinh 3.4: LIME ---
    print("\nSinh giai thich LIME cho 1 mau...")
    X_tr, X_te, y_tr, _ = train_test_split(
        X, y_enc, test_size=TEST_SIZE, random_state=42, stratify=y_enc
    )
    X_tr_s, y_tr_s = apply_smote(X_tr, y_tr, seed=42)
    # Train lai 1 model cho LIME (de feature order khop voi X_train day du)
    lime_model = XGBClassifier(
        n_estimators=100, random_state=42, use_label_encoder=False,
        eval_metric="mlogloss", verbosity=0,
    )
    lime_model.fit(X_tr_s, y_tr_s)
    lime_explain(
        lime_model, X_tr_s, X_te, feature_names, le.classes_,
        out_html=os.path.join(OUT_DIR, "fig_3_4_lime_sample.html"),
        out_png=os.path.join(OUT_DIR, "fig_3_4_lime_sample.png"),
    )

    # --- Tom tat ---
    summary = {
        "data_file": os.path.basename(csv_path),
        "n_samples": int(len(X)),
        "n_features": int(len(feature_names)),
        "n_classes": int(len(le.classes_)),
        "class_distribution": {str(k): int(v) for k, v in pd.Series(y).value_counts().items()},
        "n_runs": N_RUNS,
        "test_size": TEST_SIZE,
        "alpha": ALPHA,
        "output_files": sorted(os.listdir(OUT_DIR)),
    }
    with open(os.path.join(OUT_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 70)
    print(f"HOAN THANH. Tat ca ket qua luu tai: {OUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
