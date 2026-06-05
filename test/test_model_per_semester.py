"""
Kiểm thử mô hình XGBoost dự đoán kết quả tốt nghiệp theo từng học kì.

Mô tả:
    - Mỗi sinh viên trong dữ liệu test sinh ra 10 mẫu (kì 1 → kì 10).
    - Mẫu thuộc kì N chỉ chứa các môn nằm trong `subject_columns` của model kiN
      (đúng bộ đặc trưng mà mô hình đã được huấn luyện ở kì đó).
    - Bundle `models/xgb_splits/xgb_splits_bundle.pkl` được nạp và sử dụng để
      dự đoán cho từng mẫu. Multi-model predictor sẽ tự route về model kiN tương ứng.

Đầu vào:
    Một thư mục test (mặc định `test/test_splits/`) chứa 10 file CSV
    `ki1.csv` ... `ki10.csv` cùng định dạng với `splits/kiN.csv`:
        - Các cột môn theo kì N
        - Cột nhãn: ưu tiên `nhan` (số 1..5), fallback `Loai_tot_nghiep` (text)
        - (Tùy chọn) cột `MSSV` để truy nguyên sinh viên

Đầu ra (ghi vào `test/results/`):
    1. `predictions_detail.csv` — chi tiết từng mẫu (kì, nhãn thực, nhãn dự đoán, đúng/sai, top-prob)
    2. `report.txt`             — accuracy tổng, theo kì, theo nhãn, classification_report,
                                  so sánh với accuracy đã train (metrics_library.csv)
    3. `accuracy_per_semester.png` — biểu đồ cột so sánh test vs train theo từng kì
    4. `confusion_matrix.png`      — confusion matrix tổng hợp

Cách chạy:
    python test/test_model_per_semester.py
    python test/test_model_per_semester.py --test-dir path/to/test_splits
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# Cho phép import predictor.py từ thư mục cha
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from predictor import load_xgboost_splits_bundle  # noqa: E402

# ----- Mapping nhãn số <-> text (theo Bảng 3.5 trong khóa luận) -----
LABEL_NUM_TO_TEXT = {
    1: "Đã tốt nghiệp - Giỏi",
    2: "Đã tốt nghiệp - Khá",
    3: "Đã tốt nghiệp - Trung bình",
    4: "Vượt quá thời hạn tốt nghiệp do không đạt toeic",
    5: "Vượt quá thời hạn tốt nghiệp do không hoàn thành môn học",
}
LABEL_TEXT_TO_NUM = {v: k for k, v in LABEL_NUM_TO_TEXT.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kiểm thử mô hình XGBoost theo từng kì")
    parser.add_argument(
        "--test-dir",
        default=os.path.join(SCRIPT_DIR, "test_splits"),
        help="Thư mục chứa ki1.csv .. ki10.csv để test",
    )
    parser.add_argument(
        "--bundle-path",
        default=os.path.join(PROJECT_DIR, "models", "xgb_splits", "xgb_splits_bundle.pkl"),
        help="Đường dẫn bundle .pkl",
    )
    parser.add_argument(
        "--train-metrics",
        default=os.path.join(PROJECT_DIR, "models", "xgb_splits", "metrics_library.csv"),
        help="File metrics_library.csv (accuracy train) để đối chứng",
    )
    parser.add_argument(
        "--out-dir",
        default=os.path.join(SCRIPT_DIR, "results"),
        help="Thư mục xuất kết quả",
    )
    return parser.parse_args()


def resolve_label(row: pd.Series) -> Optional[str]:
    """Lấy nhãn thực tế từ một dòng test. Ưu tiên cột `nhan` (số), fallback text."""
    if "nhan" in row.index and pd.notna(row["nhan"]):
        try:
            num = int(row["nhan"])
        except (TypeError, ValueError):
            num = None
        if num in LABEL_NUM_TO_TEXT:
            return LABEL_NUM_TO_TEXT[num]
    if "Loai_tot_nghiep" in row.index and pd.notna(row["Loai_tot_nghiep"]):
        return str(row["Loai_tot_nghiep"]).strip()
    return None


def build_input_scores(row: pd.Series, subject_columns: List[str]) -> Dict[str, float]:
    """Trích đúng các môn mà model kì N yêu cầu từ một dòng dữ liệu test."""
    scores: Dict[str, float] = {}
    for subject in subject_columns:
        if subject in row.index and pd.notna(row[subject]):
            try:
                scores[subject] = float(row[subject])
            except (TypeError, ValueError):
                scores[subject] = 0.0
        else:
            # Môn thiếu → 0 (đồng nhất với cách model train xử lý môn chưa học)
            scores[subject] = 0.0
    return scores


def evaluate_semester(
    bundle,
    semester_name: str,
    csv_path: str,
) -> Tuple[pd.DataFrame, Optional[float]]:
    """Predict mọi dòng trong file kiN.csv. Trả về DataFrame chi tiết + accuracy."""
    fw = bundle.models.get(semester_name)
    if fw is None:
        print(f"  [SKIP] Bundle không có model cho '{semester_name}'")
        return pd.DataFrame(), None

    subject_columns: List[str] = fw.subject_columns or []
    df = pd.read_csv(csv_path)

    rows = []
    for idx, row in df.iterrows():
        true_label = resolve_label(row)
        if true_label is None:
            continue

        input_scores = build_input_scores(row, subject_columns)
        result = bundle.predict(input_scores)
        if not result:
            continue
        pred_label, probabilities = result
        top_prob = float(probabilities.get(pred_label, 0.0)) if probabilities else 0.0

        rows.append(
            {
                "MSSV": row.get("MSSV", idx),
                "semester": semester_name,
                "n_features_used": len(subject_columns),
                "true_label": true_label,
                "pred_label": pred_label,
                "correct": int(pred_label == true_label),
                "top_prob": round(top_prob, 4),
            }
        )

    detail_df = pd.DataFrame(rows)
    if detail_df.empty:
        return detail_df, None
    acc = accuracy_score(detail_df["true_label"], detail_df["pred_label"])
    return detail_df, float(acc)


def plot_accuracy_per_semester(
    test_acc: Dict[str, float],
    train_acc: Dict[str, float],
    out_path: str,
) -> None:
    semesters = sorted(
        set(test_acc.keys()) | set(train_acc.keys()),
        key=lambda s: int(s.replace("ki", "")) if s.startswith("ki") and s[2:].isdigit() else 99,
    )
    test_vals = [test_acc.get(s, np.nan) for s in semesters]
    train_vals = [train_acc.get(s, np.nan) for s in semesters]

    x = np.arange(len(semesters))
    width = 0.38

    fig, ax = plt.subplots(figsize=(11, 5))
    bars_train = ax.bar(x - width / 2, train_vals, width, label="Train (đã có)", color="#7aa7d6")
    bars_test = ax.bar(x + width / 2, test_vals, width, label="Test (kiểm thử)", color="#e8804b")

    ax.set_xticks(x)
    ax.set_xticklabels(semesters)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("So sánh Accuracy: Train vs Test theo từng học kì")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for bars, vals in ((bars_train, train_vals), (bars_test, test_vals)):
        for bar, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_confusion_matrix(y_true: List[str], y_pred: List[str], out_path: str) -> None:
    labels = sorted(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    # Rút gọn nhãn dài cho dễ đọc
    short = [lbl if len(lbl) <= 22 else lbl[:20] + "…" for lbl in labels]
    ax.set_xticklabels(short, rotation=35, ha="right")
    ax.set_yticklabels(short)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thực tế")
    ax.set_title("Ma trận nhầm lẫn — toàn bộ kì gộp")

    thresh = cm.max() / 2 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def load_train_metrics(path: str) -> Dict[str, float]:
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)
    if "split" not in df.columns or "accuracy" not in df.columns:
        return {}
    return {str(r["split"]): float(r["accuracy"]) for _, r in df.iterrows()}


def write_report(
    out_path: str,
    overall_acc: float,
    per_semester: Dict[str, float],
    per_label_acc: Dict[str, float],
    train_acc: Dict[str, float],
    cls_report: str,
    n_samples_total: int,
    n_semesters_evaluated: int,
) -> None:
    lines: List[str] = []
    lines.append("=" * 72)
    lines.append("BÁO CÁO KIỂM THỬ MÔ HÌNH XGBOOST THEO TỪNG HỌC KÌ")
    lines.append("=" * 72)
    lines.append("")
    lines.append(f"Tổng số mẫu test:     {n_samples_total}")
    lines.append(f"Số kì được đánh giá:  {n_semesters_evaluated}")
    lines.append(f"Accuracy tổng:        {overall_acc:.4f}")
    lines.append("")

    lines.append("-" * 72)
    lines.append("So sánh Accuracy theo kì (Test vs Train)")
    lines.append("-" * 72)
    lines.append(f"{'Kì':<6}{'Train':>10}{'Test':>10}{'Δ (Test-Train)':>18}")
    semesters = sorted(
        set(per_semester) | set(train_acc),
        key=lambda s: int(s.replace("ki", "")) if s.startswith("ki") and s[2:].isdigit() else 99,
    )
    for s in semesters:
        tr = train_acc.get(s)
        te = per_semester.get(s)
        tr_s = f"{tr:.4f}" if tr is not None else "  n/a "
        te_s = f"{te:.4f}" if te is not None else "  n/a "
        if tr is not None and te is not None:
            diff = te - tr
            diff_s = f"{diff:+.4f}"
        else:
            diff_s = "  n/a "
        lines.append(f"{s:<6}{tr_s:>10}{te_s:>10}{diff_s:>18}")
    lines.append("")

    lines.append("-" * 72)
    lines.append("Accuracy theo từng nhãn thực tế")
    lines.append("-" * 72)
    for lbl, acc in sorted(per_label_acc.items(), key=lambda x: -x[1]):
        lines.append(f"  {lbl:<55} {acc:.4f}")
    lines.append("")

    lines.append("-" * 72)
    lines.append("Classification report (precision / recall / f1)")
    lines.append("-" * 72)
    lines.append(cls_report)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> int:
    args = parse_args()

    if not os.path.isdir(args.test_dir):
        print(f"[ERROR] Không tìm thấy thư mục test: {args.test_dir}")
        return 1

    bundle = load_xgboost_splits_bundle(args.bundle_path)
    if bundle is None or not bundle.models:
        print(f"[ERROR] Không nạp được bundle: {args.bundle_path}")
        return 1
    print(f"[OK] Nạp bundle với {len(bundle.models)} model: {sorted(bundle.models.keys())}")

    train_acc = load_train_metrics(args.train_metrics)
    os.makedirs(args.out_dir, exist_ok=True)

    all_details: List[pd.DataFrame] = []
    per_semester_acc: Dict[str, float] = {}

    # Quét file kiN.csv trong test-dir
    for fname in sorted(
        os.listdir(args.test_dir),
        key=lambda s: int(s.replace("ki", "").replace(".csv", ""))
        if s.startswith("ki") and s.endswith(".csv") and s[2:-4].isdigit()
        else 99,
    ):
        if not (fname.startswith("ki") and fname.endswith(".csv")):
            continue
        semester = fname[: -len(".csv")]  # 'ki3'
        csv_path = os.path.join(args.test_dir, fname)
        print(f"\n[{semester}] đọc {csv_path}")
        detail, acc = evaluate_semester(bundle, semester, csv_path)
        if detail.empty or acc is None:
            print(f"  → không có mẫu hợp lệ")
            continue
        per_semester_acc[semester] = acc
        all_details.append(detail)
        print(f"  → {len(detail)} mẫu, accuracy = {acc:.4f}")

    if not all_details:
        print("[ERROR] Không có mẫu nào được đánh giá. Kiểm tra lại file test.")
        return 1

    detail_df = pd.concat(all_details, ignore_index=True)

    # --- Metrics tổng ---
    overall_acc = accuracy_score(detail_df["true_label"], detail_df["pred_label"])

    per_label_acc: Dict[str, float] = {}
    for lbl, grp in detail_df.groupby("true_label"):
        per_label_acc[str(lbl)] = float(accuracy_score(grp["true_label"], grp["pred_label"]))

    cls_report = classification_report(
        detail_df["true_label"], detail_df["pred_label"], zero_division=0
    )

    # --- Xuất file ---
    detail_path = os.path.join(args.out_dir, "predictions_detail.csv")
    detail_df.to_csv(detail_path, index=False, encoding="utf-8-sig")

    report_path = os.path.join(args.out_dir, "report.txt")
    write_report(
        report_path,
        overall_acc=overall_acc,
        per_semester=per_semester_acc,
        per_label_acc=per_label_acc,
        train_acc=train_acc,
        cls_report=cls_report,
        n_samples_total=len(detail_df),
        n_semesters_evaluated=len(per_semester_acc),
    )

    bar_path = os.path.join(args.out_dir, "accuracy_per_semester.png")
    plot_accuracy_per_semester(per_semester_acc, train_acc, bar_path)

    cm_path = os.path.join(args.out_dir, "confusion_matrix.png")
    plot_confusion_matrix(
        detail_df["true_label"].tolist(),
        detail_df["pred_label"].tolist(),
        cm_path,
    )

    print("\n" + "=" * 60)
    print(f"Accuracy tổng (test): {overall_acc:.4f}")
    print(f"Chi tiết:  {detail_path}")
    print(f"Báo cáo:   {report_path}")
    print(f"Biểu đồ:   {bar_path}")
    print(f"Conf-mat:  {cm_path}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
