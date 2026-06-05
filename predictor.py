from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pandas as pd
import numpy as np
import joblib
import os
from typing import Optional
import json
import re

class XGBoostGraduationFramework:
    def __init__(self):
        self.xgb_model = None
        self.label_encoder = None
        self.subject_columns = None
        self.X_train_for_lime = None  # Training features dùng cho LIME explainer
        self.score_ranges = [0, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 3.8, 4.0]
        self.subject_score_constraints = {
            'KLTN': [1.5, 2.0, 2.5, 3.0, 3.5, 3.8, 4.0]
        }

    def load_data(self, file_path):
        # Robust CSV reading (common for Vietnamese CSVs exported with BOM)
        try:
            df = pd.read_csv(file_path, encoding='utf-8-sig')
        except Exception:
            df = pd.read_csv(file_path)
        exclude_cols = ['Xếp loại', 'Trạng thái', 'Loai_tot_nghiep', 'nhan']
        self.subject_columns = [col for col in df.columns if col not in exclude_cols]
        return df

    def train_xgboost(
        self,
        df,
        use_smote: bool = True,
        use_class_weight: bool = True,
        smote_k_neighbors: int = 3,
    ):
        X = df[self.subject_columns]
        y = df['Loai_tot_nghiep']
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(y)

        # Stratify to keep class proportions in train/test
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y_encoded,
            test_size=0.2,
            random_state=42,
            stratify=y_encoded if len(np.unique(y_encoded)) > 1 else None,
        )
        # Lưu X_train gốc (trước SMOTE) để dùng cho LIME explainer.
        # Lưu trước SMOTE để distribution phản ánh data thật, không bị nhân bản.
        self.X_train_for_lime = X_train.copy() if hasattr(X_train, 'copy') else np.array(X_train)

        if use_smote:
            try:
                from imblearn.over_sampling import SMOTE

                # Ensure k_neighbors < min_class_count
                class_counts = pd.Series(y_train).value_counts()
                min_class_count = int(class_counts.min()) if not class_counts.empty else 0
                if min_class_count >= 2:
                    k_neighbors = min(smote_k_neighbors, min_class_count - 1)
                    smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
                    X_train, y_train = smote.fit_resample(X_train, y_train)
                else:
                    print("⚠️ SMOTE bị bỏ qua vì lớp nhỏ nhất có < 2 mẫu.")
            except Exception as e:
                print(f"⚠️ Không thể áp dụng SMOTE: {e}")

        sample_weight = None
        if use_class_weight:
            try:
                from sklearn.utils.class_weight import compute_sample_weight

                sample_weight = compute_sample_weight(class_weight='balanced', y=y_train)
            except Exception as e:
                print(f"⚠️ Không thể tính class_weight: {e}")

        self.xgb_model = XGBClassifier(
            n_estimators=100,
            # learning_rate=0.1,         # tốc độ học
            # max_depth=6,               # độ sâu tối đa của mỗi cây
            # subsample=0.8,             # tỷ lệ mẫu sử dụng cho mỗi cây
            # colsample_bytree=0.8,      # tỷ lệ đặc trưng sử dụng cho mỗi cây
            random_state=42,
            use_label_encoder=False,
            eval_metric='mlogloss',
        )
        if sample_weight is not None:
            self.xgb_model.fit(X_train, y_train, sample_weight=sample_weight)
        else:
            self.xgb_model.fit(X_train, y_train)

        accuracy = self.xgb_model.score(X_test, y_test)
        print(f"Độ chính xác XGBoost: {accuracy:.4f}")
        return accuracy

    def predict(self, input_scores):
        if self.xgb_model is None or self.subject_columns is None:
            return None
        input_array = np.zeros((1, len(self.subject_columns)))
        for i, subject in enumerate(self.subject_columns):
            input_array[0, i] = input_scores.get(subject, 0)
        pred_encoded = self.xgb_model.predict(input_array)[0]
        prediction = self.label_encoder.inverse_transform([pred_encoded])[0]
        probs = self.xgb_model.predict_proba(input_array)[0]
        probabilities = {self.label_encoder.classes_[i]: probs[i] for i in range(len(probs))}
        return prediction, probabilities
#dùng cho windown nhí note
    # def save_model(self, model_path):
    #     joblib.dump({
    #         'xgb_model': self.xgb_model,
    #         'label_encoder': self.label_encoder,
    #         'subject_columns': self.subject_columns
    #     }, model_path)
#dùng cho macbook Nhí note
    def save_model(self, model_path):
        model_dir = os.path.dirname(model_path)
        if model_dir:
            os.makedirs(model_dir, exist_ok=True)
        # joblib.dump({
        #     'xgb_model': self.xgb_model,
        #     'label_encoder': self.label_encoder,
        #     'subject_columns': self.subject_columns
        # }, model_path)
        joblib.dump({
            'xgb_model': self.xgb_model,
            'label_encoder': self.label_encoder,
            'subject_columns': self.subject_columns,
            'X_train_for_lime': getattr(self, 'X_train_for_lime', None),
        }, model_path)

#dùng cho windown nhí note
    # def load_model(self, model_path):
    #     try:
    #         model_data = joblib.load(model_path)
    #         self.xgb_model = model_data['xgb_model']
    #         self.label_encoder = model_data['label_encoder']
    #         self.subject_columns = model_data['subject_columns']
    #         return True
    #     except:
    #         return False

#dùng cho macbook Nhí note
    def load_model(self, model_path):
        try:
            if not os.path.exists(model_path):
                return False
            model_data = joblib.load(model_path)
            self.xgb_model = model_data['xgb_model']
            self.label_encoder = model_data['label_encoder']
            self.subject_columns = model_data['subject_columns']
            return True
        except:
            return False
        
    def validate_score(self, subject, score):
        if subject == 'TOEIC':
            return score in [0, 1]
        elif subject in self.subject_score_constraints:
            return score in self.subject_score_constraints[subject]
        else:
            return score in self.score_ranges

    def get_valid_scores(self, subject):
        if subject == 'TOEIC':
            return [0, 1]
        elif subject in self.subject_score_constraints:
            return self.subject_score_constraints[subject]
        else:
            return self.score_ranges

    def get_score_validation_message(self, subject, score):
        if subject == 'TOEIC':
            if score not in [0, 1]:
                return f"TOEIC chỉ nhận giá trị 'Đạt' (1) hoặc 'Không đạt' (0)."
        elif subject == 'KLTN':
            if score not in self.subject_score_constraints['KLTN']:
                return f"Điểm KLTN phải từ 1.5 đến 4.0. Điểm {score} không hợp lệ."
        else:
            if score not in self.score_ranges:
                return f"Điểm {subject} phải trong khoảng {self.score_ranges}. Điểm {score} không hợp lệ."
        return None


class XGBoostMultiModelPredictor:
    """Holds many XGBoostGraduationFramework models (one per split CSV).

    Exposes `subject_columns` as the union of all subjects so the existing UI
    can keep rendering/validating fields.
    """

    def __init__(self):
        self.models = {}  # key: model_name -> XGBoostGraduationFramework
        self.subject_columns = []

        # Keep same validation behavior as XGBoostGraduationFramework
        self.score_ranges = [0, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 3.8, 4.0]
        self.subject_score_constraints = {
            'KLTN': [1.5, 2.0, 2.5, 3.0, 3.5, 3.8, 4.0]
        }

    def _rebuild_union_subjects(self):
        union = set()
        for fw in self.models.values():
            for col in (fw.subject_columns or []):
                union.add(col)
        self.subject_columns = sorted(union)

    def add_model(self, name: str, framework: XGBoostGraduationFramework):
        self.models[name] = framework
        self._rebuild_union_subjects()

    def load_models(self, models_dir: str) -> bool:
        if not models_dir or not os.path.isdir(models_dir):
            return False

        loaded_any = False
        for fname in sorted(os.listdir(models_dir)):
            if not fname.lower().endswith('.pkl'):
                continue
            fpath = os.path.join(models_dir, fname)
            try:
                model_data = joblib.load(fpath)
                fw = XGBoostGraduationFramework()
                fw.xgb_model = model_data.get('xgb_model')
                fw.label_encoder = model_data.get('label_encoder')
                fw.subject_columns = model_data.get('subject_columns')
                fw.X_train_for_lime = model_data.get('X_train_for_lime')
                if fw.xgb_model is None or fw.label_encoder is None or not fw.subject_columns:
                    continue
                name = os.path.splitext(fname)[0]
                self.models[name] = fw
                loaded_any = True
            except Exception:
                continue

        self._rebuild_union_subjects()
        return loaded_any

    def _pick_best_model(self, input_scores: dict):
        if not self.models:
            return None

        # Prefer models where ALL required subjects are provided
        fully_matching = []
        for name, fw in self.models.items():
            req = fw.subject_columns or []
            if req and all(subject in input_scores for subject in req):
                fully_matching.append((name, fw))
        if fully_matching:
            # If multiple, pick the one with more subjects (more information)
            fully_matching.sort(key=lambda t: len(t[1].subject_columns or []), reverse=True)
            return fully_matching[0]

        # Otherwise pick the model with maximum overlap
        best = None
        best_overlap = -1
        best_req_len = -1
        keys = set(input_scores.keys())
        for name, fw in self.models.items():
            req = set(fw.subject_columns or [])
            overlap = len(req & keys)
            req_len = len(req)
            if overlap > best_overlap or (overlap == best_overlap and req_len > best_req_len):
                best = (name, fw)
                best_overlap = overlap
                best_req_len = req_len
        return best

    def predict(self, input_scores: dict):
        input_scores = input_scores or {}

        if not self.models:
            return None

        # Weighted ensemble by overlap ratios (handles học vượt/thiếu môn)
        # Score balances: how much a model's subjects are covered AND
        # how much of user's input is explained by that model.
        keys = set(input_scores.keys())
        candidates = []

        for _, fw in self.models.items():
            req = fw.subject_columns or []
            if not req:
                continue
            req_set = set(req)
            overlap = len(req_set & keys)
            if overlap <= 0:
                continue
            ratio_req = overlap / len(req_set)
            ratio_keys = overlap / len(keys) if keys else 0.0
            score = ratio_req * ratio_keys
            candidates.append((score, ratio_req, ratio_keys, fw))

        if not candidates:
            return None

        best_score = max(c[0] for c in candidates)
        # Keep only models close to the best (avoid wrong semester dominance)
        keep = [c for c in candidates if c[0] >= best_score * 0.85]
        if not keep:
            keep = [max(candidates, key=lambda c: c[0])]

        weighted_agg = {}
        total_weight = 0.0
        for score, _, _, fw in keep:
            out = fw.predict(input_scores)
            if not out:
                continue
            _, probs = out
            if not probs:
                continue
            # Square to penalize low-coverage models more strongly
            weight = float(score) ** 2
            for label, p in probs.items():
                weighted_agg[label] = weighted_agg.get(label, 0.0) + float(p) * weight
            total_weight += weight

        if total_weight <= 0:
            return None

        probabilities = {k: v / total_weight for k, v in weighted_agg.items()}
        prediction = max(probabilities, key=lambda k: probabilities[k]) if probabilities else None
        return prediction, probabilities

    # Validation helpers (same behavior as XGBoostGraduationFramework)
    def validate_score(self, subject, score):
        if subject == 'TOEIC':
            return score in [0, 1]
        elif subject in self.subject_score_constraints:
            return score in self.subject_score_constraints[subject]
        else:
            return score in self.score_ranges

    def get_valid_scores(self, subject):
        if subject == 'TOEIC':
            return [0, 1]
        elif subject in self.subject_score_constraints:
            return self.subject_score_constraints[subject]
        else:
            return self.score_ranges

    def get_score_validation_message(self, subject, score):
        if subject == 'TOEIC':
            if score not in [0, 1]:
                return f"TOEIC chỉ nhận giá trị 'Đạt' (1) hoặc 'Không đạt' (0)."
        elif subject == 'KLTN':
            if score not in self.subject_score_constraints['KLTN']:
                return f"Điểm KLTN phải từ 1.5 đến 4.0. Điểm {score} không hợp lệ."
        else:
            if score not in self.score_ranges:
                return f"Điểm {subject} phải trong khoảng {self.score_ranges}. Điểm {score} không hợp lệ."
        return None
        

def train_and_save_xgboost():
    raise RuntimeError(
        "Đã chuyển sang train theo 10 file trong thư mục 'splits/'. "
        "Hãy dùng train_and_save_xgboost_splits()."
    )


def train_and_save_xgboost_splits(
    splits_dir: Optional[str] = None,
    models_dir: Optional[str] = None,
    save_individual: bool = False,
    use_smote: bool = True,
    use_class_weight: bool = True,
    smote_k_neighbors: int = 3,
):
    """Train 1 XGBoost model per CSV in splits_dir and save all models.

    Default paths (relative to predictor.py):
      - splits_dir: <script_dir>/splits
      - models_dir: <script_dir>/models/xgb_splits

    Returns:
      XGBoostMultiModelPredictor instance (with union subject_columns).
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    splits_dir = splits_dir or os.path.join(script_dir, 'splits')
    models_dir = models_dir or os.path.join(script_dir, 'models', 'xgb_splits')

    if not os.path.isdir(splits_dir):
        raise FileNotFoundError(f"Không tìm thấy thư mục splits: {splits_dir}")

    os.makedirs(models_dir, exist_ok=True)

    def _split_sort_key(filename: str):
        """Sort ki1..ki10 by numeric order (avoid lexicographic ki10 before ki2)."""
        base = os.path.splitext(os.path.basename(filename))[0]
        m = re.match(r'^(?:ki|k)(\d+)$', base, flags=re.IGNORECASE)
        if m:
            return (0, int(m.group(1)))
        # Fallback: keep other CSVs stable after ki*
        return (1, base.lower())

    csv_names = [f for f in os.listdir(splits_dir) if f.lower().endswith('.csv')]
    csv_names.sort(key=_split_sort_key)
    csv_files = [os.path.join(splits_dir, f) for f in csv_names]

    if not csv_files:
        raise FileNotFoundError(f"Không có file CSV trong splits: {splits_dir}")

    bundle = XGBoostMultiModelPredictor()
    metrics_rows = []

    for csv_path in csv_files:
        name = os.path.splitext(os.path.basename(csv_path))[0]
        fw = XGBoostGraduationFramework()
        df = fw.load_data(csv_path)
        print(f"\n==> Train split '{name}': {os.path.basename(csv_path)}")
        print(f"   Số bản ghi: {len(df)}")
        print(f"   Môn: {fw.subject_columns}")
        accuracy = fw.train_xgboost(
            df,
            use_smote=use_smote,
            use_class_weight=use_class_weight,
            smote_k_neighbors=smote_k_neighbors,
        )

        if save_individual:
            model_path = os.path.join(models_dir, f"{name}.pkl")
            fw.save_model(model_path)
            print(f"   ✅ Saved: {model_path}")

        metrics_rows.append({
            'split': name,
            'csv': os.path.basename(csv_path),
            'n_rows': int(len(df)),
            'n_features': int(len(fw.subject_columns or [])),
            'accuracy': float(accuracy) if accuracy is not None else None,
        })

        bundle.add_model(name, fw)

    # Save experiment library (10 runs): JSON + CSV
    try:
        metrics_json_path = os.path.join(models_dir, 'metrics_library.json')
        with open(metrics_json_path, 'w', encoding='utf-8') as f:
            json.dump(
                {
                    'created_at': pd.Timestamp.utcnow().isoformat(),
                    'splits_dir': splits_dir,
                    'models_dir': models_dir,
                    'results': metrics_rows,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        metrics_csv_path = os.path.join(models_dir, 'metrics_library.csv')
        pd.DataFrame(metrics_rows).to_csv(metrics_csv_path, index=False, encoding='utf-8-sig')
        print(f"\n📚 Đã lưu thư viện kết quả: {metrics_json_path}")
        print(f"📚 Đã lưu thư viện kết quả: {metrics_csv_path}")
    except Exception as e:
        print(f"\n⚠️ Không thể lưu thư viện kết quả metrics_library.*: {e}")

    # Save a single bundle PKL for easy loading/calling later.
    # This contains all split models + encoders + subject columns, plus metrics.
    try:
        bundle_path = os.path.join(models_dir, 'xgb_splits_bundle.pkl')
        payload = {
            'created_at': pd.Timestamp.utcnow().isoformat(),
            'splits_dir': splits_dir,
            'models_dir': models_dir,
            'metrics': metrics_rows,
            'models': {},
        }
        # for name, fw in bundle.models.items():
        #     payload['models'][name] = {
        #         'xgb_model': fw.xgb_model,
        #         'label_encoder': fw.label_encoder,
        #         'subject_columns': fw.subject_columns,
        #     }
        for name, fw in bundle.models.items():
            payload['models'][name] = {
                'xgb_model': fw.xgb_model,
                'label_encoder': fw.label_encoder,
                'subject_columns': fw.subject_columns,
                'X_train_for_lime': getattr(fw, 'X_train_for_lime', None),
    }


        joblib.dump(payload, bundle_path)
        print(f"📦 Đã lưu bundle model: {bundle_path}")
    except Exception as e:
        print(f"\n⚠️ Không thể lưu bundle model xgb_splits_bundle.pkl: {e}")

    if save_individual:
        print(f"\n✅ Đã train & lưu {len(bundle.models)} mô hình (ki*.pkl) trong: {models_dir}")
    else:
        print(f"\n✅ Đã train {len(bundle.models)} mô hình và chỉ lưu bundle trong: {models_dir}")
    return bundle


def load_xgboost_splits_models(models_dir: Optional[str] = None):
    """Load all split models from models_dir and return XGBoostMultiModelPredictor."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = models_dir or os.path.join(script_dir, 'models', 'xgb_splits')

    # 1) Prefer single bundle file if present
    if os.path.isfile(models_dir) and models_dir.lower().endswith('.pkl'):
        bundle = load_xgboost_splits_bundle(bundle_path=models_dir)
        if bundle is not None:
            return bundle

    bundle_path = os.path.join(models_dir, 'xgb_splits_bundle.pkl')
    if os.path.exists(bundle_path):
        bundle = load_xgboost_splits_bundle(bundle_path=bundle_path)
        if bundle is not None:
            return bundle

    # 2) Fallback: load individual per-split .pkl files from directory
    bundle = XGBoostMultiModelPredictor()
    ok = bundle.load_models(models_dir)
    return bundle if ok else None


def load_xgboost_splits_bundle(bundle_path: Optional[str] = None):
    """Load all split models from a single bundle .pkl and return XGBoostMultiModelPredictor."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    bundle_path = bundle_path or os.path.join(script_dir, 'models', 'xgb_splits', 'xgb_splits_bundle.pkl')
    if not os.path.exists(bundle_path):
        return None
    try:
        payload = joblib.load(bundle_path)
    except Exception:
        return None

    models_obj = payload.get('models') if isinstance(payload, dict) else None
    if not isinstance(models_obj, dict) or not models_obj:
        return None

    bundle = XGBoostMultiModelPredictor()
    # for name, model_data in models_obj.items():
    #     if not isinstance(model_data, dict):
    #         continue
    #     fw = XGBoostGraduationFramework()
    #     fw.xgb_model = model_data.get('xgb_model')
    #     fw.label_encoder = model_data.get('label_encoder')
    #     fw.subject_columns = model_data.get('subject_columns')
    #     if fw.xgb_model is None or fw.label_encoder is None or not fw.subject_columns:
    #         continue
    #     bundle.add_model(str(name), fw)
    for name, model_data in models_obj.items():
        if not isinstance(model_data, dict):
            continue
        fw = XGBoostGraduationFramework()
        fw.xgb_model = model_data.get('xgb_model')
        fw.label_encoder = model_data.get('label_encoder')
        fw.subject_columns = model_data.get('subject_columns')
        fw.X_train_for_lime = model_data.get('X_train_for_lime')  # Có thể None nếu bundle cũ
        if fw.xgb_model is None or fw.label_encoder is None or not fw.subject_columns:
            continue
        bundle.add_model(str(name), fw)

    return bundle if bundle.models else None

if __name__ == "__main__":
    # Default: train from splits/ only
    train_and_save_xgboost_splits()

    def validate_predictions_sample(self, df, n_samples=10):
        """Kiểm tra dự đoán trên một số mẫu cụ thể"""
        print("\n" + "="*80)
        print("KIỂM TRA DỰ ĐOÁN TRÊN CÁC MẪU CỤ THỂ")
        print("="*80)
        
        # Lấy ngẫu nhiên n_samples
        sample_df = df.sample(n=min(n_samples, len(df)), random_state=42)
        
        correct_predictions = 0
        total_predictions = 0
        
        for idx, row in sample_df.iterrows():
            # Lấy điểm thực tế
            actual_result = row['Loai_tot_nghiep']
            
            # Tạo input scores
            input_scores = {}
            for subject in self.subject_columns:
                if pd.notna(row[subject]):
                    input_scores[subject] = row[subject]
            
            # Dự đoán
            prediction_result = self.predict_with_rules_and_rf(input_scores)
            predicted_result = prediction_result['rf_prediction']
            
            # So sánh
            is_correct = (actual_result == predicted_result)
            if is_correct:
                correct_predictions += 1
            total_predictions += 1
            
            # In kết quả
            status = "✅ ĐÚNG" if is_correct else "❌ SAI"
            print(f"\nMẫu {total_predictions}:")
            print(f"  Điểm: {dict(input_scores)}")
            print(f"  Thực tế: {actual_result}")
            print(f"  Dự đoán: {predicted_result}")
            print(f"  Kết quả: {status}")
            
            # Hiển thị top 3 xác suất
            if prediction_result['rf_probabilities']:
                top_3 = sorted(prediction_result['rf_probabilities'].items(), 
                              key=lambda x: x[1], reverse=True)[:3]
                print(f"  Top 3 xác suất: {[(label, f'{prob:.3f}') for label, prob in top_3]}")
        
        accuracy = correct_predictions / total_predictions
        print(f"\n📊 KẾT QUẢ KIỂM TRA MẪU:")
        print(f"  Đúng: {correct_predictions}/{total_predictions}")
        print(f"  Độ chính xác: {accuracy:.3f} ({accuracy*100:.1f}%)")
        
        return accuracy

    def compare_with_baseline(self, df):
        """So sánh với các baseline đơn giản"""
        print("\n" + "="*80)
        print("SO SÁNH VỚI CÁC BASELINE")
        print("="*80)
        
        from sklearn.dummy import DummyClassifier
        from sklearn.metrics import accuracy_score
        
        # Chuẩn bị dữ liệu
        X = df[self.subject_columns]
        y = df['Loai_tot_nghiep']
        y_encoded = self.label_encoder.transform(y)
        
        X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
        
        # Random Forest accuracy
        rf_pred = self.rf_model.predict(X_test)
        rf_accuracy = accuracy_score(y_test, rf_pred)
        
        # Baseline 1: Luôn dự đoán class phổ biến nhất
        dummy_majority = DummyClassifier(strategy='most_frequent')
        dummy_majority.fit(X_train, y_train)
        majority_pred = dummy_majority.predict(X_test)
        majority_accuracy = accuracy_score(y_test, majority_pred)
        
        # Baseline 2: Dự đoán ngẫu nhiên
        dummy_random = DummyClassifier(strategy='uniform', random_state=42)
        dummy_random.fit(X_train, y_train)
        random_pred = dummy_random.predict(X_test)
        random_accuracy = accuracy_score(y_test, random_pred)
        
        # Baseline 3: Dự đoán theo tỷ lệ class trong training
        dummy_stratified = DummyClassifier(strategy='stratified', random_state=42)
        dummy_stratified.fit(X_train, y_train)
        stratified_pred = dummy_stratified.predict(X_test)
        stratified_accuracy = accuracy_score(y_test, stratified_pred)
        
        print(f"🤖 Random Forest:           {rf_accuracy:.4f} ({rf_accuracy*100:.1f}%)")
        print(f"📊 Baseline - Majority:     {majority_accuracy:.4f} ({majority_accuracy*100:.1f}%)")
        print(f"🎲 Baseline - Random:       {random_accuracy:.4f} ({random_accuracy*100:.1f}%)")
        print(f"⚖️ Baseline - Stratified:   {stratified_accuracy:.4f} ({stratified_accuracy*100:.1f}%)")
        
        # Improvement
        improvement_over_majority = rf_accuracy - majority_accuracy
        improvement_over_random = rf_accuracy - random_accuracy
        
        print(f"\n📈 CẢI THIỆN SO VỚI BASELINE:")
        print(f"  vs Majority: +{improvement_over_majority:.4f} ({improvement_over_majority*100:.1f}% points)")
        print(f"  vs Random: +{improvement_over_random:.4f} ({improvement_over_random*100:.1f}% points)")
        
        # Phân phối class trong data
        print(f"\n📊 PHÂN PHỐI CLASS TRONG DỮ LIỆU:")
        class_distribution = pd.Series(y).value_counts().sort_index()
        for class_name, count in class_distribution.items():
            percentage = count / len(y) * 100
            print(f"  {class_name}: {count} ({percentage:.1f}%)")
        
        return {
            'rf_accuracy': rf_accuracy,
            'majority_accuracy': majority_accuracy,
            'random_accuracy': random_accuracy,
            'stratified_accuracy': stratified_accuracy,
            'improvement_over_majority': improvement_over_majority,
            'improvement_over_random': improvement_over_random
        }

