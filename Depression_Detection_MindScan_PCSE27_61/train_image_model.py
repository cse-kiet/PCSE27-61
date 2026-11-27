"""
train_image_model.py — Train a visual depression classifier for MindScan AI.

Uses a 40-dimensional handcrafted feature vector per image (colour psychology,
contrast, texture, composition, histogram) trained on Gradient Boosting + SVM.
No deep learning / TensorFlow required.

Dataset structure expected:
  dataset_images/
      depressed/   <-- images showing depressed affect (sad faces, dark scenes)
      normal/      <-- images showing normal/happy affect

Usage:
  python train_image_model.py
"""

import os
import sys
import numpy as np                                              # type: ignore
from sklearn.ensemble import GradientBoostingClassifier         # type: ignore
from sklearn.svm import SVC                                     # type: ignore
from sklearn.calibration import CalibratedClassifierCV          # type: ignore
from sklearn.preprocessing import StandardScaler                # type: ignore
from sklearn.model_selection import train_test_split, StratifiedKFold  # type: ignore
from sklearn.metrics import (accuracy_score, precision_score,   # type: ignore
                              recall_score, f1_score,
                              classification_report)
import joblib                                                   # type: ignore

# Import the feature extractor from utils
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import extract_image_features

DATASET_DIR = 'dataset_images'
MODEL_DIR   = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)


def load_dataset():
    """Load all images and return (X, y) where X is feature matrix, y is labels."""
    classes = {
        'depressed': 0,
        'normal':    1,
    }

    for cls in classes:
        cls_dir = os.path.join(DATASET_DIR, cls)
        if not os.path.isdir(cls_dir):
            print(f"[ERROR] Missing folder: {cls_dir}")
            print("Please organise your images as:")
            print("  dataset_images/depressed/  <-- sad/depressed face images")
            print("  dataset_images/normal/     <-- happy/normal face images")
            return None, None

    X, y = [], []
    skipped = 0

    for cls_name, label in classes.items():
        cls_dir   = os.path.join(DATASET_DIR, cls_name)
        img_files = [f for f in os.listdir(cls_dir)
                     if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))]
        print(f"  Loading {len(img_files)} images from '{cls_name}/'...")

        for img_name in img_files:
            img_path = os.path.join(cls_dir, img_name)
            feats    = extract_image_features(img_path)
            if feats is not None:
                X.append(feats)
                y.append(label)
            else:
                skipped += 1
                print(f"    Skipped (unreadable): {img_name}")

    if skipped:
        print(f"  {skipped} image(s) could not be read and were skipped.")

    if not X:
        print("[ERROR] No valid images were loaded. Check your dataset_images/ folder.")
        return None, None

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


def train():
    print("=" * 60)
    print("  MindScan AI — Visual Depression Model Training")
    print("=" * 60)
    print()

    # ── 1. Check dataset ──────────────────────────────────────────────────────
    if not os.path.isdir(DATASET_DIR):
        print(f"[ERROR] Dataset directory not found: {DATASET_DIR}/")
        return

    print("[1/4] Loading and feature-extracting images...")
    X, y = load_dataset()
    if X is None:
        return

    n_dep    = int(np.sum(y == 0))
    n_normal = int(np.sum(y == 1))
    total    = len(y)
    print(f"\n  Total images loaded : {total}")
    print(f"  Depressed class     : {n_dep}")
    print(f"  Normal class        : {n_normal}")
    print(f"  Feature dimensions  : {X.shape[1]}")

    if total < 10:
        print("\n[WARNING] Very few images! Aim for at least 50 per class for reliable results.")
        print("  The model will still train, but accuracy may be low.")
    if n_dep == 0 or n_normal == 0:
        print("[ERROR] Need images in BOTH depressed/ and normal/ folders.")
        return

    # ── 2. Preprocess ─────────────────────────────────────────────────────────
    print("\n[2/4] Scaling features...")
    scaler  = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Stratified split
    test_size = 0.25 if total >= 20 else 0.2
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=test_size, random_state=42, stratify=y
        )
    except ValueError:
        # Not enough samples to stratify
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=test_size, random_state=42
        )

    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")

    # ── 3. Train two models, pick the best ────────────────────────────────────
    print("\n[3/4] Training models...")

    candidates = {}

    # Model A: Gradient Boosting (handles nonlinear feature interactions well)
    print("  Training Gradient Boosting Classifier...")
    gb = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.08,
        max_depth=3,
        subsample=0.8,
        min_samples_leaf=1,
        random_state=42,
    )
    gb.fit(X_train, y_train)
    gb_pred = gb.predict(X_test)
    candidates['GradientBoosting'] = {
        'model':     gb,
        'accuracy':  accuracy_score(y_test, gb_pred),
        'precision': precision_score(y_test, gb_pred, zero_division=0, pos_label=0),
        'recall':    recall_score(y_test, gb_pred, zero_division=0, pos_label=0),
        'f1':        f1_score(y_test, gb_pred, zero_division=0, pos_label=0),
    }

    # Model B: Calibrated SVM (good for small datasets with clear feature boundaries)
    print("  Training SVM (RBF kernel, calibrated)...")
    cv_folds = min(3, n_dep, n_normal)  # ensure enough samples per fold
    if cv_folds >= 2:
        svm_base = SVC(kernel='rbf', C=10, gamma='scale', class_weight='balanced',
                       probability=False, random_state=42)
        svm = CalibratedClassifierCV(svm_base, cv=cv_folds, method='isotonic')
    else:
        svm = SVC(kernel='rbf', C=10, gamma='scale', class_weight='balanced',
                  probability=True, random_state=42)
    svm.fit(X_train, y_train)
    svm_pred = svm.predict(X_test)
    candidates['SVM-RBF'] = {
        'model':     svm,
        'accuracy':  accuracy_score(y_test, svm_pred),
        'precision': precision_score(y_test, svm_pred, zero_division=0, pos_label=0),
        'recall':    recall_score(y_test, svm_pred, zero_division=0, pos_label=0),
        'f1':        f1_score(y_test, svm_pred, zero_division=0, pos_label=0),
    }

    # ── 4. Select best by F1 ──────────────────────────────────────────────────
    best_name   = max(candidates, key=lambda k: candidates[k]['f1'])
    best        = candidates[best_name]
    best_model  = best['model']

    print("\n[4/4] Results")
    print("-" * 60)
    for name, m in candidates.items():
        marker = " <-- BEST" if name == best_name else ""
        print(f"  {name}{marker}")
        print(f"    Accuracy : {m['accuracy']:.1%}")
        print(f"    Precision: {m['precision']:.1%}  (depressed class)")
        print(f"    Recall   : {m['recall']:.1%}  (depressed class)")
        print(f"    F1       : {m['f1']:.1%}")
        print()

    if len(X_test) > 0:
        print("Detailed Classification Report (best model):")
        print(classification_report(y_test, best_model.predict(X_test),
                                    target_names=['Depressed', 'Normal']))

    # ── 5. Feature importance (GB only) ───────────────────────────────────────
    if best_name == 'GradientBoosting':
        feature_names = [
            'mean_brightness', 'median_brightness', 'brightness_std', 'luminance', 'dark_px_ratio',
            'mean_saturation', 'low_sat_ratio', 'warmth', 'red_ratio', 'blue_ratio',
            'grey_ratio', 'cold_index', 'muted_ratio',
            'contrast_R', 'contrast_G', 'contrast_B', 'overall_contrast', 'dynamic_range',
            'sharpness', 'edge_density', 'texture_mean', 'texture_std', 'texture_uniformity',
            'centre_brightness', 'corner_brightness', 'centre_vs_corner',
            'symmetry', 'upper_brightness', 'lower_brightness', 'corner_dark_ratio',
            'dark_bin_mass', 'light_bin_mass', 'entropy', 'intensity_skew', 'bimodality',
            'RG_imbalance', 'RB_imbalance', 'GB_imbalance', 'sepia_score', 'cyan_score',
        ]
        importances = best_model.feature_importances_
        top_idx     = np.argsort(importances)[::-1][:10]
        print("\nTop 10 most important visual features:")
        for i, idx in enumerate(top_idx):
            name = feature_names[idx] if idx < len(feature_names) else f'feat_{idx}'
            print(f"  {i+1:2d}. {name:<30} {importances[idx]:.4f}")

    # ── 6. Save model + quality metadata ─────────────────────────────────────
    scaler_save = os.path.join(MODEL_DIR, 'image_scaler.pkl')
    model_save  = os.path.join(MODEL_DIR, 'image_gb_model.pkl')
    meta_save   = os.path.join(MODEL_DIR, 'image_model_meta.json')
    joblib.dump(scaler,     scaler_save)
    joblib.dump(best_model, model_save)

    # Compute per-class recall on the full training set for reliability scoring
    all_pred      = best_model.predict(X_scaled)
    dep_recall_tr = recall_score(y, all_pred, pos_label=0, zero_division=0)
    nrm_recall_tr = recall_score(y, all_pred, pos_label=1, zero_division=0)

    # Reliability score: 1.0 = perfect, 0.0 = useless
    # Penalise heavily if either class recall is 0 (model predicts only one class)
    reliability = (dep_recall_tr * nrm_recall_tr) ** 0.5   # geometric mean

    meta = {
        'best_model':      best_name,
        'accuracy':        best['accuracy'],
        'precision':       best['precision'],
        'recall':          best['recall'],
        'f1':              best['f1'],
        'dep_recall_train':dep_recall_tr,
        'nrm_recall_train':nrm_recall_tr,
        'reliability':     reliability,
        'n_depressed':     int(n_dep),
        'n_normal':        int(n_normal),
        'n_total':         int(total),
        'n_features':      int(X.shape[1]),
    }
    import json as _json
    with open(meta_save, 'w') as f:
        _json.dump(meta, f, indent=2)

    print(f"\nScaler saved  : {scaler_save}")
    print(f"Model saved   : {model_save}")
    print(f"Meta saved    : {meta_save}")
    print(f"\nBest model    : {best_name}")
    print(f"Best F1 score : {best['f1']:.1%}")
    print(f"Reliability   : {reliability:.1%}  (dep_recall={dep_recall_tr:.1%}, nrm_recall={nrm_recall_tr:.1%})")
    if reliability < 0.5:
        print("\n[WARNING] Reliability is low — model will be blended with heuristic.")
        print("          Add more training images (50+ per class) to improve this.")
    print()
    print("=" * 60)
    print("  Training complete! MindScan AI will now use this")
    print("  visual model instead of the brightness heuristic.")
    print("=" * 60)


if __name__ == '__main__':
    train()
