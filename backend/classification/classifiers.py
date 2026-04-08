"""
classification/classifiers.py
All 7 classifiers for EEG Motor Imagery: SVM, NB, LSTM, RF, LDA, XGBoost, AdaBoost.
"""
import numpy as np
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, roc_auc_score)
from xgboost import XGBClassifier


def extract_features(data: np.ndarray, fs: int = 512) -> np.ndarray:
    """
    Extract band-power + statistical features from EEG data.

    Args:
        data: (trials, channels, samples)
        fs: sampling frequency

    Returns:
        features: (trials, n_features)
    """
    from scipy.signal import welch

    bands = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
    feats_all = []

    for trial in data:
        trial_feats = []
        for ch in range(trial.shape[0]):
            sig = trial[ch]
            # Band powers
            freqs, psd = welch(sig, fs=fs, nperseg=min(256, len(sig)))
            for lo, hi in bands:
                idx = np.logical_and(freqs >= lo, freqs <= hi)
                trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
                trial_feats.append(trapz(psd[idx], freqs[idx]))
            # Statistical features
            trial_feats.extend([np.mean(sig), np.std(sig),
                                 np.max(sig) - np.min(sig)])
        feats_all.append(trial_feats)

    return np.array(feats_all)


def compute_roc_auc(y_true, y_pred_prob, n_classes):
    """Safe ROC-AUC for binary and multi-class."""
    try:
        if n_classes == 2:
            return float(roc_auc_score(y_true, y_pred_prob[:, 1]))
        else:
            return float(roc_auc_score(y_true, y_pred_prob,
                                        multi_class='ovr', average='macro'))
    except Exception:
        return None


def evaluate_classifier(clf, X: np.ndarray, y: np.ndarray,
                         clf_name: str, cv_folds: int = 5) -> dict:
    """
    Cross-validate classifier and return all metrics.

    Args:
        clf: sklearn-compatible classifier (with predict_proba if possible)
        X: feature matrix (trials, features)
        y: labels (trials,)
        clf_name: display name
        cv_folds: number of CV folds

    Returns:
        dict with accuracy, precision, recall, f1, auc_roc, confusion_matrix
    """
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    n_classes = len(le.classes_)

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    y_pred = cross_val_predict(clf, X, y_enc, cv=cv, method='predict')

    acc = float(accuracy_score(y_enc, y_pred))
    prec = float(precision_score(y_enc, y_pred, average='macro',
                                  zero_division=0))
    rec = float(recall_score(y_enc, y_pred, average='macro', zero_division=0))
    f1 = float(f1_score(y_enc, y_pred, average='macro', zero_division=0))
    cm = confusion_matrix(y_enc, y_pred).tolist()

    # ROC-AUC (needs predict_proba)
    auc = None
    if hasattr(clf, 'predict_proba'):
        try:
            y_prob = cross_val_predict(clf, X, y_enc, cv=cv,
                                        method='predict_proba')
            auc = compute_roc_auc(y_enc, y_prob, n_classes)
        except Exception:
            pass

    return {
        "classifier": clf_name,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "auc_roc": round(auc, 4) if auc is not None else None,
        "confusion_matrix": cm
    }


def run_all_classifiers(data: np.ndarray, labels: np.ndarray,
                         selected_channels: list = None,
                         fs: int = 512,
                         requested: list = None) -> list:
    """
    Run all (or selected) classifiers on EEG data.

    Args:
        data: (trials, channels, samples)
        labels: (trials,) class labels
        selected_channels: list of channel indices to use (None = all)
        fs: sampling frequency
        requested: list of classifier names to run (None = all)

    Returns:
        list of result dicts, one per classifier
    """
    if selected_channels is not None:
        data = data[:, selected_channels, :]

    X = extract_features(data, fs=fs)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    n_classes = len(np.unique(labels))

    all_clfs = {
        "SVM": SVC(kernel='rbf', probability=True, random_state=42),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(n_estimators=200,
                                                random_state=42, n_jobs=-1),
        "LDA": LinearDiscriminantAnalysis(),
        "XGBoost": XGBClassifier(n_estimators=100, use_label_encoder=False,
                                  eval_metric='mlogloss', random_state=42,
                                  verbosity=0),
        "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=42),
    }

    if requested:
        all_clfs = {k: v for k, v in all_clfs.items() if k in requested}

    results = []
    for name, clf in all_clfs.items():
        try:
            res = evaluate_classifier(clf, X_scaled, labels, name)
            results.append(res)
        except Exception as e:
            results.append({"classifier": name, "error": str(e)})

    # LSTM handled separately (PyTorch)
    if requested is None or "RNN (LSTM)" in requested:
        try:
            lstm_result = run_lstm_classifier(data, labels, fs)
            results.append(lstm_result)
        except Exception as e:
            results.append({"classifier": "RNN (LSTM)", "error": str(e)})

    # Sort by accuracy descending
    results.sort(key=lambda r: r.get("accuracy", 0), reverse=True)
    return results


def run_lstm_classifier(data: np.ndarray, labels: np.ndarray,
                         fs: int = 512) -> dict:
    """
    Train a simple LSTM on raw EEG epochs and return metrics.

    Args:
        data: (trials, channels, samples)
        labels: (trials,)

    Returns:
        dict with classifier metrics
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                  f1_score, confusion_matrix)

    le = LabelEncoder()
    y_enc = le.fit_transform(labels)
    n_classes = len(le.classes_)

    # (trials, samples, channels) for LSTM
    X_tensor = torch.FloatTensor(data.transpose(0, 2, 1))
    y_tensor = torch.LongTensor(y_enc)

    class LSTMModel(nn.Module):
        def __init__(self, input_size, hidden_size=64, num_layers=2,
                     n_classes=2):
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                                batch_first=True, dropout=0.3)
            self.fc = nn.Linear(hidden_size, n_classes)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    input_size = data.shape[1]  # channels

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    all_preds, all_true = [], []

    for train_idx, val_idx in cv.split(X_tensor, y_enc):
        X_tr, X_val = X_tensor[train_idx].to(device), X_tensor[val_idx].to(device)
        y_tr, y_val = y_tensor[train_idx].to(device), y_tensor[val_idx].to(device)

        model = LSTMModel(input_size, n_classes=n_classes).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()

        dataset = TensorDataset(X_tr, y_tr)
        loader = DataLoader(dataset, batch_size=16, shuffle=True)

        for epoch in range(30):
            model.train()
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            preds = model(X_val).argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_true.extend(y_val.cpu().numpy())

    acc = float(accuracy_score(all_true, all_preds))
    prec = float(precision_score(all_true, all_preds, average='macro',
                                  zero_division=0))
    rec = float(recall_score(all_true, all_preds, average='macro',
                               zero_division=0))
    f1 = float(f1_score(all_true, all_preds, average='macro', zero_division=0))
    cm = confusion_matrix(all_true, all_preds).tolist()

    return {
        "classifier": "RNN (LSTM)",
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "auc_roc": None,
        "confusion_matrix": cm
    }
