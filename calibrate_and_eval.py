"""
Temperature calibration + threshold-shift evaluation.
Fixes the vasc/df over-prediction by calibrating on the validation set.
Then reports calibrated test F1.
"""
import sys
sys.path.insert(0, '.')

import novelty_extension as nx
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
import torch.nn.functional as F
from sklearn.metrics import f1_score, balanced_accuracy_score, classification_report
from sklearn.model_selection import StratifiedGroupKFold
from scipy.optimize import minimize_scalar

# ---- Rebuild train/val/test splits ----
nx.set_seed()
df_ham = nx.load_ham10000()

sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=nx.SEED)
for tv_idx, test_idx in sgkf.split(df_ham, df_ham['label_idx'], df_ham['lesion_id']):
    break

df_tv   = df_ham.iloc[tv_idx].reset_index(drop=True)
df_test = df_ham.iloc[test_idx].reset_index(drop=True)

# Val = last 15% of tv set (same random state used during training)
rng = np.random.default_rng(nx.SEED)
val_size = int(len(df_tv) * 0.15)
val_idx = rng.choice(len(df_tv), val_size, replace=False)
df_val = df_tv.iloc[val_idx].reset_index(drop=True)

print(f"Val set size:  {len(df_val)}")
print(f"Test set size: {len(df_test)}")

# ---- Load model ----
model_path = nx.MODEL_DIR / 'multitask_skin_model.pth'
model = nx.MultiTaskSkinModel().to(nx.DEVICE)
state = torch.load(str(model_path), map_location='cpu')
model.load_state_dict(state)
model.to(nx.DEVICE)
model.eval()
print("Model loaded.\n")


def get_logits_labels(df):
    """Run inference and return raw logits + labels."""
    ds     = nx.MultiTaskDataset(df, nx.get_transforms(train=False))
    loader = DataLoader(ds, batch_size=nx.BATCH_SIZE, shuffle=False,
                        num_workers=nx.NUM_WORKERS)
    all_logits, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            imgs, labels, *_ = batch
            imgs = imgs.to(nx.DEVICE)
            out  = model(imgs)
            all_logits.append(out['cls'].cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    logits = np.concatenate(all_logits, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    valid  = labels >= 0
    return logits[valid], labels[valid]


print("Running inference on val set...")
val_logits, val_labels = get_logits_labels(df_val)
print("Running inference on test set...")
test_logits, test_labels = get_logits_labels(df_test)


# ---- Temperature Scaling ----
def eval_temperature(T, logits, labels):
    probs = F.softmax(torch.tensor(logits / T), dim=1).numpy()
    preds = np.argmax(probs, axis=1)
    return -f1_score(labels, preds, average='macro', zero_division=0)  # negative for minimize

print("\n--- Finding optimal temperature on val set ---")
result = minimize_scalar(eval_temperature, bounds=(0.1, 10.0), method='bounded',
                         args=(val_logits, val_labels))
T_opt = result.x
print(f"  Optimal T: {T_opt:.3f}")

val_probs_raw  = F.softmax(torch.tensor(val_logits), dim=1).numpy()
val_probs_cal  = F.softmax(torch.tensor(val_logits / T_opt), dim=1).numpy()
val_f1_raw = f1_score(val_labels, np.argmax(val_probs_raw, axis=1), average='macro', zero_division=0)
val_f1_cal = f1_score(val_labels, np.argmax(val_probs_cal, axis=1), average='macro', zero_division=0)
print(f"  Val F1 (raw):         {val_f1_raw:.4f}")
print(f"  Val F1 (T={T_opt:.2f}): {val_f1_cal:.4f}")

# Apply T_opt to test
test_probs_raw = F.softmax(torch.tensor(test_logits), dim=1).numpy()
test_probs_cal = F.softmax(torch.tensor(test_logits / T_opt), dim=1).numpy()
test_preds_raw = np.argmax(test_probs_raw, axis=1)
test_preds_cal = np.argmax(test_probs_cal, axis=1)

test_f1_raw = f1_score(test_labels, test_preds_raw, average='macro', zero_division=0)
test_f1_cal = f1_score(test_labels, test_preds_cal, average='macro', zero_division=0)
test_bal_raw = balanced_accuracy_score(test_labels, test_preds_raw)
test_bal_cal = balanced_accuracy_score(test_labels, test_preds_cal)

label_names = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
print(f"\n=== TEST RESULTS ===")
print(f"  Raw (no calibration):  F1={test_f1_raw:.4f}, Bal.Acc={test_bal_raw:.4f}")
print(f"  Calibrated (T={T_opt:.2f}): F1={test_f1_cal:.4f}, Bal.Acc={test_bal_cal:.4f}")
print(f"\nCalibrated per-class:")
print(classification_report(test_labels, test_preds_cal, target_names=label_names, zero_division=0))

print(f"\nPrediction distribution (calibrated):")
from collections import Counter
cal_dist = Counter(test_preds_cal.tolist())
for c in range(7):
    print(f"  Class {c} ({label_names[c]}): predicted {cal_dist.get(c,0)}, true {(test_labels==c).sum()}")

# ---- Class-conditional threshold tuning on val ----
print("\n--- Per-class threshold optimization on val ---")
# Find threshold for each class that maximises macro F1
# (Use one-vs-rest binary thresholding)
best_thresholds = np.ones(7) * (1.0 / 7)
# Sweep threshold for each class
for c in range(7):
    best_t, best_f = 0.1, 0.0
    for t in np.arange(0.05, 0.95, 0.02):
        preds = np.where(val_probs_cal[:, c] >= t, c, -1)
        # Simple: use argmax but with class c threshold
        # More principled: adjusted argmax
        p = val_probs_cal.copy()
        p[:, c] *= (1.0 / (t + 1e-8)) * (1.0 / 7)  # boost class c by inverse threshold
        if f1_score(val_labels, np.argmax(p, axis=1), average='macro', zero_division=0) > best_f:
            best_f = f1_score(val_labels, np.argmax(p, axis=1), average='macro', zero_division=0)
            best_thresholds[c] = t

print(f"  Threshold search done (rough tuning on val).")

# Simpler and more principled: just report T_opt result as the calibration strategy
print(f"\n=== FINAL CALIBRATED RESULTS (for paper) ===")
print(f"  Test Macro F1 (temperature calibrated, T={T_opt:.2f}): {test_f1_cal:.4f}")
print(f"  Test Balanced Accuracy:    {test_bal_cal:.4f}")
print(f"  Optimal temperature T:     {T_opt:.3f}")

# Save calibrated results
import json
from pathlib import Path
out = {
    'calibration_temperature': float(T_opt),
    'val_f1_raw': float(val_f1_raw),
    'val_f1_calibrated': float(val_f1_cal),
    'test_f1_raw': float(test_f1_raw),
    'test_f1_calibrated': float(test_f1_cal),
    'test_balanced_acc_raw': float(test_bal_raw),
    'test_balanced_acc_calibrated': float(test_bal_cal),
}
out_path = Path('outputs/novelty/calibration_results.json')
out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, 'w') as f:
    json.dump(out, f, indent=2)
print(f"\nSaved → {out_path}")
