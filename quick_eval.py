"""
Quick diagnostic: compare test F1 with TTA vs without TTA.
Also checks per-class F1 to identify which classes are collapsing.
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

# ---- Rebuild test split (same as training) ----
nx.set_seed()
df_ham = nx.load_ham10000()

sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=nx.SEED)
for tv_idx, test_idx in sgkf.split(df_ham, df_ham['label_idx'], df_ham['lesion_id']):
    break
df_test = df_ham.iloc[test_idx].reset_index(drop=True)
print(f"Test set size: {len(df_test)}")
print(f"Class distribution:\n{df_test['dx'].value_counts()}")

# ---- Load model ----
model_path = nx.MODEL_DIR / 'multitask_skin_model.pth'
print(f"\nLoading {model_path}")
model = nx.MultiTaskSkinModel().to(nx.DEVICE)
state = torch.load(str(model_path), map_location='cpu')
model.load_state_dict(state)
model.to(nx.DEVICE)
model.eval()
print("Model loaded.")

# ---- Inference WITHOUT TTA ----
print("\n=== Evaluation WITHOUT TTA ===")
ds = nx.MultiTaskDataset(df_test, nx.get_transforms(train=False))
loader = DataLoader(ds, batch_size=nx.BATCH_SIZE, shuffle=False,
                    num_workers=nx.NUM_WORKERS)

all_preds, all_labels, all_probs = [], [], []
with torch.no_grad():
    for batch in loader:
        # Dataset returns (img, label, breslow, stage, duration, fst_group)
        imgs, labels, *_ = batch
        imgs = imgs.to(nx.DEVICE)
        out = model(imgs)
        probs = F.softmax(out['cls'], dim=1).cpu().numpy()
        preds = np.argmax(probs, axis=1)
        labels = labels.cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())
        all_probs.extend(probs.tolist())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)

# Filter valid (label != -1)
valid = all_labels >= 0
preds_v = all_preds[valid]
labels_v = all_labels[valid]

f1_no_tta = f1_score(labels_v, preds_v, average='macro', zero_division=0)
bal_acc_no_tta = balanced_accuracy_score(labels_v, preds_v)
print(f"  Macro F1 (no TTA): {f1_no_tta:.4f}")
print(f"  Balanced Acc:      {bal_acc_no_tta:.4f}")
print(f"\nPer-class breakdown:")
label_names = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
print(classification_report(labels_v, preds_v, target_names=label_names, zero_division=0))

# ---- Check prediction distribution ----
print("\nPrediction distribution (no TTA):")
from collections import Counter
pred_dist = Counter(preds_v.tolist())
for c in range(7):
    print(f"  Class {c} ({label_names[c]}): predicted {pred_dist.get(c,0)}, true {(labels_v==c).sum()}")

# ---- Inference WITH TTA ----
print("\n=== Evaluation WITH TTA ===")
needed_cols = ['image_path', 'dx', 'label_idx', 'fst_group',
               'breslow_mm', 'stage_ajcc', 'duration_months', 'source']
df_eval = df_test[needed_cols].copy()
tta_probs, tta_labels = nx.tta_evaluate(model, df_eval)

if len(tta_probs) > 0:
    tta_preds = np.argmax(tta_probs, axis=1)
    valid_tta = tta_labels >= 0
    f1_tta = f1_score(tta_labels[valid_tta], tta_preds[valid_tta], average='macro', zero_division=0)
    bal_acc_tta = balanced_accuracy_score(tta_labels[valid_tta], tta_preds[valid_tta])
    print(f"  Macro F1 (TTA):    {f1_tta:.4f}")
    print(f"  Balanced Acc:      {bal_acc_tta:.4f}")
    print(f"\nPrediction distribution (TTA):")
    tta_pred_dist = Counter(tta_preds[valid_tta].tolist())
    for c in range(7):
        print(f"  Class {c} ({label_names[c]}): predicted {tta_pred_dist.get(c,0)}, true {(tta_labels[valid_tta]==c).sum()}")

print(f"\n--- SUMMARY ---")
print(f"Val F1 (best epoch, no TTA): 0.3820")
print(f"Test F1 (no TTA):            {f1_no_tta:.4f}")
if len(tta_probs) > 0:
    print(f"Test F1 (with TTA):          {f1_tta:.4f}")
