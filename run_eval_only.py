"""
Evaluation-only script — loads the saved multi-task model and runs
sections 7-11 without retraining. Run after novelty_extension.py completes training.
"""
import sys
sys.path.insert(0, '.')

import novelty_extension as nx
import torch, pandas as pd, numpy as np
from pathlib import Path

# ---- rebuild datasets (fast, no training) ----
nx.set_seed()

df_ham   = nx.load_ham10000()
df_midas = nx.load_mra_midas()
df_emb   = nx.load_emb()
uq_calib = nx.load_uq_calibration()

from sklearn.model_selection import StratifiedGroupKFold

df_ham['lesion_id_col'] = df_ham['lesion_id']
sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=nx.SEED)
for tv_idx, test_idx in sgkf.split(df_ham, df_ham['label_idx'], df_ham['lesion_id']):
    break
df_ham_test = df_ham.iloc[test_idx].reset_index(drop=True)

needed_cols = ['image_path', 'dx', 'label_idx', 'fst_group',
               'breslow_mm', 'stage_ajcc', 'duration_months', 'source']

if len(df_emb) > 0:
    emb_train = df_emb.sample(frac=0.85, random_state=nx.SEED)
    emb_test  = df_emb.drop(emb_train.index)
else:
    emb_test = pd.DataFrame()

if len(df_midas) > 0:
    midas_train = df_midas.sample(frac=0.8, random_state=nx.SEED)
    midas_test  = df_midas.drop(midas_train.index)
else:
    midas_test = pd.DataFrame()

# ---- load saved model ----
model_path = nx.MODEL_DIR / 'multitask_skin_model.pth'
print(f"Loading model from {model_path}")
model = nx.MultiTaskSkinModel().to(nx.DEVICE)
state = torch.load(str(model_path), map_location='cpu')
model.load_state_dict(state)
model.to(nx.DEVICE)
model.eval()
print("Model loaded.")

# ---- Section 7: HAM10000 test evaluation (with TTA) ----
df_eval = df_ham_test[needed_cols].copy()
results, cls_outputs, fst_list = nx.full_evaluation(model, df_eval, use_tta=True)

# ---- Section 7b: EMB evaluation ----
if len(emb_test) > 0:
    print("\n--- EMB test set (Breslow + Duration + Stage) ---")
    for col in needed_cols:
        if col not in emb_test.columns:
            emb_test[col] = -1 if col in ('label_idx', 'stage_ajcc') else np.nan
    emb_results, _, _ = nx.full_evaluation(model, emb_test[needed_cols], use_tta=False)
    results['emb_breslow_mae']  = emb_results.get('breslow_mae', float('nan'))
    results['emb_duration_mae'] = emb_results.get('duration_mae', float('nan'))

# ---- Section 8: FST stratified ----
if len(midas_test) > 0:
    fst_results = nx.fst_stratified_eval(model, midas_test)
else:
    fst_results = {}
    print("No MRA-MIDAS test samples.")

# ---- Section 9b: MC Dropout uncertainty ----
from torch.utils.data import DataLoader
import torch.nn.functional as F

print("\n--- MC Dropout Uncertainty Estimation ---")
ds_mc     = nx.MultiTaskDataset(df_eval, nx.get_transforms(train=False))
loader_mc = DataLoader(ds_mc, batch_size=nx.BATCH_SIZE, shuffle=False,
                        num_workers=nx.NUM_WORKERS)
cls_means, cls_stds, dur_means, dur_stds, mc_labels = \
    nx.predict_with_uncertainty(model, loader_mc, n_samples=nx.N_MC_SAMPLES)
if len(cls_means) > 0:
    mean_entropy = -np.sum(cls_means * np.log(cls_means + 1e-9), axis=1).mean()
    print(f"  Mean predictive entropy: {mean_entropy:.4f}")
    print(f"  Mean duration std (MC):  {dur_stds.mean():.2f} months")
    results['mc_mean_entropy'] = float(mean_entropy)
    results['mc_dur_std_mean'] = float(dur_stds.mean())

# ---- Sample clinical reports ----
print("\n--- Sample Clinical Reports ---")
import os
sample_rows = df_ham_test.sample(min(3, len(df_ham_test)), random_state=nx.SEED)
for _, row in sample_rows.iterrows():
    if os.path.exists(row['image_path']):
        nx.generate_clinical_report(model, row['image_path'], true_label=row['dx'],
                                    use_mc_dropout=True)

# ---- Ablation study ----
nx.run_ablation_study(df_eval)

# ---- Save all outputs ----
nx.save_outputs(results, {}, fst_results, uq_calib)
