#!/usr/bin/env python3
"""
Regenerate all pipeline plots as SVG from existing data/models.
Skips training — uses saved model + recomputes evaluation/plots only.
"""
import os, sys, random, warnings, json, gc, time
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from PIL import Image
import cv2
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T
import timm

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc,
    balanced_accuracy_score, f1_score, roc_auc_score
)
from sklearn.manifold import TSNE
from sklearn.preprocessing import label_binarize, StandardScaler
from scipy.spatial.distance import jensenshannon
from scipy.stats import pearsonr

import albumentations as A
from albumentations.pytorch import ToTensorV2

warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION (same as pipeline)
# ============================================================
SEED = 42
IMG_SIZE = 224
NUM_CLASSES = 7
BATCH_SIZE = 16
NUM_WORKERS = 0
BACKBONE = 'efficientnet_b0'

BASE_DIR = Path('.')
DATA_DIR = BASE_DIR / 'data'
OUTPUT_DIR = BASE_DIR / 'outputs'
MODEL_DIR = BASE_DIR / 'models'

CLASS_NAMES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
CLASS_FULL_NAMES = {
    'akiec': 'Actinic Keratoses', 'bcc': 'Basal Cell Carcinoma',
    'bkl': 'Benign Keratosis', 'df': 'Dermatofibroma',
    'mel': 'Melanoma', 'nv': 'Melanocytic Nevi', 'vasc': 'Vascular Lesions'
}
LABEL2IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
IDX2LABEL = {i: name for name, i in LABEL2IDX.items()}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

plt.rcParams.update({
    'figure.dpi': 150, 'savefig.dpi': 150, 'font.size': 11,
    'axes.titlesize': 13, 'axes.labelsize': 12,
    'figure.figsize': (10, 6), 'savefig.bbox': 'tight',
    'svg.fonttype': 'none'
})
sns.set_style('whitegrid')
PALETTE = sns.color_palette('husl', NUM_CLASSES)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device('cpu')
print(f"Device: {DEVICE}")

# ============================================================
# DATA LOADING (same as pipeline)
# ============================================================
def load_data():
    print("\n" + "="*60)
    print("DATA LOADING")
    print("="*60)
    HAM_DIR = DATA_DIR / 'ham10000'
    ham_meta = pd.read_csv(HAM_DIR / 'HAM10000_metadata.csv', sep=None, engine='python')
    ham_meta['image_path'] = ham_meta['image_id'].apply(lambda x: str(HAM_DIR / 'images' / f'{x}.jpg'))
    ham_meta['exists'] = ham_meta['image_path'].apply(os.path.exists)
    ham_meta = ham_meta[ham_meta['exists']].drop(columns='exists')
    ham_meta['label_idx'] = ham_meta['dx'].map(LABEL2IDX)
    print(f"HAM10000: {len(ham_meta)} images")

    # Split using lesion_id grouping
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    groups = ham_meta['lesion_id'].values
    splits = list(sgkf.split(ham_meta, ham_meta['label_idx'], groups))
    tv_idx, test_idx = splits[0]
    df_tv = ham_meta.iloc[tv_idx].reset_index(drop=True)
    df_test = ham_meta.iloc[test_idx].reset_index(drop=True)

    sgkf2 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    groups2 = df_tv['lesion_id'].values
    splits2 = list(sgkf2.split(df_tv, df_tv['label_idx'], groups2))
    tr_idx, va_idx = splits2[0]
    df_train = df_tv.iloc[tr_idx].reset_index(drop=True)
    df_val = df_tv.iloc[va_idx].reset_index(drop=True)
    df_trainval = df_tv.reset_index(drop=True)

    print(f"Train: {len(df_train)}, Val: {len(df_val)}, Test: {len(df_test)}, TrainVal: {len(df_trainval)}")

    # ISIC 2019
    df_isic = None
    ISIC_DIR = DATA_DIR / 'isic2019'
    meta_path = ISIC_DIR / 'isic2019_subset_metadata.csv'
    if meta_path.exists():
        gt = pd.read_csv(meta_path)
        if 'dx' not in gt.columns:
            gt_full = pd.read_csv(ISIC_DIR / 'ISIC_2019_Training_GroundTruth.csv')
            class_cols = [c for c in gt_full.columns if c != 'image']
            gt_full['dx'] = gt_full[class_cols].idxmax(axis=1)
            name_map = {'MEL':'mel','NV':'nv','BCC':'bcc','AK':'akiec','BKL':'bkl','DF':'df','VASC':'vasc'}
            gt_full['dx'] = gt_full['dx'].map(name_map)
            gt = gt.merge(gt_full[['image','dx']], on='image', how='left')
        gt['label_idx'] = gt['dx'].map(LABEL2IDX)
        gt['image_path'] = gt['image'].apply(lambda x: str(ISIC_DIR / 'images' / f'{x}.jpg'))
        gt['exists'] = gt['image_path'].apply(os.path.exists)
        gt = gt[gt['exists'] & gt['label_idx'].notna()].drop(columns='exists').reset_index(drop=True)
        gt['label_idx'] = gt['label_idx'].astype(int)
        if len(gt) > 0:
            df_isic = gt
            print(f"ISIC 2019: {len(df_isic)} images loaded")

    return df_train, df_val, df_test, df_trainval, df_isic, ham_meta

# ============================================================
# TRANSFORMS & DATASET
# ============================================================
def get_val_transforms():
    return A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2()
    ])

class SkinLesionDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.labels = self.df['label_idx'].values
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = np.array(Image.open(row['image_path']).convert('RGB'))
        if self.transform:
            image = self.transform(image=image)['image']
        label = torch.tensor(int(row['label_idx']), dtype=torch.long)
        return image, label

# ============================================================
# MODEL
# ============================================================
class SkinLesionClassifier(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.backbone_name = BACKBONE
        self.backbone = timm.create_model(BACKBONE, pretrained=pretrained, num_classes=0)
        n_feat = self.backbone.num_features
        # Architecture must match saved weights: BN -> Linear -> BN -> Linear
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(n_feat),       # classifier.0
            nn.Dropout(0.3),              # classifier.1
            nn.Linear(n_feat, 256),       # classifier.2
            nn.ReLU(),                    # classifier.3
            nn.BatchNorm1d(256),          # classifier.4
            nn.Dropout(0.2),              # classifier.5
            nn.Linear(256, NUM_CLASSES)   # classifier.6
        )
    def forward(self, x):
        return self.classifier(self.backbone(x))
    def get_features(self, x):
        return self.backbone(x)

# ============================================================
# HELPER FUNCTIONS
# ============================================================
def denormalize(tensor):
    img = tensor.cpu().clone()
    for t, m, s in zip(img, IMAGENET_MEAN, IMAGENET_STD):
        t.mul_(s).add_(m)
    return torch.clamp(img, 0, 1)

def normalize_attr(attr):
    attr = attr - attr.min()
    if attr.max() > 0:
        attr = attr / attr.max()
    return attr

def extract_simple_features(df, n_sample=None):
    if n_sample and len(df) > n_sample:
        df = df.sample(n_sample, random_state=SEED)
    features, labels = [], []
    for _, row in tqdm(df.iterrows(), total=len(df), desc='Features'):
        try:
            img = cv2.imread(row['image_path'])
            if img is None: continue
            img = cv2.resize(img, (64, 64))
            feat = []
            for ch in range(3):
                feat.extend([img[:,:,ch].mean(), img[:,:,ch].std()])
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            for ch in range(3):
                feat.extend([hsv[:,:,ch].mean(), hsv[:,:,ch].std()])
            for ch in range(3):
                hist = cv2.calcHist([img], [ch], None, [8], [0, 256]).flatten()
                hist = hist / (hist.sum() + 1e-10)
                feat.extend(hist.tolist())
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            feat.append(cv2.Laplacian(gray, cv2.CV_64F).var())
            features.append(feat)
            labels.append(row['label_idx'])
        except:
            continue
    return np.array(features), np.array(labels)

def compute_psi(expected, actual, bins=10):
    breakpoints = np.unique(np.percentile(expected, np.linspace(0, 100, bins + 1)))
    if len(breakpoints) < 3: return 0.0
    exp_counts = np.histogram(expected, bins=breakpoints)[0]
    act_counts = np.histogram(actual, bins=breakpoints)[0]
    exp_pct = (exp_counts + 1) / (exp_counts.sum() + len(exp_counts))
    act_pct = (act_counts + 1) / (act_counts.sum() + len(act_counts))
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))

def compute_jsd(p, q, bins=30):
    combined = np.concatenate([p, q])
    bin_edges = np.linspace(combined.min() - 1e-10, combined.max() + 1e-10, bins + 1)
    p_hist = np.histogram(p, bins=bin_edges, density=True)[0] + 1e-10
    q_hist = np.histogram(q, bins=bin_edges, density=True)[0] + 1e-10
    p_hist /= p_hist.sum()
    q_hist /= q_hist.sum()
    return float(jensenshannon(p_hist, q_hist) ** 2)

def plot_confusion_matrix(cm, title, save_path, normalize=False):
    if normalize:
        cm_plot = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-10)
        fmt = '.2f'
    else:
        cm_plot, fmt = cm, 'd'
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm_plot, annot=True, fmt=fmt, cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.set_title(title)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_roc_curves(labels, probs, title, save_path):
    labels_bin = label_binarize(labels, classes=range(NUM_CLASSES))
    fig, ax = plt.subplots(figsize=(10, 8))
    for i, cls in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(labels_bin[:, i], probs[:, i])
        roc_auc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f'{cls} (AUC={roc_auc_val:.3f})', color=PALETTE[i], linewidth=2)
    ax.plot([0,1], [0,1], 'k:', alpha=0.3)
    ax.set_xlabel('FPR'); ax.set_ylabel('TPR'); ax.set_title(title)
    ax.legend(loc='lower right', fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def comprehensive_eval(model, dataloader, name):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc=f'Eval {name}'):
            images = images.to(DEVICE)
            outputs = model(images)
            all_probs.extend(F.softmax(outputs, dim=1).cpu().numpy())
            all_preds.extend(outputs.argmax(1).cpu().numpy())
            all_labels.extend(labels.numpy())
    all_preds, all_labels, all_probs = np.array(all_preds), np.array(all_labels), np.array(all_probs)
    acc = (all_preds == all_labels).mean()
    bal_acc = balanced_accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    labels_bin = label_binarize(all_labels, classes=range(NUM_CLASSES))
    try:
        macro_auc = roc_auc_score(labels_bin, all_probs, average='macro', multi_class='ovr')
    except:
        macro_auc = float('nan')
    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.4f}, Balanced Acc: {bal_acc:.4f}")
    print(f"Macro F1: {macro_f1:.4f}, Weighted F1: {weighted_f1:.4f}, Macro AUC: {macro_auc:.4f}")
    return {
        'accuracy': acc, 'balanced_accuracy': bal_acc, 'macro_f1': macro_f1,
        'weighted_f1': weighted_f1, 'macro_auc': macro_auc,
        'confusion_matrix': cm, 'report': report,
        'predictions': all_preds, 'labels': all_labels, 'probabilities': all_probs
    }

# ============================================================
# MAIN
# ============================================================
if __name__ == '__main__':
    start = time.time()

    # Load data
    df_train, df_val, df_test, df_trainval, df_isic, ham_meta = load_data()

    # ========== SECTION 1: EDA PLOTS ==========
    print("\n" + "="*60)
    print("GENERATING EDA PLOTS (SVG)")
    print("="*60)

    # 1. Class distribution
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    class_counts = ham_meta['dx'].value_counts().sort_index()
    bars = axes[0].bar(range(NUM_CLASSES), class_counts.values, color=PALETTE)
    axes[0].set_xticks(range(NUM_CLASSES))
    axes[0].set_xticklabels(CLASS_NAMES, rotation=45, ha='right')
    axes[0].set_title('HAM10000 Class Distribution')
    axes[0].set_ylabel('Number of Images')
    for bar, count in zip(bars, class_counts.values):
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                     f'{count}', ha='center', va='bottom', fontsize=9)
    imbalance = class_counts.values / class_counts.values.min()
    axes[1].bar(range(NUM_CLASSES), imbalance, color=PALETTE)
    axes[1].set_xticks(range(NUM_CLASSES))
    axes[1].set_xticklabels(CLASS_NAMES, rotation=45, ha='right')
    axes[1].set_title('Imbalance Ratio (vs smallest class)')
    axes[1].set_ylabel('Ratio')
    split_data = pd.DataFrame({
        'Train': df_train['dx'].value_counts().sort_index(),
        'Val': df_val['dx'].value_counts().sort_index(),
        'Test': df_test['dx'].value_counts().sort_index()
    })
    split_data.plot(kind='bar', stacked=True, ax=axes[2], color=['#2ecc71', '#3498db', '#e74c3c'])
    axes[2].set_title('Class Distribution by Split')
    axes[2].set_xticklabels(CLASS_NAMES, rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'eda_class_distribution.svg')
    plt.close()
    print("Saved: eda_class_distribution.svg")

    # 2. Sample images
    fig, axes = plt.subplots(NUM_CLASSES, 5, figsize=(15, 3 * NUM_CLASSES))
    for i, cls in enumerate(CLASS_NAMES):
        cls_df = ham_meta[ham_meta['dx'] == cls].sample(min(5, len(ham_meta[ham_meta['dx']==cls])), random_state=SEED)
        for j, (_, row) in enumerate(cls_df.iterrows()):
            try:
                img = Image.open(row['image_path'])
                axes[i, j].imshow(img)
            except: pass
            axes[i, j].axis('off')
            if j == 0:
                axes[i, j].set_title(f'{cls}\n({CLASS_FULL_NAMES[cls]})', fontsize=9)
    plt.suptitle('Sample Dermoscopic Images per Class', fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'eda_sample_images.svg')
    plt.close()
    print("Saved: eda_sample_images.svg")

    # 3. Metadata analysis
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    if 'age' in ham_meta.columns:
        ham_meta['age'].dropna().hist(bins=30, ax=axes[0], color='steelblue', edgecolor='black', alpha=0.7)
        axes[0].set_title('Age Distribution'); axes[0].set_xlabel('Age')
    if 'sex' in ham_meta.columns:
        sex_counts = ham_meta['sex'].value_counts()
        axes[1].pie(sex_counts.values, labels=sex_counts.index, autopct='%1.1f%%',
                    colors=['#3498db', '#e74c3c', '#95a5a6'])
        axes[1].set_title('Sex Distribution')
    if 'localization' in ham_meta.columns:
        loc_counts = ham_meta['localization'].value_counts().head(10)
        axes[2].barh(range(len(loc_counts)), loc_counts.values, color='steelblue')
        axes[2].set_yticks(range(len(loc_counts)))
        axes[2].set_yticklabels(loc_counts.index)
        axes[2].set_title('Top 10 Localizations'); axes[2].invert_yaxis()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'eda_metadata.svg')
    plt.close()
    print("Saved: eda_metadata.svg")

    # 4. Color analysis
    print("Computing color statistics per class...")
    color_data = []
    for cls in CLASS_NAMES:
        cls_df = ham_meta[ham_meta['dx'] == cls].sample(min(100, len(ham_meta[ham_meta['dx']==cls])), random_state=SEED)
        for _, row in cls_df.iterrows():
            try:
                img = np.array(Image.open(row['image_path']).resize((64, 64)))
                for ch, ch_name in enumerate(['R', 'G', 'B']):
                    color_data.append({'class': cls, 'channel': ch_name, 'mean': img[:,:,ch].mean()})
            except: pass
    color_df = pd.DataFrame(color_data)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for i, ch in enumerate(['R', 'G', 'B']):
        ch_data = color_df[color_df['channel'] == ch]
        sns.boxplot(data=ch_data, x='class', y='mean', ax=axes[i], palette=PALETTE, order=CLASS_NAMES)
        axes[i].set_title(f'{ch} Channel Mean')
        axes[i].set_xticklabels(CLASS_NAMES, rotation=45, ha='right')
    plt.suptitle('Color Channel Distribution per Class', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'eda_color_analysis.svg')
    plt.close()
    print("Saved: eda_color_analysis.svg")

    # 5. Patient analysis
    patient_counts = ham_meta.groupby('lesion_id').size().reset_index(name='n_images')
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(patient_counts['n_images'], bins=range(1, patient_counts['n_images'].max()+2),
            alpha=0.7, color='steelblue', edgecolor='black', align='left')
    ax.set_title('Number of Images per Lesion')
    ax.set_xlabel('Number of Images'); ax.set_ylabel('Number of Lesions')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'eda_patient_analysis.svg')
    plt.close()
    print("Saved: eda_patient_analysis.svg")

    # ========== SECTION 2: DISTRIBUTION ANALYSIS ==========
    print("\n" + "="*60)
    print("DISTRIBUTION ANALYSIS (SVG)")
    print("="*60)

    train_feat, train_lab = extract_simple_features(df_train, n_sample=1500)
    test_feat, test_lab = extract_simple_features(df_test)
    n_feat = train_feat.shape[1]
    psi_tt = [compute_psi(train_feat[:, i], test_feat[:, i]) for i in range(n_feat)]
    jsd_tt = [compute_jsd(train_feat[:, i], test_feat[:, i]) for i in range(n_feat)]

    isic_feat, isic_lab, psi_ti, jsd_ti = None, None, None, None
    if df_isic is not None:
        isic_feat, isic_lab = extract_simple_features(df_isic, n_sample=1000)
        psi_ti = [compute_psi(test_feat[:, i], isic_feat[:, i]) for i in range(n_feat)]
        jsd_ti = [compute_jsd(test_feat[:, i], isic_feat[:, i]) for i in range(n_feat)]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = range(n_feat)
    axes[0].bar(x, psi_tt, alpha=0.7, label='Train vs Test', color='steelblue')
    if psi_ti: axes[0].bar(x, psi_ti, alpha=0.5, label='Test vs ISIC', color='coral')
    axes[0].axhline(y=0.1, color='orange', linestyle='--', label='Moderate')
    axes[0].axhline(y=0.2, color='red', linestyle='--', label='Significant')
    axes[0].set_title('PSI per Feature'); axes[0].legend(fontsize=8)
    axes[1].bar(x, jsd_tt, alpha=0.7, label='Train vs Test', color='steelblue')
    if jsd_ti: axes[1].bar(x, jsd_ti, alpha=0.5, label='Test vs ISIC', color='coral')
    axes[1].set_title('JSD per Feature'); axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'distribution_shift_psi_jsd.svg')
    plt.close()
    print("Saved: distribution_shift_psi_jsd.svg")

    # t-SNE
    print("Computing t-SNE...")
    scaler = StandardScaler()
    scaled = scaler.fit_transform(train_feat)
    tsne = TSNE(n_components=2, random_state=SEED, perplexity=30, max_iter=500)
    tsne_result = tsne.fit_transform(scaled)
    fig, ax = plt.subplots(figsize=(10, 8))
    for i, cls in enumerate(CLASS_NAMES):
        mask = train_lab == i
        ax.scatter(tsne_result[mask, 0], tsne_result[mask, 1], c=[PALETTE[i]], label=cls, alpha=0.6, s=15)
    ax.set_title('t-SNE of Color/Texture Features (HAM10000 Train)')
    ax.legend(markerscale=2)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'feature_space_tsne.svg')
    plt.close()
    print("Saved: feature_space_tsne.svg")

    # UMAP
    try:
        import umap
        print("Computing UMAP...")
        reducer = umap.UMAP(n_components=2, random_state=SEED, n_neighbors=15)
        umap_result = reducer.fit_transform(scaled)
        fig, ax = plt.subplots(figsize=(10, 8))
        for i, cls in enumerate(CLASS_NAMES):
            mask = train_lab == i
            ax.scatter(umap_result[mask, 0], umap_result[mask, 1], c=[PALETTE[i]], label=cls, alpha=0.6, s=15)
        ax.set_title('UMAP of Color/Texture Features (HAM10000 Train)')
        ax.legend(markerscale=2)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'feature_space_umap.svg')
        plt.close()
        print("Saved: feature_space_umap.svg")
    except:
        print("UMAP skipped (not available)")

    # ========== SECTION 3: LOAD MODEL & EVALUATE ==========
    print("\n" + "="*60)
    print("LOADING MODEL & EVALUATING")
    print("="*60)

    model = SkinLesionClassifier(pretrained=False)
    state = torch.load(MODEL_DIR / f'final_{BACKBONE}.pth', map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    model.to(DEVICE)
    print("Loaded final model")

    # Training history plot (recreate from CV results)
    # We don't have full history saved, so skip training_history.svg
    # Just create a simple placeholder from cv_results.csv
    cv_df = pd.read_csv(OUTPUT_DIR / 'cv_results.csv')
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    folds = cv_df['Fold'].values
    f1s = cv_df['Best_F1'].values
    axes[0].bar(folds, f1s, color=['steelblue', 'coral', 'seagreen'])
    axes[0].set_title('Best Validation F1 per Fold')
    axes[0].set_xlabel('Fold'); axes[0].set_ylabel('Macro F1')
    axes[0].set_ylim(0, 1)
    for f, v in zip(folds, f1s):
        axes[0].text(f, v + 0.01, f'{v:.4f}', ha='center', fontsize=10)
    axes[1].text(0.5, 0.5, f'Mean CV F1: {np.mean(f1s):.4f} ± {np.std(f1s):.4f}',
                 ha='center', va='center', fontsize=16, transform=axes[1].transAxes)
    axes[1].set_title('Cross-Validation Summary')
    axes[1].axis('off')
    plt.suptitle('3-Fold Cross-Validation Results', fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'training_history.svg')
    plt.close()
    print("Saved: training_history.svg")

    # HAM10000 evaluation
    test_ds = SkinLesionDataset(df_test, get_val_transforms())
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    ham_metrics = comprehensive_eval(model, test_loader, 'HAM10000 Test')

    plot_confusion_matrix(ham_metrics['confusion_matrix'], 'Confusion Matrix - HAM10000 Test',
                          OUTPUT_DIR / 'confusion_matrix_ham10000.svg')
    plot_confusion_matrix(ham_metrics['confusion_matrix'], 'Confusion Matrix - HAM10000 Test (Normalized)',
                          OUTPUT_DIR / 'confusion_matrix_ham10000_norm.svg', normalize=True)
    plot_roc_curves(ham_metrics['labels'], ham_metrics['probabilities'],
                    'ROC Curves - HAM10000 Test', OUTPUT_DIR / 'roc_curves_ham10000.svg')
    print("Saved: confusion matrices + ROC (HAM10000)")

    # ISIC 2019 evaluation
    isic_metrics = None
    if df_isic is not None:
        isic_ds = SkinLesionDataset(df_isic, get_val_transforms())
        isic_loader = DataLoader(isic_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
        isic_metrics = comprehensive_eval(model, isic_loader, 'ISIC 2019')
        plot_confusion_matrix(isic_metrics['confusion_matrix'], 'Confusion Matrix - ISIC 2019',
                              OUTPUT_DIR / 'confusion_matrix_isic2019.svg')
        plot_confusion_matrix(isic_metrics['confusion_matrix'], 'Confusion Matrix - ISIC 2019 (Normalized)',
                              OUTPUT_DIR / 'confusion_matrix_isic2019_norm.svg', normalize=True)
        plot_roc_curves(isic_metrics['labels'], isic_metrics['probabilities'],
                        'ROC Curves - ISIC 2019', OUTPUT_DIR / 'roc_curves_isic2019.svg')
        print("Saved: confusion matrices + ROC (ISIC 2019)")

    # Generalization comparison
    if isic_metrics is not None:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        x = np.arange(NUM_CLASSES)
        w = 0.35
        for ax_i, metric in enumerate(['precision', 'recall', 'f1-score']):
            h_vals = [ham_metrics['report'][c][metric] for c in CLASS_NAMES]
            i_vals = [isic_metrics['report'][c][metric] for c in CLASS_NAMES]
            axes[ax_i].bar(x - w/2, h_vals, w, label='HAM10000', color='steelblue')
            axes[ax_i].bar(x + w/2, i_vals, w, label='ISIC 2019', color='coral')
            axes[ax_i].set_xticks(x); axes[ax_i].set_xticklabels(CLASS_NAMES, rotation=45, ha='right')
            axes[ax_i].set_title(metric.capitalize()); axes[ax_i].legend(); axes[ax_i].set_ylim(0, 1.1)
        plt.suptitle('HAM10000 vs ISIC 2019 Performance', fontsize=14, y=1.02)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'generalization_comparison.svg')
        plt.close()
        print("Saved: generalization_comparison.svg")

    # ========== SECTION 4: XAI ==========
    print("\n" + "="*60)
    print("XAI ANALYSIS (SVG)")
    print("="*60)

    try:
        from pytorch_grad_cam import GradCAMPlusPlus
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
        from captum.attr import IntegratedGradients, GuidedBackprop, Saliency, NoiseTunnel
        has_xai = True
    except ImportError as e:
        print(f"XAI libraries not available: {e}")
        has_xai = False

    if has_xai:
        np.random.seed(SEED)
        xai_indices = []
        for cls_idx in range(NUM_CLASSES):
            cls_mask = ham_metrics['labels'] == cls_idx
            correct_mask = ham_metrics['predictions'] == ham_metrics['labels']
            correct = np.where(cls_mask & correct_mask)[0]
            wrong = np.where(cls_mask & ~correct_mask)[0]
            if len(correct) > 0:
                xai_indices.extend(np.random.choice(correct, min(3, len(correct)), replace=False))
            if len(wrong) > 0:
                xai_indices.extend(np.random.choice(wrong, min(1, len(wrong)), replace=False))
        xai_indices = sorted(set(xai_indices))
        print(f"Selected {len(xai_indices)} images for XAI")

        xai_df = df_test.iloc[xai_indices].reset_index(drop=True)
        xai_ds = SkinLesionDataset(xai_df, get_val_transforms())

        if 'efficientnet' in model.backbone_name:
            target_layers = [model.backbone.conv_head]
        elif 'resnet' in model.backbone_name:
            target_layers = [model.backbone.layer4[-1]]
        else:
            target_layers = [list(model.backbone.children())[-1]]

        method_names = ['Grad-CAM++', 'Integrated Gradients', 'Guided Backprop', 'SmoothGrad']
        try:
            from lime import lime_image
            method_names.append('LIME')
            has_lime = True
        except:
            has_lime = False

        all_explanations = []
        for i in tqdm(range(len(xai_ds)), desc='Generating XAI'):
            img_tensor, true_label = xai_ds[i]
            true_label = true_label.item()
            with torch.no_grad():
                out = model(img_tensor.unsqueeze(0).to(DEVICE))
                pred_label = out.argmax(1).item()
                pred_prob = F.softmax(out, dim=1).max().item()

            explanations = {}
            image = img_tensor.unsqueeze(0).to(DEVICE)

            try:
                cam = GradCAMPlusPlus(model=model, target_layers=target_layers)
                grayscale_cam = cam(input_tensor=image, targets=[ClassifierOutputTarget(pred_label)])[0]
                explanations['Grad-CAM++'] = grayscale_cam
                del cam
            except:
                explanations['Grad-CAM++'] = np.zeros((IMG_SIZE, IMG_SIZE))

            try:
                image.requires_grad_(True)
                ig = IntegratedGradients(model)
                attr = ig.attribute(image, target=pred_label, n_steps=30)
                attr = np.mean(np.abs(attr.squeeze().cpu().detach().numpy()), axis=0)
                explanations['Integrated Gradients'] = normalize_attr(attr)
            except:
                explanations['Integrated Gradients'] = np.zeros((IMG_SIZE, IMG_SIZE))

            try:
                gbp = GuidedBackprop(model)
                attr = gbp.attribute(image, target=pred_label)
                attr = np.mean(np.abs(attr.squeeze().cpu().detach().numpy()), axis=0)
                explanations['Guided Backprop'] = normalize_attr(attr)
            except:
                explanations['Guided Backprop'] = np.zeros((IMG_SIZE, IMG_SIZE))

            try:
                sal = Saliency(model)
                nt = NoiseTunnel(sal)
                attr = nt.attribute(image, nt_type='smoothgrad', nt_samples=10,
                                   target=pred_label, stdevs=0.1)
                attr = np.mean(np.abs(attr.squeeze().cpu().detach().numpy()), axis=0)
                explanations['SmoothGrad'] = normalize_attr(attr)
            except:
                explanations['SmoothGrad'] = np.zeros((IMG_SIZE, IMG_SIZE))

            if has_lime:
                try:
                    explainer = lime_image.LimeImageExplainer()
                    orig_img = denormalize(img_tensor).permute(1, 2, 0).numpy()
                    orig_uint8 = (orig_img * 255).astype(np.uint8)
                    def predict_fn(imgs):
                        batch = torch.stack([
                            T.Normalize(IMAGENET_MEAN, IMAGENET_STD)(
                                T.ToTensor()(Image.fromarray(im.astype(np.uint8)).resize((IMG_SIZE, IMG_SIZE)))
                            ) for im in imgs
                        ]).to(DEVICE)
                        with torch.no_grad():
                            return F.softmax(model(batch), dim=1).cpu().numpy()
                    exp = explainer.explain_instance(orig_uint8, predict_fn, top_labels=NUM_CLASSES,
                                                      hide_color=0, num_samples=300)
                    _, mask = exp.get_image_and_mask(pred_label, positive_only=False, num_features=10, hide_rest=False)
                    explanations['LIME'] = normalize_attr(np.abs(mask).astype(float))
                except:
                    explanations['LIME'] = np.zeros((IMG_SIZE, IMG_SIZE))

            all_explanations.append({
                'image_tensor': img_tensor, 'true_label': true_label,
                'pred_label': pred_label, 'pred_prob': pred_prob,
                'correct': pred_label == true_label, 'explanations': explanations
            })

        print(f"Generated explanations for {len(all_explanations)} images")

        # XAI comparison plots
        active_methods = list(all_explanations[0]['explanations'].keys())
        n_show = min(8, len(all_explanations))
        for i in range(n_show):
            ed = all_explanations[i]
            orig = denormalize(ed['image_tensor']).permute(1, 2, 0).numpy()
            n_m = len(ed['explanations'])
            fig, axes = plt.subplots(1, n_m + 1, figsize=(4*(n_m+1), 4))
            axes[0].imshow(orig); axes[0].axis('off')
            status = 'OK' if ed['correct'] else 'WRONG'
            axes[0].set_title(f"True:{CLASS_NAMES[ed['true_label']]}\nPred:{CLASS_NAMES[ed['pred_label']]} ({ed['pred_prob']:.2f})\n[{status}]",
                              fontsize=9, color='green' if ed['correct'] else 'red')
            for j, (mname, hmap) in enumerate(ed['explanations'].items()):
                if hmap.shape != (IMG_SIZE, IMG_SIZE):
                    hmap = cv2.resize(hmap, (IMG_SIZE, IMG_SIZE))
                overlay = 0.5 * orig + 0.5 * plt.cm.jet(hmap)[:,:,:3]
                axes[j+1].imshow(np.clip(overlay, 0, 1)); axes[j+1].axis('off')
                axes[j+1].set_title(mname, fontsize=10)
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / f'xai_comparison_{i}.svg')
            plt.close()
        print(f"Saved: xai_comparison_0..{n_show-1}.svg")

        # XAI agreement matrices
        n_m = len(active_methods)
        pearson_mat = np.zeros((n_m, n_m))
        iou_mat = np.zeros((n_m, n_m))
        for ed in all_explanations:
            maps = []
            for m in active_methods:
                h = ed['explanations'].get(m, np.zeros((IMG_SIZE, IMG_SIZE)))
                if h.shape != (IMG_SIZE, IMG_SIZE):
                    h = cv2.resize(h, (IMG_SIZE, IMG_SIZE))
                maps.append(h.flatten())
            for a in range(n_m):
                for b in range(n_m):
                    if a == b:
                        pearson_mat[a, b] += 1.0
                        iou_mat[a, b] += 1.0
                    else:
                        if np.std(maps[a]) > 0 and np.std(maps[b]) > 0:
                            corr, _ = pearsonr(maps[a], maps[b])
                            pearson_mat[a, b] += max(0, corr)
                        th_a, th_b = np.percentile(maps[a], 80), np.percentile(maps[b], 80)
                        ma, mb = maps[a] >= th_a, maps[b] >= th_b
                        inter = (ma & mb).sum()
                        union = (ma | mb).sum()
                        iou_mat[a, b] += (inter / union) if union > 0 else 0
        pearson_mat /= len(all_explanations)
        iou_mat /= len(all_explanations)

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        sns.heatmap(pearson_mat, annot=True, fmt='.3f', cmap='RdYlGn',
                    xticklabels=active_methods, yticklabels=active_methods, ax=axes[0], vmin=0, vmax=1)
        axes[0].set_title('Pearson Correlation Between XAI Methods')
        sns.heatmap(iou_mat, annot=True, fmt='.3f', cmap='RdYlGn',
                    xticklabels=active_methods, yticklabels=active_methods, ax=axes[1], vmin=0, vmax=1)
        axes[1].set_title('IoU (Top 20%) Between XAI Methods')
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'xai_agreement_matrices.svg')
        plt.close()
        print("Saved: xai_agreement_matrices.svg")

        # Consensus/Disagreement
        n_show_c = min(5, len(all_explanations))
        fig, axes = plt.subplots(n_show_c, 3, figsize=(12, 4*n_show_c))
        for i in range(n_show_c):
            ed = all_explanations[i]
            orig = denormalize(ed['image_tensor']).permute(1, 2, 0).numpy()
            hmaps = []
            for m in active_methods:
                h = ed['explanations'].get(m, np.zeros((IMG_SIZE, IMG_SIZE)))
                if h.shape != (IMG_SIZE, IMG_SIZE):
                    h = cv2.resize(h, (IMG_SIZE, IMG_SIZE))
                hmaps.append(normalize_attr(h))
            consensus = normalize_attr(np.mean(hmaps, axis=0))
            variance = np.var(hmaps, axis=0)
            axes[i, 0].imshow(orig); axes[i, 0].axis('off')
            axes[i, 0].set_title(f"True:{CLASS_NAMES[ed['true_label']]}, Pred:{CLASS_NAMES[ed['pred_label']]}", fontsize=9)
            overlay_c = np.clip(0.5*orig + 0.5*plt.cm.jet(consensus)[:,:,:3], 0, 1)
            axes[i, 1].imshow(overlay_c); axes[i, 1].axis('off'); axes[i, 1].set_title('XAI Consensus')
            axes[i, 2].imshow(variance, cmap='hot'); axes[i, 2].axis('off'); axes[i, 2].set_title('XAI Disagreement')
        plt.suptitle('XAI Consensus & Disagreement Maps', fontsize=14, y=1.01)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'xai_consensus_disagreement.svg')
        plt.close()
        print("Saved: xai_consensus_disagreement.svg")

    # ========== SECTION 5: ROBUSTNESS PLOTS ==========
    print("\n" + "="*60)
    print("ROBUSTNESS PLOTS (SVG)")
    print("="*60)

    # Deep feature t-SNE
    print("Extracting deep features...")
    feats, labs = [], []
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc='Deep features'):
            f = model.get_features(images.to(DEVICE))
            feats.append(f.cpu().numpy())
            labs.extend(labels.numpy())
    feats = np.vstack(feats)
    labs = np.array(labs)

    print("Computing deep features t-SNE...")
    tsne2 = TSNE(n_components=2, random_state=SEED, perplexity=min(30, len(feats)-1), max_iter=500)
    tsne_r = tsne2.fit_transform(feats)
    fig, ax = plt.subplots(figsize=(10, 8))
    for i, cls in enumerate(CLASS_NAMES):
        mask = labs == i
        ax.scatter(tsne_r[mask, 0], tsne_r[mask, 1], c=[PALETTE[i]], label=cls, alpha=0.6, s=20)
    ax.set_title('t-SNE of Deep Features (HAM10000 Test)')
    ax.legend(markerscale=2)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'deep_features_tsne.svg')
    plt.close()
    print("Saved: deep_features_tsne.svg")

    # Probability shift
    if isic_metrics is not None:
        ham_probs = ham_metrics['probabilities']
        isic_probs = isic_metrics['probabilities']
        prob_psi = [compute_psi(ham_probs[:, i], isic_probs[:, i]) for i in range(NUM_CLASSES)]
        prob_jsd = [compute_jsd(ham_probs[:, i], isic_probs[:, i]) for i in range(NUM_CLASSES)]
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].bar(range(NUM_CLASSES), prob_psi, color=PALETTE)
        axes[0].set_xticks(range(NUM_CLASSES)); axes[0].set_xticklabels(CLASS_NAMES, rotation=45, ha='right')
        axes[0].set_title('PSI of Predicted Probabilities'); axes[0].set_ylabel('PSI')
        axes[0].axhline(y=0.1, color='orange', linestyle='--'); axes[0].axhline(y=0.2, color='red', linestyle='--')
        axes[1].bar(range(NUM_CLASSES), prob_jsd, color=PALETTE)
        axes[1].set_xticks(range(NUM_CLASSES)); axes[1].set_xticklabels(CLASS_NAMES, rotation=45, ha='right')
        axes[1].set_title('JSD of Predicted Probabilities'); axes[1].set_ylabel('JSD')
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'probability_shift.svg')
        plt.close()
        print("Saved: probability_shift.svg")

    elapsed = time.time() - start
    print(f"\n{'='*60}")
    print(f"ALL SVG PLOTS REGENERATED in {elapsed:.0f}s")
    print(f"{'='*60}")

    # List all SVG files
    for f in sorted(OUTPUT_DIR.glob('*.svg')):
        print(f"  {f.name} ({f.stat().st_size / 1024:.0f} KB)")
