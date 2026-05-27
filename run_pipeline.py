#!/usr/bin/env python3
"""
Multi-class Skin Lesion Pattern Recognition with Comparative XAI
================================================================
Complete pipeline: EDA -> Training -> Evaluation -> XAI -> Robustness
Optimized for CPU execution. Publication-quality outputs.
"""

import os, sys, random, warnings, json, gc, time
from pathlib import Path
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from PIL import Image
import cv2
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T
import timm

from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc,
    balanced_accuracy_score, f1_score, roc_auc_score
)
from sklearn.manifold import TSNE
from sklearn.preprocessing import label_binarize, StandardScaler
from scipy.spatial.distance import jensenshannon
from scipy.stats import pearsonr, spearmanr

import albumentations as A
from albumentations.pytorch import ToTensorV2

warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================
SEED = 42
IMG_SIZE = 224
NUM_CLASSES = 7
BATCH_SIZE = 16
NUM_WORKERS = 0  # Windows compatibility
MAX_EPOCHS = 12
PATIENCE = 4
LEARNING_RATE = 1e-4
N_FOLDS = 3
BACKBONE = 'efficientnet_b0'  # Good balance of speed and accuracy

BASE_DIR = Path('.')
DATA_DIR = BASE_DIR / 'data'
OUTPUT_DIR = BASE_DIR / 'outputs'
MODEL_DIR = BASE_DIR / 'models'
for d in [OUTPUT_DIR, MODEL_DIR]:
    d.mkdir(exist_ok=True)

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

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    os.environ['PYTHONHASHSEED'] = str(seed)

set_seed()
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")


# ============================================================
# SECTION 1: DATA LOADING
# ============================================================
def load_data():
    print("\n" + "="*60)
    print("SECTION 1: DATA LOADING")
    print("="*60)

    HAM_DIR = DATA_DIR / 'ham10000'
    ham_meta = pd.read_csv(HAM_DIR / 'HAM10000_metadata.csv', sep='\t')

    # Clean quotes from fields
    for col in ham_meta.columns:
        if ham_meta[col].dtype == object:
            ham_meta[col] = ham_meta[col].str.strip('"')

    ham_meta['image_path'] = ham_meta['image_id'].apply(
        lambda x: str(HAM_DIR / 'images' / f'{x}.jpg')
    )
    ham_meta['label_idx'] = ham_meta['dx'].map(LABEL2IDX)
    ham_meta['age'] = pd.to_numeric(ham_meta['age'], errors='coerce')

    # Verify images exist
    ham_meta['exists'] = ham_meta['image_path'].apply(os.path.exists)
    print(f"HAM10000: {ham_meta['exists'].sum()}/{len(ham_meta)} images found")
    ham_meta = ham_meta[ham_meta['exists']].drop(columns='exists').reset_index(drop=True)

    print(f"Class distribution:\n{ham_meta['dx'].value_counts().sort_index()}")
    print(f"Unique lesions: {ham_meta['lesion_id'].nunique()}")

    # Patient-level split
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    for trainval_idx, test_idx in sgkf.split(ham_meta, ham_meta['label_idx'], ham_meta['lesion_id']):
        break
    df_test = ham_meta.iloc[test_idx].reset_index(drop=True)
    df_trainval = ham_meta.iloc[trainval_idx].reset_index(drop=True)

    sgkf2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED+1)
    for train_idx, val_idx in sgkf2.split(df_trainval, df_trainval['label_idx'], df_trainval['lesion_id']):
        break
    df_train = df_trainval.iloc[train_idx].reset_index(drop=True)
    df_val = df_trainval.iloc[val_idx].reset_index(drop=True)

    # Verify no leakage
    assert len(set(df_train['lesion_id']) & set(df_val['lesion_id'])) == 0
    assert len(set(df_train['lesion_id']) & set(df_test['lesion_id'])) == 0
    assert len(set(df_val['lesion_id']) & set(df_test['lesion_id'])) == 0

    print(f"\nSplits: Train={len(df_train)}, Val={len(df_val)}, Test={len(df_test)}")
    print("No patient leakage verified!")

    # ISIC 2019
    ISIC_DIR = DATA_DIR / 'isic2019'
    df_isic = None
    if (ISIC_DIR / 'isic2019_subset_metadata.csv').exists():
        gt = pd.read_csv(ISIC_DIR / 'isic2019_subset_metadata.csv')
        label_map = {'MEL':'mel','NV':'nv','BCC':'bcc','AK':'akiec','BKL':'bkl','DF':'df','VASC':'vasc'}
        if 'label' not in gt.columns:
            class_cols = [c for c in gt.columns if c in label_map]
            gt['label'] = gt[class_cols].idxmax(axis=1)
        if 'dx' not in gt.columns:
            gt['dx'] = gt['label'].map(label_map)
        gt['label_idx'] = gt['dx'].map(LABEL2IDX)
        gt['image_path'] = gt['image'].apply(lambda x: str(ISIC_DIR / 'images' / f'{x}.jpg'))
        gt['exists'] = gt['image_path'].apply(os.path.exists)
        gt = gt[gt['exists'] & gt['label_idx'].notna()].drop(columns='exists').reset_index(drop=True)
        gt['label_idx'] = gt['label_idx'].astype(int)
        if len(gt) > 0:
            df_isic = gt
            print(f"\nISIC 2019: {len(df_isic)} images loaded")
            print(f"Class distribution:\n{df_isic['dx'].value_counts().sort_index()}")

    return df_train, df_val, df_test, df_trainval, df_isic


# ============================================================
# SECTION 2: EDA
# ============================================================
def run_eda(df_train, df_val, df_test, ham_meta):
    print("\n" + "="*60)
    print("SECTION 2: EXPLORATORY DATA ANALYSIS")
    print("="*60)

    # 2.1 Class distribution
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

    # 2.2 Sample images per class
    fig, axes = plt.subplots(NUM_CLASSES, 5, figsize=(15, 3 * NUM_CLASSES))
    for i, cls in enumerate(CLASS_NAMES):
        cls_df = ham_meta[ham_meta['dx'] == cls].sample(min(5, len(ham_meta[ham_meta['dx']==cls])), random_state=SEED)
        for j, (_, row) in enumerate(cls_df.iterrows()):
            try:
                img = Image.open(row['image_path'])
                axes[i, j].imshow(img)
            except Exception:
                pass
            axes[i, j].axis('off')
            if j == 0:
                axes[i, j].set_title(f'{cls}\n({CLASS_FULL_NAMES[cls]})', fontsize=9)
    plt.suptitle('Sample Dermoscopic Images per Class', fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'eda_sample_images.svg')
    plt.close()
    print("Saved: eda_sample_images.svg")

    # 2.3 Metadata analysis
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    if 'age' in ham_meta.columns:
        ham_meta['age'].dropna().hist(bins=30, ax=axes[0], color='steelblue', edgecolor='black', alpha=0.7)
        axes[0].set_title('Age Distribution')
        axes[0].set_xlabel('Age')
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
        axes[2].set_title('Top 10 Localizations')
        axes[2].invert_yaxis()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'eda_metadata.svg')
    plt.close()
    print("Saved: eda_metadata.svg")

    # 2.4 Color analysis per class
    print("Computing color statistics per class...")
    color_data = []
    for cls in CLASS_NAMES:
        cls_df = ham_meta[ham_meta['dx'] == cls].sample(min(100, len(ham_meta[ham_meta['dx']==cls])), random_state=SEED)
        for _, row in cls_df.iterrows():
            try:
                img = np.array(Image.open(row['image_path']).resize((64, 64)))
                for ch, ch_name in enumerate(['R', 'G', 'B']):
                    color_data.append({'class': cls, 'channel': ch_name, 'mean': img[:,:,ch].mean()})
            except:
                pass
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

    # 2.5 Lesions per patient
    patient_counts = ham_meta.groupby('lesion_id').size().reset_index(name='n_images')
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(patient_counts['n_images'], bins=range(1, patient_counts['n_images'].max()+2),
            alpha=0.7, color='steelblue', edgecolor='black', align='left')
    ax.set_title('Number of Images per Lesion')
    ax.set_xlabel('Number of Images')
    ax.set_ylabel('Number of Lesions')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'eda_patient_analysis.svg')
    plt.close()
    print("Saved: eda_patient_analysis.svg")


# ============================================================
# SECTION 3: FEATURE EXTRACTION & DISTRIBUTION ANALYSIS
# ============================================================
def extract_simple_features(df, n_sample=None):
    """Extract color/texture features for distribution analysis."""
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
    if len(breakpoints) < 3:
        return 0.0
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


def run_distribution_analysis(df_train, df_test, df_isic=None):
    print("\n" + "="*60)
    print("SECTION 3: DISTRIBUTION ANALYSIS (PSI, JSD, t-SNE)")
    print("="*60)

    train_feat, train_lab = extract_simple_features(df_train, n_sample=1500)
    test_feat, test_lab = extract_simple_features(df_test)

    n_feat = train_feat.shape[1]
    psi_tt = [compute_psi(train_feat[:, i], test_feat[:, i]) for i in range(n_feat)]
    jsd_tt = [compute_jsd(train_feat[:, i], test_feat[:, i]) for i in range(n_feat)]

    print(f"Train vs Test - Mean PSI: {np.mean(psi_tt):.4f}, Mean JSD: {np.mean(jsd_tt):.4f}")

    isic_feat, isic_lab = None, None
    psi_ti, jsd_ti = None, None
    if df_isic is not None:
        isic_feat, isic_lab = extract_simple_features(df_isic, n_sample=1000)
        psi_ti = [compute_psi(test_feat[:, i], isic_feat[:, i]) for i in range(n_feat)]
        jsd_ti = [compute_jsd(test_feat[:, i], isic_feat[:, i]) for i in range(n_feat)]
        print(f"Test vs ISIC  - Mean PSI: {np.mean(psi_ti):.4f}, Mean JSD: {np.mean(jsd_ti):.4f}")

    # PSI/JSD plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = range(n_feat)
    axes[0].bar(x, psi_tt, alpha=0.7, label='Train vs Test', color='steelblue')
    if psi_ti:
        axes[0].bar(x, psi_ti, alpha=0.5, label='Test vs ISIC', color='coral')
    axes[0].axhline(y=0.1, color='orange', linestyle='--', label='Moderate')
    axes[0].axhline(y=0.2, color='red', linestyle='--', label='Significant')
    axes[0].set_title('PSI per Feature')
    axes[0].legend(fontsize=8)

    axes[1].bar(x, jsd_tt, alpha=0.7, label='Train vs Test', color='steelblue')
    if jsd_ti:
        axes[1].bar(x, jsd_ti, alpha=0.5, label='Test vs ISIC', color='coral')
    axes[1].set_title('JSD per Feature')
    axes[1].legend(fontsize=8)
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
        ax.scatter(tsne_result[mask, 0], tsne_result[mask, 1],
                   c=[PALETTE[i]], label=cls, alpha=0.6, s=15)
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
            ax.scatter(umap_result[mask, 0], umap_result[mask, 1],
                       c=[PALETTE[i]], label=cls, alpha=0.6, s=15)
        ax.set_title('UMAP of Color/Texture Features (HAM10000 Train)')
        ax.legend(markerscale=2)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'feature_space_umap.svg')
        plt.close()
        print("Saved: feature_space_umap.svg")
    except:
        print("UMAP skipped (not available)")

    return train_feat, train_lab, test_feat, test_lab, isic_feat, isic_lab


# ============================================================
# SECTION 4: DATASET & AUGMENTATION
# ============================================================
def get_train_transforms():
    return A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=30,
                           border_mode=cv2.BORDER_REFLECT_101, p=0.5),
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1.0),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=20, p=1.0),
        ], p=0.5),
        A.CoarseDropout(max_holes=8, max_height=IMG_SIZE//16, max_width=IMG_SIZE//16,
                        min_holes=1, min_height=IMG_SIZE//32, min_width=IMG_SIZE//32,
                        fill_value=0, p=0.3),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2()
    ])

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

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = np.array(Image.open(row['image_path']).convert('RGB'))
        if self.transform:
            image = self.transform(image=image)['image']
        label = torch.tensor(int(row['label_idx']), dtype=torch.long)
        return image, label

def get_balanced_sampler(labels):
    counts = Counter(labels)
    weights = [1.0 / counts[int(l)] for l in labels]
    return WeightedRandomSampler(weights, len(weights), replacement=True)

def get_class_weights(labels):
    counts = Counter(labels)
    total = sum(counts.values())
    return torch.tensor([total / (NUM_CLASSES * counts[i]) for i in range(NUM_CLASSES)], dtype=torch.float32)


# ============================================================
# SECTION 5: MODEL
# ============================================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce = F.cross_entropy(inputs, targets, weight=self.alpha, reduction='none')
        pt = torch.exp(-ce)
        return (((1 - pt) ** self.gamma) * ce).mean()

class SkinLesionClassifier(nn.Module):
    def __init__(self, backbone_name=BACKBONE, num_classes=NUM_CLASSES, dropout=0.3, pretrained=True):
        super().__init__()
        self.backbone_name = backbone_name
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        with torch.no_grad():
            self.feature_dim = self.backbone(torch.randn(1, 3, IMG_SIZE, IMG_SIZE)).shape[-1]
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(self.feature_dim),
            nn.Dropout(dropout),
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout / 2),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.backbone(x))

    def get_features(self, x):
        return self.backbone(x)


# ============================================================
# SECTION 6: TRAINING
# ============================================================
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    all_preds, all_labels = [], []
    for images, labels in tqdm(loader, desc='Train', leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        all_preds.extend(outputs.argmax(1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    return total_loss / len(loader.dataset), \
           f1_score(all_labels, all_preds, average='macro', zero_division=0), \
           balanced_accuracy_score(all_labels, all_preds)

@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds, all_labels, all_probs = [], [], []
    for images, labels in tqdm(loader, desc='Val', leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * images.size(0)
        all_probs.extend(F.softmax(outputs, dim=1).cpu().numpy())
        all_preds.extend(outputs.argmax(1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    return (total_loss / len(loader.dataset),
            f1_score(all_labels, all_preds, average='macro', zero_division=0),
            balanced_accuracy_score(all_labels, all_preds),
            np.array(all_preds), np.array(all_labels), np.array(all_probs))


def run_training(df_trainval, df_val, df_test, df_isic=None):
    print("\n" + "="*60)
    print("SECTION 6: MODEL TRAINING")
    print("="*60)

    # K-Fold CV
    print(f"\n--- {N_FOLDS}-Fold Cross-Validation ---")
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold_results = []

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(df_trainval, df_trainval['label_idx'], df_trainval['lesion_id'])):
        print(f"\n--- Fold {fold+1}/{N_FOLDS} ---")
        df_tr = df_trainval.iloc[tr_idx]
        df_va = df_trainval.iloc[va_idx]
        assert len(set(df_tr['lesion_id']) & set(df_va['lesion_id'])) == 0

        tr_ds = SkinLesionDataset(df_tr, get_train_transforms())
        va_ds = SkinLesionDataset(df_va, get_val_transforms())
        tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, sampler=get_balanced_sampler(df_tr['label_idx'].values), num_workers=NUM_WORKERS, pin_memory=False)
        va_loader = DataLoader(va_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

        model = SkinLesionClassifier().to(DEVICE)
        cw = get_class_weights(df_tr['label_idx'].values).to(DEVICE)
        criterion = FocalLoss(alpha=cw)
        optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-6)

        best_f1, patience_cnt, best_state = 0, 0, None
        history = {'train_loss':[], 'val_loss':[], 'train_f1':[], 'val_f1':[]}

        for epoch in range(MAX_EPOCHS):
            t_loss, t_f1, t_acc = train_epoch(model, tr_loader, criterion, optimizer, DEVICE)
            v_loss, v_f1, v_acc, _, _, _ = validate(model, va_loader, criterion, DEVICE)
            scheduler.step()
            history['train_loss'].append(t_loss)
            history['val_loss'].append(v_loss)
            history['train_f1'].append(t_f1)
            history['val_f1'].append(v_f1)

            print(f"  Ep {epoch+1}/{MAX_EPOCHS} | TrLoss:{t_loss:.4f} TrF1:{t_f1:.4f} | VaLoss:{v_loss:.4f} VaF1:{v_f1:.4f} VaAcc:{v_acc:.4f}")

            if v_f1 > best_f1:
                best_f1 = v_f1
                patience_cnt = 0
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                torch.save(best_state, MODEL_DIR / f'{BACKBONE}_fold{fold}.pth')
            else:
                patience_cnt += 1
                if patience_cnt >= PATIENCE:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break

        fold_results.append({'fold': fold+1, 'best_f1': best_f1, 'history': history})
        del model, optimizer, scheduler
        gc.collect()

    f1_scores = [r['best_f1'] for r in fold_results]
    print(f"\nCV Results: F1 = {np.mean(f1_scores):.4f} +/- {np.std(f1_scores):.4f}")

    # Save CV results
    cv_df = pd.DataFrame([{'Fold': r['fold'], 'Best_F1': r['best_f1']} for r in fold_results])
    cv_df.to_csv(OUTPUT_DIR / 'cv_results.csv', index=False)

    # Training curves from last fold
    h = fold_results[-1]['history']
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(h['train_loss'], label='Train'); axes[0].plot(h['val_loss'], label='Val')
    axes[0].set_title('Loss'); axes[0].legend(); axes[0].set_xlabel('Epoch')
    axes[1].plot(h['train_f1'], label='Train'); axes[1].plot(h['val_f1'], label='Val')
    axes[1].set_title('Macro F1'); axes[1].legend(); axes[1].set_xlabel('Epoch')
    plt.suptitle('Training History (Last Fold)', fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'training_history.svg')
    plt.close()
    print("Saved: training_history.svg")

    # Train final model on full trainval
    print("\n--- Training Final Model ---")
    full_ds = SkinLesionDataset(df_trainval, get_train_transforms())
    val_ds = SkinLesionDataset(df_val, get_val_transforms())
    full_loader = DataLoader(full_ds, batch_size=BATCH_SIZE, sampler=get_balanced_sampler(df_trainval['label_idx'].values), num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    final_model = SkinLesionClassifier().to(DEVICE)
    cw = get_class_weights(df_trainval['label_idx'].values).to(DEVICE)
    criterion = FocalLoss(alpha=cw)
    optimizer = optim.AdamW(final_model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-6)

    best_f1, patience_cnt, best_state = 0, 0, None
    for epoch in range(MAX_EPOCHS):
        t_loss, t_f1, _ = train_epoch(final_model, full_loader, criterion, optimizer, DEVICE)
        v_loss, v_f1, v_acc, _, _, _ = validate(final_model, val_loader, criterion, DEVICE)
        scheduler.step()
        print(f"  Final Ep {epoch+1}/{MAX_EPOCHS} | TrF1:{t_f1:.4f} | VaF1:{v_f1:.4f} VaAcc:{v_acc:.4f}")
        if v_f1 > best_f1:
            best_f1 = v_f1
            patience_cnt = 0
            best_state = {k: v.cpu().clone() for k, v in final_model.state_dict().items()}
            torch.save(best_state, MODEL_DIR / f'final_{BACKBONE}.pth')
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    final_model.load_state_dict(best_state)
    final_model.to(DEVICE)
    print(f"Final model best val F1: {best_f1:.4f}")

    return final_model, fold_results


# ============================================================
# SECTION 7: EVALUATION
# ============================================================
def comprehensive_eval(model, dataloader, name, device=DEVICE):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc=f'Eval {name}'):
            images = images.to(device)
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
    print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES, zero_division=0))

    return {
        'accuracy': acc, 'balanced_accuracy': bal_acc, 'macro_f1': macro_f1,
        'weighted_f1': weighted_f1, 'macro_auc': macro_auc,
        'confusion_matrix': cm, 'report': report, 'report_df': pd.DataFrame(report).T,
        'predictions': all_preds, 'labels': all_labels, 'probabilities': all_probs
    }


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


def bootstrap_ci(labels, preds, metric_fn, n_boot=1000):
    rng = np.random.RandomState(SEED)
    scores = []
    for _ in range(n_boot):
        idx = rng.randint(0, len(labels), len(labels))
        scores.append(metric_fn(labels[idx], preds[idx]))
    return np.mean(scores), np.percentile(scores, 2.5), np.percentile(scores, 97.5)


def run_evaluation(model, df_test, df_isic):
    print("\n" + "="*60)
    print("SECTION 7: EVALUATION")
    print("="*60)

    test_ds = SkinLesionDataset(df_test, get_val_transforms())
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    ham_metrics = comprehensive_eval(model, test_loader, 'HAM10000 Test')

    # Confusion matrices
    plot_confusion_matrix(ham_metrics['confusion_matrix'], 'Confusion Matrix - HAM10000 Test',
                          OUTPUT_DIR / 'confusion_matrix_ham10000.svg')
    plot_confusion_matrix(ham_metrics['confusion_matrix'], 'Confusion Matrix - HAM10000 Test (Normalized)',
                          OUTPUT_DIR / 'confusion_matrix_ham10000_norm.svg', normalize=True)
    print("Saved: confusion matrices")

    # ROC curves
    plot_roc_curves(ham_metrics['labels'], ham_metrics['probabilities'],
                    'ROC Curves - HAM10000 Test', OUTPUT_DIR / 'roc_curves_ham10000.svg')
    print("Saved: roc_curves_ham10000.svg")

    # Bootstrap CI
    print("\nBootstrap 95% CIs (1000 samples)...")
    for name, fn in [('Macro F1', lambda y,p: f1_score(y,p,average='macro',zero_division=0)),
                     ('Balanced Acc', balanced_accuracy_score),
                     ('Accuracy', lambda y,p: (y==p).mean())]:
        mean, lo, hi = bootstrap_ci(ham_metrics['labels'], ham_metrics['predictions'], fn)
        print(f"  {name}: {mean:.4f} [{lo:.4f}, {hi:.4f}]")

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

    # Results table
    rows = []
    for cls in CLASS_NAMES:
        row = {'Class': f'{cls} ({CLASS_FULL_NAMES[cls]})',
               'HAM Prec': f"{ham_metrics['report'][cls]['precision']:.3f}",
               'HAM Rec': f"{ham_metrics['report'][cls]['recall']:.3f}",
               'HAM F1': f"{ham_metrics['report'][cls]['f1-score']:.3f}"}
        if isic_metrics:
            row.update({'ISIC Prec': f"{isic_metrics['report'][cls]['precision']:.3f}",
                        'ISIC Rec': f"{isic_metrics['report'][cls]['recall']:.3f}",
                        'ISIC F1': f"{isic_metrics['report'][cls]['f1-score']:.3f}"})
        rows.append(row)
    results_df = pd.DataFrame(rows)
    results_df.to_csv(OUTPUT_DIR / 'results_table.csv', index=False)
    print("Saved: results_table.csv")

    # Generalization comparison plot
    if isic_metrics:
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

    return ham_metrics, isic_metrics


# ============================================================
# SECTION 8: COMPARATIVE XAI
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


def run_xai(model, df_test, ham_metrics):
    print("\n" + "="*60)
    print("SECTION 8: COMPARATIVE XAI ANALYSIS")
    print("="*60)

    from pytorch_grad_cam import GradCAMPlusPlus
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    from captum.attr import IntegratedGradients, GuidedBackprop, Saliency, NoiseTunnel

    model.eval()

    # Select XAI samples: mix of correct and incorrect, all classes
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

    # Get target layer for Grad-CAM
    if 'efficientnet' in model.backbone_name:
        target_layers = [model.backbone.conv_head]
    elif 'resnet' in model.backbone_name:
        target_layers = [model.backbone.layer4[-1]]
    else:
        target_layers = [list(model.backbone.children())[-1]]

    method_names = ['Grad-CAM++', 'Integrated Gradients', 'Guided Backprop', 'SmoothGrad']
    all_explanations = []

    # Try to add LIME
    try:
        from lime import lime_image
        method_names.append('LIME')
        has_lime = True
    except:
        has_lime = False

    for i in tqdm(range(len(xai_ds)), desc='Generating XAI'):
        img_tensor, true_label = xai_ds[i]
        true_label = true_label.item()

        with torch.no_grad():
            out = model(img_tensor.unsqueeze(0).to(DEVICE))
            pred_label = out.argmax(1).item()
            pred_prob = F.softmax(out, dim=1).max().item()

        explanations = {}
        image = img_tensor.unsqueeze(0).to(DEVICE)

        # 1. Grad-CAM++
        try:
            cam = GradCAMPlusPlus(model=model, target_layers=target_layers)
            grayscale_cam = cam(input_tensor=image, targets=[ClassifierOutputTarget(pred_label)])[0]
            explanations['Grad-CAM++'] = grayscale_cam
            del cam
        except Exception as e:
            explanations['Grad-CAM++'] = np.zeros((IMG_SIZE, IMG_SIZE))

        # 2. Integrated Gradients
        try:
            image.requires_grad_(True)
            ig = IntegratedGradients(model)
            attr = ig.attribute(image, target=pred_label, n_steps=30)
            attr = np.mean(np.abs(attr.squeeze().cpu().detach().numpy()), axis=0)
            explanations['Integrated Gradients'] = normalize_attr(attr)
        except Exception as e:
            explanations['Integrated Gradients'] = np.zeros((IMG_SIZE, IMG_SIZE))

        # 3. Guided Backpropagation
        try:
            gbp = GuidedBackprop(model)
            attr = gbp.attribute(image, target=pred_label)
            attr = np.mean(np.abs(attr.squeeze().cpu().detach().numpy()), axis=0)
            explanations['Guided Backprop'] = normalize_attr(attr)
        except Exception as e:
            explanations['Guided Backprop'] = np.zeros((IMG_SIZE, IMG_SIZE))

        # 4. SmoothGrad
        try:
            sal = Saliency(model)
            nt = NoiseTunnel(sal)
            attr = nt.attribute(image, nt_type='smoothgrad', nt_samples=10,
                               target=pred_label, stdevs=0.1)
            attr = np.mean(np.abs(attr.squeeze().cpu().detach().numpy()), axis=0)
            explanations['SmoothGrad'] = normalize_attr(attr)
        except Exception as e:
            explanations['SmoothGrad'] = np.zeros((IMG_SIZE, IMG_SIZE))

        # 5. LIME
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

    # Visualize XAI comparisons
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

    # Quantitative XAI agreement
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

    # Save agreement data
    pd.DataFrame(pearson_mat, index=active_methods, columns=active_methods).to_csv(
        OUTPUT_DIR / 'xai_pearson_correlation.csv')

    # Consensus and Disagreement maps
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

    # XAI Sanity Check: compare with random model
    print("\nRunning XAI sanity check (random model comparison)...")
    random_model = SkinLesionClassifier(pretrained=False).to(DEVICE)
    random_model.eval()

    sanity_results = {m: [] for m in active_methods}
    for i in range(min(3, len(all_explanations))):
        ed = all_explanations[i]
        # Get random model explanations (just Grad-CAM for speed)
        img = ed['image_tensor'].unsqueeze(0).to(DEVICE)
        try:
            if 'efficientnet' in random_model.backbone_name:
                rtl = [random_model.backbone.conv_head]
            else:
                rtl = [list(random_model.backbone.children())[-1]]
            cam_r = GradCAMPlusPlus(model=random_model, target_layers=rtl)
            with torch.no_grad():
                rp = random_model(img).argmax(1).item()
            r_hmap = cam_r(input_tensor=img, targets=[ClassifierOutputTarget(rp)])[0].flatten()
            t_hmap = ed['explanations']['Grad-CAM++'].flatten()
            if np.std(t_hmap) > 0 and np.std(r_hmap) > 0:
                corr, _ = pearsonr(t_hmap, r_hmap)
                sanity_results['Grad-CAM++'].append(corr)
            del cam_r
        except:
            pass

    for m in active_methods:
        vals = sanity_results.get(m, [])
        if vals:
            mean_corr = np.mean(vals)
            passed = 'Yes' if abs(mean_corr) < 0.5 else 'No'
            print(f"  {m}: corr_with_random={mean_corr:.3f}, passed={passed}")
    del random_model

    # XAI Summary
    xai_summary = pd.DataFrame({
        'Method': active_methods,
        'Mean Agreement (Pearson)': [np.mean(pearson_mat[i, :][pearson_mat[i, :] < 1]) for i in range(n_m)],
        'Mean Agreement (IoU)': [np.mean(iou_mat[i, :][iou_mat[i, :] < 1]) for i in range(n_m)],
    })
    xai_summary.to_csv(OUTPUT_DIR / 'xai_summary.csv', index=False)
    print("Saved: xai_summary.csv")

    return all_explanations, active_methods


# ============================================================
# SECTION 9: ROBUSTNESS & GENERALIZATION
# ============================================================
def run_robustness(model, ham_metrics, isic_metrics, df_test):
    print("\n" + "="*60)
    print("SECTION 9: ROBUSTNESS & GENERALIZATION")
    print("="*60)

    # Deep feature t-SNE
    print("Extracting deep features for t-SNE...")
    test_ds = SkinLesionDataset(df_test, get_val_transforms())
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    model.eval()
    feats, labs = [], []
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc='Deep features'):
            f = model.get_features(images.to(DEVICE))
            feats.append(f.cpu().numpy())
            labs.extend(labels.numpy())
    feats = np.vstack(feats)
    labs = np.array(labs)

    print("Computing t-SNE on deep features...")
    tsne = TSNE(n_components=2, random_state=SEED, perplexity=min(30, len(feats)-1), max_iter=500)
    tsne_r = tsne.fit_transform(feats)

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

    # Probability distribution shift (if ISIC available)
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

        # Per-class degradation
        print("\nPerformance degradation (HAM10000 -> ISIC 2019):")
        for cls in CLASS_NAMES:
            h_f1 = ham_metrics['report'][cls]['f1-score']
            i_f1 = isic_metrics['report'][cls]['f1-score']
            print(f"  {cls}: F1 {h_f1:.3f} -> {i_f1:.3f} ({i_f1-h_f1:+.3f})")

    # Temperature Scaling
    print("\nTemperature Scaling for Calibration...")
    def compute_ece(probs, labels, n_bins=15):
        confs = np.max(probs, axis=1)
        preds = np.argmax(probs, axis=1)
        accs = preds == labels
        ece = 0
        for i in range(n_bins):
            lo, hi = i/n_bins, (i+1)/n_bins
            in_bin = (confs > lo) & (confs <= hi)
            if in_bin.sum() > 0:
                ece += np.abs(accs[in_bin].mean() - confs[in_bin].mean()) * in_bin.mean()
        return ece

    ece_before = compute_ece(ham_metrics['probabilities'], ham_metrics['labels'])
    print(f"ECE before calibration: {ece_before:.4f}")

    # Simple temperature search
    best_t, best_ece = 1.0, ece_before
    for t in np.arange(0.5, 3.0, 0.1):
        scaled = F.softmax(torch.log(torch.tensor(ham_metrics['probabilities']) + 1e-10) / t, dim=1).numpy()
        ece = compute_ece(scaled, ham_metrics['labels'])
        if ece < best_ece:
            best_ece, best_t = ece, t
    print(f"Optimal temperature: {best_t:.1f}, ECE after: {best_ece:.4f}")


# ============================================================
# SECTION 10: SAVE ALL OUTPUTS
# ============================================================
def save_final_outputs(ham_metrics, isic_metrics, model):
    print("\n" + "="*60)
    print("SECTION 10: FINAL OUTPUTS")
    print("="*60)

    summary = {
        'Model': BACKBONE,
        'HAM10000_Accuracy': float(ham_metrics['accuracy']),
        'HAM10000_Balanced_Accuracy': float(ham_metrics['balanced_accuracy']),
        'HAM10000_Macro_F1': float(ham_metrics['macro_f1']),
        'HAM10000_Weighted_F1': float(ham_metrics['weighted_f1']),
        'HAM10000_Macro_AUC': float(ham_metrics['macro_auc']),
        'Num_Params': sum(p.numel() for p in model.parameters()),
        'Image_Size': IMG_SIZE,
        'Seed': SEED,
        'K_Folds': N_FOLDS,
    }
    if isic_metrics:
        summary.update({
            'ISIC2019_Accuracy': float(isic_metrics['accuracy']),
            'ISIC2019_Balanced_Accuracy': float(isic_metrics['balanced_accuracy']),
            'ISIC2019_Macro_F1': float(isic_metrics['macro_f1']),
            'ISIC2019_Macro_AUC': float(isic_metrics['macro_auc']),
        })

    with open(OUTPUT_DIR / 'final_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    # LaTeX table
    results_df = pd.read_csv(OUTPUT_DIR / 'results_table.csv')
    latex = results_df.to_latex(index=False, escape=True)
    with open(OUTPUT_DIR / 'results_table.tex', 'w') as f:
        f.write(latex)

    print("\nAll outputs saved to ./outputs/")
    print("\nGenerated files:")
    for f in sorted(OUTPUT_DIR.glob('*')):
        print(f"  {f.name} ({f.stat().st_size / 1024:.0f} KB)")

    for k, v in summary.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    print("\n" + "="*60)
    print("PIPELINE COMPLETE!")
    print("="*60)


# ============================================================
# MAIN
# ============================================================
if __name__ == '__main__':
    start_time = time.time()

    # 1. Load data
    df_train, df_val, df_test, df_trainval, df_isic = load_data()
    ham_meta = pd.concat([df_train, df_val, df_test], ignore_index=True)

    # 2. EDA
    run_eda(df_train, df_val, df_test, ham_meta)

    # 3. Distribution analysis
    run_distribution_analysis(df_train, df_test, df_isic)

    # 4-6. Training
    final_model, fold_results = run_training(df_trainval, df_val, df_test, df_isic)

    # 7. Evaluation
    ham_metrics, isic_metrics = run_evaluation(final_model, df_test, df_isic)

    # 8. XAI
    all_explanations, xai_methods = run_xai(final_model, df_test, ham_metrics)

    # 9. Robustness
    run_robustness(final_model, ham_metrics, isic_metrics, df_test)

    # 10. Save
    save_final_outputs(ham_metrics, isic_metrics, final_model)

    elapsed = time.time() - start_time
    print(f"\nTotal runtime: {elapsed/60:.1f} minutes")
