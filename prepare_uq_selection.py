"""
UQ Longitudinal Dataset — Smart Subset Selection
=================================================
Reads the tile Excel files and builds a target list of ~2,000 dermoscopic
image filenames to use for timeframe training. Strategy:

  Priority 1 — ALL visits of every histopathology-confirmed malignant lesion
               (melanoma, BCC, SCC) — real progression ground truth
  Priority 2 — ALL visits of every biopsied benign lesion — confirmed stable
  Priority 3 — First + last visit only of a random 500 unbiopsied benign
               lesions — stable baseline variety

After extraction, run this script with --copy to move only the selected
images into data/uq_longitudinal/selected/

Usage:
  # Step 1 — generate target list (run now, before image extraction)
  python prepare_uq_selection.py

  # Step 2 — after extraction finishes, copy selected images
  python prepare_uq_selection.py --copy --source "D:/path/to/extracted/dermoscopic/folder"
"""

import argparse, re, shutil, os
from pathlib import Path
import pandas as pd
import numpy as np

# ── paths ──────────────────────────────────────────────────────────────────
GENERAL_XLSX  = Path(r"D:\New folder\866990d01449152d_NIMARE-A11453_A11453\data\Tile Images\General Tile images with link to dermoscopic images.xlsx")
HIGHRISK_XLSX = Path(r"D:\New folder\866990d01449152d_NIMARE-A11453_A11453\data\Tile Images\HighRisk Tile images with link to dermoscopic images.xlsx")
PARTICIPANT_XLSX = Path(r"D:\New folder\866990d01449152d_NIMARE-A11453_A11453\data\Participant's Metadata.xlsx")

OUT_DIR      = Path("data/uq_longitudinal")
SELECTED_DIR = OUT_DIR / "selected"
TARGET_CSV   = OUT_DIR / "target_images.csv"
META_CSV     = OUT_DIR / "uq_metadata.csv"

BENIGN_SAMPLE_N = 500   # unbiopsied benign lesions to sample (first+last visit)
SEED            = 42

MALIGNANT_KEYWORDS = ['melanoma', 'basal cell', 'bcc', 'squamous', 'scc',
                      'malignant', 'carcinoma', 'lentigo maligna']


# ── helpers ────────────────────────────────────────────────────────────────
def parse_visit_number(participant_visit: str) -> int:
    """Extract integer visit number from 'General1_visit3' → 3."""
    m = re.search(r'visit(\d+)', str(participant_visit), re.IGNORECASE)
    return int(m.group(1)) if m else 0


def is_malignant(diagnosis: str) -> bool:
    if pd.isna(diagnosis):
        return False
    d = str(diagnosis).lower()
    return any(kw in d for kw in MALIGNANT_KEYWORDS)


def normalise_histo(val) -> str:
    """Normalise Yes/YES/yes → 'yes', everything else → 'no'."""
    return 'yes' if str(val).strip().lower() in ('yes', 'true', '1') else 'no'


def parse_derm_id(derm_id: str):
    """
    Parse 'General1_Lesion3_visit2.jpg' into
    (participant='General1', lesion='Lesion3', visit=2, filename='General1_Lesion3_visit2.jpg')
    Returns None if unparseable.
    """
    s = str(derm_id).strip()
    fname = Path(s).name  # drop any path prefix
    stem  = Path(fname).stem
    parts = stem.split('_')
    if len(parts) < 3:
        return None
    m = re.search(r'visit(\d+)', stem, re.IGNORECASE)
    if not m:
        return None
    visit = int(m.group(1))
    # participant = everything before the first 'Lesion' or 'lesion'
    lesion_match = re.search(r'(_[Ll]esion\d+)', stem)
    if not lesion_match:
        return None
    participant = stem[:lesion_match.start()]
    lesion_id   = lesion_match.group(1).lstrip('_')
    return {'participant': participant, 'lesion': lesion_id,
            'visit': visit, 'filename': fname}


# ── main build ─────────────────────────────────────────────────────────────
def build_target_list():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading Excel files (may take a minute)…")
    gen  = pd.read_excel(GENERAL_XLSX,  engine='openpyxl')
    high = pd.read_excel(HIGHRISK_XLSX, engine='openpyxl')

    # Normalise column names
    gen.columns  = [c.strip() for c in gen.columns]
    high.columns = [c.strip() for c in high.columns]

    # Rename verbose column to short standard names
    derm_col_gen  = [c for c in gen.columns  if 'Dermoscopic' in c][0]
    derm_col_high = [c for c in high.columns if 'Dermoscopic' in c][0]
    gen  = gen.rename(columns={derm_col_gen:  'derm_image_id'})
    high = high.rename(columns={derm_col_high: 'derm_image_id'})

    # Add source tag and normalise histo result
    gen['source']        = 'General'
    high['source']       = 'HighRisk'
    gen['histo_yn']      = gen['Histopathologic_Result'].apply(normalise_histo)
    high['histo_yn']     = high['Histopathologic_Result'].apply(normalise_histo)

    # Merge
    shared = ['Uniqie_ID', 'Participant_visit', 'Lesion_Exact_Location',
              'Lesion_Simple_Location', 'Diagnosis', 'histo_yn',
              'derm_image_id', 'source']
    # Add next-visit link columns that exist in both
    for i in range(1, 5):
        col = f'Corresponding_LesionID_for_next_{i}_visit'
        if col in gen.columns:  shared.append(col)
    df = pd.concat([gen[shared], high[[c for c in shared if c in high.columns]]],
                   ignore_index=True)

    print(f"Combined tile rows: {len(df):,}")

    # Drop rows with no dermoscopic image
    df = df[df['derm_image_id'].notna() & (df['derm_image_id'] != '')].copy()

    # Parse visit number and lesion key
    df['visit_num']  = df['Participant_visit'].apply(parse_visit_number)
    parsed           = df['derm_image_id'].apply(parse_derm_id)
    df['p_id']       = parsed.apply(lambda x: x['participant'] if x else None)
    df['lesion_key'] = parsed.apply(lambda x: f"{x['participant']}_{x['lesion']}" if x else None)
    df['filename']   = parsed.apply(lambda x: x['filename'] if x else None)

    df = df[df['filename'].notna()].copy()

    # Deduplicate — one row per unique dermoscopic image
    df = df.sort_values('visit_num').drop_duplicates(subset='filename', keep='first')
    print(f"Unique dermoscopic images: {len(df):,}")

    # ── tag malignancy ──────────────────────────────────────────────────────
    df['is_malignant'] = df['Diagnosis'].apply(is_malignant)
    df['is_biopsied']  = df['histo_yn'] == 'yes'

    print(f"\nDiagnosis breakdown:")
    print(f"  Malignant (any): {df['is_malignant'].sum():,}")
    print(f"  Biopsied:        {df['is_biopsied'].sum():,}")
    print(f"  Benign:          {(~df['is_malignant']).sum():,}")

    selected_rows = []

    # ── Priority 1: ALL visits of confirmed malignant lesions ───────────────
    malignant_lesions = df[df['is_malignant']]['lesion_key'].dropna().unique()
    p1 = df[df['lesion_key'].isin(malignant_lesions)].copy()
    p1['priority'] = 1
    p1['reason']   = 'confirmed_malignant'
    selected_rows.append(p1)
    print(f"\nPriority 1 — confirmed malignant lesions: {len(malignant_lesions)} lesions, "
          f"{len(p1)} dermoscopic images")

    # ── Priority 2: ALL visits of biopsied-benign lesions ──────────────────
    biopsied_benign_lesions = df[df['is_biopsied'] & ~df['is_malignant']]['lesion_key'].dropna().unique()
    p2 = df[df['lesion_key'].isin(biopsied_benign_lesions)].copy()
    p2['priority'] = 2
    p2['reason']   = 'biopsied_benign'
    selected_rows.append(p2)
    print(f"Priority 2 — biopsied benign lesions: {len(biopsied_benign_lesions)} lesions, "
          f"{len(p2)} dermoscopic images")

    # ── Priority 3: first+last visit of random unbiopsied benign lesions ───
    already_selected = set(p1['lesion_key'].tolist()) | set(p2['lesion_key'].tolist())
    unbiopsied_benign = df[~df['is_malignant'] & ~df['is_biopsied'] &
                           ~df['lesion_key'].isin(already_selected) &
                           df['lesion_key'].notna()]

    # Group by lesion, keep only first and last visit
    rng = np.random.default_rng(SEED)
    unique_lesions = unbiopsied_benign['lesion_key'].unique()
    sampled_lesions = rng.choice(unique_lesions,
                                 size=min(BENIGN_SAMPLE_N, len(unique_lesions)),
                                 replace=False)

    p3_rows = []
    for lk in sampled_lesions:
        group = unbiopsied_benign[unbiopsied_benign['lesion_key'] == lk].sort_values('visit_num')
        if len(group) == 1:
            p3_rows.append(group.iloc[[0]])
        else:
            p3_rows.append(group.iloc[[0, -1]])  # first and last visit

    if p3_rows:
        p3 = pd.concat(p3_rows, ignore_index=True)
        p3['priority'] = 3
        p3['reason']   = 'benign_sample_first_last'
        selected_rows.append(p3)
        print(f"Priority 3 — benign sample (first+last): {len(sampled_lesions)} lesions, "
              f"{len(p3)} dermoscopic images")

    # ── Combine and build timeframe labels ─────────────────────────────────
    target = pd.concat(selected_rows, ignore_index=True).drop_duplicates(subset='filename')

    # months_elapsed: visit 1 = 0 months, visit 2 = 6 months, etc.
    # Anchored to FIRST visit of that lesion
    first_visit = (target.groupby('lesion_key')['visit_num']
                          .transform('min'))
    target['months_elapsed'] = (target['visit_num'] - first_visit) * 6

    # Malignant lesions: duration_target = months from first appearance to last known visit
    last_visit = target.groupby('lesion_key')['visit_num'].transform('max')
    target['total_span_months'] = (last_visit - first_visit) * 6

    print(f"\n{'='*55}")
    print(f"TOTAL SELECTED: {len(target):,} dermoscopic images")
    print(f"  Unique lesions:    {target['lesion_key'].nunique():,}")
    print(f"  Malignant images:  {(target['priority']==1).sum():,}")
    print(f"  Biopsied benign:   {(target['priority']==2).sum():,}")
    print(f"  Unbiopsied benign: {(target['priority']==3).sum():,}")
    print(f"  Months range:      0 – {target['months_elapsed'].max()} months")
    print(f"{'='*55}")

    # Save target list
    out_cols = ['filename', 'lesion_key', 'p_id', 'visit_num', 'months_elapsed',
                'total_span_months', 'Diagnosis', 'is_malignant', 'is_biopsied',
                'priority', 'reason', 'Lesion_Simple_Location', 'source']
    target[[c for c in out_cols if c in target.columns]].to_csv(TARGET_CSV, index=False)
    print(f"\nSaved target list → {TARGET_CSV}")
    print(f"Ready for --copy step once images are extracted.")
    return target


# ── copy step ──────────────────────────────────────────────────────────────
def copy_selected(source_root: str):
    """
    Walk source_root recursively, copy every file whose name appears in
    target_images.csv into data/uq_longitudinal/selected/.
    """
    if not TARGET_CSV.exists():
        print("Run without --copy first to generate the target list.")
        return

    SELECTED_DIR.mkdir(parents=True, exist_ok=True)
    target = pd.read_csv(TARGET_CSV)
    target_set = set(target['filename'].str.lower().tolist())

    print(f"Looking for {len(target_set):,} images under: {source_root}")
    found, skipped = 0, 0

    for root, dirs, files in os.walk(source_root):
        for fname in files:
            if fname.lower() in target_set:
                src  = Path(root) / fname
                dest = SELECTED_DIR / fname
                if not dest.exists():
                    shutil.copy2(src, dest)
                found += 1
                if found % 100 == 0:
                    print(f"  Copied {found}/{len(target_set)}…", end='\r')
            else:
                skipped += 1

    print(f"\nDone. Copied {found} images to {SELECTED_DIR}")
    missing = len(target_set) - found
    if missing:
        print(f"Warning: {missing} target images not found in source folder.")

    # Update metadata with actual file paths
    target['image_path'] = target['filename'].apply(
        lambda f: str(SELECTED_DIR / f) if (SELECTED_DIR / f).exists() else None)
    target.to_csv(META_CSV, index=False)
    print(f"Updated metadata with paths → {META_CSV}")


# ── entry point ────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--copy', action='store_true',
                        help='Copy selected images (run after extraction)')
    parser.add_argument('--source', type=str, default='',
                        help='Root folder of extracted UQ dermoscopic images')
    args = parser.parse_args()

    if args.copy:
        if not args.source:
            print("Provide --source path to extracted images folder.")
        else:
            copy_selected(args.source)
    else:
        build_target_list()
