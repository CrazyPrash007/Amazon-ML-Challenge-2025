# DGX-ready: Standalone Image Model Training Pipeline (SUBSET VERSION)
# - Trains on a smaller subset of images to avoid disk quota errors.
# - Saves out-of-fold (OOF) and test predictions for later ensembling.

# ---------------------------------------------------------
# IMPORTS
# ---------------------------------------------------------
import os
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# Deep Learning
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.models as models
from PIL import Image

# Import the provided image downloader
try:
    from utils import download_images
    USE_UTILS = True
    print("utils.py imported successfully.")
except ImportError:
    USE_UTILS = False
    print("Warning: Could not import from utils.py. Image downloading will be skipped.")

# ---------------------------------------------------------
# HELPERS & CONFIGURATION
# ---------------------------------------------------------
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
NUM_WORKERS = 16
print(f"Using device: {DEVICE}")

def smape(true, pred, eps=1e-9):
    num = np.abs(pred - true)
    den = (np.abs(true) + np.abs(pred)) / 2.0 + eps
    return 100.0 * np.mean(num / den)

def safe_expm1(x):
    y = np.expm1(x)
    return np.where((np.isnan(y)) | (y <= 0), 0.01, y)

# ---------------------------------------------------------
# 1) DATA LOADING
# ---------------------------------------------------------
print("Loading data...")
try:
    train = pd.read_csv('train.csv')
    test = pd.read_csv('test.csv')
except FileNotFoundError as e:
    print(f"Error: {e}. Make sure train.csv and test.csv are in the same folder.")
    exit()

train['log_price'] = np.log1p(train['price'])

# ---------------------------------------------------------
# 2) IMAGE DOWNLOADING & PATH MAPPING
# ---------------------------------------------------------
print("\nPreparing for image model...")
IMAGE_DIR = "images"
os.makedirs(IMAGE_DIR, exist_ok=True)

if USE_UTILS:
    print("Preparing to download a subset of images...")
    all_df = pd.concat([train[['sample_id', 'image_link']], test[['sample_id', 'image_link']]])
    all_df = all_df.dropna(subset=['image_link']).drop_duplicates(subset=['image_link'])

    # --- MODIFIED: Reduce the number of images to download ---
    # We will only use the first 50,000 images to save space.
    all_df = all_df.head(50000)
    print(f"WARNING: Training on a reduced subset of {len(all_df)} images to save space.")
    # ----------------------------------------------------------

    download_images(image_links=all_df['image_link'].tolist(), download_folder=IMAGE_DIR)

def get_image_path_from_link(link):
    if not isinstance(link, str): return np.nan
    filename = Path(link).name
    path = os.path.join(IMAGE_DIR, filename)
    return path if os.path.exists(path) else np.nan

train['image_path'] = train['image_link'].apply(get_image_path_from_link)
test['image_path'] = test['image_link'].apply(get_image_path_from_link)

train_img_df = train[train['image_path'].notna()].reset_index(drop=True)
print(f"Train images available: {len(train_img_df)} / {len(train)}")

# ---------------------------------------------------------
# 3) PYTORCH COMPONENTS (DATASET & MODEL)
# ---------------------------------------------------------
IMG_SIZE = 256
img_transform_train = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)), T.RandomHorizontalFlip(),
    T.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    T.ToTensor(), T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
img_transform_val = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class ImageDataset(Dataset):
    def _init_(self, df, is_train=True, transform=None):
        self.df, self.is_train, self.transform = df, is_train, transform
    def _len_(self): return len(self.df)
    def _getitem_(self, idx):
        row = self.df.iloc[idx]
        path = row['image_path']
        img = Image.open(path).convert('RGB') if pd.notna(path) else Image.new('RGB', (IMG_SIZE, IMG_SIZE), color='black')
        if self.transform: img = self.transform(img)
        if self.is_train: return img, torch.tensor(row['log_price'], dtype=torch.float32)
        return img

class ImageRegressor(nn.Module):
    def _init_(self):
        super()._init_()
        self.backbone = models.efficientnet_b0(weights='DEFAULT')
        in_feat = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()
        self.head = nn.Sequential(nn.Linear(in_feat, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1))
        for p in self.backbone.parameters(): p.requires_grad = False
    def forward(self, x):
        return self.head(self.backbone(x)).squeeze(1)

# ---------------------------------------------------------
# 4) K-FOLD TRAINING
# ---------------------------------------------------------
from sklearn.model_selection import KFold
kf = KFold(n_splits=5, shuffle=True, random_state=42)

img_oof_log = np.zeros(len(train_img_df))
img_test_preds = np.zeros((len(test), 5))
IMG_EPOCHS, IMG_BATCH = 6, 64

for fold, (tr_idx, va_idx) in enumerate(kf.split(train_img_df)):
    print(f"\n--- Image Model Fold {fold+1}/5 ---")
    tr_ds = ImageDataset(train_img_df.iloc[tr_idx], transform=img_transform_train)
    va_ds = ImageDataset(train_img_df.iloc[va_idx], transform=img_transform_val)
    tr_loader = DataLoader(tr_ds, batch_size=IMG_BATCH, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=IMG_BATCH*2, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    
    model = ImageRegressor().to(DEVICE)
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
    criterion = nn.L1Loss()
    
    for ep in range(IMG_EPOCHS):
        model.train()
        pbar = tqdm(tr_loader, desc=f"Epoch {ep+1}/{IMG_EPOCHS}")
        for imgs, ys in pbar:
            opt.zero_grad()
            preds = model(imgs.to(DEVICE))
            loss = criterion(preds, ys.to(DEVICE))
            loss.backward()
            opt.step()
            pbar.set_postfix(loss=f'{loss.item():.4f}')
    
    model.eval()
    with torch.no_grad():
        val_preds = []
        for imgs, _ in va_loader:
            p = model(imgs.to(DEVICE)).cpu().numpy()
            val_preds.append(p)
        img_oof_log[va_idx] = np.concatenate(val_preds)
        
        test_ds = ImageDataset(test, is_train=False, transform=img_transform_val)
        test_loader = DataLoader(test_ds, batch_size=IMG_BATCH*2, shuffle=False)
        fold_test_preds = []
        for imgs in test_loader:
            p = model(imgs.to(DEVICE)).cpu().numpy()
            fold_test_preds.append(p)
        img_test_preds[:, fold] = np.concatenate(fold_test_preds)

# ---------------------------------------------------------
# 5) SAVE PREDICTIONS
# ---------------------------------------------------------
print("\nSaving image model predictions...")
oof_df = pd.DataFrame({'sample_id': train_img_df['sample_id'], 'image_oof_log_price': img_oof_log})
oof_df.to_csv('image_oof_preds.csv', index=False)
print("Saved out-of-fold predictions to 'image_oof_preds.csv'")

test_preds_df = pd.DataFrame({'sample_id': test['sample_id'], 'image_test_log_price': img_test_preds.mean(axis=1)})
test_preds_df.to_csv('image_test_preds.csv', index=False)
print("Saved test predictions to 'image_test_preds.csv'")

img_oof_price = safe_expm1(img_oof_log)
if len(img_oof_price) > 0:
    cv_score = smape(train_img_df['price'], img_oof_price)
    print(f"\nImage Model CV SMAPE (on items with images): {cv_score:.4f}%")