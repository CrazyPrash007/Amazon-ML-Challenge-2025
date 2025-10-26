 # DGX-ready: Dual-Model (Text + Image) Pricing Pipeline
# - Assumes train.csv, test.csv, and utils.py are in the same folder.
# - Produces test_out.csv in the same folder.

# ---------------------------------------------------------
# IMPORTS
# ---------------------------------------------------------
import os
import re
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

# ML
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import KFold
import lightgbm as lgb

# Deep Learning
from sentence_transformers import SentenceTransformer
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.models as models
from PIL import Image

# --- MODIFIED: Import utils.py directly ---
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
# --- MODIFIED: Configuration for DGX ---
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
NUM_WORKERS = 16  # Use more CPU cores for data loading
print(f"Using device: {DEVICE}")

def smape(true, pred, eps=1e-9):
    num = np.abs(pred - true)
    den = (np.abs(true) + np.abs(pred)) / 2.0 + eps
    return 100.0 * np.mean(num / den)

def extract_ipq(text):
    if not isinstance(text, str): return np.nan
    m = re.findall(r'(\d+(?:\.\d+)?)\s*(?:pack|pcs|count|ctn|pk)', text, flags=re.I)
    if m:
        try:
            v = float(m[0])
            return v if v > 0 else 1.0
        except:
            return 1.0
    return 1.0

def clean_text(x):
    x = str(x).replace('\n', ' ').replace('\r', ' ')
    x = re.sub(r'[^0-9a-zA-Z%.,()/-]+', ' ', x)
    return x.strip().lower()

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

# ---------------------------------------------------------
# 2) FEATURE EXTRACTION (TEXT)
# ---------------------------------------------------------
print("Extracting text features...")
for df in [train, test]:
    df['catalog_content'] = df['catalog_content'].fillna('').astype(str)
    df['clean_text'] = df['catalog_content'].apply(clean_text)
    df['num_chars'] = df['clean_text'].str.len()
    df['num_words'] = df['clean_text'].str.split().str.len()
    df['ipq'] = df['catalog_content'].apply(extract_ipq).fillna(1.0)
train['log_price'] = np.log1p(train['price'])
tab_cols = ['num_chars', 'num_words', 'ipq']

# ---------------------------------------------------------
# 4) STRONG TEXT MODEL: SENTENCETRANSFORMER + MLP
# ---------------------------------------------------------
print("\nExtracting SentenceTransformer embeddings...")
sbert_model = SentenceTransformer('all-MiniLM-L6-v2', device=DEVICE)
train_embs = sbert_model.encode(train['clean_text'].tolist(), batch_size=256, show_progress_bar=True)
test_embs = sbert_model.encode(test['clean_text'].tolist(), batch_size=256, show_progress_bar=True)

class TextDataset(Dataset):
    def _init_(self, embs, tab, targets=None):
        self.embs, self.tab, self.targets = embs.astype(np.float32), tab.astype(np.float32), targets
    def _len_(self): return len(self.embs)
    def _getitem_(self, idx):
        if self.targets is None: return self.embs[idx], self.tab[idx]
        return self.embs[idx], self.tab[idx], self.targets[idx]

class TextRegressor(nn.Module):
    def _init_(self, emb_dim, tab_dim):
        super()._init_()
        self.net = nn.Sequential(
            nn.Linear(emb_dim + tab_dim, 512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 1)
        )
    def forward(self, x_emb, x_tab):
        return self.net(torch.cat([x_emb, x_tab], dim=1)).squeeze(1)

text_oof_log = np.zeros(len(train))
text_test_preds = np.zeros((len(test), 5))
kf = KFold(n_splits=5, shuffle=True, random_state=42)
EPOCHS, BATCH_SIZE = 8, 128

for fold, (tr_idx, va_idx) in enumerate(kf.split(train)):
    print(f"\n--- Text MLP Fold {fold+1}/5 ---")
    tr_ds = TextDataset(train_embs[tr_idx], train[tab_cols].iloc[tr_idx].values, train['log_price'].iloc[tr_idx].values.astype(np.float32))
    va_ds = TextDataset(train_embs[va_idx], train[tab_cols].iloc[va_idx].values, train['log_price'].iloc[va_idx].values.astype(np.float32))
    tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=BATCH_SIZE * 2, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    model = TextRegressor(train_embs.shape[1], len(tab_cols)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    criterion = nn.L1Loss()
    
    for ep in range(EPOCHS):
        model.train()
        # --- MODIFIED: Added tqdm progress bar ---
        pbar = tqdm(tr_loader, desc=f"Epoch {ep+1}/{EPOCHS}")
        for emb_batch, tab_batch, y_batch in pbar:
            opt.zero_grad()
            preds = model(emb_batch.to(DEVICE), tab_batch.to(DEVICE))
            loss = criterion(preds, y_batch.to(DEVICE))
            loss.backward()
            opt.step()
            pbar.set_postfix(loss=f'{loss.item():.4f}')

    # Inference
    model.eval()
    with torch.no_grad():
        val_preds = []
        for emb_batch, tab_batch, _ in va_loader:
            p = model(emb_batch.to(DEVICE), tab_batch.to(DEVICE)).cpu().numpy()
            val_preds.append(p)
        text_oof_log[va_idx] = np.concatenate(val_preds)
        
        test_ds = TextDataset(test_embs, test[tab_cols].values)
        test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE * 2, shuffle=False)
        fold_test_preds = []
        for emb_batch, tab_batch in test_loader:
            p = model(emb_batch.to(DEVICE), tab_batch.to(DEVICE)).cpu().numpy()
            fold_test_preds.append(p)
        text_test_preds[:, fold] = np.concatenate(fold_test_preds)

text_oof_price = safe_expm1(text_oof_log)
text_test_price = safe_expm1(text_test_preds.mean(axis=1))
print(f"Text MLP CV SMAPE: {smape(train['price'], text_oof_price):.4f}%")
test['price_text_emb'] = text_test_price

# ---------------------------------------------------------
# 5) IMAGE MODEL: EFFICIENTNET REGRESSION
# ---------------------------------------------------------
print("\nPreparing for image model...")
os.makedirs("images", exist_ok=True)
if USE_UTILS:
    print("Downloading images (can be slow)...")
    all_df = pd.concat([train[['sample_id', 'image_link']], test[['sample_id', 'image_link']]])
    to_download = all_df.dropna(subset=['image_link'])
    download_images(to_download['image_link'].tolist(), save_dir="images/", prefix_map=to_download['sample_id'].tolist())

def get_image_path(sid):
    p = f"images/{sid}.jpg"
    return p if os.path.exists(p) else np.nan

train['image_path'] = train['sample_id'].apply(get_image_path)
test['image_path'] = test['sample_id'].apply(get_image_path)
train_img_df = train[train['image_path'].notna()].reset_index(drop=True)
print(f"Train images available: {len(train_img_df)}/{len(train)}")

IMG_SIZE = 256
img_transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)), T.RandomHorizontalFlip(),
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
        img = Image.open(row['image_path']).convert('RGB')
        if self.transform: img = self.transform(img)
        if self.is_train: return img, torch.tensor(row['log_price'], dtype=torch.float32)
        return img

# --- MODIFIED: Using EfficientNet-B0 ---
class ImageRegressor(nn.Module):
    def _init_(self):
        super()._init_()
        self.backbone = models.efficientnet_b0(weights='DEFAULT')
        in_feat = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()
        self.head = nn.Sequential(nn.Linear(in_feat, 128), nn.ReLU(), nn.Linear(128, 1))
        for p in self.backbone.parameters(): p.requires_grad = False
    def forward(self, x):
        return self.head(self.backbone(x)).squeeze(1)

img_oof_log = np.zeros(len(train_img_df))
img_test_preds = np.zeros((len(test), 5))
IMG_EPOCHS, IMG_BATCH = 6, 64

for fold, (tr_idx, va_idx) in enumerate(kf.split(train_img_df)):
    print(f"\n--- Image Model Fold {fold+1}/5 ---")
    tr_ds = ImageDataset(train_img_df.iloc[tr_idx], transform=img_transform)
    va_ds = ImageDataset(train_img_df.iloc[va_idx], transform=img_transform_val)
    tr_loader = DataLoader(tr_ds, batch_size=IMG_BATCH, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=IMG_BATCH*2, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    
    model = ImageRegressor().to(DEVICE)
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
    
    for ep in range(IMG_EPOCHS):
        model.train()
        # --- MODIFIED: Added tqdm progress bar ---
        pbar = tqdm(tr_loader, desc=f"Epoch {ep+1}/{IMG_EPOCHS}")
        for imgs, ys in pbar:
            opt.zero_grad()
            preds = model(imgs.to(DEVICE))
            loss = nn.L1Loss()(preds, ys.to(DEVICE))
            loss.backward()
            opt.step()
            pbar.set_postfix(loss=f'{loss.item():.4f}')
    
    # Inference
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

img_oof_price = safe_expm1(img_oof_log)
img_test_price = safe_expm1(img_test_preds.mean(axis=1))
print(f"Image Model CV SMAPE (on items with images): {smape(train_img_df['price'], img_oof_price):.4f}%")
test['price_image'] = img_test_price

# ---------------------------------------------------------
# 6) ENSEMBLE & SUBMISSION
# ---------------------------------------------------------
print("\nEnsembling predictions and creating submission file...")
# Combine with a 60/40 weighted average, falling back to just text if no image
test['final_price'] = 0.6 * test['price_text_emb'] + 0.4 * test['price_image']
test['final_price'] = test['final_price'].fillna(test['price_text_emb']) # Fallback
test['final_price'] = np.where(test['final_price'] <= 0, 0.01, test['final_price'])

submission = test[['sample_id', 'final_price']].rename(columns={'final_price': 'price'})
submission.to_csv('test_out.csv', index=False)

print("\nFinished! Submission file 'test_out.csv' has been created.")


