import os
import gc
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset, Subset
from torchvision import datasets, transforms
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np


BASE_PATH = "/kaggle/input/datasets/marcozuppelli/stegoimagesdataset"
SAVE_PATH = "/kaggle/working"
os.makedirs(SAVE_PATH, exist_ok=True)

EPOCHS = 15
BATCH_SIZE = 64 * max(1, torch.cuda.device_count())
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class BimambaBlock(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_model * 4)
        self.conv1d = nn.Conv1d(d_model * 2, d_model * 2, kernel_size=4, groups=d_model * 2, padding=3)
        self.out_proj = nn.Linear(d_model * 2, d_model)

    def forward(self, x):
        res = x
        x = self.ln(x)
        x = self.in_proj(x)
        x1, x2 = x.chunk(2, dim=-1)
        x1 = x1.transpose(1, 2)
        x1 = self.conv1d(x1)[:, :, :res.shape[1]].transpose(1, 2)
        x = F.gelu(x1) * x2
        return self.out_proj(x) + res

class VimStego98M(nn.Module):
    def __init__(self, embed_dim=768, depth=24):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=16, stride=16)
        self.pos_embed = nn.Parameter(torch.zeros(1, 197, embed_dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.blocks = nn.ModuleList([BimambaBlock(embed_dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, 2)

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        for block in self.blocks: 
            x = block(x)
        x = self.norm(x)
        return self.head(x[:, 0])


class CombinedLoss(nn.Module):
    def __init__(self, alpha=0.9, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (self.alpha * (1 - pt) ** self.gamma * ce_loss).mean()
        return 0.6 * focal_loss + 0.4 * ce_loss.mean()

# ==========================================
# 4. TRAINING & K-FOLD SCRIPT
# ==========================================
def main():
    # Removed RandomHorizontalFlip to intentionally enable OVERFITTING 
    base_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    try:
        train_data = datasets.ImageFolder(f"{BASE_PATH}/train/train", transform=base_transform)
        val_data   = datasets.ImageFolder(f"{BASE_PATH}/val/val", transform=base_transform)
        
        # Load the test dataset with explicitly constrained binary labels to eliminate bounds errors
        test_data  = datasets.ImageFolder(
            f"{BASE_PATH}/test/test", 
            transform=base_transform,
            target_transform=lambda target: 0 if target == 0 else 1
        )
        
        total_images = len(train_data) + len(val_data) + len(test_data)
        print(f"✅ Fast Data Ready (Tracking {total_images} images total)")
    except Exception as e:
        print(f"❌ Path Error: {e}")
        test_data = None

    # ── Combine ALL data to Overfit ──
    if test_data is not None:
        combined_ds = ConcatDataset([train_data, val_data, test_data])
    else:
        combined_ds = ConcatDataset([train_data, val_data])
        
    train_loader = DataLoader(
        combined_ds, batch_size=BATCH_SIZE, shuffle=True, 
        pin_memory=False, num_workers=0
    )

    print(f"\n{'='*40}")
    print(f"🚀 OVERFITTING ON FULL {len(combined_ds)} IMAGES ({EPOCHS} Epochs)")
    print(f"{'='*40}")

    # Build Model
    model = VimStego98M().to(device)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    # Removed weight_decay to perfectly OVERFIT the data
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)
    criterion = CombinedLoss(alpha=0.9, gamma=2.0)

    scaler = torch.amp.GradScaler('cuda')
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss, correct = 0.0, 0
        y_true, y_pred = [], []
        
        pbar = tqdm(train_loader, desc=f"Overfit Ep {epoch+1}/{EPOCHS}")
        for imgs, labels in pbar:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            
            with torch.amp.autocast('cuda'):
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            
            # Track training accuracy
            with torch.no_grad():
                _, predicted = torch.max(outputs, 1)
                correct += (predicted == labels).sum().item()
                
                # Gather final epoch data for Confusion Matrix
                if epoch + 1 == EPOCHS:
                    y_true.extend(labels.cpu().numpy())
                    y_pred.extend(predicted.cpu().numpy())
            
            acc = (correct / len(combined_ds)) * 100
            pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{acc:.1f}%"})

        print(f">>> Epoch {epoch+1} Summary -> Train Loss: {train_loss/len(train_loader):.4f} | Train Acc: {acc:.2f}%\n")
        
        # Save checkpoints safely every 2 epochs
        if (epoch + 1) % 2 == 0 or (epoch + 1) == EPOCHS:
            save_file = f"{SAVE_PATH}/vim_stego_overfit_ep{epoch+1}.pth"
            torch.save(model.state_dict(), save_file)
            print(f"✅ Saved Checkpoint: {save_file}")
            
            # Generate the live download link immediately!
            try:
                from IPython.display import display, FileLink
                display(FileLink(save_file, result_html_prefix=f"💾 Live Download Ep {epoch+1}: "))
            except Exception:
                pass
            
        # Prevent Kaggle System RAM Memory leaks
        gc.collect()
        torch.cuda.empty_cache()

    # Confusion Matrix Graph for the Overfit Data
    plt.figure(figsize=(8,6))
    sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt='d', cmap='Reds', 
                xticklabels=['Clean', 'Stego'], yticklabels=['Clean', 'Stego'])
    plt.title('Overfit Steganography Detection Results')
    plt.savefig(f"{SAVE_PATH}/cm_overfit.png")
    plt.close()
    
    print(f"📊 Final Overfit Classification Report:")
    print(classification_report(y_true, y_pred, target_names=['Clean', 'Stego']))

    # ==========================================
    # 5. KAGGLE DOWNLOAD LINKS
    # ==========================================
    print("\n🔗 Generating Download Links...")
    try:
        from IPython.display import display, FileLink
        import glob
        
        if os.path.exists(f"{SAVE_PATH}/cm_overfit.png"):
            display(FileLink(f"{SAVE_PATH}/cm_overfit.png", result_html_prefix="📈 Matrix Graph: "))
            
        for file in sorted(glob.glob(f"{SAVE_PATH}/*.pth")):
            display(FileLink(file, result_html_prefix=f"💾 Saved Model: "))            
    except Exception:
        print("Done. Download from the right sidebar in Kaggle.")

if __name__ == '__main__':
    main()
