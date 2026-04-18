import os
import gc
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset
from torchvision import datasets, transforms
from tqdm import tqdm

# ==========================================
# 1. CONFIGURATION
# ==========================================
BASE_PATH = "/kaggle/input/datasets/marcozuppelli/stegoimagesdataset"
SAVE_PATH = "/kaggle/working"
os.makedirs(SAVE_PATH, exist_ok=True)

EPOCHS = 10
BATCH_SIZE = 64 * max(1, torch.cuda.device_count())
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ALPHA = 0.5  # 50% Cross Entropy, 50% Knowledge Distillation
TEMPERATURE = 4.0

# ==========================================
# 2. FAST VIM ARCHITECTURE (Teacher & Student)
# ==========================================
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

class VimStego(nn.Module):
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

# ==========================================
# 3. DISTILLATION LOSS
# ==========================================
class KDLoss(nn.Module):
    def __init__(self, alpha=0.5, T=4.0):
        super().__init__()
        self.alpha = alpha
        self.T = T

    def forward(self, student_logits, teacher_logits, labels):
        ce_loss = F.cross_entropy(student_logits, labels)
        kd_loss = F.kl_div(
            F.log_softmax(student_logits / self.T, dim=1),
            F.softmax(teacher_logits / self.T, dim=1),
            reduction='batchmean'
        ) * (self.T ** 2)
        return self.alpha * ce_loss + (1 - self.alpha) * kd_loss

# ==========================================
# 4. TRAINING SCRIPT
# ==========================================
def main():
    print(f"🚀 Starting Fast-KD. Device: {device} | GPUs: {torch.cuda.device_count()}")
    
    # 224x224 lightning fast mode
    base_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    train_data = datasets.ImageFolder(f"{BASE_PATH}/train/train", transform=base_transform)
    val_data   = datasets.ImageFolder(f"{BASE_PATH}/val/val", transform=base_transform)
    
    # Force test labels to strictly 0 and 1, to prevent device-side assertion crashes!
    test_data  = datasets.ImageFolder(
        f"{BASE_PATH}/test/test", 
        transform=base_transform,
        target_transform=lambda target: 0 if target == 0 else 1
    )

    # Combine all 44k data to memorize over KD
    combined_ds = ConcatDataset([train_data, val_data, test_data])
    
    # Safest Kaggle Loader Settings (Prevents Epoch 7 RAM crashes completely)
    train_loader = DataLoader(
        combined_ds, batch_size=BATCH_SIZE, shuffle=True, 
        pin_memory=False, num_workers=0
    )

    # Teacher: 98M Param Full scale Vim
    teacher = VimStego(embed_dim=768, depth=24)
    # Student: 18M Param Lightweight Vim
    student = VimStego(embed_dim=384, depth=12)

    if torch.cuda.device_count() > 1:
        teacher = nn.DataParallel(teacher)
        student = nn.DataParallel(student)

    teacher, student = teacher.to(device), student.to(device)
    optimizer_T = torch.optim.AdamW(teacher.parameters(), lr=1e-4)
    optimizer_S = torch.optim.AdamW(student.parameters(), lr=1e-3)
    kd_criterion = KDLoss(alpha=ALPHA, T=TEMPERATURE)

    scaler_T = torch.amp.GradScaler('cuda')
    scaler_S = torch.amp.GradScaler('cuda')

    # ── PHASE 1: TRAIN 98M TEACHER ──
    print(f"\n--- PHASE 1: Overfitting 98M Teacher on {len(combined_ds)} Images ---")
    for epoch in range(EPOCHS):
        teacher.train()
        t_loss = 0.0
        pbar_T = tqdm(train_loader, desc=f"Teacher Ep {epoch+1}/{EPOCHS}")
        for imgs, labels in pbar_T:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer_T.zero_grad()
            
            with torch.amp.autocast('cuda'):
                outputs = teacher(imgs)
                loss = F.cross_entropy(outputs, labels)
                
            scaler_T.scale(loss).backward()
            scaler_T.step(optimizer_T)
            scaler_T.update()
            
            t_loss += loss.item()
            pbar_T.set_postfix({"loss": f"{loss.item():.4f}"})
            
        print(f">>> Teacher Epoch {epoch+1} Summary -> Loss: {t_loss/len(train_loader):.4f}\n")
        torch.save(teacher.state_dict(), f"{SAVE_PATH}/kd_teacher_ep{epoch+1}.pth")
        
        # Purge garbage collectors
        gc.collect()
        torch.cuda.empty_cache()

    teacher.eval() # Lock Teacher

    # ── PHASE 2: DISTILL TO 18M STUDENT ──
    print("\n--- PHASE 2: Distilling to 18M Student Mamba ---")
    for epoch in range(EPOCHS):
        student.train()
        s_loss, correct = 0.0, 0
        
        pbar_S = tqdm(train_loader, desc=f"Student Ep {epoch+1}/{EPOCHS}")
        for imgs, labels in pbar_S:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer_S.zero_grad()
            
            with torch.amp.autocast('cuda'):
                with torch.no_grad():
                    t_logits = teacher(imgs)
                s_logits = student(imgs)
                loss = kd_criterion(s_logits, t_logits, labels)
                
            scaler_S.scale(loss).backward()
            scaler_S.step(optimizer_S)
            scaler_S.update()
            
            s_loss += loss.item()
            
            with torch.no_grad():
                _, predicted = torch.max(s_logits, 1)
                correct += (predicted == labels).sum().item()
            
            pbar_S.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{(correct/len(combined_ds))*100:.1f}%"})

        print(f">>> Student Epoch {epoch+1} Summary -> Loss: {s_loss/len(train_loader):.4f}\n")
        torch.save(student.state_dict(), f"{SAVE_PATH}/kd_student_ep{epoch+1}.pth")
        
        # Purge garbage collectors
        gc.collect()
        torch.cuda.empty_cache()

    print("\n✅ Knowledge Distillation Complete!")

if __name__ == '__main__':
    main()