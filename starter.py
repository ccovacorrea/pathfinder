import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pathfinder_data import dice_score, load_test, load_train, save_submission

# Configuration et hyperparamètres
SANITY_ONLY = os.environ.get("SANITY_ONLY") == "1"
N_EPOCHS = 3 if SANITY_ONLY else 15
BATCH_SIZE = 4
LR = 1e-3
WEIGHT_DECAY = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = DEVICE == "cuda"
SUPERVISE_STEPS = (3, 6, 10)

X, Y = load_train()
X_test = load_test()

# Découpage train / validation fixe (ne pas modifier)
rng = np.random.default_rng(0)
perm = rng.permutation(len(X))
n_val = 500
idx_val, idx_tr = perm[:n_val], perm[n_val:]
train_rng = np.random.default_rng(42)

if USE_AMP:
    torch.backends.cudnn.benchmark = True

class Block(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.net(x)

class hGRUCell(nn.Module):
    def __init__(self, channels, steps=10):
        super().__init__()
        self.steps = steps
        self.g1_conv = nn.Conv2d(channels, channels, 1)
        self.g2_conv = nn.Conv2d(channels, channels, 1)
        self.w_inh = nn.Conv2d(channels, channels, 5, padding=2, bias=False)
        self.w_exc = nn.Conv2d(channels, channels, 5, padding=4, dilation=2, bias=False)
        self.norm_inh = nn.GroupNorm(8, channels)
        self.norm_h1 = nn.GroupNorm(8, channels)
        self.norm_exc = nn.GroupNorm(8, channels)
        self.norm_tilde = nn.GroupNorm(8, channels)
        self.alpha = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))
        self.mu = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))
        self.kappa = nn.Parameter(torch.full((1, channels, 1, 1), 0.5))
        self.omega = nn.Parameter(torch.full((1, channels, 1, 1), 0.5))
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))
        nn.init.constant_(self.g1_conv.bias, 0.0)
        nn.init.constant_(self.g2_conv.bias, 0.0)

    def forward(self, x, supervise_steps=()):
        h = torch.zeros_like(x)
        aux_states = []
        for t in range(1, self.steps + 1):
            g1 = torch.sigmoid(self.g1_conv(h))
            c1 = self.norm_inh(self.w_inh(h * g1))
            h1 = torch.tanh(self.norm_h1(x - (self.alpha * h + self.mu) * c1))
            g2 = torch.sigmoid(self.g2_conv(h1))
            c2 = self.norm_exc(self.w_exc(h1))
            h_tilde = torch.tanh(self.norm_tilde(self.kappa * h1 + self.omega * c2 + self.gamma * h1 * c2))
            h = (1.0 - g2) * h + g2 * h_tilde
            if t in supervise_steps: aux_states.append(h)
        return h, aux_states

class UNetHGRU(nn.Module):
    def __init__(self, widths=(8, 16, 32, 48), steps=10):
        super().__init__()
        self.down = nn.ModuleList()
        c = 1
        for w in widths:
            self.down.append(Block(c, w))
            c = w
        self.hgru = hGRUCell(c, steps=steps)
        self.fuse = nn.Sequential(nn.Conv2d(2 * c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True))
        self.aux_head = nn.Conv2d(c, 1, 1)
        self.upconv = nn.ModuleList()
        self.up = nn.ModuleList()
        for w in reversed(widths[:-1]):
            self.upconv.append(nn.ConvTranspose2d(c, w, 2, stride=2))
            self.up.append(Block(2 * w, w))
            c = w
        self.head = nn.Conv2d(c, 1, 1)

    def forward(self, x, supervise_steps=()):
        skips = []
        for i, block in enumerate(self.down):
            x = block(x)
            if i < len(self.down) - 1:
                skips.append(x)
                x = F.max_pool2d(x, 2)
        h, aux_states = self.hgru(x, supervise_steps=supervise_steps)
        x = self.fuse(torch.cat([x, h], dim=1))
        for upconv, block in zip(self.upconv, self.up):
            x = upconv(x)
            x = block(torch.cat([x, skips.pop()], dim=1))
        logits = self.head(x)
        if supervise_steps: return logits, [self.aux_head(s) for s in aux_states]
        return logits

def to_tensor(batch):
    return torch.from_numpy(batch).to(DEVICE).unsqueeze(1).float().div_(255.0)

def augment_d4(xb, yb, gen):
    k = int(gen.integers(0, 4))
    if k:
        xb = torch.rot90(xb, k, dims=(2, 3))
        yb = torch.rot90(yb, k, dims=(2, 3))
    if gen.random() < 0.5:
        xb = torch.flip(xb, dims=(3,))
        yb = torch.flip(yb, dims=(3,))
    return xb.contiguous(), yb.contiguous()

def tversky_loss(logits, target, alpha=0.3, beta=0.7, eps=1.0):
    p = torch.sigmoid(logits)
    tp = (p * target).sum(dim=(1, 2, 3))
    fp = (p * (1 - target)).sum(dim=(1, 2, 3))
    fn = ((1 - p) * target).sum(dim=(1, 2, 3))
    return 1 - ((tp + eps) / (tp + alpha * fp + beta * fn + eps)).mean()

@torch.no_grad()
def eval_val_probs(model, X_arr, indices, batch_size=8):
    model.eval()
    probs = []
    for i in range(0, len(indices), batch_size):
        idx = np.sort(indices[i:i + batch_size])
        xb = to_tensor(X_arr[idx])
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
            logits = model(xb)
        probs.append(torch.sigmoid(logits.float()).squeeze(1).cpu().numpy())
    return np.concatenate(probs)

@torch.no_grad()
def predict_tta(model, images, batch_size=4):
    model.eval()
    all_probs = []
    for i in range(0, len(images), batch_size):
        xb = to_tensor(images[i:i + batch_size])
        preds = []
        for k in range(4): # 4 rotations
            p = torch.sigmoid(model(torch.rot90(xb, k, dims=(2, 3))).float())
            preds.append(torch.rot90(p, -k, dims=(2, 3)))
        xb_f = torch.flip(xb, dims=(3,))
        for k in range(4): # 4 rotations + flip
            p = torch.sigmoid(model(torch.rot90(xb_f, k, dims=(2, 3))).float())
            p = torch.rot90(p, -k, dims=(2, 3))
            preds.append(torch.flip(p, dims=(3,)))
        all_probs.append(torch.stack(preds).mean(dim=0).squeeze(1).cpu().numpy())
    return np.concatenate(all_probs)

model = UNetHGRU(widths=(8, 16, 32, 48), steps=10).to(DEVICE)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_EPOCHS, eta_min=1e-5)
scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

best_val_dice = -1.0
start_time = time.time()

for epoch in range(N_EPOCHS):
    t0 = time.time()
    model.train()
    order = train_rng.permutation(idx_tr)
    loss_sum, n_batches = 0.0, 0
    for i in range(0, len(order), BATCH_SIZE):
        b = np.sort(order[i:i + BATCH_SIZE])
        xb, yb = to_tensor(X[b]), torch.from_numpy(Y[b]).to(DEVICE).unsqueeze(1).float()
        xb, yb = augment_d4(xb, yb, train_rng)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
            logits, aux_logits = model(xb, supervise_steps=SUPERVISE_STEPS)
            loss_main = F.binary_cross_entropy_with_logits(logits.float(), yb) + tversky_loss(logits.float(), yb)
            yb_c = F.max_pool2d(yb, 8)
            loss_aux = sum(F.binary_cross_entropy_with_logits(a.float(), yb_c) + tversky_loss(a.float(), yb_c) for a in aux_logits) / len(aux_logits)
            loss = loss_main + 0.25 * loss_aux
        
        if torch.isnan(loss) or torch.isinf(loss):
            print("NaN/Inf detected"); exit(1)
        
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        loss_sum += loss_main.item(); n_batches += 1
        
        if SANITY_ONLY and n_batches >= 5:
            vram = torch.cuda.max_memory_allocated() / 1e6
            if vram < 3200: print("SANITY_OK"); exit(0)
            else: print(f"VRAM too high: {vram:.0f} Mo"); exit(1)

    sched.step()
    val_probs = eval_val_probs(model, X, idx_val)
    val_dice = dice_score(val_probs > 0.5, Y[idx_val])
    dt = time.time() - t0
    if not SANITY_ONLY:
        print(f"Epoch {epoch+1}/{N_EPOCHS} : loss={loss_sum/n_batches:.4f} Dice={val_dice:.4f} ({dt:.1f}s) VRAM={torch.cuda.max_memory_allocated()/1e6:.0f}MB", flush=True)
    if val_dice > best_val_dice:
        best_val_dice = val_dice
        torch.save(model.state_dict(), "best_model_candidate.pt")
    
    if not SANITY_ONLY and (time.time() - start_time + dt > 3850):
        print("Stopping early to stay under time limit"); break

# Final eval with TTA and threshold optimization
if not SANITY_ONLY:
    model.load_state_dict(torch.load("best_model_candidate.pt"))
    val_probs = predict_tta(model, X[idx_val], batch_size=4)
    best_thr, best_dice = 0.5, -1.0
    for thr in np.linspace(0.1, 0.9, 17):
        d = dice_score(val_probs > thr, Y[idx_val])
        if d > best_dice: best_dice, best_thr = d, thr
    print(f"VAL_DICE: {best_dice:.4f} (thr={best_thr:.2f})")
    test_probs = predict_tta(model, X_test, batch_size=4)
    save_submission(test_probs > best_thr, "submission_candidate.zip", expected_shape=X_test.shape)
