import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pathfinder_data import dice_score, load_test, load_train, save_submission

X, Y = load_train()
X_test = load_test()
print("train :", X.shape, Y.shape, "| test :", X_test.shape)
print("fraction de pixels positifs dans les masques :", Y.mean().round(4))

# Découpage train / validation fixe (ne pas modifier)
rng = np.random.default_rng(0)
perm = rng.permutation(len(X))
n_val = 500
idx_val, idx_tr = perm[:n_val], perm[n_val:]


def threshold_baseline(images, thr=127):
    flip = images.mean() > 127
    return (images < thr) if flip else (images > thr)


print("Dice (validation), seuillage :", round(dice_score(threshold_baseline(X[idx_val]), Y[idx_val]), 4))

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
use_amp = device == "cuda"
print("device :", device, "| AMP fp16 :", use_amp)


class Block(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, widths=(16, 32, 64, 128)):
        super().__init__()
        self.down = nn.ModuleList()
        c = 1
        for w in widths:
            self.down.append(Block(c, w))
            c = w
        self.up = nn.ModuleList()
        self.upconv = nn.ModuleList()
        for w in reversed(widths[:-1]):
            self.upconv.append(nn.ConvTranspose2d(c, w, 2, stride=2))
            self.up.append(Block(2 * w, w))
            c = w
        self.head = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.down):
            x = block(x)
            if i < len(self.down) - 1:
                skips.append(x)
                x = F.max_pool2d(x, 2)
        for upconv, block in zip(self.upconv, self.up):
            x = upconv(x)
            x = block(torch.cat([x, skips.pop()], dim=1))
        return self.head(x)


def to_tensor(batch):
    return torch.from_numpy(batch).to(device).unsqueeze(1).float().div_(255.0)


def soft_dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(1, 2, 3))
    denom = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return 1 - ((2 * inter + eps) / (denom + eps)).mean()


@torch.no_grad()
def predict(model, images, batch_size=8):
    model.eval()
    out = []
    for i in range(0, len(images), batch_size):
        xb = to_tensor(images[i:i + batch_size])
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(xb)
        out.append(torch.sigmoid(logits.float()).squeeze(1).cpu().numpy())
    return np.concatenate(out)


model = UNet().to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
n_epochs, batch_size = 5, 4

best_val_dice = -1.0
best_state = None

for epoch in range(n_epochs):
    t0 = time.time()
    if use_amp:
        torch.cuda.reset_peak_memory_stats()
    model.train()
    order = rng.permutation(idx_tr)
    loss_sum = torch.zeros((), device=device)
    n_batches = 0
    for i in range(0, len(order), batch_size):
        b = np.sort(order[i:i + batch_size])
        xb = to_tensor(X[b])
        yb = torch.from_numpy(Y[b]).to(device).unsqueeze(1).float()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(xb)
        # Perte calculée en float32 pour éviter tout overflow fp16 sur 512x512
        logits_f = logits.float()
        loss = F.binary_cross_entropy_with_logits(logits_f, yb) + soft_dice_loss(logits_f, yb)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        loss_sum += loss.detach()
        n_batches += 1
    avg_loss = (loss_sum / n_batches).item()
    val_dice = dice_score(predict(model, X[idx_val]) > 0.5, Y[idx_val])
    dt = time.time() - t0
    vram_str = f" | VRAM max={torch.cuda.max_memory_allocated() / 1e6:.0f} Mo" if use_amp else ""
    print(f"époque {epoch + 1} : loss={avg_loss:.4f}  Dice val={val_dice:.4f}  ({dt:.1f}s){vram_str}", flush=True)
    if val_dice > best_val_dice:
        best_val_dice = val_dice
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

if best_state is not None:
    model.load_state_dict(best_state)
print(f"VAL_DICE: {best_val_dice:.4f}")

pred_test = predict(model, X_test)
save_submission(pred_test, "submission_candidate.zip", expected_shape=X_test.shape)
