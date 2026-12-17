import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pathfinder_data import dice_score, load_test, load_train, save_submission

X, Y = load_train()
X_test = load_test()
print("train :", X.shape, Y.shape, "| test :", X_test.shape, flush=True)
print("fraction de pixels positifs dans les masques :", Y.mean().round(4), flush=True)

# Découpage train / validation fixe (ne pas modifier)
rng = np.random.default_rng(0)
perm = rng.permutation(len(X))
n_val = 500
idx_val, idx_tr = perm[:n_val], perm[n_val:]
train_rng = np.random.default_rng(42)


def threshold_baseline(images, thr=127):
    flip = images.mean() > 127
    return (images < thr) if flip else (images > thr)


print("Dice (validation), seuillage :", round(dice_score(threshold_baseline(X[idx_val]), Y[idx_val]), 4), flush=True)

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
use_amp = device == "cuda"
if use_amp:
    torch.backends.cudnn.benchmark = True
print("device :", device, "| AMP fp16 :", use_amp, flush=True)


class Block(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class hGRUCell(nn.Module):
    def __init__(self, channels, steps=10):
        super().__init__()
        self.steps = steps
        self.g1_conv = nn.Conv2d(channels, channels, 1)
        self.g2_conv = nn.Conv2d(channels, channels, 1)
        # Inhibition locale (croisements) + excitation dilatée (saut entre tirets)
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

            if t in supervise_steps:
                aux_states.append(h)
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
        self.fuse = nn.Sequential(
            nn.Conv2d(2 * c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True)
        )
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
        if supervise_steps:
            return logits, [self.aux_head(s) for s in aux_states]
        return logits


def to_tensor(batch):
    return torch.from_numpy(batch).to(device).unsqueeze(1).float().div_(255.0)


def augment_d4(xb, yb, gen):
    k = int(gen.integers(0, 4))
    if k:
        xb = torch.rot90(xb, k, dims=(2, 3))
        yb = torch.rot90(yb, k, dims=(2, 3))
    if gen.random() < 0.5:
        xb = torch.flip(xb, dims=(3,))
        yb = torch.flip(yb, dims=(3,))
    return xb.contiguous(), yb.contiguous()


def soft_dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(1, 2, 3))
    denom = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return 1 - ((2 * inter + eps) / (denom + eps)).mean()


@torch.no_grad()
def eval_val_dice(model, X_arr, Y_arr, indices, batch_size=8, thr=0.5):
    model.eval()
    total = 0.0
    for i in range(0, len(indices), batch_size):
        idx = np.sort(indices[i:i + batch_size])
        xb = to_tensor(X_arr[idx])
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(xb)
        pred_bin = (torch.sigmoid(logits.float()).squeeze(1) > thr).cpu().numpy()
        total += dice_score(pred_bin, Y_arr[idx]) * len(idx)
    return float(total / len(indices))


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


model = UNetHGRU(widths=(8, 16, 32, 48), steps=10).to(device)
print(f"Paramètres : {sum(p.numel() for p in model.parameters()):,}", flush=True)

n_epochs, batch_size = 12, 4
supervise_steps = (3, 6, 10)
opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=1e-5)
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

best_val_dice = -1.0
best_state = None

for epoch in range(n_epochs):
    t0 = time.time()
    if use_amp:
        torch.cuda.reset_peak_memory_stats()
    model.train()
    order = train_rng.permutation(idx_tr)
    loss_sum = torch.zeros((), device=device)
    n_batches = 0

    for i in range(0, len(order), batch_size):
        b = np.sort(order[i:i + batch_size])
        xb = to_tensor(X[b])
        yb = torch.from_numpy(Y[b]).to(device).unsqueeze(1).float()
        xb, yb = augment_d4(xb, yb, train_rng)
        yb_coarse = F.max_pool2d(yb, kernel_size=8)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits, aux_logits = model(xb, supervise_steps=supervise_steps)

        # Loss calculée impérativement en float32 (évite tout overflow fp16)
        logits_f = logits.float()
        loss_main = F.binary_cross_entropy_with_logits(logits_f, yb) + soft_dice_loss(logits_f, yb)
        loss_aux = sum(
            F.binary_cross_entropy_with_logits(a.float(), yb_coarse) + soft_dice_loss(a.float(), yb_coarse)
            for a in aux_logits
        ) / len(aux_logits)
        loss = loss_main + 0.25 * loss_aux

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        loss_sum += loss_main.detach()
        n_batches += 1

    sched.step()
    avg_loss = (loss_sum / n_batches).item()
    val_dice = eval_val_dice(model, X, Y, idx_val, batch_size=8)
    dt = time.time() - t0
    vram_str = f" | VRAM max={torch.cuda.max_memory_allocated() / 1e6:.0f} Mo" if use_amp else ""
    lr_now = opt.param_groups[0]["lr"]
    print(f"époque {epoch + 1}/{n_epochs} : loss={avg_loss:.4f}  Dice val={val_dice:.4f}  lr={lr_now:.2e}  ({dt:.1f}s){vram_str}", flush=True)

    if val_dice > best_val_dice:
        best_val_dice = val_dice
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        torch.save(best_state, "best_model.pt")

if best_state is not None:
    model.load_state_dict(best_state)
print(f"VAL_DICE: {best_val_dice:.4f}", flush=True)

pred_test = predict(model, X_test, batch_size=8)
save_submission(pred_test, "submission_candidate.zip", expected_shape=X_test.shape)
