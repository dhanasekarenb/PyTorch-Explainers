"""Train torchvision's VisionTransformer small on 8x8 handwritten digits, export weights and reference values."""
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torchvision.models import VisionTransformer

from common import write_pack

torch.manual_seed(7)
torch.set_num_threads(6)
d = load_digits()
x = torch.tensor(d.images, dtype=torch.float32) / 16
y = torch.tensor(d.target)
tr, te = train_test_split(np.arange(len(x)), test_size=0.2, random_state=7, stratify=d.target)


def batch3(a):  # the class expects 3 colour channels: a grey digit repeats the same value in each
    return a[:, None].expand(-1, 3, -1, -1)


def augment(a):
    """Random shifts of up to one pixel and small brightness changes, so drawn digits work too."""
    out = torch.zeros_like(a)
    dy, dx = torch.randint(-1, 2, (2, len(a)))
    for sy in (-1, 0, 1):
        for sx in (-1, 0, 1):
            m = (dy == sy) & (dx == sx)
            if m.any():
                p = torch.nn.functional.pad(a[m], (1, 1, 1, 1))
                out[m] = p[:, 1 - sy : 9 - sy, 1 - sx : 9 - sx]
    return (out * (0.8 + 0.4 * torch.rand(len(a), 1, 1)) + 0.03 * torch.randn_like(out)).clamp(0, 1)


cfg = dict(image_size=8, patch_size=2, num_layers=3, num_heads=4, hidden_dim=48, mlp_dim=96, num_classes=10)
model = VisionTransformer(**cfg, dropout=0.05)
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.05)
EPOCHS, B = 60, 64
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=EPOCHS * (len(tr) // B + 1))
for ep in range(EPOCHS):
    model.train()
    perm = np.random.default_rng(ep).permutation(tr)
    for i in range(0, len(perm), B):
        idx = perm[i : i + B]
        loss = torch.nn.functional.cross_entropy(model(batch3(augment(x[idx]))), y[idx], label_smoothing=0.05)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
model.eval()
with torch.no_grad():
    logits = model(batch3(x[te]))
    acc = (logits.argmax(1) == y[te]).float().mean().item()
print("test accuracy", round(acc, 4), "params", sum(p.numel() for p in model.parameters()))

# Examples for the page: one correctly read test image per digit, plus every misread test image.
pred = logits.argmax(1)
good = [int(te[next(i for i in range(len(te)) if y[te[i]] == k and pred[i] == k)]) for k in range(10)]
bad = [int(te[i]) for i in range(len(te)) if pred[i] != y[te[i]]][:4]
ids = good + bad

# Reference values for the maths check, from PyTorch itself.
ref = {}
with torch.no_grad():
    img = batch3(x[ids[3:4]])
    t = model._process_input(img)
    ref["ref.patches"] = t[0]
    t = torch.cat([model.class_token.expand(1, -1, -1), t], 1) + model.encoder.pos_embedding
    for li, layer in enumerate(model.encoder.layers):
        q = layer.ln_1(t)
        _, w = layer.self_attention(q, q, q, need_weights=True, average_attn_weights=False)
        ref[f"ref.attn{li}"] = w[0]
        t = layer(t)
        ref[f"ref.block{li}"] = t[0]
    ref["ref.logits_all"] = model(batch3(x[ids]))

arrays = {k: v.numpy() for k, v in model.state_dict().items()}
arrays["examples"] = x[ids].numpy()
arrays |= {k: v.numpy() for k, v in ref.items()}
write_pack("vit", "model", arrays, {**cfg, "testAccuracy": acc, "testCount": len(te), "trainCount": len(tr),
    "params": sum(p.numel() for p in model.parameters()), "labels": y[ids].tolist(), "misread": len(bad), "refExample": 3,
    "torch": torch.__version__})
