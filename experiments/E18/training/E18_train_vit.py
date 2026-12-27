#!/usr/bin/env python3
"""E18, network: a small vision transformer on CIFAR-100, trained in two steps and frozen.

Architecture: ViT-Tiny/16 (width 192, 12 blocks, 3 heads, MLP 768, pre-norm, GELU, class token) on images enlarged from 32 to 128 pixels, 64 patches and
the class token. Start: the public ImageNet-21k weights of Steiner et al. (TMLR 2022), model `vit_tiny_patch16_224.augreg_in21k` of the timm library
(Apache-2.0), position embedding resampled from 14 x 14 to 8 x 8, a new linear classifier for 100 classes.

Step 1 (`vit`): fine-tuning. Step 2 (`vit_hwa`): retraining for analog arrays as for the ResNet-18 of E14 (Joshi et al., Nature Commun. 11, 2473, 2020):
in the forward pass every matrix that is stored in an array (patch embedding, qkv, projection, both MLP layers of every block, classifier) receives
Gaussian noise with the standard deviation ETA times its largest magnitude; backward pass and update use the clean weights; after every update the weights
of each matrix are clipped to ALPHA standard deviations. ETA is the error of a weight on the devices of E18 after rescaling, 0.084 at t0 and 0.103 at
10^4 t0. The 0.038 of E14 was tried first: after two epochs the network had 86 % of 500 test images right without devices, 63 % on a chip at t0 and 38 %
at 10^4 t0. The inputs of these matrices pass their converters: clipped at a full scale, the QUANTILE of their
magnitude over N_RANGE training images in the network of step 1, and rounded to 127 levels per sign (gradient of the rounding: one inside the full scale,
zero outside). The full scales stay fixed and are stored with the weights as `<matrix>.range`.

Data: CIFAR-100, binary version (https://www.cs.toronto.edu/~kriz/cifar.html).

    python E18_train_vit.py --step 1 --data cifar-100-binary --pretrained vit_tiny_patch16_224_augreg_in21k.safetensors --out e18
    python E18_train_vit.py --step 2 --data cifar-100-binary --out e18

Outputs in --out: weights_<net>.npz, reference_<net>.npz (logits of the first 256 test images, test accuracy), train_log_<net>.txt, test_set.npz.
"""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SIDE, PATCH, WIDTH, DEPTH, HEADS, HIDDEN, CLASSES = 128, 16, 192, 12, 3, 768, 100
STEPS = {1: {"net": "vit", "seed": 20261361, "epochs": 5, "lr": 1e-4, "head_lr": 1e-3, "warmup": 200},
         2: {"net": "vit_hwa", "seed": 20261362, "epochs": 20, "lr": 2e-4, "head_lr": 2e-4, "warmup": 200}}
BATCH, WEIGHT_DECAY, SMOOTHING, ALPHA, ETA, N_REFERENCE = 128, 0.05, 0.1, 2.5, 0.09, 256
QUANTILE, N_RANGE, LEVELS = 0.999, 512, 127


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(WIDTH, eps=1e-6), nn.LayerNorm(WIDTH, eps=1e-6)
        self.attn = nn.ModuleDict({"qkv": nn.Linear(WIDTH, 3 * WIDTH), "proj": nn.Linear(WIDTH, WIDTH)})
        self.mlp = nn.ModuleDict({"fc1": nn.Linear(WIDTH, HIDDEN), "fc2": nn.Linear(HIDDEN, WIDTH)})

    def forward(self, x):
        n, t, _ = x.shape
        q, k, v = self.attn["qkv"](self.norm1(x)).reshape(n, t, 3, HEADS, WIDTH // HEADS).permute(2, 0, 3, 1, 4)
        x = x + self.attn["proj"](F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, t, WIDTH))
        return x + self.mlp["fc2"](F.gelu(self.mlp["fc1"](self.norm2(x))))


class ViT(nn.Module):
    """Parameter names of timm."""

    def __init__(self):
        super().__init__()
        self.cls_token, self.pos_embed = nn.Parameter(torch.zeros(1, 1, WIDTH)), nn.Parameter(torch.zeros(1, 1 + (SIDE // PATCH) ** 2, WIDTH))
        self.patch_embed = nn.ModuleDict({"proj": nn.Conv2d(3, WIDTH, PATCH, PATCH)})
        self.blocks, self.norm, self.head = nn.ModuleList([Block() for _ in range(DEPTH)]), nn.LayerNorm(WIDTH, eps=1e-6), nn.Linear(WIDTH, CLASSES)

    def forward(self, x):
        x = self.patch_embed["proj"](x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], dim=1) + self.pos_embed
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x[:, 0]))


def stored(model):
    """The matrices that are stored in arrays."""
    return [m.weight for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def modules(model):
    return {n: m for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))}


def full_scales(model, x):
    """QUANTILE of the magnitude of the inputs of every stored matrix over the images x."""
    top, count, hooks, keep = {}, {}, [], 1.0 - QUANTILE

    def see(name):
        def hook(_, v):
            u = v[0].detach().abs().flatten()
            k = min(u.numel(), int(keep * u.numel() * len(x) / 128) + 2)
            top.setdefault(name, []).append(u.topk(k).values)
            count[name] = count.get(name, 0) + u.numel()
        return hook

    for n, m in modules(model).items():
        hooks.append(m.register_forward_pre_hook(see(n)))
    model.eval()
    with torch.no_grad():
        for i in range(0, len(x), 128):
            model(enlarge(x[i:i + 128]))
    for h in hooks:
        h.remove()
    return {n: float(torch.cat(v).sort(descending=True).values[int(keep * count[n])]) for n, v in top.items()}


def add_converters(model, scale):
    def hook(a):
        def f(_, v):
            u = v[0].clamp(-a, a)
            return (u + (torch.round(u / a * LEVELS) * (a / LEVELS) - u).detach(),)
        return f

    for n, m in modules(model).items():
        m.register_forward_pre_hook(hook(scale[n]))


def load_cifar(folder):
    out = []
    for name in ("train.bin", "test.bin"):
        a = np.fromfile(Path(folder) / name, np.uint8).reshape(-1, 3074)                         # coarse label, fine label, image
        out += [a[:, 2:].reshape(-1, 3, 32, 32), a[:, 1].astype(np.int64)]
    return out


def enlarge(u8):
    """Input of the network: pixels scaled to [-1, 1], enlarged four times by bicubic interpolation."""
    return F.interpolate(u8.float() / 127.5 - 1.0, size=(SIDE, SIDE), mode="bicubic", align_corners=False)


def augment(u8, gen):
    n = len(u8)
    x, dy, dx, flip = F.pad(u8.float(), (4, 4, 4, 4)), torch.randint(0, 9, (n,), generator=gen), torch.randint(0, 9, (n,), generator=gen), torch.rand(n, generator=gen) < 0.5
    r = torch.arange(32)
    x = x[torch.arange(n)[:, None, None, None], torch.arange(3)[None, :, None, None], (dy[:, None] + r)[:, None, :, None], (dx[:, None] + r)[:, None, None, :]]
    return torch.where(flip[:, None, None, None], x.flip(3), x)


def evaluate(model, x, y):
    model.eval()
    with torch.no_grad():
        return float(torch.cat([model(enlarge(x[i:i + 250])).argmax(1) == y[i:i + 250] for i in range(0, len(x), 250)]).float().mean())


def evaluate_noisy(model, ws, x, y):
    """Mean accuracy on 2000 images over three draws of the weight noise."""
    g, clean, acc = torch.Generator().manual_seed(0), [w.detach().clone() for w in ws], []
    with torch.no_grad():
        for _ in range(3):
            for w, c in zip(ws, clean):
                w.copy_(c + torch.randn(w.shape, generator=g) * (ETA * float(c.abs().max())))
            acc.append(evaluate(model, x[:2000], y[:2000]))
        for w, c in zip(ws, clean):
            w.copy_(c)
    return float(np.mean(acc))


def from_pretrained(model, path):
    from safetensors.torch import load_file
    sd = load_file(path)
    pos = sd["pos_embed"]
    grid = F.interpolate(pos[:, 1:].reshape(1, 14, 14, WIDTH).permute(0, 3, 1, 2), size=(SIDE // PATCH,) * 2, mode="bicubic", align_corners=False, antialias=True)
    sd["pos_embed"] = torch.cat([pos[:, :1], grid.permute(0, 2, 3, 1).reshape(1, -1, WIDTH)], dim=1)
    sd = {k: v for k, v in sd.items() if not k.startswith("head.")}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected or set(missing) != {"head.weight", "head.bias"}:
        raise SystemExit(f"weights do not fit: {missing} {unexpected}")
    nn.init.trunc_normal_(model.head.weight, std=0.02)
    nn.init.zeros_(model.head.bias)


def clip_(ws):
    with torch.no_grad():
        for w in ws:
            b = ALPHA * float(w.std())
            w.clamp_(-b, b)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--step", type=int, choices=(1, 2), required=True)
    ap.add_argument("--data", default="cifar-100-binary")
    ap.add_argument("--pretrained", default="vit_tiny_patch16_224_augreg_in21k.safetensors")
    ap.add_argument("--out", default="e18")
    ap.add_argument("--resume", action="store_true", help="continue from the last state in --out")
    ap.add_argument("--batches", type=int, default=None, help="batches per epoch, for a trial")
    args = ap.parse_args()
    s, out = STEPS[args.step], Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(s["seed"])
    gen = torch.Generator().manual_seed(s["seed"] + 1)
    state = torch.load(out / f"state_{s['net']}.pt", weights_only=False) if args.resume else None
    log = open(out / f"train_log_{s['net']}.txt", "a" if state else "w", encoding="utf-8")

    def note(msg):
        print(msg, flush=True)
        if note.quiet:
            return
        log.write(msg + "\n")
        log.flush()

    note.quiet = state is not None                                                                # the head of the log is there already
    xa, ya, xe, ye = [torch.from_numpy(v) for v in load_cifar(args.data)]
    model = ViT()
    if args.step == 1:
        from_pretrained(model, args.pretrained)
        np.savez_compressed(out / "test_set.npz", x=xe.numpy(), y=ye.numpy().astype(np.uint8))
        note(f"start: {hashlib.sha256(Path(args.pretrained).read_bytes()).hexdigest()}")
    else:
        model.load_state_dict({k: torch.from_numpy(v) for k, v in np.load(out / "weights_vit.npz").items()})
        note(f"start: weights_vit.npz {hashlib.sha256((out / 'weights_vit.npz').read_bytes()).hexdigest()}, test accuracy {evaluate(model, xe, ye):.4f}")
    ws, noisy = stored(model), args.step == 2
    scale = {}
    if noisy:
        scale = full_scales(model, xa[:N_RANGE])
        add_converters(model, scale)
        note(f"with converters at the inputs: test accuracy {evaluate(model, xe, ye):.4f}")
        clip_(ws)
        note(f"after the first clipping at {ALPHA} standard deviations: test accuracy {evaluate(model, xe, ye):.4f}")
    head = [p for n, p in model.named_parameters() if n.startswith("head.")]
    decay = [p for n, p in model.named_parameters() if p.ndim > 1 and not n.startswith("head.") and n not in ("cls_token", "pos_embed")]
    rest = [p for n, p in model.named_parameters() if not (n.startswith("head.") or (p.ndim > 1 and n not in ("cls_token", "pos_embed")))]
    opt = torch.optim.AdamW([{"params": decay, "lr": s["lr"], "weight_decay": WEIGHT_DECAY}, {"params": rest, "lr": s["lr"], "weight_decay": 0.0},
                             {"params": head, "lr": s["head_lr"], "weight_decay": 0.0}])
    per = args.batches or len(xa) // BATCH
    total = s["epochs"] * per
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / s["warmup"]) * 0.5 * (1.0 + np.cos(np.pi * min(1.0, i / total))))
    note(f"{s['net']}: seed {s['seed']}, {s['epochs']} epochs, batch {BATCH}, AdamW, learning rate {s['lr']:g} (classifier {s['head_lr']:g}), cosine schedule, warm-up {s['warmup']} steps, "
         f"weight decay {WEIGHT_DECAY}, label smoothing {SMOOTHING}, gradient norm at most 1, random crop with padding 4 and horizontal flip"
         + (f"; forward noise {ETA} x max|W| per matrix, clipping at {ALPHA} standard deviations after every update" if noisy else ""))
    first, start = 0, 0
    if state:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        gen.set_state(state["gen"])
        first, start = state["epoch"], state["batch"]
    note.quiet = False
    for ep in range(first, s["epochs"]):
        t0, tot, n = time.time(), 0.0, 0
        order = state["order"] if state and ep == first and start else torch.randperm(len(xa), generator=gen)
        if state and ep == first and start:
            tot, n = state["tot"], state["n"]
        model.train()
        for i in range(start if ep == first else 0, per):
            j = order[i * BATCH:(i + 1) * BATCH]
            x, y = enlarge(augment(xa[j], gen)), ya[j]
            if noisy:
                clean = [w.detach().clone() for w in ws]
                with torch.no_grad():
                    for w in ws:
                        w.add_(torch.randn(w.shape, generator=gen) * (ETA * float(w.abs().max())))
            with torch.autocast("cpu", dtype=torch.bfloat16):
                z = model(x)
            loss = F.cross_entropy(z.float(), y, label_smoothing=SMOOTHING)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if noisy:
                with torch.no_grad():
                    for w, c in zip(ws, clean):
                        w.copy_(c)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if noisy:
                clip_(ws)
            tot, n = tot + float(loss.detach()) * len(y), n + len(y)
            if args.batches or (i + 1) % 50 == 0:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "gen": gen.get_state(), "epoch": ep, "batch": i + 1, "order": order,
                            "tot": tot, "n": n}, out / "state.tmp")
                (out / "state.tmp").rename(out / f"state_{s['net']}.pt")
                print(f"  epoch {ep + 1}, batch {i + 1} of {per}: loss {tot / n:.4f} ({time.time() - t0:.0f} s)", flush=True)
        note(f"epoch {ep + 1}: train loss {tot / n:.4f}, test accuracy {evaluate(model, xe, ye):.4f}"
             + (f", with weight noise {evaluate_noisy(model, ws, xe, ye):.4f} (2000 images, three draws)" if noisy else ""))
    model.eval()
    np.savez(out / f"weights_{s['net']}.npz", **{k: v.detach().float().numpy() for k, v in model.state_dict().items()}, **{f"{n}.range": np.float32(a) for n, a in scale.items()})
    acc = evaluate(model, xe, ye)
    with torch.no_grad():
        ref = model(enlarge(xe[:N_REFERENCE])).numpy()
    np.savez(out / f"reference_{s['net']}.npz", logits=ref, test_accuracy=np.float64(acc))
    note(f"largest max|W| / std over the matrices: {max(float(w.abs().max() / w.std()) for w in ws):.4f}")
    note(f"test accuracy (10000 images): {acc:.4f}")
    log.close()


if __name__ == "__main__":
    main()
