#!/usr/bin/env python3
"""E14, step 2: retrain the frozen ResNet-18 for analog deployment (GPU) and freeze the result.

The procedure follows Joshi et al. (Nature Commun. 11, 2473, 2020): starting from the trained
network of step 1, every convolution and the linear layer receive Gaussian noise in the
forward pass only, with standard deviation ETA times the largest weight magnitude of the layer
(recomputed at every step; backward pass and update use the clean weights), and after every
update the weights of each layer are clipped to ALPHA standard deviations of that layer. ALPHA
is the value used there for ResNet-34 and the default clipping value of aihwkit; ETA is the
value used there (0.94 uS at 25 uS). After the last update the largest magnitude of every layer
is its clipping value, so mapping the largest magnitude to the full device range maps the
clipped range, as in the paper.

Retraining: 30 epochs from the step-1 weights, batch 128, SGD with Nesterov momentum 0.9,
learning rate 0.01 with a cosine schedule per step, weight decay 5e-4, the augmentation of
step 1, float32, deterministic kernels, fixed seed.

Run in a GPU session, in a folder with E14_train_resnet18.py and the step-1 weights.pt:

    python E14_finetune_hwa.py --weights weights.pt --out e14_hwa_outputs

Outputs in --out: weights_hwa.npz, weights_hwa.pt, reference_hwa.npz (logits of the first 256
test images, test accuracy in evaluation mode), finetune_log.txt, SHA256SUMS.txt and
e14_hwa_outputs.zip with all of them.
"""

from __future__ import annotations

import argparse
import os
import time
import zipfile
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torchvision  # noqa: E402
import torchvision.transforms as T  # noqa: E402

from E14_train_resnet18 import BATCH, MEAN, MOMENTUM, N_REFERENCE, STD, WEIGHT_DECAY, ResNet18, evaluate, \
    seed_all, sha256  # noqa: E402

SEED = 20261237
EPOCHS = 30
LR = 0.01
ALPHA = 2.5
ETA = 0.038
STEP1_WEIGHTS_SHA256 = "804c4d3dd3195040b7644b59440d9d5947471a56e9fba220b688053f0e6ce48f"


def mapped(model):
    return [m.weight for m in model.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))]


def clip_(weights):
    with torch.no_grad():
        for w in weights:
            b = ALPHA * float(w.std())
            w.clamp_(-b, b)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", default="weights.pt")
    ap.add_argument("--out", default="e14_hwa_outputs")
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise SystemExit("a GPU session is needed")
    if sha256(args.weights) != STEP1_WEIGHTS_SHA256:
        raise SystemExit("the step-1 weights differ from the frozen file")
    dev = torch.device("cuda")
    seed_all(SEED)
    log = open(out / "finetune_log.txt", "w", encoding="utf-8")

    def note(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    norm = T.Normalize(MEAN, STD)
    train_set = torchvision.datasets.CIFAR10(args.data, train=True, download=True,
                                             transform=T.Compose([T.RandomCrop(32, padding=4),
                                                                  T.RandomHorizontalFlip(), T.ToTensor(), norm]))
    test_set = torchvision.datasets.CIFAR10(args.data, train=False, download=True,
                                            transform=T.Compose([T.ToTensor(), norm]))
    g = torch.Generator()
    g.manual_seed(SEED)

    def worker_init(wid):
        s = SEED + 1 + wid
        np.random.seed(s)

    train_loader = torch.utils.data.DataLoader(train_set, batch_size=BATCH, shuffle=True, num_workers=2,
                                               generator=g, worker_init_fn=worker_init, drop_last=False)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=500, shuffle=False, num_workers=2)
    model = ResNet18().to(dev)
    sd = torch.load(args.weights, map_location=dev)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected or any(not k.endswith("num_batches_tracked") for k in missing):
        raise SystemExit(f"state dict mismatch: {missing} {unexpected}")
    note(f"step-1 weights {STEP1_WEIGHTS_SHA256}, test accuracy {evaluate(model, test_loader, dev):.4f}")
    ws = mapped(model)
    clip_(ws)
    note(f"after the first clipping at {ALPHA} standard deviations: test accuracy {evaluate(model, test_loader, dev):.4f}")
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM, nesterov=True, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * len(train_loader))
    gen = torch.Generator(device=dev)
    gen.manual_seed(SEED + 100)
    note(f"retraining: seed {SEED}, {EPOCHS} epochs, batch {BATCH}, SGD lr {LR} momentum {MOMENTUM} nesterov, "
         f"weight decay {WEIGHT_DECAY}, cosine schedule per step, forward noise {ETA} x max|W| per layer, "
         f"clipping at {ALPHA} standard deviations per layer after every update")
    for ep in range(EPOCHS):
        t0 = time.time()
        model.train()
        tot, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(dev), y.to(dev)
            clean = [w.detach().clone() for w in ws]
            with torch.no_grad():
                for w in ws:
                    w.add_(torch.randn(w.shape, device=dev, generator=gen) * (ETA * float(w.abs().max())))
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            with torch.no_grad():
                for w, c in zip(ws, clean):
                    w.copy_(c)
            opt.step()
            sched.step()
            clip_(ws)
            tot += float(loss) * len(y)
            n += len(y)
        acc = evaluate(model, test_loader, dev)
        note(f"epoch {ep + 1:2d}: train loss {tot / n:.4f}, test accuracy {acc:.4f} ({time.time() - t0:.0f} s)")

    model.eval()
    ratio = max(float(w.abs().max() / w.std()) for w in ws)
    sd = {k: v.detach().cpu().float() for k, v in model.state_dict().items() if v.dtype.is_floating_point}
    torch.save(sd, out / "weights_hwa.pt")
    np.savez(out / "weights_hwa.npz", **{k: v.numpy() for k, v in sd.items()})
    acc = evaluate(model, test_loader, dev)
    xs = torch.stack([test_set[i][0] for i in range(N_REFERENCE)]).to(dev)
    with torch.no_grad():
        logits = model(xs).cpu().numpy().astype(np.float32)
    np.savez(out / "reference_hwa.npz", logits=logits, test_accuracy=np.float64(acc), mean=np.array(MEAN),
             std=np.array(STD))
    note(f"largest max|W| / std over the layers: {ratio:.4f}")
    note(f"final test accuracy (evaluation mode, 10000 images): {acc:.4f}")
    log.close()
    names = ["weights_hwa.npz", "weights_hwa.pt", "reference_hwa.npz", "finetune_log.txt", Path(__file__).name]
    if not (out / Path(__file__).name).exists():
        (out / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    with open(out / "SHA256SUMS.txt", "w", encoding="utf-8") as fh:
        for nm in names:
            fh.write(f"{sha256(out / nm)}  {nm}\n")
    with zipfile.ZipFile(out / "e14_hwa_outputs.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for nm in names + ["SHA256SUMS.txt"]:
            z.write(out / nm, nm)
    print((out / "SHA256SUMS.txt").read_text())


if __name__ == "__main__":
    main()
