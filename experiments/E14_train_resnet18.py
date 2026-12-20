#!/usr/bin/env python3
"""E14, step 1: train the ResNet-18 of the network workload once on CIFAR-10 (GPU) and freeze it.

Every later step of E14 (mapping to crossbar blocks, drift, faults, the checkers, accuracy)
starts from the files written here and runs on a CPU with numpy; the SHA-256 of the weights
is part of E14's plan. The training itself is seeded, but the frozen file, not a retraining,
is what the later steps reproduce.

Network: ResNet-18 for 32 x 32 inputs (3 x 3 stem with 64 channels, no max pooling, four
stages of two basic blocks with 64, 128, 256, 512 channels, global average pooling, a
512 x 10 linear layer). Training: 30 epochs, batch 128, SGD with Nesterov momentum 0.9,
learning rate 0.1 with a cosine schedule, weight decay 5e-4, random crop with 4-pixel
padding and horizontal flips, inputs normalized with the CIFAR-10 channel means and
standard deviations; float32 throughout, deterministic kernels.

Run in a GPU session (for example Colab with a T4):

    python E14_train_resnet18.py --out e14_outputs

Outputs in --out: weights.npz (every parameter and buffer, float32, keys of the state dict),
weights.pt (the same state dict), test_set.npz (the CIFAR-10 test images as uint8 N x 32 x 32
x 3 and the labels), reference.npz (the logits of the first 256 test images and the test
accuracy in evaluation mode), train_log.txt, SHA256SUMS.txt, and e14_outputs.zip with all of
them.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import random
import time
import zipfile
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torchvision  # noqa: E402
import torchvision.transforms as T  # noqa: E402

SEED = 20261231
EPOCHS = 30
BATCH = 128
LR = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
N_REFERENCE = 256


class BasicBlock(nn.Module):
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.shortcut = nn.Sequential()
        if stride != 1 or c_in != c_out:
            self.shortcut = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNet18(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        layers, c_in = [], 64
        for c_out, stride in ((64, 1), (128, 2), (256, 2), (512, 2)):
            layers.append(nn.Sequential(BasicBlock(c_in, c_out, stride), BasicBlock(c_out, c_out, 1)))
            c_in = c_out
        self.layer1, self.layer2, self.layer3, self.layer4 = layers
        self.linear = nn.Linear(512, n_classes)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer4(self.layer3(self.layer2(self.layer1(out))))
        out = out.mean(dim=(2, 3))                                  # global average pooling
        return self.linear(out)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate(model, loader, dev):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            p = model(x.to(dev)).argmax(1).cpu()
            correct += int((p == y).sum())
            total += len(y)
    return correct / total


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="e14_outputs")
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise SystemExit("a GPU session is needed")
    dev = torch.device("cuda")
    seed_all(SEED)
    log = open(out / "train_log.txt", "w", encoding="utf-8")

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
        random.seed(s)

    train_loader = torch.utils.data.DataLoader(train_set, batch_size=BATCH, shuffle=True, num_workers=2,
                                               generator=g, worker_init_fn=worker_init, drop_last=False)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=500, shuffle=False, num_workers=2)
    model = ResNet18().to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM, nesterov=True, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * len(train_loader))
    note(f"ResNet-18, CIFAR-10, seed {SEED}, {EPOCHS} epochs, batch {BATCH}, SGD lr {LR} momentum {MOMENTUM} "
         f"nesterov, weight decay {WEIGHT_DECAY}, cosine schedule per step, crop 4 + flip")
    for ep in range(EPOCHS):
        t0 = time.time()
        model.train()
        tot, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(dev), y.to(dev)
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(y)
            n += len(y)
        acc = evaluate(model, test_loader, dev)
        note(f"epoch {ep + 1:2d}: train loss {tot / n:.4f}, test accuracy {acc:.4f} ({time.time() - t0:.0f} s)")

    model.eval()
    sd = {k: v.detach().cpu().float() for k, v in model.state_dict().items() if v.dtype.is_floating_point}
    torch.save(sd, out / "weights.pt")
    np.savez(out / "weights.npz", **{k: v.numpy() for k, v in sd.items()})
    raw = torchvision.datasets.CIFAR10(args.data, train=False, download=False)
    np.savez_compressed(out / "test_set.npz", x=np.asarray(raw.data, np.uint8), y=np.asarray(raw.targets, np.int64))
    acc = evaluate(model, test_loader, dev)
    xs = torch.stack([test_set[i][0] for i in range(N_REFERENCE)]).to(dev)
    with torch.no_grad():
        logits = model(xs).cpu().numpy().astype(np.float32)
    np.savez(out / "reference.npz", logits=logits, test_accuracy=np.float64(acc), mean=np.array(MEAN),
             std=np.array(STD))
    note(f"final test accuracy (evaluation mode, 10000 images): {acc:.4f}")
    log.close()
    names = ["weights.npz", "weights.pt", "test_set.npz", "reference.npz", "train_log.txt",
             Path(__file__).name]
    if not (out / Path(__file__).name).exists():
        (out / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    with open(out / "SHA256SUMS.txt", "w", encoding="utf-8") as fh:
        for nm in names:
            fh.write(f"{sha256(out / nm)}  {nm}\n")
    with zipfile.ZipFile(out / "e14_outputs.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for nm in names + ["SHA256SUMS.txt"]:
            z.write(out / nm, nm)
    print((out / "SHA256SUMS.txt").read_text())


if __name__ == "__main__":
    main()
