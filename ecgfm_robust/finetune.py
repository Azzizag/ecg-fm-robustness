"""Stage 2: fine-tuning recipes compared in the study.

  clean : BCE on clean inputs only (standard fine-tuning)
  aug   : BCE on an input that is corrupted with probability p_aug
  ccft  : corruption-consistent fine-tuning
          L = BCE(f(x), y) + BCE(f(x~), y) + lambda * (1 - cos(z, z~))
          x~ = same record with a random TRAINING-POOL corruption.

One corruption family (default: electrode motion 'em') is held out from
training and only appears at test time, so a gain on it measures
generalisation to an unseen artifact, not memorisation of the training noise.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import corruptions as C
from . import data as D
from . import preprocess as P
from .leads import LEAD_SCENARIOS, apply_lead_scenario

FS = 500


# ------------------------------------------------------------ baseline CNN
class _Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 7, stride, 3, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 7, 1, 3, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.skip = (nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))
                     if stride != 1 or cin != cout else nn.Identity())

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        return F.relu(self.b2(self.c2(y)) + self.skip(x))


class ResNet1D(nn.Module):
    """From-scratch reference (3.3M parameters). Input (B, 12, 5000)."""
    dim = 256

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(12, 64, 15, 2, 7, bias=False), nn.BatchNorm1d(64), nn.ReLU(),
                                  nn.MaxPool1d(3, 2, 1))
        chans, layers, cin = [64, 128, 192, 256], [], 64
        for i, c in enumerate(chans):
            layers += [_Block(cin, c, 1 if i == 0 else 2), _Block(c, c, 1)]
            cin = c
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        return self.body(self.stem(x)).mean(-1)


# --------------------------------------------------------- encoder wrappers
class Backbone(nn.Module):
    """Uniform interface: forward(prepped tensor) -> (B, dim) embedding."""

    def __init__(self, kind, repo_dir=None, ckpt=None, setting="P"):
        super().__init__()
        self.kind, self.setting = kind, setting
        if kind == "baseline":
            self.net, self.dim = ResNet1D(), ResNet1D.dim
        elif kind == "ecgfounder":
            from .encoders import ECGFounderEncoder
            self.net, self.dim = ECGFounderEncoder(repo_dir, ckpt, device="cpu").model, 1024
        elif kind == "jepa":
            from .encoders import JEPAEncoder
            self.net, self.dim = JEPAEncoder(repo_dir, ckpt, device="cpu").model, 768
        else:
            raise ValueError(kind)

    def prep(self, x):
        """Same P/R settings as Stage 1, so a model is trained and tested
        with the same front-end."""
        return P.model_input(self.kind, x, self.setting)

    def forward(self, x):
        if self.kind == "ecgfounder":
            return self.net(x)[1]
        if self.kind == "jepa":
            return self.net.representation(x)
        return self.net(x)


class Classifier(nn.Module):
    def __init__(self, backbone, n_classes):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.dim, n_classes)

    def forward(self, x):
        z = self.backbone(x)
        return self.head(z), z


# ------------------------------------------------------------------ data
TRAIN_KINDS = ("bw", "ma", "powerline", "white", "leads")


def random_train_corruption(x, bank, rng, kinds, snr_range=(0, 24)):
    kind = kinds[rng.integers(len(kinds))]
    snr = rng.uniform(*snr_range)
    if kind in ("bw", "ma", "em"):
        return C.add_nstdb_noise(x, bank, kind, snr, rng, pool="train")
    if kind == "powerline":
        return C.add_powerline(x, FS, snr, rng)
    if kind == "white":
        return C.add_white_noise(x, snr, rng)
    if kind == "leads":
        names = [k for k in LEAD_SCENARIOS if k != "full"]
        return apply_lead_scenario(x, LEAD_SCENARIOS[names[rng.integers(len(names))]])[0]
    raise ValueError(kind)


class TwoViewDataset(torch.utils.data.Dataset):
    def __init__(self, root, df, y, prep, bank, kinds, mode, p_aug=0.5, seed=0):
        self.root, self.df, self.y, self.prep = root, df, y.astype(np.float32), prep
        self.bank, self.kinds, self.mode, self.p_aug = bank, kinds, mode, p_aug
        self.seed = seed

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i, np.random.randint(1 << 30)))
        x = D.load_signal(self.root, self.df.iloc[i]["filename_hr"])
        if self.mode == "clean":
            a = b = x
        elif self.mode == "aug":
            a = random_train_corruption(x, self.bank, rng, self.kinds) if rng.random() < self.p_aug else x
            b = a
        else:  # ccft
            a, b = x, random_train_corruption(x, self.bank, rng, self.kinds)
        return (torch.from_numpy(self.prep(a)), torch.from_numpy(self.prep(b)),
                torch.from_numpy(self.y[i]))


def loss_fn(model, xa, xb, y, mode, lam):
    la, za = model(xa)
    if mode != "ccft":
        return F.binary_cross_entropy_with_logits(la, y)
    lb, zb = model(xb)
    cons = (1 - F.cosine_similarity(za, zb, dim=1)).mean()
    return (F.binary_cross_entropy_with_logits(la, y) + F.binary_cross_entropy_with_logits(lb, y)
            + lam * cons)


def param_groups(model, lr_backbone, lr_head, wd):
    return [{"params": model.backbone.parameters(), "lr": lr_backbone, "weight_decay": wd},
            {"params": model.head.parameters(), "lr": lr_head, "weight_decay": wd}]
