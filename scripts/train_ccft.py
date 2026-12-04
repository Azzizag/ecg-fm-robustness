"""Stage-2 training: clean / aug / ccft fine-tuning with early stopping.

    python scripts/train_ccft.py --ptbxl PATH --nstdb PATH --backbone ecgfounder \
        --repo ECGFounder --ckpt ECGFounder/checkpoint/12_lead_ECGFounder.pth \
        --mode ccft --lam 0.5 --seed 0 --out runs/ecgfounder_ccft_s0

Model selection uses fold 9 only: mean of clean val AUROC and val AUROC
under TRAINING-POOL corruptions. Fold 10 is never touched here.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ecgfm_robust import corruptions as C
from ecgfm_robust import data as D
from ecgfm_robust import finetune as FT
from ecgfm_robust import metrics as M


def evaluate(model, loader, device):
    model.eval()
    P, Y = [], []
    with torch.no_grad():
        for xa, _, y in loader:
            P.append(torch.sigmoid(model(xa.to(device))[0]).float().cpu().numpy())
            Y.append(y.numpy())
    return np.concatenate(Y), np.concatenate(P)


def main(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu"
    meta = D.load_ptbxl_meta(a.ptbxl)
    tr, va, _ = D.split(meta)
    if a.limit:
        tr, va = tr.head(a.limit), va.head(max(a.limit // 4, 8))
    ytr, yva = D.labels(tr), D.labels(va)
    keep = (ytr.sum(0) > 0) & (yva.sum(0) > 0)
    ytr, yva = ytr[:, keep], yva[:, keep]

    bank = C.NoiseBank.from_nstdb(a.nstdb)
    kinds = tuple(k for k in FT.TRAIN_KINDS if k != a.holdout)
    bb = FT.Backbone(a.backbone, a.repo, a.ckpt, setting=a.setting)
    model = FT.Classifier(bb, ytr.shape[1]).to(dev)

    mk = lambda df, y, mode, shuffle: torch.utils.data.DataLoader(
        FT.TwoViewDataset(a.ptbxl, df, y, bb.prep, bank, kinds, mode, seed=a.seed),
        batch_size=a.bs, shuffle=shuffle, num_workers=a.workers, drop_last=shuffle)
    dl_tr = mk(tr, ytr, a.mode, True)
    dl_va_clean = mk(va, yva, "clean", False)
    dl_va_corr = mk(va, yva, "aug", False)        # p_aug=0.5, training-pool noise only

    lr_bb = a.lr_head if a.backbone == "baseline" else a.lr_backbone
    opt = torch.optim.AdamW(FT.param_groups(model, lr_bb, a.lr_head, a.wd))
    steps = a.epochs * -(-len(dl_tr) // a.accum)
    warm = max(1, int(0.05 * steps))                # 5% linear warm-up, then cosine decay to 0
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: (t + 1) / warm if t < warm else 0.5 * (1 + np.cos(np.pi * (t - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))
    best, bad, log = -1, 0, []
    for ep in range(a.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        opt.zero_grad(set_to_none=True)
        for it, (xa, xb, y) in enumerate(dl_tr, 1):
            xa, xb, y = xa.to(dev), xb.to(dev), y.to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(dev == "cuda")):
                loss = FT.loss_fn(model, xa, xb, y, a.mode, a.lam) / a.accum
            scaler.scale(loss).backward()
            tot += loss.item() * a.accum
            if it % a.accum == 0 or it == len(dl_tr):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
        auc_c = M.macro_auroc(*evaluate(model, dl_va_clean, dev))
        auc_n = M.macro_auroc(*evaluate(model, dl_va_corr, dev))
        score = (auc_c + auc_n) / 2
        log.append({"epoch": ep, "loss": tot / max(len(dl_tr), 1), "val_clean": auc_c,
                    "val_corrupt": auc_n, "sec": time.time() - t0})
        print(log[-1])
        if score > best:
            best, bad = score, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                break
    json.dump({"args": vars(a), "log": log, "best_val_score": best}, open(out / "train_log.json", "w"), indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptbxl", required=True)
    ap.add_argument("--nstdb", required=True)
    ap.add_argument("--backbone", default="baseline", choices=["baseline", "ecgfounder", "jepa"])
    ap.add_argument("--repo"), ap.add_argument("--ckpt")
    ap.add_argument("--mode", default="ccft", choices=["clean", "aug", "ccft"])
    ap.add_argument("--holdout", default="em")
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation steps")
    ap.add_argument("--lr_backbone", type=float, default=1e-5)
    ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="runs/run")
    ap.add_argument("--setting", default="P", choices=["P", "R"])
    main(ap.parse_args())
