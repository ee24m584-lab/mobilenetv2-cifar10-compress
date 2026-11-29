"""Train MobileNet-v2 on CIFAR-10 (baseline, Q1). Logs to W&B and saves best checkpoint."""
import argparse
import json
import os

import torch
import torch.nn as nn
import wandb

from data import get_cifar10
from evaluate import evaluate
from models import build_mobilenetv2
from utils import set_seed


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--width_mult", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--cutout", type=int, default=1)
    p.add_argument("--amp", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--save_path", default="./checkpoints/mbv2_baseline.pt")
    p.add_argument("--project", default="cs6886w-a2-mobilenetv2")
    p.add_argument("--no_wandb", action="store_true")
    return p.parse_args()


def main():
    a = parse_args()
    wandb.init(project=a.project, config=vars(a), name="baseline",
               mode="disabled" if a.no_wandb else "online")
    set_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = get_cifar10(a.batch_size, a.data_dir, a.num_workers,
                                            bool(a.cutout), a.seed)
    model = build_mobilenetv2(a.width_mult, a.dropout).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=a.momentum,
                          nesterov=True, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, epochs=a.epochs,
                                                steps_per_epoch=len(train_loader), pct_start=0.2)
    crit = nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)
    use_amp = bool(a.amp) and dev.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    os.makedirs(os.path.dirname(a.save_path), exist_ok=True)
    best, hist = 0.0, []
    for ep in range(a.epochs):
        model.train()  # re-enter train mode every epoch (evaluate() switches to eval)
        ls, corr, tot = 0.0, 0, 0
        for x, y in train_loader:
            x = x.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, enabled=use_amp):
                out = model(x)
                loss = crit(out, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            ls += loss.item() * y.size(0)
            corr += out.argmax(1).eq(y).sum().item()
            tot += y.size(0)
        vl, va = evaluate(model, test_loader, dev)
        rec = dict(epoch=ep, train_loss=ls / tot, train_acc=100 * corr / tot, val_loss=vl, val_acc=va)
        hist.append(rec)
        wandb.log(rec)
        print(" | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                         for k, v in rec.items()), flush=True)
        if va > best:
            best = va
            torch.save({"model": model.state_dict(), "config": vars(a), "val_acc": va}, a.save_path)
    with open(a.save_path.replace(".pt", "_history.json"), "w") as f:
        json.dump(hist, f)
    wandb.summary["best_val_acc"] = best
    print(f"best test acc {best:.2f}%")
    wandb.finish()


if __name__ == "__main__":
    main()
