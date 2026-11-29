"""Compress a trained MobileNet-v2 and report accuracy / in-memory size.

    python test.py --weight_quant_bits 8 --activation_quant_bits 8
    python test.py --weight_quant_bits 4 --activation_quant_bits 6 --qat_epochs 3
"""
import argparse
import json

import torch
import torch.nn as nn
import wandb

from compress import (activation_report, calibrate, convert, fp32_model_bytes, freeze,
                      set_act_mode, weight_size_report)
from data import get_cifar10
from evaluate import evaluate
from models import build_mobilenetv2
from utils import set_seed

MB = 1024 ** 2


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="./checkpoints/mbv2_baseline.pt")
    p.add_argument("--weight_quant_bits", type=int, default=8)
    p.add_argument("--activation_quant_bits", type=int, default=8)
    p.add_argument("--first_last_bits", type=int, default=8, help="bits for first conv + classifier")
    p.add_argument("--granularity", default="per_channel", choices=["per_channel", "per_tensor"])
    p.add_argument("--act_pct", type=float, default=100.0, help="activation clipping percentile")
    p.add_argument("--calib_batches", type=int, default=8)
    p.add_argument("--qat_epochs", type=int, default=0, help="quantisation-aware fine-tune epochs")
    p.add_argument("--qat_lr", type=float, default=0.01)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--project", default="cs6886w-a2-compression")
    p.add_argument("--wandb", action="store_true")
    return p.parse_args(argv)


def load_baseline(path, device):
    ck = torch.load(path, map_location=device)
    c = ck["config"]
    m = build_mobilenetv2(c["width_mult"], c["dropout"]).to(device)
    m.load_state_dict(ck["model"])
    return m.eval()


def qat(qm, train_loader, test_loader, device, epochs, lr):
    """Quantisation-aware fine-tuning with straight-through estimators (own implementation)."""
    opt = torch.optim.SGD(qm.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(train_loader))
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    for ep in range(epochs):
        qm.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            crit(qm(x), y).backward()
            opt.step()
            sched.step()
        print(f"  qat epoch {ep}: test acc {evaluate(qm, test_loader, device)[1]:.2f}", flush=True)


def run(a, loaders=None):
    set_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = loaders or get_cifar10(a.batch_size, a.data_dir, a.num_workers, True, a.seed)
    base = load_baseline(a.checkpoint, dev)
    base_acc = evaluate(base, test_loader, dev)[1]
    base_bytes = fp32_model_bytes(base)

    qm = convert(base, a.weight_quant_bits, a.activation_quant_bits, a.first_last_bits,
                 a.granularity == "per_channel", a.act_pct).to(dev)
    calibrate(qm, train_loader, dev, a.calib_batches)
    ptq_acc = evaluate(qm, test_loader, dev)[1]
    if a.qat_epochs > 0:
        qat(qm, train_loader, test_loader, dev, a.qat_epochs, a.qat_lr)
    freeze(qm)                                   # real N-bit packed storage from here on
    acc = evaluate(qm, test_loader, dev)[1]

    # activation memory: really pack the codes of every layer output for a single image
    set_act_mode(qm, "quant", measure=True)
    with torch.no_grad():
        qm(next(iter(test_loader))[0][:1].to(dev))
    ar = activation_report(qm)
    set_act_mode(qm, "quant", measure=False)
    wr = weight_size_report(qm)

    # "weights" include everything the model must hold besides activations
    w_ratio = base_bytes / wr["total"]
    a_ratio = ar["fp32_total"] / ar["packed_total"]
    total_ratio = (base_bytes + ar["fp32_total"]) / (wr["total"] + ar["packed_total"])
    res = dict(baseline_acc=base_acc, ptq_acc=ptq_acc, acc=acc,
               acc_drop=base_acc - acc,
               weight_bits=a.weight_quant_bits, act_bits=a.activation_quant_bits,
               first_last_bits=a.first_last_bits, granularity=a.granularity,
               act_pct=a.act_pct, qat_epochs=a.qat_epochs,
               baseline_size_mb=base_bytes / MB, model_size_mb=wr["total"] / MB,
               weight_ratio=w_ratio, act_ratio=a_ratio, total_ratio=total_ratio,
               act_fp32_kb=ar["fp32_total"] / 1024, act_packed_kb=ar["packed_total"] / 1024,
               act_peak_ratio=ar["fp32_peak"] / ar["packed_peak"],
               **{f"size_{k}_bytes": v for k, v in wr.items()})
    return res


if __name__ == "__main__":
    args = parse_args()
    wandb.init(project=args.project, config=vars(args), mode="online" if args.wandb else "disabled")
    out = run(args)
    wandb.log(out)
    print(json.dumps(out, indent=2))
