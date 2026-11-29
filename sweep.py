"""Q3: run the compression pipeline over many settings, one W&B run each.

    python sweep.py            # runs every config in CONFIGS, logs to W&B (parallel coordinates)
"""
import argparse

import wandb

from data import get_cifar10
from test import parse_args, run

# (weight_bits, act_bits, granularity, first_last_bits, act_pct, qat_epochs)
CONFIGS = [
    (8, 8, "per_channel", 8, 100.0, 0),
    (8, 8, "per_tensor", 8, 100.0, 0),
    (6, 8, "per_channel", 8, 100.0, 0),
    (6, 6, "per_channel", 8, 99.99, 0),
    (4, 8, "per_channel", 8, 100.0, 0),
    (4, 6, "per_channel", 8, 99.99, 0),
    (4, 8, "per_channel", 8, 100.0, 3),
    (4, 6, "per_channel", 8, 99.99, 3),
    (4, 4, "per_channel", 8, 99.99, 3),
    (3, 6, "per_channel", 8, 99.99, 3),
    (3, 4, "per_channel", 8, 99.99, 3),
    (2, 6, "per_channel", 8, 99.99, 5),
    (2, 4, "per_channel", 8, 99.99, 5),
    (3, 8, "per_channel", 8, 100.0, 3),
]

if __name__ == "__main__":
    sp = argparse.ArgumentParser()
    sp.add_argument("--project", default="cs6886w-a2-compression")
    sp.add_argument("--only", type=int, nargs="*", help="indices of CONFIGS to run")
    sa = sp.parse_args()
    loaders = None
    for i, (wb, ab, gran, fl, pct, qe) in enumerate(CONFIGS):
        if sa.only is not None and i not in sa.only:
            continue
        a = parse_args([f"--weight_quant_bits={wb}", f"--activation_quant_bits={ab}",
                        f"--granularity={gran}", f"--first_last_bits={fl}",
                        f"--act_pct={pct}", f"--qat_epochs={qe}", f"--project={sa.project}"])
        loaders = loaders or get_cifar10(a.batch_size, a.data_dir, a.num_workers, True, a.seed)
        wandb.init(project=sa.project, config=vars(a), name=f"w{wb}_a{ab}_{gran}_qat{qe}", reinit=True)
        res = run(a, loaders)
        wandb.log(res)
        for k, v in res.items():
            wandb.summary[k] = v
        print(i, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()
                  if k in ("acc", "ptq_acc", "weight_ratio", "act_ratio", "total_ratio", "model_size_mb")},
              flush=True)
        wandb.finish()
