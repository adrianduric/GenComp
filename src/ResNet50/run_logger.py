import csv
import os

import torch


class RunLogger:
    """Collects one row of metrics per epoch and writes them to metrics.csv in log_dir."""

    def __init__(self, log_dir):
        self.log_dir = log_dir
        self.rows = []

    def log_epoch(self, **kwargs):
        self.rows.append(
            {
                k: v.item() if isinstance(v, torch.Tensor) else v
                for k, v in kwargs.items()
            }
        )

    def save(self):
        if not self.rows:
            return
        path = os.path.join(self.log_dir, "metrics.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.rows[0].keys())
            w.writeheader()
            w.writerows(self.rows)
