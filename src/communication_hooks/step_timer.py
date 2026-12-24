import csv
import os
import time

import torch


class StepTimer:
    """Per-step timer for forward pass, backward pass, compression and communication."""

    _CSV_FIELDS = (
        "epoch",
        "step",
        "iter_global",
        "fwd_ms",
        "bwd_ms",
        "bwd_total_ms",
        "compression_ms",
        "comm_ms",
        "step_wall_ms",
    )

    def __init__(self, device, csv_path=None):
        self.device = device
        self._fwd_start = torch.cuda.Event(enable_timing=True)
        self._fwd_end = torch.cuda.Event(enable_timing=True)
        self._bwd_start = torch.cuda.Event(enable_timing=True)
        self._bwd_end = torch.cuda.Event(enable_timing=True)
        self._pending_compression_events = []
        self._pending_comm_events = []
        self._steps = 0
        self._wall_start = None

        self._csv_path = csv_path
        self._csv_file = None
        self._csv_writer = None
        if csv_path is not None:
            already_exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
            self._csv_file = open(csv_path, "a", buffering=1, newline="")
            self._csv_writer = csv.DictWriter(
                self._csv_file, fieldnames=self._CSV_FIELDS
            )
            if not already_exists:
                self._csv_writer.writeheader()

        self.reset_epoch()

    def reset_epoch(self):
        self.epoch_fwd_ms = 0.0
        self.epoch_bwd_ms = 0.0
        self.epoch_compression_ms = 0.0
        self.epoch_comm_ms = 0.0
        self._steps = 0

    def fwd_begin(self):
        self._wall_start = time.perf_counter()
        self._fwd_start.record()

    def fwd_end(self):
        self._fwd_end.record()

    def bwd_begin(self):
        self._bwd_start.record()

    def bwd_end(self):
        self._bwd_end.record()

    def add_compression_event_pair(self, start, end):
        """Queue a compression (start, end) CUDA event pair for resolution at step_end_and_flush()."""
        self._pending_compression_events.append((start, end))

    def add_comm_event_pair(self, start, end):
        """Queue a communication (start, end) CUDA event pair for resolution at step_end_and_flush()."""
        self._pending_comm_events.append((start, end))

    def step_end_and_flush(self, epoch=None, step=None, iter_global=None):
        torch.cuda.synchronize(self.device)
        step_wall_ms = (
            (time.perf_counter() - self._wall_start) * 1000.0
            if self._wall_start is not None
            else 0.0
        )

        fwd_ms = self._fwd_start.elapsed_time(self._fwd_end)
        bwd_total_ms = self._bwd_start.elapsed_time(self._bwd_end)

        compression_ms = 0.0
        for start, end in self._pending_compression_events:
            compression_ms += start.elapsed_time(end)
        self._pending_compression_events.clear()

        comm_ms = 0.0
        for start, end in self._pending_comm_events:
            comm_ms += start.elapsed_time(end)
        self._pending_comm_events.clear()

        bwd_ms = max(0.0, bwd_total_ms - compression_ms - comm_ms)

        self.epoch_fwd_ms += fwd_ms
        self.epoch_bwd_ms += bwd_ms
        self.epoch_compression_ms += compression_ms
        self.epoch_comm_ms += comm_ms
        self._steps += 1

        if (
            self._csv_writer is not None
            and epoch is not None
            and step is not None
            and iter_global is not None
        ):
            row = {
                "epoch": epoch,
                "step": step,
                "iter_global": iter_global,
                "fwd_ms": fwd_ms,
                "bwd_ms": bwd_ms,
                "bwd_total_ms": bwd_total_ms,
                "compression_ms": compression_ms,
                "comm_ms": comm_ms,
                "step_wall_ms": step_wall_ms,
            }
            assert tuple(row.keys()) == self._CSV_FIELDS
            self._csv_writer.writerow(row)

        return {
            "fwd_ms": fwd_ms,
            "bwd_ms": bwd_ms,
            "bwd_total_ms": bwd_total_ms,
            "compression_ms": compression_ms,
            "comm_ms": comm_ms,
            "step_wall_ms": step_wall_ms,
        }

    def epoch_averages(self):
        n = max(1, self._steps)
        return {
            "step_timer/fwd_ms": self.epoch_fwd_ms / n,
            "step_timer/bwd_ms": self.epoch_bwd_ms / n,
            "step_timer/compression_ms": self.epoch_compression_ms / n,
            "step_timer/comm_ms": self.epoch_comm_ms / n,
        }


_step_timer = None


def init_step_timer(device, csv_path=None):
    """Initialize the module-global StepTimer singleton. Call once per process."""
    global _step_timer
    _step_timer = StepTimer(device, csv_path=csv_path)
    return _step_timer


def get_step_timer():
    """Return the module-global StepTimer, or None if not yet initialized."""
    return _step_timer


def cuda_event_pair():
    """Create a (start, end) CUDA event pair on the current stream for later elapsed_time()."""
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    return start, end
