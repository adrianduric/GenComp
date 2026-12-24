# Copyright (c) 2018-2019, NVIDIA CORPORATION
# Copyright (c) 2017-      Facebook, Inc
#
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
import json
import os
import sys
import time
from copy import deepcopy
from functools import wraps
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.cuda.amp import autocast
from torch.nn.parallel import DistributedDataParallel as DDP

try:
    import wandb
except ImportError:
    wandb = None

from . import logger as log
from . import utils
from .logger import TrainingMetrics, ValidationMetrics
from .models.common import EMA

# communication_hooks/ is in src/
sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
)

from communication_hooks import powerSGD_hook as powerSGD
from communication_hooks import default_hooks as default

# New imports for GenComp
from communication_hooks.powersgd import (
    PowerSGDState,
    find_compressible_modules,
    powerSGD_hook,
)
from communication_hooks.step_timer import cuda_event_pair, get_step_timer, init_step_timer
from memory_logger import log_memory


class TimedAllReduceState:
    """Minimal state used to time uncompressed DDP allreduce communication."""

    def __init__(self, process_group):
        self.process_group = process_group
        self.iter = 0

        # Compression-style counters kept for logger compatibility.
        self.total_numel_before_compression = 0
        self.total_numel_after_compression = 0
        self.epoch_numel_before_compression = 0
        self.epoch_numel_after_compression = 0
        self.bytes_comm_epoch = 0
        self.bytes_uncompressed_epoch = 0

        # Communication timing counters.
        self.comm_time_epoch_s = 0.0
        self.comm_time_total_s = 0.0
        self.iter_comm_time_s = 0.0
        self.last_iter_comm_time_s = 0.0

    def maybe_increase_iter(self, bucket):
        if bucket.is_last():
            self.iter += 1

    def compression_stats(self):
        compress_rate = (
            self.total_numel_before_compression / self.total_numel_after_compression
            if self.total_numel_after_compression > 0
            else 1.0
        )
        return (
            compress_rate,
            self.total_numel_before_compression,
            self.total_numel_after_compression,
        )


def timed_allreduce_hook(
    state: TimedAllReduceState, bucket: torch.distributed.GradBucket
) -> torch.futures.Future[torch.Tensor]:
    """Vanilla allreduce hook with wall-clock communication timing."""
    process_group = state.process_group
    group_to_use = (
        process_group if process_group is not None else torch.distributed.group.WORLD
    )

    input_tensor = bucket.buffer()
    numel = input_tensor.numel()

    # Unflatten the 1-D buffer into one gradient tensor per parameter.
    tensors = bucket.gradients()
    for tensor in tensors:
        matrix = tensor.view(tensor.shape[0], -1)
        n, m = matrix.shape
        state.bytes_comm_epoch += n * m
        state.bytes_uncompressed_epoch += n * m

    state.total_numel_before_compression += numel
    state.total_numel_after_compression += numel
    state.epoch_numel_before_compression += numel
    state.epoch_numel_after_compression += numel

    step_timer = get_step_timer()
    if step_timer is not None:
        _comm_start_ev, _comm_end_ev = cuda_event_pair()
        _comm_start_ev.record()
    comm_start_s = time.perf_counter()
    fut = default._allreduce_fut(group_to_use, input_tensor)

    def finalize(fut):
        bucket_comm_time_s = time.perf_counter() - comm_start_s
        state.iter_comm_time_s += bucket_comm_time_s
        if step_timer is not None:
            _comm_end_ev.record()
            step_timer.add_comm_event_pair(_comm_start_ev, _comm_end_ev)
        if bucket.is_last():
            state.last_iter_comm_time_s = state.iter_comm_time_s
            state.comm_time_epoch_s += state.last_iter_comm_time_s
            state.comm_time_total_s += state.last_iter_comm_time_s
            state.iter_comm_time_s = 0.0

        state.maybe_increase_iter(bucket)
        return fut.value()

    return fut.then(finalize)


def _rank_0_wandb_active() -> bool:
    if wandb is None or wandb.run is None:
        return False
    if torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    return True


def _flatten_opt_compress_params(opt_compress_param) -> list:
    flat_params = []
    if not isinstance(opt_compress_param, (list, tuple)):
        return flat_params

    for bucket_params in opt_compress_param:
        if isinstance(bucket_params, (list, tuple)):
            params_iter = bucket_params
        else:
            params_iter = (bucket_params,)

        for param in params_iter:
            try:
                flat_params.append(int(param))
            except (TypeError, ValueError):
                continue

    return flat_params


_layerwise_opt_param_history_table = None


def _build_layerwise_histogram(layerwise_params: list):
    if not layerwise_params:
        return None

    # Build one histogram bin per layer index where each bin value is that layer's rank.
    bin_edges = [idx - 0.5 for idx in range(len(layerwise_params) + 1)]
    return wandb.Histogram(np_histogram=(layerwise_params, bin_edges))


def _append_layerwise_history(epoch: int, layerwise_params: list):
    global _layerwise_opt_param_history_table

    if _layerwise_opt_param_history_table is None:
        _layerwise_opt_param_history_table = wandb.Table(
            columns=["epoch", "layer_idx", "compression_param"]
        )

    for layer_idx, compression_param in enumerate(layerwise_params):
        _layerwise_opt_param_history_table.add_data(
            epoch + 1,
            layer_idx,
            compression_param,
        )

    return _layerwise_opt_param_history_table


def _epoch_metrics(
    epoch: int,
    epoch_time_s: float,
    cumulative_time_s: float,
    train_metrics: TrainingMetrics,
    val_metrics_map: Dict[str, ValidationMetrics],
    trainer: "Trainer",
    numel_before_at_epoch_start: int,
    numel_after_at_epoch_start: int,
) -> dict:
    def _meter_epoch(metrics_obj, key):
        logger_obj = metrics_obj.logger
        if logger_obj is None or key not in logger_obj.metrics:
            return None
        return logger_obj.metrics[key]["meter"].get_epoch()

    state = getattr(trainer.executor, "state", None)
    numel_uncompressed = (
        getattr(state, "total_numel_before_compression", 0) - numel_before_at_epoch_start
    )
    numel_communicated = (
        getattr(state, "total_numel_after_compression", 0) - numel_after_at_epoch_start
    )
    communication_time_epoch_s = float(getattr(state, "comm_time_epoch_s", 0.0))
    val = val_metrics_map.get("val")
    step_timer = get_step_timer()
    return {
        "epoch": epoch + 1,
        "epoch_time": epoch_time_s,
        "cumulative_time": cumulative_time_s,
        "train_loss": _meter_epoch(train_metrics, "train.loss"),
        "val_loss": None if val is None else _meter_epoch(val, "val.loss"),
        "val_accuracy": None if val is None else _meter_epoch(val, "val.top1"),
        "val_top5_accuracy": None if val is None else _meter_epoch(val, "val.top5"),
        "numel_communicated": numel_communicated,
        "numel_uncompressed": numel_uncompressed,
        "compression_ratio": (
            numel_uncompressed / numel_communicated if numel_communicated > 0 else 1.0
        ),
        "communication_time_epoch_s": communication_time_epoch_s,
        "communication_time_cumulative_s": float(
            getattr(state, "comm_time_total_s", communication_time_epoch_s)
        ),
        "throughput": _meter_epoch(train_metrics, "train.total_ips"),
        "lr": trainer.optimizer.param_groups[0]["lr"],
        **(step_timer.epoch_averages() if step_timer is not None else {}),
    }


def _log_epoch_to_wandb(epoch: int, metrics: dict, trainer: "Trainer", log_layer_plots: bool) -> None:
    payload = dict(metrics)
    state = getattr(trainer.executor, "state", None)
    opt_compress_params_flat = _flatten_opt_compress_params(
        getattr(state, "opt_compress_param", [])
    )
    if opt_compress_params_flat:
        payload["compression.opt_params_per_layer_json"] = json.dumps(
            opt_compress_params_flat
        )
        payload["compression.opt_params_per_layer_hist"] = wandb.Histogram(
            opt_compress_params_flat
        )
        if log_layer_plots:
            payload["compression.opt_params_by_layer_hist"] = _build_layerwise_histogram(
                opt_compress_params_flat
            )
            payload["compression.opt_params_by_layer_history"] = _append_layerwise_history(
                epoch, opt_compress_params_flat
            )

    wandb.log(payload)


class Executor:
    def __init__(
        self,
        model: nn.Module,
        loss: Optional[nn.Module],
        cuda: bool = True,
        memory_format: torch.memory_format = torch.contiguous_format,
        amp: bool = False,
        scaler: Optional[torch.cuda.amp.GradScaler] = None,
        divide_loss: int = 1,
        ts_script: bool = False,
        state=None,
    ):
        assert not (amp and scaler is None), "Gradient Scaler is needed for AMP"

        def xform(m: nn.Module) -> nn.Module:
            if cuda:
                m = m.cuda()
            m.to(memory_format=memory_format)
            return m

        self.model = xform(model)
        #self.optimizer = optimizer
        #self.train_loader = train_loader
        if ts_script:
            self.model = torch.jit.script(self.model)
        self.ts_script = ts_script
        self.loss = xform(loss) if loss is not None else None
        self.amp = amp
        self.scaler = scaler
        self.is_distributed = False
        self.divide_loss = divide_loss
        self.state = state
        self._fwd_bwd = None
        self._forward = None
        if cuda and torch.cuda.is_available():
            init_step_timer(torch.cuda.current_device())

    def reset_epoch_timers(self):
        _step_timer = get_step_timer()
        if _step_timer is not None:
            _step_timer.reset_epoch()

    def distributed(self, gpu_id, train_loader_len, optimizer, train_loader,
                    comp_scheme="none", framework=None, powersgd_rank=4,
                    start_compression=8, adjust_freq=1,
                    start_powersgd_iter=50, min_compression_rate=2.0,
                    use_error_feedback=True, warm_start=True,
                    orthogonalization_epsilon=0.0, error_measure="CSDiv",
                    adjust_alpha=1.0, adjust_beta=2.0, adjust_gamma=0.5, adjust_delta=1e-2,
                    error_method_iter=5, rank_step=1, acc_iter=10,
                    warmup_after_adjusting=False, one_shot_DP=False,
                    use_snapshot=True, activation_cap=0, log_dir=None):
        self.is_distributed = True
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self.model = DDP(self.model, device_ids=[gpu_id], output_device=gpu_id)

        global_rank0 = int(os.environ.get("RANK", "0")) == 0
        if adjust_freq < 0:
            adjust_freq = train_loader_len
            if global_rank0:
                print(f"[Config] adjust_freq resolved to train_loader_len = {adjust_freq}", flush=True)

        # Resolve compression warmup: iter-based flag wins if set; otherwise
        # fall back to epoch-based --start_compression * train_loader_len.
        if start_powersgd_iter is not None:
            start_iter = start_powersgd_iter
            start_iter_src = "start_compression_iter"
        else:
            start_iter = start_compression * train_loader_len
            start_iter_src = f"start_compression*len(loader)={start_compression}*{train_loader_len}"
        if global_rank0:
            print(f"[Config] start_powerSGD_iter={start_iter} (from {start_iter_src})")

        state = None
        if comp_scheme == "none":
            state = TimedAllReduceState(torch.distributed.group.WORLD)
            self.model.register_comm_hook(state, timed_allreduce_hook)
            if global_rank0:
                print("[rank0] Using timed allreduce hook (no compression)", flush=True)

        elif framework == "uniform":
            if global_rank0:
                print(f"Registering PowerSGD rank={powersgd_rank} start_iter={start_iter}")
            state = powerSGD.PowerSGDState(torch.distributed.group.WORLD,
                                           matrix_approximation_rank=powersgd_rank,
                                           warm_start=False,
                                           start_powerSGD_iter=start_iter)
            self.model.register_comm_hook(state, powerSGD.powerSGD_hook)

        else:
            if global_rank0:
                print(f"Registering GenComp rank={powersgd_rank} error_measure={error_measure} framework={framework}")
            state = PowerSGDState(torch.distributed.group.WORLD,
                                  matrix_approximation_rank=powersgd_rank,
                                  start_powerSGD_iter=start_iter,
                                  min_compression_rate=min_compression_rate,
                                  use_error_feedback=use_error_feedback,
                                  warm_start=warm_start,
                                  orthogonalization_epsilon=orthogonalization_epsilon,
                                  adjust_freq=adjust_freq,
                                  adjust_alpha=adjust_alpha,
                                  adjust_beta=adjust_beta,
                                  adjust_gamma=adjust_gamma,
                                  adjust_delta=adjust_delta,
                                  error_measure=error_measure,
                                  adaptive_comp_framework=framework,
                                  error_method_iter=error_method_iter,
                                  rank_step=rank_step,
                                  acc_iter=acc_iter,
                                  warmup_after_adjusting=warmup_after_adjusting,
                                  model=self.model,
                                  optimizer=optimizer,
                                  train_loader=train_loader,
                                  update_compression_params=True,
                                  one_shot_DP=one_shot_DP,
                                  use_snapshot=use_snapshot,
                                  activation_cap=activation_cap,
                                  log_dir=log_dir,)
            self.model.register_comm_hook(state, powerSGD_hook)
            self.state = state
            if global_rank0:
                def register_activation_hooks(model, state):

                    def make_hook(param):
                        # Keyed by id(param) so the hook lookup in the comm hook
                        # (state.layer_inputs_by_param.get(id(param))) always finds the
                        # right activation regardless of bucket ordering.
                        def hook(module, inputs, output):
                            # Skip during validation: forward-pass sim uses
                            # training-batch activations, and val passes would
                            # overwrite with wrong-batch tensors while paying
                            # ~53 Python-callback costs per batch.
                            if not module.training:
                                return
                            if not state.iter_capture_active:
                                return
                            x = inputs[0].detach()
                            if state.activation_cap > 0:
                                x = x[:state.activation_cap]
                            state.layer_inputs_by_param[id(param)] = x
                        return hook

                    modules_to_compress = find_compressible_modules(model, state)

                    for module in modules_to_compress:
                        if isinstance(module, torch.nn.Conv2d):
                            conv_kwargs = {
                                "stride": module.stride,
                                "padding": module.padding,
                                "dilation": module.dilation,
                                "groups": module.groups,
                            }
                            state.conv_kwargs_by_param[id(module.weight)] = conv_kwargs
                        module.register_forward_hook(make_hook(module.weight))

                register_activation_hooks(self.model, state)

        self.state = state

        # Re-init step timer on rank 0 with per-step CSV path now that log_dir
        # is known. Executor.__init__ created a CSV-less timer earlier; this
        # overrides it so we get logs/<run>/step_timings.csv on rank 0 only.
        if torch.cuda.is_available() and global_rank0 and log_dir is not None:
            init_step_timer(
                torch.cuda.current_device(),
                csv_path=os.path.join(log_dir, "step_timings.csv"),
            )

        torch.cuda.current_stream().wait_stream(s)

    def _fwd_bwd_fn(
        self,
        input: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        step_timer = get_step_timer()
        if step_timer is not None:
            step_timer.fwd_begin()
        with autocast(enabled=self.amp):
            loss = self.loss(self.model(input), target)
            loss /= self.divide_loss
        if step_timer is not None:
            step_timer.fwd_end()

        if step_timer is not None:
            step_timer.bwd_begin()
        self.scaler.scale(loss).backward()
        if step_timer is not None:
            step_timer.bwd_end()

        return loss

    def _forward_fn(
        self, input: torch.Tensor, target: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad(), autocast(enabled=self.amp):
            output = self.model(input)
            loss = None if self.loss is None else self.loss(output, target)

        return output if loss is None else loss, output

    def optimize(self, fn):
        return fn

    @property
    def forward_backward(self):
        if self._fwd_bwd is None:
            if self.loss is None:
                raise NotImplementedError(
                    "Loss must not be None for forward+backward step"
                )
            self._fwd_bwd = self.optimize(self._fwd_bwd_fn)
        return self._fwd_bwd

    @property
    def forward(self):
        if self._forward is None:
            self._forward = self.optimize(self._forward_fn)
        return self._forward

    def train(self):
        self.model.train()
        if self.loss is not None:
            self.loss.train()

    def eval(self):
        self.model.eval()
        if self.loss is not None:
            self.loss.eval()


class Trainer:
    def __init__(
        self,
        executor: Executor,
        optimizer: torch.optim.Optimizer,
        grad_acc_steps: int,
        ema: Optional[float] = None,
    ):
        self.executor = executor
        self.optimizer = optimizer
        self.grad_acc_steps = grad_acc_steps
        self.use_ema = False
        if ema is not None:
            self.ema_executor = deepcopy(self.executor)
            self.ema = EMA(ema, self.ema_executor.model)
            self.use_ema = True

        self.optimizer.zero_grad(set_to_none=True)
        self.steps_since_update = 0

    def train(self):
        self.executor.train()
        if self.use_ema:
            self.ema_executor.train()

    def eval(self):
        self.executor.eval()
        if self.use_ema:
            self.ema_executor.eval()

    def train_step(self, input, target, step=None, epoch=None, batch_idx=None):
        loss = self.executor.forward_backward(input, target)

        self.steps_since_update += 1

        if self.steps_since_update == self.grad_acc_steps:
            if self.executor.scaler is not None:
                self.executor.scaler.step(self.optimizer)
                self.executor.scaler.update()
            else:
                self.optimizer.step()
            self.optimizer.zero_grad()
            self.steps_since_update = 0

        torch.cuda.synchronize()
        step_timer = get_step_timer()
        if step_timer is not None:
            # iter_global tracks state.iter (what start_powerSGD_iter compares
            # against in the comm hook). Falls back to the global step for
            # uncompressed runs where state has no iter attribute.
            _state = getattr(self.executor, "state", None)
            iter_global = getattr(_state, "iter", step) if _state is not None else step
            step_timer.step_end_and_flush(epoch, batch_idx, iter_global)

        if self.use_ema:
            self.ema(self.executor.model, step=step)

        return loss

    def validation_steps(self) -> Dict[str, Callable]:
        vsd: Dict[str, Callable] = {"val": self.executor.forward}
        if self.use_ema:
            vsd["val_ema"] = self.ema_executor.forward
        return vsd

    def state_dict(self) -> dict:
        res = {
            "state_dict": self.executor.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }
        if self.use_ema:
            res["state_dict_ema"] = self.ema_executor.model.state_dict()

        return res


def train(
    train_step,
    train_loader,
    lr_scheduler,
    log_fn,
    timeout_handler,
    prof=-1,
    step=0,
    epoch=0,
    memory_dir=None,
):
    interrupted = False

    end = time.time()

    data_iter = enumerate(train_loader)

    for i, (input, target) in data_iter:
        bs = input.size(0)
        lr = lr_scheduler(i)
        data_time = time.time() - end

        loss = train_step(input, target, step=step + i, epoch=epoch, batch_idx=i)
        if memory_dir is not None:
            log_memory(step + i + 1, torch.cuda.current_device(), memory_dir)
        it_time = time.time() - end

        with torch.no_grad():
            if torch.distributed.is_initialized():
                reduced_loss = utils.reduce_tensor(loss.detach())
            else:
                reduced_loss = loss.detach()

        log_fn(
            compute_ips=utils.calc_ips(bs, it_time - data_time),
            total_ips=utils.calc_ips(bs, it_time),
            data_time=data_time,
            compute_time=it_time - data_time,
            lr=lr,
            loss=reduced_loss.item(),
        )

        end = time.time()
        if prof > 0 and (i + 1 >= prof):
            time.sleep(5)
            break
        if ((i + 1) % 20 == 0) and timeout_handler.interrupted:
            time.sleep(5)
            interrupted = True
            break

    return interrupted


def validate(infer_fn, val_loader, log_fn, prof=-1, with_loss=True):
    top1 = log.AverageMeter()
    # switch to evaluate mode

    end = time.time()

    data_iter = enumerate(val_loader)

    for i, (input, target) in data_iter:
        bs = input.size(0)
        data_time = time.time() - end

        if with_loss:
            loss, output = infer_fn(input, target)
        else:
            output = infer_fn(input)

        with torch.no_grad():
            prec1, prec5 = utils.accuracy(output.data, target, topk=(1, 5))

            if torch.distributed.is_initialized():
                if with_loss:
                    reduced_loss = utils.reduce_tensor(loss.detach())
                prec1 = utils.reduce_tensor(prec1)
                prec5 = utils.reduce_tensor(prec5)
            else:
                if with_loss:
                    reduced_loss = loss.detach()

        prec1 = prec1.item()
        prec5 = prec5.item()
        infer_result = {
            "top1": (prec1, bs),
            "top5": (prec5, bs),
        }

        if with_loss:
            infer_result["loss"] = (reduced_loss.item(), bs)

        torch.cuda.synchronize()

        it_time = time.time() - end

        top1.record(prec1, bs)

        log_fn(
            compute_ips=utils.calc_ips(bs, it_time - data_time),
            total_ips=utils.calc_ips(bs, it_time),
            data_time=data_time,
            compute_time=it_time - data_time,
            **infer_result,
        )

        end = time.time()
        if (prof > 0) and (i + 1 >= prof):
            time.sleep(5)
            break

    return top1.get_val()


# Train loop {{{
def train_loop(
    trainer: Trainer,
    lr_scheduler,
    train_loader,
    train_loader_len,
    val_loader,
    logger,
    should_backup_checkpoint,
    best_prec1=0,
    start_epoch=0,
    end_epoch=0,
    early_stopping_patience=-1,
    prof=-1,
    skip_training=False,
    skip_validation=False,
    save_checkpoints=True,
    checkpoint_dir="./",
    checkpoint_filename="checkpoint.pth.tar",
    run_logger=None,
    log_layer_plots=False,
    memory_dir=None,
):
    train_metrics = TrainingMetrics(logger)
    val_metrics = {
        k: ValidationMetrics(logger, k) for k in trainer.validation_steps().keys()
    }
    training_step = trainer.train_step

    prec1 = -1
    if early_stopping_patience > 0:
        epochs_since_improvement = 0
    backup_prefix = (
        checkpoint_filename[: -len("checkpoint.pth.tar")]
        if checkpoint_filename.endswith("checkpoint.pth.tar")
        else ""
    )

    if int(os.environ.get("RANK", "0")) == 0:
        print(f"RUNNING EPOCHS FROM {start_epoch} TO {end_epoch}")
    _run_start_time = time.time()
    with utils.TimeoutHandler() as timeout_handler:
        interrupted = False
        for epoch in range(start_epoch, end_epoch):
            _epoch_start_time = time.time()
            trainer.executor.reset_epoch_timers()
            _hook_state = getattr(trainer.executor, "state", None)
            if _hook_state is not None:
                _numel_before_at_epoch_start = getattr(
                    _hook_state, "total_numel_before_compression", 0
                )
                _numel_after_at_epoch_start = getattr(
                    _hook_state, "total_numel_after_compression", 0
                )
                if hasattr(_hook_state, "comm_time_epoch_s"):
                    _hook_state.comm_time_epoch_s = 0.0
                if hasattr(_hook_state, "iter_comm_time_s"):
                    _hook_state.iter_comm_time_s = 0.0
                if hasattr(_hook_state, "last_iter_comm_time_s"):
                    _hook_state.last_iter_comm_time_s = 0.0
            else:
                _numel_before_at_epoch_start = 0
                _numel_after_at_epoch_start = 0
            if logger is not None:
                logger.start_epoch()
            if not skip_training:
                if logger is not None:
                    data_iter = logger.iteration_generator_wrapper(
                        train_loader, mode="train"
                    )
                else:
                    data_iter = train_loader

                trainer.train()
                interrupted = train(
                    training_step,
                    data_iter,
                    lambda i: lr_scheduler(trainer.optimizer, i, epoch),
                    train_metrics.log,
                    timeout_handler,
                    prof=prof,
                    step=epoch * train_loader_len,
                    epoch=epoch,
                    memory_dir=memory_dir,
                )

            if not skip_validation:
                trainer.eval()
                for k, infer_fn in trainer.validation_steps().items():
                    if logger is not None:
                        data_iter = logger.iteration_generator_wrapper(
                            val_loader, mode="val"
                        )
                    else:
                        data_iter = val_loader

                    step_prec1, _ = validate(
                        infer_fn,
                        data_iter,
                        val_metrics[k].log,
                        prof=prof,
                    )

                    if k == "val":
                        prec1 = step_prec1

                if prec1 > best_prec1:
                    is_best = True
                    best_prec1 = prec1
                else:
                    is_best = False
            else:
                is_best = False
                best_prec1 = 0

            if logger is not None:
                logger.end_epoch()

            _epoch_time_s = time.time() - _epoch_start_time
            _cumulative_time_s = time.time() - _run_start_time
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                metrics = _epoch_metrics(
                    epoch=epoch,
                    epoch_time_s=_epoch_time_s,
                    cumulative_time_s=_cumulative_time_s,
                    train_metrics=train_metrics,
                    val_metrics_map=val_metrics,
                    trainer=trainer,
                    numel_before_at_epoch_start=_numel_before_at_epoch_start,
                    numel_after_at_epoch_start=_numel_after_at_epoch_start,
                )
                if run_logger is not None:
                    run_logger.log_epoch(**metrics)
                if _rank_0_wandb_active():
                    _log_epoch_to_wandb(epoch, metrics, trainer, log_layer_plots)

            if save_checkpoints and (
                not torch.distributed.is_initialized()
                or torch.distributed.get_rank() == 0
            ):
                if should_backup_checkpoint(epoch):
                    backup_filename = "{}checkpoint-{}.pth.tar".format(
                        backup_prefix, epoch + 1
                    )
                else:
                    backup_filename = None
                checkpoint_state = {
                    "epoch": epoch + 1,
                    "best_prec1": best_prec1,
                    **trainer.state_dict(),
                }
                utils.save_checkpoint(
                    checkpoint_state,
                    is_best,
                    checkpoint_dir=checkpoint_dir,
                    backup_filename=backup_filename,
                    filename=checkpoint_filename,
                )

            if early_stopping_patience > 0:
                if not is_best:
                    epochs_since_improvement += 1
                else:
                    epochs_since_improvement = 0
                if epochs_since_improvement >= early_stopping_patience:
                    break
            if interrupted:
                break


# }}}
