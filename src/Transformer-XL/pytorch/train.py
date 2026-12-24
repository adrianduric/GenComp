# coding: utf-8

# Copyright (c) 2019-2020, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import functools
import itertools
import logging
import math
import os
import shutil
import sys
import time
import json
import dllogger
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import wandb


from torch.nn.parallel import DistributedDataParallel

import lamb
import utils
from data_utils import get_lm_corpus
from mem_transformer import MemTransformerLM
from run_logger import RunLogger
from utils.data_parallel import BalancedDataParallel
from utils.exp_utils import AverageMeter
from utils.exp_utils import TimeoutHandler
from utils.exp_utils import benchmark
from utils.exp_utils import create_exp_dir
from utils.exp_utils import l2_promote
from utils.exp_utils import log_env_info
from utils.exp_utils import register_ignoring_timeout_handler

# communication_hooks/ is in src/
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from communication_hooks import powersgd, topk
from communication_hooks import powerSGD_hook as uniform_powersgd
from communication_hooks.powersgd import PowerSGDState, powerSGD_hook
from communication_hooks.step_timer import get_step_timer, init_step_timer
from communication_hooks.topk import TopKState, topk_hook


def register_activation_hooks(modules, state):
    """Registers a forward hook on each module that stores its input in state.layer_inputs_by_param while state.iter_capture_active is set."""

    def make_hook(param):
        # Keyed by id(param), so the communication hook finds each layer's activation regardless of the bucket order
        def hook(module, inputs, output):
            if not module.training or not state.iter_capture_active:
                return
            x = inputs[0].detach()
            if state.activation_cap > 0:
                x = x[: state.activation_cap]
            state.layer_inputs_by_param[id(param)] = x

        return hook

    for module in modules:
        module.register_forward_hook(make_hook(module.weight))


def register_adaptive_softmax_activation_hooks(model, state):
    # The projections emb_projs[i] of AdaptiveEmbedding and out_projs[i] of ProjectedAdaptiveLogSoftmax are raw parameters rather than the weight of a module, so register_activation_hooks cannot capture their inputs. Replacing the forward methods of these two modules does, and leaves the model files unchanged.
    inner = model.module if hasattr(model, "module") else model
    word_emb = getattr(inner, "word_emb", None)
    crit = getattr(inner, "crit", None)

    if (
        word_emb is not None
        and getattr(word_emb, "emb_projs", None) is not None
        and len(word_emb.emb_projs) > 0
    ):
        _patch_adaptive_embedding_forward(word_emb, state)

    if (
        crit is not None
        and getattr(crit, "out_projs", None) is not None
        and len(crit.out_projs) > 0
    ):
        _patch_proj_adaptive_logsoftmax_compute_logit(crit, state)


def _patch_adaptive_embedding_forward(word_emb, state):
    # The same code as AdaptiveEmbedding.forward in mem_transformer.py, plus the capture before each F.linear(_, emb_projs[i]). Evaluation passes are not captured, so they cannot overwrite the training activations.
    cap = lambda x: x if state.activation_cap <= 0 else x[: state.activation_cap]

    def patched_forward(inp):
        if word_emb.div_val == 1:
            embed = word_emb.emb_layers[0](inp)
            if word_emb.d_proj != word_emb.d_embed:
                if word_emb.training and state.iter_capture_active:
                    state.layer_inputs_by_param[id(word_emb.emb_projs[0])] = cap(
                        embed.detach()
                    )
                embed = F.linear(embed, word_emb.emb_projs[0])
        else:
            param = next(word_emb.parameters())
            inp_flat = inp.view(-1)
            emb_flat = torch.zeros(
                [inp_flat.size(0), word_emb.d_proj],
                dtype=param.dtype,
                device=param.device,
            )
            for i in range(len(word_emb.cutoffs)):
                l_idx, r_idx = word_emb.cutoff_ends[i], word_emb.cutoff_ends[i + 1]
                mask_i = (inp_flat >= l_idx) & (inp_flat < r_idx)
                indices_i = mask_i.nonzero(as_tuple=False).squeeze()
                if indices_i.numel() == 0:
                    continue
                inp_i = inp_flat.index_select(0, indices_i) - l_idx
                emb_i = word_emb.emb_layers[i](inp_i)
                if word_emb.training and state.iter_capture_active:
                    state.layer_inputs_by_param[id(word_emb.emb_projs[i])] = cap(
                        emb_i.detach()
                    )
                emb_i = F.linear(emb_i, word_emb.emb_projs[i]).to(emb_flat.dtype)
                emb_flat.index_copy_(0, indices_i, emb_i)
            embed = emb_flat.view(*inp.size(), word_emb.d_proj)

        embed.mul_(word_emb.emb_scale)
        return embed

    word_emb.forward = patched_forward


def _patch_proj_adaptive_logsoftmax_compute_logit(crit, state):
    # The same code as ProjectedAdaptiveLogSoftmax._compute_logit in utils/proj_adaptive_softmax.py, plus the capture before the einsum. A tied projection has the same id as the matching emb_projs[i], so the later capture overwrites the earlier one.
    # The layer computes hidden @ proj, while the communication hook simulates X @ proj.T, which needs a square proj.
    cap = lambda x: x if state.activation_cap <= 0 else x[: state.activation_cap]

    def patched_compute_logit(hidden, weight, bias, proj):
        if proj is None:
            logit = F.linear(hidden, weight, bias=bias)
        else:
            if crit.training and state.iter_capture_active:
                state.layer_inputs_by_param[id(proj)] = cap(hidden.detach())
            logit = torch.einsum("bd,de,ev->bv", hidden, proj, weight.t())
            if bias is not None:
                logit = logit + bias
        return logit

    crit._compute_logit = patched_compute_logit


def find_capturable_params(model):
    """Returns the ids of the parameters whose input an activation hook can capture: module weights and the projections of the adaptive embedding and softmax."""
    inner = model.module if hasattr(model, "module") else model

    capturable = {
        id(module.weight)
        for module in model.modules()
        if getattr(module, "weight", None) is not None and module.weight.ndim >= 2
    }

    word_emb = getattr(inner, "word_emb", None)
    if word_emb is not None and getattr(word_emb, "emb_projs", None) is not None:
        capturable.update(id(proj) for proj in word_emb.emb_projs)

    crit = getattr(inner, "crit", None)
    if crit is not None and getattr(crit, "out_projs", None) is not None:
        capturable.update(id(proj) for proj in crit.out_projs if proj is not None)

    return capturable


def register_uniform_powersgd(para_model, args):
    """Registers PyTorch's PowerSGD hook, which uses the same rank for every layer, and returns its state."""
    state = uniform_powersgd.PowerSGDState(
        torch.distributed.group.WORLD,
        matrix_approximation_rank=args.powersgd_rank,
        start_powerSGD_iter=args.start_compression_iter,
    )
    para_model.register_comm_hook(state, uniform_powersgd.powerSGD_hook)
    return state


def register_gencomp_powersgd(para_model, optimizer, tr_iter, args):
    """Registers the PowerSGD hook with GenComp's rank selection and returns its state."""
    state = PowerSGDState(
        torch.distributed.group.WORLD,
        model=para_model,
        optimizer=optimizer,
        train_loader=tr_iter,
        matrix_approximation_rank=args.powersgd_rank,
        start_powerSGD_iter=args.start_compression_iter,
        min_compression_rate=args.min_compression_rate,
        use_error_feedback=args.use_error_feedback,
        warm_start=args.warm_start,
        orthogonalization_epsilon=args.orthogonalization_epsilon,
        adjust_freq=args.adjust_freq,
        adjust_alpha=args.adjust_alpha,
        adjust_beta=args.adjust_beta,
        adjust_gamma=args.adjust_gamma,
        adjust_delta=args.adjust_delta,
        rank_step=args.rank_step,
        error_measure=args.error_measure,
        adaptive_comp_framework=args.adaptive_comp_framework,
        error_method_iter=args.error_method_iter,
        acc_iter=args.acc_iter,
        warmup_after_adjusting=args.warmup_after_adjusting,
        one_shot_DP=args.one_shot_dp,
        use_snapshot=not args.no_snapshot,
        activation_cap=args.activation_cap,
        log_dir=args.work_dir,
    )
    para_model.register_comm_hook(state, powerSGD_hook)
    return state


def register_topk(para_model, optimizer, tr_iter, args):
    """Registers the top-k hook, which covers every framework, and returns its state."""
    framework = args.adaptive_comp_framework
    state = TopKState(
        torch.distributed.group.WORLD,
        model=para_model,
        optimizer=optimizer,
        train_loader=tr_iter,
        k_ratio=args.k_ratio,
        start_topk_iter=args.start_compression_iter,
        min_compression_rate=args.min_compression_rate,
        index_el_count=args.index_el_count,
        # LEGACY's code sends the raw gradient: its layer-size top-k never adds the error-feedback memory (https://github.com/LEGACY-compression/LEGACY/blob/e52e0ca5b61ba64eeeca2cbcf3ebc6c02c538fcc/models/Transformer-XL/pytorch/compressor.py#L81-L83)
        use_error_feedback=framework != "legacy",
        adjust_freq=args.adjust_freq,
        adjust_alpha=args.adjust_alpha,
        adjust_delta=args.adjust_delta,
        error_measure=args.error_measure,
        adaptive_comp_framework=args.adaptive_comp_framework,
        acc_iter=args.acc_iter,
        use_snapshot=not args.no_snapshot,
        activation_cap=args.activation_cap,
        update_compression_params=framework != "uniform",
        one_shot_DP=args.one_shot_dp,
        accordion_mode="alone" if framework == "accordion" else None,
        accordion_k_low=args.accordion_k_low,
        accordion_k_high=args.accordion_k_high,
        accordion_eta=args.accordion_eta,
        legacy_mode="layer" if framework == "legacy" else None,
        legacy_splits=args.legacy_splits,
        legacy_k_ratios=args.legacy_k_ratios,
        log_dir=args.work_dir,
    )
    # Set on every rank, because all ranks must compress the same tensors
    state.capturable_param_ids = find_capturable_params(para_model)
    para_model.register_comm_hook(state, topk_hook)
    return state


def register_compression(para_model, optimizer, tr_iter, args):
    """Registers the communication hook for --comp_scheme and --adaptive_comp_framework on para_model and returns its state, or None without compression."""
    if args.comp_scheme == "none":
        return None

    if args.comp_scheme == "topk":
        state = register_topk(para_model, optimizer, tr_iter, args)
        find_compressible_modules = topk.find_compressible_modules
    elif args.adaptive_comp_framework == "uniform":
        return register_uniform_powersgd(para_model, args)
    else:
        state = register_gencomp_powersgd(para_model, optimizer, tr_iter, args)
        find_compressible_modules = powersgd.find_compressible_modules

    # Only rank 0 computes the error table, so only rank 0 captures activations
    if (
        args.adaptive_comp_framework == "gencomp_a"
        and utils.distributed.get_rank() == 0
    ):
        register_activation_hooks(find_compressible_modules(para_model, state), state)
        register_adaptive_softmax_activation_hooks(para_model, state)
    return state


def _rank_0_wandb_active():
    if wandb is None or wandb.run is None:
        return False
    if torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    return True


# W&B table with each layer's compression parameter over the training steps
_layerwise_opt_param_history_table = None


def _build_layerwise_histogram(layerwise_params):
    """Builds a histogram with one bin per layer, whose value is that layer's compression parameter (rank or k_ratio)."""
    bin_edges = [idx - 0.5 for idx in range(len(layerwise_params) + 1)]
    return wandb.Histogram(np_histogram=(layerwise_params, bin_edges))


def _append_layerwise_history(step, layerwise_params):
    """Appends each layer's compression parameter at this step to the history table and returns the table."""
    global _layerwise_opt_param_history_table

    if _layerwise_opt_param_history_table is None:
        _layerwise_opt_param_history_table = wandb.Table(
            columns=["step", "layer_idx", "compression_param"]
        )

    for layer_idx, compression_param in enumerate(layerwise_params):
        _layerwise_opt_param_history_table.add_data(step, layer_idx, compression_param)

    return _layerwise_opt_param_history_table


def _compression_metrics(compression_state):
    """Elements before and after compression, their ratio and the communication time, all cumulative: the hooks count from the start of compression and never reset."""
    before = getattr(compression_state, "total_numel_before_compression", 0)
    after = getattr(compression_state, "total_numel_after_compression", 0)
    return {
        "numel_uncompressed": before,
        "numel_communicated": after,
        "compression_ratio": before / after if after > 0 else 1.0,
        "communication_time_cumulative_s": getattr(
            compression_state, "comm_time_total_s", 0.0
        ),
    }


def _log_to_wandb(payload, step, compression_state=None, log_layer_plots=False):
    if not _rank_0_wandb_active():
        return

    wandb_payload = dict(payload)
    if compression_state is not None:
        before = getattr(compression_state, "total_numel_before_compression", 0)
        after = getattr(compression_state, "total_numel_after_compression", 0)
        if before > 0 or after > 0:
            wandb_payload.update(_compression_metrics(compression_state))
        elif hasattr(compression_state, "comm_time_total_s"):
            wandb_payload["communication_time_cumulative_s"] = (
                compression_state.comm_time_total_s
            )

        # One rank or k_ratio per layer; PyTorch's uniform PowerSGD state has no such list
        opt_compress_params = [
            param
            for bucket_params in getattr(compression_state, "opt_compress_param", [])
            for param in bucket_params
        ]
        if opt_compress_params:
            wandb_payload["compression.opt_params_per_layer_json"] = json.dumps(
                opt_compress_params
            )
            wandb_payload["compression.opt_params_per_layer_hist"] = wandb.Histogram(
                opt_compress_params
            )
            if log_layer_plots:
                wandb_payload["compression.opt_params_by_layer_hist"] = (
                    _build_layerwise_histogram(opt_compress_params)
                )
                wandb_payload["compression.opt_params_by_layer_history"] = (
                    _append_layerwise_history(step, opt_compress_params)
                )

    # Forward, backward, compression and communication time in ms, averaged over all steps so far
    step_timer = get_step_timer()
    if step_timer is not None:
        wandb_payload.update(step_timer.epoch_averages())

    wandb.log(wandb_payload, step=step)


MEMORY_COUNTERS = {
    "allocated": torch.cuda.memory_allocated,
    "max_allocated": torch.cuda.max_memory_allocated,
    "reserved": torch.cuda.memory_reserved,
    "max_reserved": torch.cuda.max_memory_reserved,
}


def read_memory_counters(device):
    """PyTorch's CUDA memory counters of this rank in bytes; the max_ counters cover the time since the last torch.cuda.reset_peak_memory_stats."""
    return {name: counter(device) for name, counter in MEMORY_COUNTERS.items()}


def write_memory_row(path, train_step, counters):
    """Appends one row (train_step and the counters) to this rank's memory CSV, writing the header first if the file is new."""
    new_file = not os.path.exists(path)
    with open(path, "a") as f:
        if new_file:
            f.write(",".join(["train_step", *counters]) + "\n")
        f.write(
            ",".join(str(value) for value in [train_step, *counters.values()]) + "\n"
        )


def log_memory_to_wandb(train_step, counters, device):
    """Gathers the counters of all ranks and logs rank 0's and, per counter, the maximum over the other ranks to W&B."""
    values = torch.tensor(list(counters.values()), dtype=torch.float64)
    gathered = torch.stack(utils.distributed.all_gather_tensors(values, device)).cpu()
    if not _rank_0_wandb_active():
        return
    payload = {
        f"memory/rank0_{name}_bytes": gathered[0, i].item()
        for i, name in enumerate(counters)
    }
    if len(gathered) > 1:
        other_ranks_max = gathered[1:].max(dim=0).values
        payload.update(
            {
                f"memory/other_ranks_max_{name}_bytes": other_ranks_max[i].item()
                for i, name in enumerate(counters)
            }
        )
    wandb.log(payload, step=train_step)


def log_memory(train_step, device, work_dir):
    """Records this rank's CUDA memory counters for the iteration that just ended, then resets the peak counters so that the next maxima cover one iteration."""
    counters = read_memory_counters(device)
    rank = utils.distributed.get_rank()
    write_memory_row(
        os.path.join(work_dir, f"memory_rank{rank}.csv"), train_step, counters
    )
    log_memory_to_wandb(train_step, counters, device)
    torch.cuda.reset_peak_memory_stats(device)


def parse_args():

    parent_parser = argparse.ArgumentParser(
        description="PyTorch Transformer-XL Language Model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        add_help=False,
    )

    parser = argparse.ArgumentParser(parents=[parent_parser], add_help=True)

    general = parser.add_argument_group("general setup")
    general.add_argument(
        "--work_dir", default="LM-TFM", type=str, help="Directory for the results"
    )
    general.add_argument(
        "--append_dataset",
        action="store_true",
        help="Automatically append dataset name to work_dir",
    )
    general.add_argument(
        "--append_time",
        action="store_true",
        help="Automatically append current time to work_dir",
    )
    general.add_argument(
        "--cuda",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run training on a GPU using CUDA",
    )
    general.add_argument(
        "--fp16", action="store_true", help="Run training in fp16/mixed precision"
    )
    general.add_argument(
        "--restart",
        type=str,
        default="",
        help="Restart training from the saved checkpoint",
    )
    general.add_argument(
        "--debug", action="store_true", help="Run in debug mode (do not create exp dir)"
    )
    general.add_argument(
        "--log_all_ranks",
        action="store_true",
        help="Enable logging from all distributed ranks",
    )
    general.add_argument(
        "--dllog_file",
        type=str,
        default="train_log.json",
        help="Name of the DLLogger output file",
    )
    general.add_argument(
        "--txtlog_file",
        type=str,
        default="train_log.log",
        help="Name of the txt log file",
    )
    general.add_argument("--save_all", action="store_true", help="Save all checkpoints")
    general.add_argument(
        "--no_env", action="store_true", help="Do not print info on execution env"
    )
    general.add_argument(
        "--no_eval", action="store_true", help="Disable model evaluation"
    )
    general.add_argument(
        "--no_test", action="store_true", help="Disable model evaluation on test data"
    )
    general.add_argument(
        "--no_checkpoint",
        action="store_true",
        help="Never write checkpoints; the final test then uses the best-validation weights kept in memory",
    )
    general.add_argument("--log_interval", type=int, default=10, help="Report interval")
    general.add_argument(
        "--log_memory",
        action="store_true",
        help="Log PyTorch's CUDA memory counters on every rank after each training iteration, to memory_rank{rank}.csv in work_dir and to W&B (rank 0 and the maximum over the other ranks)",
    )
    general.add_argument(
        "--target_throughput",
        type=float,
        default=None,
        help="Target training throughput (for benchmarking)",
    )
    general.add_argument(
        "--target_perplexity",
        type=float,
        default=None,
        help="Target validation perplexity (for benchmarking)",
    )
    general.add_argument(
        "--apex_amp_opt_level",
        type=str,
        default="O2",
        choices=["O0", "O1", "O2", "O3"],
        help="Optimization level for apex amp",
    )
    general.add_argument(
        "--amp",
        choices=["apex", "pytorch"],
        default="pytorch",
        help="Implementation of automatic mixed precision",
    )
    general.add_argument(
        "--affinity",
        type=str,
        default="socket_unique_interleaved",
        choices=[
            "socket",
            "single",
            "single_unique",
            "socket_unique_interleaved",
            "socket_unique_continuous",
            "disabled",
        ],
        help="type of CPU affinity",
    )

    # DATASET SETTINGS
    dataset = parser.add_argument_group("dataset setup")
    dataset.add_argument(
        "--data",
        type=str,
        default="../data/wikitext-103",
        help="Location of the data corpus",
    )
    dataset.add_argument(
        "--dataset",
        type=str,
        default="wt103",
        choices=["wt103", "lm1b", "enwik8", "text8"],
        help="Dataset name",
    )
    dataset.add_argument(
        "--vocab",
        type=str,
        default="word",
        choices=["word", "bpe"],
        help="Type of vocabulary",
    )
    # MODEL SETTINGS
    model = parser.add_argument_group("model setup")
    model.add_argument("--n_layer", type=int, default=16, help="Number of total layers")
    model.add_argument("--n_head", type=int, default=8, help="Number of heads")
    model.add_argument("--d_head", type=int, default=64, help="Head dimension")
    model.add_argument("--d_embed", type=int, default=-1, help="Embedding dimension")
    model.add_argument("--d_model", type=int, default=512, help="Model dimension")
    model.add_argument(
        "--d_inner", type=int, default=2048, help="Inner dimension in feedforward layer"
    )
    model.add_argument("--dropout", type=float, default=0.1, help="Global dropout rate")
    model.add_argument(
        "--dropatt", type=float, default=0.0, help="Attention probability dropout rate"
    )
    model.add_argument(
        "--pre_lnorm",
        action="store_true",
        help="Apply LayerNorm to the input instead of the output",
    )
    model.add_argument(
        "--attn_type",
        type=int,
        default=0,
        help="Attention type. 0 for ours, 1 for Shaw et al,"
        "2 for Vaswani et al, 3 for Al Rfou et al.",
    )
    model.add_argument(
        "--not_tied",
        action="store_true",
        help="Do not tie the word embedding and softmax weights",
    )
    model.add_argument(
        "--clamp_len",
        type=int,
        default=-1,
        help="Use the same pos embeddings after clamp_len",
    )
    model.add_argument(
        "--adaptive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use adaptive softmax",
    )
    model.add_argument(
        "--div_val",
        type=int,
        default=1,
        help="Dividend value for adaptive input and softmax",
    )
    model.add_argument(
        "--sample_softmax",
        type=int,
        default=-1,
        help="Number of samples in sampled softmax",
    )
    model.add_argument(
        "--init", default="normal", type=str, help="Parameter initializer to use"
    )
    model.add_argument(
        "--emb_init", default="normal", type=str, help="Parameter initializer to use"
    )
    model.add_argument(
        "--init_range",
        type=float,
        default=0.1,
        help="Parameters initialized by U(-init_range, init_range)",
    )
    model.add_argument(
        "--emb_init_range",
        type=float,
        default=0.01,
        help="Parameters initialized by U(-init_range, init_range)",
    )
    model.add_argument(
        "--init_std",
        type=float,
        default=0.02,
        help="Parameters initialized by N(0, init_std)",
    )
    model.add_argument(
        "--proj_init_std",
        type=float,
        default=0.01,
        help="Parameters initialized by N(0, init_std)",
    )
    # OPTIMIZER SETTINGS
    opt = parser.add_argument_group("optimizer setup")
    opt.add_argument(
        "--optim",
        default="jitlamb",
        type=str,
        choices=["adam", "sgd", "adagrad", "lamb", "jitlamb"],
        help="Optimizer to use",
    )
    opt.add_argument("--lr", type=float, default=0.01, help="Initial learning rate")
    opt.add_argument("--mom", type=float, default=0.0, help="Momentum for sgd")
    opt.add_argument(
        "--scheduler",
        default="cosine",
        type=str,
        choices=["cosine", "inv_sqrt", "dev_perf", "constant"],
        help="LR scheduler to use",
    )
    opt.add_argument(
        "--max_step_scheduler",
        type=int,
        default=None,
        help="Max number of training steps for LR scheduler",
    )
    opt.add_argument(
        "--warmup_step",
        type=int,
        default=1000,
        help="Number of iterations for LR warmup",
    )
    opt.add_argument(
        "--decay_rate",
        type=float,
        default=0.5,
        help="Decay factor when ReduceLROnPlateau is used",
    )
    opt.add_argument(
        "--lr_min",
        type=float,
        default=0.0,
        help="Minimum learning rate during annealing",
    )
    opt.add_argument("--clip", type=float, default=0.25, help="Gradient clipping")
    opt.add_argument(
        "--weight_decay", type=float, default=0.0, help="Weight decay for adam|lamb"
    )
    opt.add_argument(
        "--clip_nonemb",
        action="store_true",
        help="Only clip the gradient of non-embedding params",
    )
    opt.add_argument("--patience", type=int, default=0, help="Patience")
    opt.add_argument(
        "--eta_min",
        type=float,
        default=0.001,
        help="Min learning rate for cosine scheduler",
    )

    training = parser.add_argument_group("training setup")
    training.add_argument(
        "--max_step", type=int, default=15000, help="Max number of training steps"
    )
    training.add_argument(
        "--batch_size", type=int, default=256, help="Global batch size"
    )
    training.add_argument(
        "--local_batch_size",
        type=int,
        default=None,
        help="Local (per-device) batch size, this setting \
                          overrides global --batch_size and sets batch_size \
                          to local_batch_size * world_size",
    )
    training.add_argument(
        "--batch_chunk",
        type=int,
        default=4,
        help="Split batch into chunks and train with gradient accumulation",
    )
    training.add_argument(
        "--roll",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable random shifts within each data stream",
    )
    training.add_argument(
        "--tgt_len", type=int, default=192, help="Number of tokens to predict"
    )
    training.add_argument(
        "--ext_len", type=int, default=0, help="Length of the extended context"
    )
    training.add_argument(
        "--mem_len", type=int, default=192, help="Length of the retained previous heads"
    )
    training.add_argument("--seed", type=int, default=42, help="Random seed")
    training.add_argument(
        "--multi_gpu",
        default="ddp",
        type=str,
        choices=["ddp", "dp"],
        help="Use multiple GPU",
    )
    training.add_argument(
        "--gpu0_bsz",
        type=int,
        default=-1,
        help='Batch size on gpu 0 (for "dp" backend)',
    )
    training.add_argument(
        "--same_length",
        action="store_true",
        help="Use the same attn length for all tokens",
    )
    training.add_argument("--varlen", action="store_true", help="Use variable length")
    training.add_argument(
        "--swap_mem", action="store_true", help="Swap memory tensors to cpu"
    )

    val = parser.add_argument_group("validation setup")
    val.add_argument(
        "--eval_tgt_len",
        type=int,
        default=192,
        help="Number of tokens to predict for evaluation",
    )
    val.add_argument("--eval_batch_size", type=int, default=16, help="Eval batch size")
    val.add_argument("--eval_max_steps", type=int, default=-1, help="Max eval steps")
    val.add_argument(
        "--eval_interval", type=int, default=500, help="Evaluation interval"
    )

    dist = parser.add_argument_group("distributed setup")
    dist.add_argument(
        "--local_rank",
        type=int,
        default=os.getenv("LOCAL_RANK", 0),
        help="Used for multi-process training.",
    )

    compression = parser.add_argument_group("gradient compression setup")
    compression.add_argument(
        "--comp_scheme",
        type=str,
        required=True,
        choices=["none", "powersgd", "topk"],
        help="Gradient compression scheme",
    )
    compression.add_argument(
        "--adaptive_comp_framework",
        type=str,
        default=None,
        choices=["uniform", "gencomp_a", "gencomp_g", "legacy", "accordion"],
        help="How each layer's rank or k_ratio is chosen: the same for all layers (uniform), GenComp in activation space (gencomp_a) or gradient space (gencomp_g), LEGACY or Accordion (both topk only). Must be set unless --comp_scheme is none",
    )
    compression.add_argument(
        "--error_measure",
        type=str,
        default=None,
        choices=["L2Norm", "CosSim", "KLDiv", "CSDiv", "MMD"],
        help="GenComp's error measure; gencomp_g with L2Norm is the L-GreCo baseline. Must be set for gencomp_a and gencomp_g",
    )
    compression.add_argument(
        "--start_compression_iter",
        type=int,
        default=1000,
        help="Iterations of vanilla allreduce before compression starts",
    )
    compression.add_argument(
        "--min_compression_rate",
        type=float,
        default=2.0,
        help="Min compression rate for a layer to be compressed (uniform PowerSGD always uses 2, LEGACY compresses every layer)",
    )
    compression.add_argument(
        "--log_layer_plots",
        action="store_true",
        help="Also log each layer's rank or k_ratio to W&B as a histogram with one bin per layer and as a table over the training steps",
    )

    powersgd = parser.add_argument_group("PowerSGD setup")
    powersgd.add_argument(
        "--powersgd_rank", type=int, default=32, help="Default PowerSGD rank"
    )
    powersgd.add_argument(
        "--no_error_feedback",
        action="store_false",
        dest="use_error_feedback",
        help="Disable error feedback (GenComp with PowerSGD only)",
    )
    powersgd.add_argument(
        "--no_warm_start",
        action="store_false",
        dest="warm_start",
        help="Disable warm-start of the P and Q matrices (GenComp with PowerSGD only)",
    )
    powersgd.add_argument(
        "--orthogonalization_epsilon",
        type=float,
        default=0.0,
        help="Epsilon for Gram-Schmidt orthogonalization (GenComp with PowerSGD only)",
    )

    topk = parser.add_argument_group("top-k setup")
    topk.add_argument(
        "--k_ratio",
        type=float,
        default=0.1,
        help="Default fraction of gradient elements to keep",
    )
    topk.add_argument(
        "--index_el_count",
        type=float,
        default=1.0,
        help="Size of a sparse index relative to a gradient value (1.0 = 1:1)",
    )

    gencomp = parser.add_argument_group("GenComp setup")
    gencomp.add_argument(
        "--adjust_freq",
        type=int,
        default=5000,
        help="Compressed iterations between two selections of the ranks or k_ratios (also for Accordion)",
    )
    gencomp.add_argument(
        "--acc_iter",
        type=int,
        default=None,
        help="Iterations over which gradients are accumulated before each selection; -1 uses one epoch (default: 10, or -1 for Accordion)",
    )
    gencomp.add_argument(
        "--one_shot_dp",
        action="store_true",
        help="Select the ranks or k_ratios only once",
    )
    gencomp.add_argument(
        "--adjust_alpha",
        type=float,
        default=1.0,
        help="Error-budget multiplier for the DP solver",
    )
    gencomp.add_argument(
        "--adjust_beta",
        type=float,
        default=2.0,
        help="Upper rank multiplier: max_rank = ceil(powersgd_rank * beta)",
    )
    gencomp.add_argument(
        "--adjust_gamma",
        type=float,
        default=0.25,
        help="Lower rank multiplier: min_rank = floor(powersgd_rank * gamma)",
    )
    gencomp.add_argument(
        "--adjust_delta",
        type=float,
        default=1e-2,
        help="Scaling factor of the accumulated gradients",
    )
    gencomp.add_argument(
        "--rank_step",
        type=int,
        default=8,
        help="Spacing between the candidate ranks from min_rank to max_rank; powersgd_rank must be one of them",
    )
    gencomp.add_argument(
        "--error_method_iter",
        type=int,
        default=5,
        help="Power iterations for each low-rank approximation in the error table",
    )
    gencomp.add_argument(
        "--warmup_after_adjusting",
        action="store_true",
        help="Run extra power iterations after a rank change",
    )
    gencomp.add_argument(
        "--no_snapshot",
        action="store_true",
        help="Do not store copies of the parameters for the error table (saves memory, but may make the errors less accurate)",
    )
    gencomp.add_argument(
        "--activation_cap",
        type=int,
        default=1024,
        help="Max activation samples stored per layer (0 = no cap)",
    )

    accordion = parser.add_argument_group("Accordion setup")
    accordion.add_argument(
        "--accordion_k_low",
        type=float,
        default=0.02,
        help="k_ratio outside critical regimes",
    )
    accordion.add_argument(
        "--accordion_k_high",
        type=float,
        default=0.99,
        help="k_ratio in critical regimes",
    )
    accordion.add_argument(
        "--accordion_eta",
        type=float,
        default=0.5,
        help="Relative change of a layer's accumulated-gradient norm between adjustments that marks a critical regime",
    )

    legacy = parser.add_argument_group("LEGACY setup")
    # LEGACY's layer groups (LEGACY paper §5, p. 7): small layers have fewer than 10^4 elements, as in its Transformer-XL code, where group_splits '' falls back to [10000] (https://github.com/LEGACY-compression/LEGACY/blob/e52e0ca5b61ba64eeeca2cbcf3ebc6c02c538fcc/models/Transformer-XL/pytorch/compressor.py#L8).
    # The k_ratios are S70 L9.9 in fractions instead of percent: the paper's strategy with the lowest Transformer-XL perplexity (Figs. 3e and 4c) and the highest ResNet-18/CIFAR-100 accuracy (Fig. 3c).
    legacy.add_argument(
        "--legacy_splits",
        type=int,
        nargs="*",
        default=[10000],
        help="LEGACY's group_splits: tensor-size thresholds of the layer groups; pass the flag with no values and a single k_ratio for LEGACY's uniform top-k",
    )
    legacy.add_argument(
        "--legacy_k_ratios",
        type=float,
        nargs="+",
        default=[0.70, 0.099],
        help="LEGACY's group_compressions divided by 100: one k_ratio per size group plus one for tensors above every threshold",
    )

    args, _ = parser.parse_known_args()

    args.tied = not args.not_tied

    if args.d_embed < 0:
        args.d_embed = args.d_model

    if args.ext_len < 0:
        raise RuntimeError("Extended context length must be non-negative")

    if args.mem_len == 0:
        if args.eval_tgt_len > args.ext_len + args.tgt_len:
            raise RuntimeError(
                "eval_tgt_len should be <= tgt_len + ext_len; "
                f"eval_tgt_len: {args.eval_tgt_len}, "
                f"tgt_len: {args.tgt_len}, "
                f"ext_len: {args.ext_len}"
            )
    else:
        if args.eval_tgt_len > args.mem_len + args.tgt_len:
            raise RuntimeError(
                "eval_tgt_len should be <= tgt_len + mem_len; "
                f"eval_tgt_len: {args.eval_tgt_len}, "
                f"tgt_len: {args.tgt_len}, "
                f"mem_len: {args.mem_len}"
            )

    if args.batch_size % args.batch_chunk != 0:
        raise RuntimeError("Batch size needs to be divisible by batch chunk")

    if (
        args.local_batch_size is not None
        and args.local_batch_size % args.batch_chunk != 0
    ):
        raise RuntimeError("Local batch size needs to be divisible by batch chunk")

    if args.fp16 and args.amp == "apex" and "apex" not in sys.modules:
        raise RuntimeError(
            "APEX AMP unavailable, install APEX or switch to pytorch AMP"
        )

    if args.comp_scheme != "none":
        if args.adaptive_comp_framework is None:
            raise RuntimeError(
                "--adaptive_comp_framework must be set unless --comp_scheme is none"
            )
        if (
            args.adaptive_comp_framework in ["legacy", "accordion"]
            and args.comp_scheme != "topk"
        ):
            raise RuntimeError(
                f"{args.adaptive_comp_framework} works with --comp_scheme topk only"
            )
        if (
            args.adaptive_comp_framework in ["gencomp_a", "gencomp_g"]
            and args.error_measure is None
        ):
            raise RuntimeError(
                f"--error_measure must be set for {args.adaptive_comp_framework}"
            )

    if args.acc_iter is None:
        args.acc_iter = -1 if args.adaptive_comp_framework == "accordion" else 10
    return args


def save_checkpoint(
    args,
    model,
    model_config,
    optimizer,
    scheduler,
    scaler,
    vocab,
    epoch,
    batch,
    last_iter,
    train_step,
    best_val_loss,
    is_best,
    work_dir,
    device,
):
    if args.fp16:
        if args.amp == "pytorch":
            amp_state = scaler.state_dict()
        elif args.amp == "apex":
            amp_state = amp.state_dict()
    else:
        amp_state = None

    # The recurrent memory is left out, because gathering it from all ranks needs a lot of GPU memory; a resumed run starts with empty memory
    state = {
        "args": args,
        "model_config": model_config,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "rng_states": utils.exp_utils.get_default_rng_states(device),
        "vocab": vocab,
        "amp_state": amp_state,
        "epoch": epoch,
        "batch": batch,
        "last_iter": last_iter,
        "train_step": train_step,
        "best_val_loss": best_val_loss,
    }

    last_chkpt_fname = "checkpoint_last.pt"

    with utils.distributed.sync_workers() as rank:
        last_chkpt_path = os.path.join(work_dir, last_chkpt_fname)
        if rank == 0:
            # always save last checkpoint
            logging.info(f"Saving checkpoint to {last_chkpt_path}")
            torch.save(state, last_chkpt_path)

            # save best checkpoint if better than previous best
            if is_best:
                best_chkpt_fname = "checkpoint_best.pt"
                best_chkpt_path = os.path.join(work_dir, best_chkpt_fname)
                logging.info(f"Saving checkpoint to {best_chkpt_path}")
                shutil.copy(last_chkpt_path, best_chkpt_path)

            # save every checkpoint if save_all is true
            if args.save_all:
                step_chkpt_fname = f"checkpoint_{train_step}.pt"
                step_chkpt_path = os.path.join(work_dir, step_chkpt_fname)
                logging.info(f"Saving checkpoint to {step_chkpt_path}")
                shutil.copy(last_chkpt_path, step_chkpt_path)


def load_checkpoint(path):
    if os.path.isdir(path):
        path = os.path.join(path, "checkpoint_last.pt")

    dst = f"cuda:{torch.cuda.current_device()}"
    logging.info(f"Loading checkpoint from {path}")
    # weights_only=False: checkpoint pickle contains argparse.Namespace
    # (args), not just tensors. PyTorch 2.6 default flipped to True.
    checkpoint = torch.load(path, map_location=dst, weights_only=False)
    return checkpoint


def init_weight(weight, args):
    if args.init == "uniform":
        nn.init.uniform_(weight, -args.init_range, args.init_range)
    elif args.init == "normal":
        nn.init.normal_(weight, 0.0, args.init_std)


def init_bias(bias):
    nn.init.constant_(bias, 0.0)


def weights_init(m, args):
    classname = m.__class__.__name__
    if classname.find("Linear") != -1:
        if hasattr(m, "weight") and m.weight is not None:
            init_weight(m.weight, args)
        if hasattr(m, "bias") and m.bias is not None:
            init_bias(m.bias)
    elif classname.find("AdaptiveEmbedding") != -1:
        if hasattr(m, "emb_projs"):
            for i in range(len(m.emb_projs)):
                if m.emb_projs[i] is not None:
                    nn.init.normal_(m.emb_projs[i], 0.0, args.proj_init_std)
    elif classname.find("Embedding") != -1:
        if hasattr(m, "weight"):
            init_weight(m.weight, args)
    elif classname.find("ProjectedAdaptiveLogSoftmax") != -1:
        if hasattr(m, "cluster_weight") and m.cluster_weight is not None:
            init_weight(m.cluster_weight, args)
        if hasattr(m, "cluster_bias") and m.cluster_bias is not None:
            init_bias(m.cluster_bias)
        if hasattr(m, "out_projs"):
            for i in range(len(m.out_projs)):
                if m.out_projs[i] is not None:
                    nn.init.normal_(m.out_projs[i], 0.0, args.proj_init_std)
        if hasattr(m, "out_layers_weights"):
            for i in range(len(m.out_layers_weights)):
                if m.out_layers_weights[i] is not None:
                    init_weight(m.out_layers_weights[i], args)
    elif classname.find("LayerNorm") != -1:
        if hasattr(m, "weight"):
            nn.init.normal_(m.weight, 1.0, args.init_std)
        if hasattr(m, "bias") and m.bias is not None:
            init_bias(m.bias)
    elif classname.find("TransformerLM") != -1:
        if hasattr(m, "r_emb"):
            init_weight(m.r_emb, args)
        if hasattr(m, "r_w_bias"):
            init_weight(m.r_w_bias, args)
        if hasattr(m, "r_r_bias"):
            init_weight(m.r_r_bias, args)
        if hasattr(m, "r_bias"):
            init_bias(m.r_bias)


def update_dropout(m, args):
    classname = m.__class__.__name__
    if classname.find("Dropout") != -1:
        if hasattr(m, "p"):
            m.p = args.dropout


def update_dropatt(m, args):
    if hasattr(m, "dropatt"):
        m.dropatt.p = args.dropatt


def evaluate(eval_iter, model, args):
    # Turn on evaluation mode which disables dropout.
    model.eval()

    # If the model does not use memory at all, make the ext_len longer.
    # Otherwise, make the mem_len longer and keep the ext_len the same.
    if args.mem_len == 0:
        model.reset_length(
            tgt_len=args.eval_tgt_len,
            ext_len=args.ext_len + args.tgt_len - args.eval_tgt_len,
            mem_len=args.mem_len,
        )
    else:
        model.reset_length(
            tgt_len=args.eval_tgt_len,
            ext_len=args.ext_len,
            mem_len=args.mem_len + args.tgt_len - args.eval_tgt_len,
        )

    # Evaluation
    total_len, total_loss = 0, 0.0
    with torch.no_grad():
        mems = None
        for i, (data, target, seq_len, warm) in enumerate(eval_iter):
            if args.eval_max_steps > 0 and i >= args.eval_max_steps:
                break
            enable_autocast = args.fp16 and args.amp == "pytorch"
            with torch.cuda.amp.autocast(enable_autocast):
                loss, mems = model(data, target, mems)
                loss = loss.float().mean().type_as(loss)
            if warm:
                # assert (mems is None) or mems.size(1) == model.mem_len
                total_loss += seq_len * loss.item()
                total_len += seq_len

    # Switch back to the training mode
    model.reset_length(tgt_len=args.tgt_len, ext_len=args.ext_len, mem_len=args.mem_len)
    model.train()

    return total_loss / total_len


def train_iteration(
    model,
    i,
    mems,
    data_chunks,
    target_chunks,
    scaler,
    optimizer,
    device,
    delay_unscale,
    args,
):
    cpu = torch.device("cpu")
    data_i = data_chunks[i].contiguous()
    target_i = target_chunks[i].contiguous()

    if args.swap_mem and mems[i] is not None:
        mems[i] = mems[i].to(device, non_blocking=True)

    step_timer = get_step_timer()
    if step_timer is not None:
        step_timer.fwd_begin()
    enable_autocast = args.fp16 and args.amp == "pytorch"
    with torch.cuda.amp.autocast(enable_autocast):
        loss, mems[i] = model(data_i, target_i, mems[i])
        loss = loss.float().mean().type_as(loss) / args.batch_chunk
    if step_timer is not None:
        step_timer.fwd_end()

    if args.swap_mem and mems[i] is not None:
        mems[i] = mems[i].to(cpu, non_blocking=True)

    if step_timer is not None:
        step_timer.bwd_begin()
    if args.fp16:
        if args.amp == "pytorch":
            scaler.scale(loss).backward()
        elif args.amp == "apex":
            with amp.scale_loss(
                loss, optimizer, delay_unscale=delay_unscale
            ) as scaled_loss:
                scaled_loss.backward()
    else:
        loss.backward()
    if step_timer is not None:
        step_timer.bwd_end()

    train_loss = loss.float().item()
    return train_loss


def train(
    tr_iter,
    va_iter,
    model,
    para_model,
    mems,
    model_config,
    optimizer,
    optimizer_sparse,
    scheduler,
    scheduler_sparse,
    scaler,
    vocab,
    epoch,
    last_batch,
    last_iter,
    train_step,
    best_val_loss,
    meters,
    timeout_handler,
    device,
    args,
    compression_state=None,
    run_logger=None,
    start_time=None,
):
    # Turn on training mode which enables dropout.
    model.train()
    best_model_state = None

    train_loss = 0
    cur_loss = float("inf")
    last_train_log = {}
    target_tokens = 0
    log_step = 0
    log_start_time = time.time()
    e = 0

    if args.varlen:
        train_iter = tr_iter.get_varlen_iter(start=last_iter)
    else:
        train_iter = tr_iter.get_fixlen_iter(start=last_iter)

    for batch, (data, target, seq_len, _) in enumerate(
        train_iter, start=last_batch + 1
    ):
        log_step += 1
        target_tokens += target.numel()

        for param in model.parameters():
            param.grad = None

        data_chunks = torch.chunk(data, args.batch_chunk, 1)
        target_chunks = torch.chunk(target, args.batch_chunk, 1)

        for i in range(args.batch_chunk):
            if i < args.batch_chunk - 1 and isinstance(
                para_model, DistributedDataParallel
            ):
                with para_model.no_sync():
                    train_loss_chunk = train_iteration(
                        para_model,
                        i,
                        mems,
                        data_chunks,
                        target_chunks,
                        scaler,
                        optimizer,
                        device,
                        True,
                        args,
                    )
            else:
                train_loss_chunk = train_iteration(
                    para_model,
                    i,
                    mems,
                    data_chunks,
                    target_chunks,
                    scaler,
                    optimizer,
                    device,
                    False,
                    args,
                )

            train_loss += train_loss_chunk

        if args.fp16:
            if args.amp == "pytorch":
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            elif args.amp == "apex":
                torch.nn.utils.clip_grad_norm_(amp.master_params(optimizer), args.clip)
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)

        if args.fp16 and args.amp == "pytorch":
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
            if optimizer_sparse:
                optimizer_sparse.step()

        # Per-step CSV row + wall-clock anchor.
        step_timer = get_step_timer()
        if step_timer is not None:
            _state = compression_state
            iter_global = (
                getattr(_state, "iter", train_step)
                if _state is not None
                else train_step
            )
            step_timer.step_end_and_flush(epoch, batch, iter_global)

        # step-wise learning rate annealing
        train_step += 1
        if args.scheduler in ["cosine", "constant", "dev_perf"]:
            # linear warmup stage
            if train_step < args.warmup_step:
                curr_lr = args.lr * train_step / args.warmup_step
                optimizer.param_groups[0]["lr"] = curr_lr
                if optimizer_sparse:
                    optimizer_sparse.param_groups[0]["lr"] = curr_lr * 2
            else:
                if args.scheduler == "cosine":
                    scheduler.step(train_step - args.warmup_step)
                    if scheduler_sparse:
                        scheduler_sparse.step(train_step - args.warmup_step)
        elif args.scheduler == "inv_sqrt":
            scheduler.step(train_step)
            if scheduler_sparse:
                scheduler_sparse.step(train_step)

        if args.log_memory:
            log_memory(train_step, device, args.work_dir)

        if train_step % args.log_interval == 0:
            cur_loss = train_loss / log_step
            cur_loss = utils.distributed.all_reduce_item(cur_loss, op="mean")
            train_loss = 0

            elapsed = time.time() - log_start_time
            avg_elapsed = elapsed / log_step
            avg_elapsed = utils.distributed.all_reduce_item(avg_elapsed, op="max")
            log_start_time = time.time()
            log_step = 0

            lr = optimizer.param_groups[0]["lr"]
            throughput = target_tokens / elapsed
            throughput = utils.distributed.all_reduce_item(throughput, op="sum")
            meters["train_throughput"].update(throughput)
            target_tokens = 0

            log_str = (
                "| epoch {:3d} step {:>8d} | batches {:>6d} / {:d} | lr {:.3e} "
                "| ms/batch {:5.1f} | tok/s {:7.0f} | loss {:5.2f}".format(
                    epoch,
                    train_step,
                    batch,
                    tr_iter.n_batch,
                    lr,
                    avg_elapsed * 1000,
                    throughput,
                    cur_loss,
                )
            )

            dllogger_data = {
                "epoch": epoch,
                "train_batch": batch + 1,
                "lr": lr,
                "train_time/batch": avg_elapsed * 1000,
                "train_throughput": throughput,
                "train_loss": cur_loss,
            }

            if args.dataset in ["enwik8", "text8"]:
                log_str += " | bpc {:9.5f}".format(cur_loss / math.log(2))
                dllogger_data["train_bits_per_character"] = cur_loss / math.log(2)
            else:
                log_str += " | ppl {:9.2f}".format(math.exp(cur_loss))
                dllogger_data["train_perplexity"] = math.exp(cur_loss)

            logging.info(log_str)
            dllogger.log(step=tuple([train_step]), data=dllogger_data)
            _log_to_wandb(
                payload=dllogger_data,
                step=train_step,
                compression_state=compression_state,
                log_layer_plots=args.log_layer_plots,
            )
            last_train_log = dllogger_data

        do_periodic_eval = train_step % args.eval_interval == 0
        is_final_step = train_step == args.max_step
        interrupted = timeout_handler.interrupted

        if (do_periodic_eval or is_final_step or interrupted) and not args.no_eval:
            eval_start_time = time.time()
            val_loss = evaluate(va_iter, model, args)
            val_loss = utils.distributed.all_reduce_item(val_loss, op="mean")

            logging.info("-" * 100)
            log_str = (
                "| Eval {:3d} at step {:>8d} | time: {:5.2f}s "
                "| valid loss {:5.2f}".format(
                    train_step // args.eval_interval,
                    train_step,
                    (time.time() - eval_start_time),
                    val_loss,
                )
            )

            dllogger_data = {
                "valid_elapsed": (time.time() - eval_start_time),
                "valid_loss": val_loss,
            }

            if args.dataset in ["enwik8", "text8"]:
                log_str += " | bpc {:9.5f}".format(val_loss / math.log(2))
                dllogger_data["valid_bits_per_character"] = val_loss / math.log(2)
            else:
                log_str += " | valid ppl {:9.3f}".format(math.exp(val_loss))
                dllogger_data["valid_perplexity"] = math.exp(val_loss)
            logging.info(log_str)
            logging.info("-" * 100)
            dllogger.log(step=tuple([train_step]), data=dllogger_data)
            _log_to_wandb(
                payload=dllogger_data,
                step=train_step,
                compression_state=compression_state,
                log_layer_plots=args.log_layer_plots,
            )
            if run_logger is not None and last_train_log:
                step_timer = get_step_timer()
                run_logger.log_epoch(
                    train_step=train_step,
                    cumulative_time=time.time() - start_time,
                    **last_train_log,
                    **dllogger_data,
                    **_compression_metrics(compression_state),
                    **(step_timer.epoch_averages() if step_timer is not None else {}),
                )

            last_iter = tr_iter.last_iter

            # Check if the validation loss is the best we've seen so far.
            is_best = False
            if not best_val_loss or val_loss < best_val_loss:
                best_val_loss = val_loss
                is_best = True

            if args.no_checkpoint and is_best:
                # Keep the best weights in memory so the final test still
                # measures the best-validation model without writing 2+ GB.
                best_model_state = {
                    name: value.detach().to("cpu", copy=True)
                    for name, value in model.state_dict().items()
                }
            if not args.debug and not args.no_checkpoint:
                save_checkpoint(
                    args,
                    model,
                    model_config,
                    optimizer,
                    scheduler,
                    scaler,
                    vocab,
                    epoch,
                    batch,
                    last_iter,
                    train_step,
                    best_val_loss,
                    is_best,
                    args.work_dir,
                    device,
                )

            # dev-performance based learning rate annealing
            if args.scheduler == "dev_perf":
                scheduler.step(val_loss)
                if scheduler_sparse:
                    scheduler_sparse.step(val_loss)

            # subtract eval time from timers for training
            log_start_time += time.time() - eval_start_time

            # Validation and checkpointing leave cached GPU memory in other sizes than the training step needs, which can run it out of memory
            torch.cuda.empty_cache()

        if interrupted:
            logging.info(f"Received SIGTERM, exiting")
            sys.exit(0)

        if is_final_step:
            break
    return train_step, best_val_loss, cur_loss, best_model_state


def main():
    args = parse_args()
    if args.affinity != "disabled":
        nproc_per_node = torch.cuda.device_count()
        affinity = utils.gpu_affinity.set_affinity(
            args.local_rank, nproc_per_node, args.affinity
        )
        print(f"{args.local_rank}: thread affinity: {affinity}")

    # Initialize device and distributed backend
    torch.cuda.set_device(args.local_rank)

    # Make sure each process really is on it's own GPU, right after setting rank on each GPU
    assert torch.cuda.current_device() == args.local_rank
    l2_promote()
    device = torch.device("cuda" if args.cuda else "cpu")
    utils.distributed.init_distributed(args.cuda)

    args.work_dir = utils.exp_utils.build_work_dir_name(
        args.work_dir,
        args.dataset,
        args.append_dataset,
        args.append_time,
    )

    with utils.distributed.sync_workers() as rank:
        if rank == 0:
            create_exp_dir(
                args.work_dir,
                scripts_to_save=["train.py", "mem_transformer.py"],
                debug=args.debug,
            )

    # Initialize per-step StepTimer. Rank 0 writes per-step CSV to
    # <work_dir>/step_timings.csv; other ranks run silently for wandb averages.
    if torch.cuda.is_available():
        _csv_path = (
            os.path.join(args.work_dir, "step_timings.csv") if rank == 0 else None
        )
        init_step_timer(torch.cuda.current_device(), csv_path=_csv_path)

    # Setup logging
    if args.log_all_ranks:
        log_file = f"train_log_rank_{utils.distributed.get_rank()}.log"
    else:
        log_file = args.txtlog_file
    dllog_file = args.dllog_file
    log_file = os.path.join(args.work_dir, log_file)
    dllog_file = os.path.join(args.work_dir, dllog_file)

    if args.debug:
        log_file = os.devnull
        dllog_file = os.devnull

    utils.exp_utils.setup_logging(
        log_all_ranks=args.log_all_ranks,
        filename=log_file,
    )
    utils.exp_utils.setup_dllogger(enabled=True, filename=dllog_file)

    if wandb is not None and utils.distributed.get_rank() == 0 and wandb.run is None:
        group_name = f"TransformerXL_{args.dataset}_{args.comp_scheme}"
        wandb.init(
            project=os.environ.get("WANDB_PROJECT", "GenComp"),
            group=group_name,
            name=(
                f"{group_name}"
                f"{'' if args.adaptive_comp_framework is None else '_' + args.adaptive_comp_framework}"
                f"{'' if args.error_measure is None else '_' + args.error_measure}"
                f"{'_oneshot' if args.one_shot_dp else ''}"
            ),
            config=vars(args),
        )

    if args.local_batch_size is not None:
        world_size = utils.distributed.get_world_size()
        args.batch_size = world_size * args.local_batch_size
        logging.info(
            f"--local_batch_size was set, adjusting global batch size"
            f" to {args.batch_size} (local_batch_size * world_size)"
        )
        if args.batch_size % args.batch_chunk != 0:
            raise RuntimeError("Batch size needs to be divisible by batch chunk")

    logging.info(args)
    dllogger.log(step="PARAMETER", data=vars(args))

    dllogger.metadata("train_throughput", {"unit": "tokens/s"})
    dllogger.metadata("train_elapsed", {"unit": "min"})
    dllogger.metadata("valid_elapsed", {"unit": "min"})
    dllogger.metadata("train_perplexity", {"unit": None})
    dllogger.metadata("valid_perplexity", {"unit": None})
    dllogger.metadata("train_loss", {"unit": None})
    dllogger.metadata("valid_loss", {"unit": None})

    logging.info(f"world size: {utils.distributed.get_world_size()}")

    if not args.no_env:
        log_env_info()

    register_ignoring_timeout_handler()

    # Set the random seed manually for reproducibility.
    # np.random.seed(args.seed)
    # torch.manual_seed(args.seed)

    ###########################################################################
    # Load data
    ###########################################################################
    corpus = get_lm_corpus(args.data, args.dataset, args.vocab)
    ntokens = len(corpus.vocab)
    vocab = corpus.vocab
    args.n_token = ntokens

    if args.mem_len == 0:
        eval_mem_len = 0
    else:
        eval_mem_len = args.mem_len + args.tgt_len - args.eval_tgt_len

    tr_iter = corpus.get_iterator(
        "train", args.batch_size, args.tgt_len, device=device, ext_len=args.ext_len
    )
    # One epoch is Accordion's window: its code sums each epoch's gradients for every decision (https://github.com/uw-mad-dash/Accordion/blob/82046df3484ec6160ce3488bcd2009feaebe4f80/main_bash_topk.py#L464-L469)
    if args.acc_iter < 0:
        args.acc_iter = tr_iter.n_batch
        logging.info(f"acc_iter resolved to tr_iter.n_batch = {args.acc_iter}")
        if wandb is not None and wandb.run is not None:
            wandb.config.update({"acc_iter": args.acc_iter}, allow_val_change=True)
    va_iter = corpus.get_iterator(
        "valid",
        args.eval_batch_size,
        args.eval_tgt_len,
        device=device,
        mem_len=eval_mem_len,
        ext_len=args.ext_len,
    )
    te_iter = corpus.get_iterator(
        "test",
        args.eval_batch_size,
        args.eval_tgt_len,
        device=device,
        mem_len=eval_mem_len,
        ext_len=args.ext_len,
    )

    # adaptive softmax / embedding
    cutoffs, tie_projs = [], [False]
    if args.adaptive:
        assert args.dataset in ["wt103", "lm1b"]
        if args.dataset == "wt103":
            cutoffs = [19997, 39997, 199997]
            tie_projs += [True] * len(cutoffs)
        elif args.dataset == "lm1b":
            cutoffs = [59997, 99997, 639997]
            tie_projs += [False] * len(cutoffs)
    # TODO: just test if so far data can be loaded
    # return
    print("data is loaded")
    ###########################################################################
    # Build the model
    ###########################################################################
    model_config = {
        "n_token": ntokens,
        "n_layer": args.n_layer,
        "n_head": args.n_head,
        "d_model": args.d_model,
        "d_head": args.d_head,
        "d_inner": args.d_inner,
        "dropout": args.dropout,
        "dropatt": args.dropatt,
        "dtype": None,
        "tie_weight": args.tied,
        "d_embed": args.d_embed,
        "div_val": args.div_val,
        "tie_projs": tie_projs,
        "pre_lnorm": args.pre_lnorm,
        "tgt_len": args.tgt_len,
        "ext_len": args.ext_len,
        "mem_len": args.mem_len,
        "cutoffs": cutoffs,
        "same_length": args.same_length,
        "attn_type": args.attn_type,
        "clamp_len": args.clamp_len,
        "sample_softmax": args.sample_softmax,
    }
    model = MemTransformerLM(**model_config)

    model.apply(functools.partial(weights_init, args=args))
    # ensure embedding init is not overridden by out_layer in case of weight sharing
    model.word_emb.apply(functools.partial(weights_init, args=args))

    args.n_all_param = sum([p.nelement() for p in model.parameters()])
    args.n_nonemb_param = sum([p.nelement() for p in model.layers.parameters()])

    # optimizer
    if args.optim.lower() == "sgd":
        if args.sample_softmax > 0:
            dense_params, sparse_params = [], []
            for param in model.parameters():
                if param.size() == model.word_emb.weight.size():
                    sparse_params.append(param)
                else:
                    dense_params.append(param)
            optimizer_sparse = optim.SGD(sparse_params, lr=args.lr * 2)
            optimizer = optim.SGD(dense_params, lr=args.lr, momentum=args.mom)
        else:
            optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=args.mom)
            optimizer_sparse = None
    elif args.optim.lower() == "adam":
        if args.sample_softmax > 0:
            dense_params, sparse_params = [], []
            for param in model.parameters():
                if param.size() == model.word_emb.weight.size():
                    sparse_params.append(param)
                else:
                    dense_params.append(param)
            optimizer_sparse = optim.SparseAdam(sparse_params, lr=args.lr)
            optimizer = optim.Adam(
                dense_params, lr=args.lr, weight_decay=args.weight_decay
            )
        else:
            optimizer = optim.Adam(
                model.parameters(), lr=args.lr, weight_decay=args.weight_decay
            )
            optimizer_sparse = None
    elif args.optim.lower() == "adagrad":
        optimizer = optim.Adagrad(model.parameters(), lr=args.lr)
        optimizer_sparse = None
    elif args.optim.lower() == "lamb":
        optimizer = lamb.Lamb(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        optimizer_sparse = None
    elif args.optim.lower() == "jitlamb":
        optimizer = lamb.JITLamb(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        optimizer_sparse = None

    model = model.to(device)

    scaler = None
    if args.fp16:
        if args.amp == "pytorch":
            scaler = torch.cuda.amp.GradScaler()
        elif args.amp == "apex":
            model, optimizer = amp.initialize(
                model,
                optimizer,
                opt_level=args.apex_amp_opt_level,
            )

    state = None
    if args.multi_gpu == "ddp" and torch.distributed.is_initialized():
        para_model = DistributedDataParallel(
            model,
            device_ids=[args.local_rank],
            output_device=args.local_rank,
            broadcast_buffers=False,
            find_unused_parameters=True,
        )
        state = register_compression(para_model, optimizer, tr_iter, args)
    elif args.multi_gpu == "dp":
        if args.gpu0_bsz >= 0:
            para_model = BalancedDataParallel(
                args.gpu0_bsz // args.batch_chunk, model, dim=1
            ).to(device)
        else:
            para_model = nn.DataParallel(model, dim=1).to(device)
    else:
        para_model = model

    # scheduler
    if args.scheduler == "cosine":
        if args.max_step_scheduler:
            max_step = args.max_step_scheduler
        else:
            max_step = args.max_step

        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, max_step - args.warmup_step, eta_min=args.eta_min
        )
        if args.sample_softmax > 0 and optimizer_sparse is not None:
            scheduler_sparse = optim.lr_scheduler.CosineAnnealingLR(
                optimizer_sparse, max_step - args.warmup_step, eta_min=args.eta_min
            )
        else:
            scheduler_sparse = None
    elif args.scheduler == "inv_sqrt":
        # originally used for Transformer (in Attention is all you need)
        def lr_lambda(step):
            # return a multiplier instead of a learning rate
            if step == 0 and args.warmup_step == 0:
                return 1.0
            else:
                return (
                    1.0 / (step**0.5)
                    if step > args.warmup_step
                    else step / (args.warmup_step**1.5)
                )

        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        if args.sample_softmax > 0 and optimizer_sparse is not None:
            scheduler_sparse = optim.lr_scheduler.LambdaLR(
                optimizer_sparse, lr_lambda=lr_lambda
            )
        else:
            scheduler_sparse = None
    elif args.scheduler == "dev_perf":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            factor=args.decay_rate,
            patience=args.patience,
            min_lr=args.lr_min,
        )
        if args.sample_softmax > 0 and optimizer_sparse is not None:
            scheduler_sparse = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer_sparse,
                factor=args.decay_rate,
                patience=args.patience,
                min_lr=args.lr_min,
            )
        else:
            scheduler_sparse = None
    elif args.scheduler == "constant":
        pass

    logging.info("=" * 100)
    for k, v in args.__dict__.items():
        logging.info("    - {} : {}".format(k, v))
    logging.info("=" * 100)
    logging.info("#params = {}".format(args.n_all_param))
    logging.info("#non emb params = {}".format(args.n_nonemb_param))

    train_step = 0
    start_epoch = 1
    last_batch = 0
    last_iter = 0
    best_val_loss = None
    cur_loss = float("inf")

    train_mems = [None for _ in range(args.batch_chunk)]

    if args.restart:
        try:
            checkpoint = load_checkpoint(args.restart)
            model.load_state_dict(checkpoint["model_state"])
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            scheduler.load_state_dict(checkpoint["scheduler_state"])
            if args.fp16:
                if args.amp == "pytorch":
                    scaler.load_state_dict(checkpoint["amp_state"])
                elif args.amp == "apex":
                    amp.load_state_dict(checkpoint["amp_state"])
            utils.exp_utils.set_default_rng_states(checkpoint["rng_states"], device)

            train_step = checkpoint["train_step"]
            start_epoch = checkpoint["epoch"]
            last_batch = checkpoint["batch"]
            last_iter = checkpoint["last_iter"]
            best_val_loss = checkpoint["best_val_loss"]

            if train_step >= args.max_step:
                logging.info(
                    f"Loaded checkpoint after {train_step} steps, but "
                    f"this run was scheduled for a total of "
                    f"{args.max_step} steps, exiting"
                )
                sys.exit(1)

            model.apply(functools.partial(update_dropout, args=args))
            model.apply(functools.partial(update_dropatt, args=args))
        except FileNotFoundError:
            logging.info(
                f"Could not load checkpoint from {args.restart}, "
                f"starting training from random init"
            )

    meters = {}
    warmup = args.mem_len // args.tgt_len + 2
    meters["train_throughput"] = AverageMeter(warmup=warmup)
    ###########################################################################
    # Train
    ###########################################################################
    # Loop over epochs.
    # At any point you can hit Ctrl + C to break out of training early.
    best_model_state = None
    run_logger = RunLogger(args.work_dir) if utils.distributed.get_rank() == 0 else None
    start_time = time.time()
    with TimeoutHandler() as timeout_handler:
        try:
            for epoch in itertools.count(start=start_epoch):
                if args.roll:
                    tr_iter.roll(seed=args.seed + epoch)
                train_step, best_val_loss, cur_loss, best_model_state = train(
                    tr_iter,
                    va_iter,
                    model,
                    para_model,
                    train_mems,
                    model_config,
                    optimizer,
                    optimizer_sparse,
                    scheduler,
                    scheduler_sparse,
                    scaler,
                    vocab,
                    epoch,
                    last_batch,
                    last_iter,
                    train_step,
                    best_val_loss,
                    meters,
                    timeout_handler,
                    device,
                    args,
                    compression_state=state,
                    run_logger=run_logger,
                    start_time=start_time,
                )

                last_batch = 0
                last_iter = 0

                if train_step == args.max_step:
                    logging.info("-" * 100)
                    logging.info("End of training")
                    break
        except KeyboardInterrupt:
            logging.info("-" * 100)
            logging.info("Exiting from training early")
    elapsed = time.time() - start_time

    ###########################################################################
    # Test
    ###########################################################################
    summary = {}
    test_path = os.path.join(args.work_dir, "checkpoint_best.pt")
    if (
        not args.debug
        and not args.no_test
        and not args.no_eval
        and (os.path.exists(test_path) or args.no_checkpoint)
    ):
        if args.no_checkpoint:
            # The best weights were kept in memory rather than written.
            if best_model_state is not None:
                logging.info("Testing the best model held in memory")
                model.load_state_dict(best_model_state)
        else:
            # Load the best saved model.
            checkpoint = load_checkpoint(test_path)
            model.load_state_dict(checkpoint["model_state"])

        # Run on test data.
        test_start_time = time.time()
        test_loss = evaluate(te_iter, model, args)
        test_loss = utils.distributed.all_reduce_item(test_loss, "mean")
        test_elapsed = time.time() - test_start_time

        logging.info("=" * 100)
        if args.dataset in ["enwik8", "text8"]:
            logging.info(
                "| End of training | test time: {:5.2f}s | test loss {:5.2f} | test bpc {:9.5f}".format(
                    test_elapsed, test_loss, test_loss / math.log(2)
                )
            )
        else:
            logging.info(
                "| End of training | test time: {:5.2f}s | test loss {:5.2f} | test ppl {:9.3f}".format(
                    test_elapsed, test_loss, math.exp(test_loss)
                )
            )
        logging.info("=" * 100)

        summary.update(
            {
                "test_elapsed": test_elapsed,
                "test_loss": test_loss,
            }
        )

        if args.dataset in ["enwik8", "text8"]:
            summary["test_bits_per_character"] = test_loss / math.log(2)
        else:
            summary["test_perplexity"] = math.exp(test_loss)

    logging.info(f"Training time: {(elapsed / 60):.2f} minutes")
    logging.info(f"Training throughput: {meters['train_throughput'].avg:.2f} tok/s")

    if best_val_loss:
        best_val_perplexity = math.exp(best_val_loss)
    else:
        best_val_perplexity = None

    summary.update(
        {
            "train_throughput": meters["train_throughput"].avg,
            "train_elapsed": elapsed / 60,
            "train_loss": cur_loss,
            "valid_loss": best_val_loss,
            "valid_perplexity": best_val_perplexity,
        }
    )
    dllogger.log(step=tuple(), data=summary)

    _log_to_wandb(
        payload=summary,
        step=train_step,
        compression_state=state,
        log_layer_plots=args.log_layer_plots,
    )

    if run_logger is not None:
        run_logger.save()
        config = vars(args).copy()
        config["total_training_time"] = elapsed
        with open(os.path.join(args.work_dir, "config.json"), "w") as f:
            json.dump(config, f, indent=2)

    if _rank_0_wandb_active():
        wandb.finish()

    passed = benchmark(
        target_perplexity=args.target_perplexity,
        test_perplexity=best_val_perplexity,
        target_throughput=args.target_throughput,
        test_throughput=meters["train_throughput"].avg,
    )
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    # Disable profiling executor
    try:
        torch._C._jit_set_profiling_executor(False)
        torch._C._jit_set_profiling_mode(False)
    except AttributeError:
        pass

    # Before we do anything with models, we want to ensure that we get fp16
    # execution of torch.einsum in APEX AMP.
    # Otherwise it'll default to "promote" mode, and we'll get fp32 operations.
    # Note that running `--apex_amp_opt_level O2` will remove the need for this
    # code, but it is still valid.
    if "apex" in sys.modules:
        amp.register_half_function(torch, "einsum")

    main()
