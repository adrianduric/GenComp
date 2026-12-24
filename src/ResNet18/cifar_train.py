import argparse
import json
import os
import sys
import time
from datetime import datetime

import torch
import torch.backends.cudnn as cudnn
import torch.distributed
import torch.optim as optim
import torch.utils.data.distributed
import wandb
from torch.nn.parallel import DistributedDataParallel as DDP
from torchvision import datasets, transforms
from tqdm import tqdm

from models import resnet18_psgd
from memory_logger import log_memory
from run_logger import RunLogger

# communication_hooks/ is in src/
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from communication_hooks import default_hooks as default
from communication_hooks import powersgd, qsgd, topk
from communication_hooks import powerSGD_hook as uniform_powersgd
from communication_hooks.powersgd import PowerSGDState, powerSGD_hook
from communication_hooks.qsgd import QSGDState, qsgd_hook
from communication_hooks.step_timer import (
    cuda_event_pair,
    get_step_timer,
    init_step_timer,
)
from communication_hooks.topk import TopKState, topk_hook

CIFAR100_TRAIN_MEAN = (0.5070751592371323, 0.48654887331495095, 0.4409178433670343)
CIFAR100_TRAIN_STD = (0.2673342858792401, 0.2564384629170883, 0.27615047132568404)

CIFAR10_TRAIN_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_TRAIN_STD = (0.2023, 0.1994, 0.2010)

NCOLS_SCREEN = 85


def _flatten_opt_compress_params(opt_compress_param, cast) -> list:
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
                flat_params.append(cast(param))
            except (TypeError, ValueError):
                continue

    return flat_params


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


# W&B table with each layer's compression parameter over the epochs
_layerwise_opt_param_history_table = None


def _build_layerwise_histogram(layerwise_params):
    """Builds a histogram with one bin per layer, whose value is that layer's compression parameter."""
    bin_edges = [idx - 0.5 for idx in range(len(layerwise_params) + 1)]
    return wandb.Histogram(np_histogram=(layerwise_params, bin_edges))


def _append_layerwise_history(epoch, layerwise_params):
    """Appends each layer's compression parameter at this epoch to the history table and returns the table."""
    global _layerwise_opt_param_history_table

    if _layerwise_opt_param_history_table is None:
        _layerwise_opt_param_history_table = wandb.Table(
            columns=["epoch", "layer_idx", "compression_param"]
        )

    for layer_idx, compression_param in enumerate(layerwise_params):
        _layerwise_opt_param_history_table.add_data(epoch, layer_idx, compression_param)

    return _layerwise_opt_param_history_table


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


def register_activation_hooks(model, state, modules, error_propagation):
    """Records each module's conv settings and registers the forward hooks that store activations in state while state.iter_capture_active is set."""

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
        if isinstance(module, torch.nn.Conv2d):
            state.conv_kwargs_by_param[id(module.weight)] = {
                "stride": module.stride,
                "padding": module.padding,
                "dilation": module.dilation,
                "groups": module.groups,
            }
        # With error propagation, the hook derives each layer's input from a forward pass of the model input through the earlier, compressed layers, so only the model input is captured
        if not error_propagation:
            module.register_forward_hook(make_hook(module.weight))

    if error_propagation:

        def capture_model_input(module, inputs):
            if not module.training or not state.iter_capture_active:
                return
            x = inputs[0].detach()
            if state.activation_cap > 0:
                x = x[: state.activation_cap]
            state.model_input_batch = x

        model.module.register_forward_pre_hook(capture_model_input)


def register_uncompressed(model):
    """Registers the allreduce hook that times uncompressed communication and returns its state."""
    state = TimedAllReduceState(torch.distributed.group.WORLD)
    model.register_comm_hook(state, timed_allreduce_hook)
    return state


def register_uniform_powersgd(model, args):
    """Registers PyTorch's PowerSGD hook, which uses the same rank for every layer, and returns its state."""
    state = uniform_powersgd.PowerSGDState(
        torch.distributed.group.WORLD,
        matrix_approximation_rank=args.powersgd_rank,
        start_powerSGD_iter=args.start_compression_iter,
    )
    model.register_comm_hook(state, uniform_powersgd.powerSGD_hook)
    return state


def register_gencomp_powersgd(model, optimizer, train_loader, args):
    """Registers the PowerSGD hook with GenComp's rank selection and returns its state."""
    state = PowerSGDState(
        torch.distributed.group.WORLD,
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
        model=model,
        optimizer=optimizer,
        train_loader=train_loader,
        update_compression_params=True,
        one_shot_DP=args.one_shot_dp,
        use_snapshot=not args.no_snapshot,
        activation_cap=args.activation_cap,
        log_dir=args.log_dir,
        error_propagation=args.error_propagation,
    )
    model.register_comm_hook(state, powerSGD_hook)
    return state


def register_topk(model, optimizer, train_loader, args):
    """Registers the top-k hook, which covers every framework, and returns its state."""
    framework = args.adaptive_comp_framework
    state = TopKState(
        process_group=torch.distributed.group.WORLD,
        model=model,
        optimizer=optimizer,
        train_loader=train_loader,
        k_ratio=args.k_ratio,
        k_ratio_candidates=[0.001, 0.005, 0.01, 0.05, 0.1],
        start_topk_iter=args.start_compression_iter,
        min_compression_rate=args.min_compression_rate,
        index_el_count=args.index_el_count,
        # LEGACY's code sends the raw gradient: its --no_memory flag is always set (https://github.com/LEGACY-compression/LEGACY/blob/e52e0ca5b61ba64eeeca2cbcf3ebc6c02c538fcc/models/cnn-lstm/run.py#L11), so no memory is added (https://github.com/LEGACY-compression/LEGACY/blob/e52e0ca5b61ba64eeeca2cbcf3ebc6c02c538fcc/models/cnn-lstm/train.py#L295-L298)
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
    )
    # The hook compresses only the parameters an activation hook can see; in ResNet-18 these are all weights with ndim >= 2. Set on every rank, because all ranks must compress the same tensors
    state.capturable_param_ids = {
        id(module.weight)
        for module in model.modules()
        if getattr(module, "weight", None) is not None and module.weight.ndim >= 2
    }
    model.register_comm_hook(state, topk_hook)
    return state


def register_qsgd(model, optimizer, train_loader, args):
    """Registers the QSGD hook and returns its state."""
    state = QSGDState(
        process_group=torch.distributed.group.WORLD,
        model=model,
        optimizer=optimizer,
        train_loader=train_loader,
        quantization_bits=args.quantization_bits,
        start_qsgd_iter=args.start_compression_iter,
        min_compression_rate=args.min_compression_rate,
        adjust_freq=args.adjust_freq,
        adjust_alpha=args.adjust_alpha,
        adjust_delta=args.adjust_delta,
        error_measure=args.error_measure,
        adaptive_comp_framework=args.adaptive_comp_framework,
        acc_iter=args.acc_iter,
        use_snapshot=not args.no_snapshot,
        activation_cap=args.activation_cap,
        update_compression_params=args.adaptive_comp_framework != "uniform",
        one_shot_DP=args.one_shot_dp,
    )
    model.register_comm_hook(state, qsgd_hook)
    return state


def register_compression(model, optimizer, train_loader, args):
    """Registers the communication hook for --comp_scheme and --adaptive_comp_framework on model and returns its state."""
    if args.comp_scheme == "none":
        return register_uncompressed(model)

    if args.comp_scheme == "topk":
        state = register_topk(model, optimizer, train_loader, args)
        find_compressible_modules = topk.find_compressible_modules
    elif args.comp_scheme == "qsgd":
        state = register_qsgd(model, optimizer, train_loader, args)
        find_compressible_modules = qsgd.find_compressible_modules
    elif args.adaptive_comp_framework == "uniform":
        return register_uniform_powersgd(model, args)
    else:
        state = register_gencomp_powersgd(model, optimizer, train_loader, args)
        find_compressible_modules = powersgd.find_compressible_modules

    # Only rank 0 computes the error table, so only rank 0 captures activations
    if (
        args.adaptive_comp_framework == "gencomp_a"
        and torch.distributed.get_rank() == 0
    ):
        register_activation_hooks(
            model,
            state,
            find_compressible_modules(model, state),
            args.error_propagation,
        )
    return state


def parse_args():
    parser = argparse.ArgumentParser(
        description="PyTorch CIFAR Example",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--dataset_dir",
        default="./cifar100",
        help="path to training data",
    )
    parser.add_argument(
        "--dataset",
        choices=["cifar10", "cifar100"],
        default="cifar100",
        help="which CIFAR variant to train on",
    )
    parser.add_argument("--log_dir", default="./logs", help="tensorboard log directory")
    parser.add_argument(
        "--log_memory",
        action="store_true",
        help="Log PyTorch's CUDA memory counters on every rank after each training iteration, to memory_rank{rank}.csv in the run's results directory and to W&B (rank 0 and the maximum over the other ranks)",
    )
    parser.add_argument(
        "--log_layer_plots",
        action="store_true",
        help="Also log each layer's rank, k_ratio or bit width to W&B as a histogram with one bin per layer and as a table over the epochs",
    )
    parser.add_argument(
        "--no_checkpoint",
        action="store_true",
        help="never write a model checkpoint",
    )
    parser.add_argument(
        "--checkpoint_dir",
        default="./checkpoints",
        help="directory for saving/loading model checkpoints (kept off the log dir)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume from a checkpoint in --checkpoint_dir matching this run, if present",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=256,
        help="global batch size for training, split evenly over the workers",
    )
    parser.add_argument(
        "--val_batch_size",
        type=int,
        default=256,
        help="input batch size for validation",
    )
    parser.add_argument(
        "--epochs", type=int, default=200, help="number of epochs to train"
    )
    parser.add_argument(
        "--base_lr", type=float, default=0.1, help="learning rate for a single GPU"
    )
    parser.add_argument("--momentum", type=float, default=0.9, help="SGD momentum")
    parser.add_argument("--wd", type=float, default=1e-4, help="weight decay")
    parser.add_argument(
        "--no_cuda", action="store_true", default=False, help="disables CUDA training"
    )
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument(
        "--dist_backend",
        choices=["qmpi", "nccl", "gloo"],
        default="nccl",
        help="Backend for torch distributed",
    )
    parser.add_argument(
        "--local_rank", type=int, default=-1, help="Local rank in distributed launch"
    )

    compression = parser.add_argument_group("gradient compression setup")
    compression.add_argument(
        "--comp_scheme",
        type=str,
        required=True,
        choices=["none", "powersgd", "topk", "qsgd"],
        help="Gradient compression scheme",
    )
    compression.add_argument(
        "--adaptive_comp_framework",
        type=str,
        default=None,
        choices=["uniform", "gencomp_a", "gencomp_g", "legacy", "accordion"],
        help="How each layer's rank, k_ratio or bit width is chosen: the same for all layers (uniform), GenComp in activation space (gencomp_a) or gradient space (gencomp_g), LEGACY or Accordion (both topk only). Must be set unless --comp_scheme is none",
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
        default=10,
        help="Iterations of vanilla allreduce before compression starts",
    )
    compression.add_argument(
        "--min_compression_rate",
        type=float,
        default=2.0,
        help="Min compression rate for a layer to be compressed (uniform PowerSGD always uses 2, LEGACY compresses every layer)",
    )

    powersgd = parser.add_argument_group("PowerSGD setup")
    powersgd.add_argument(
        "--powersgd_rank", type=int, default=4, help="Default PowerSGD rank"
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
        default=0.01,
        help="Default fraction of gradient elements to keep",
    )
    topk.add_argument(
        "--index_el_count",
        type=float,
        default=1.0,
        help="Size of a sparse index relative to a gradient value (1.0 = 1:1)",
    )

    qsgd = parser.add_argument_group("QSGD setup")
    qsgd.add_argument(
        "--quantization_bits",
        type=int,
        default=4,
        help="Default QSGD bit width per element, converted to the QSGD level s = 2**(bits-1) - 1",
    )

    gencomp = parser.add_argument_group("GenComp setup")
    gencomp.add_argument(
        "--adjust_freq",
        type=int,
        default=-1,
        help="Compressed iterations between two selections of the ranks, k_ratios or bit widths (also for Accordion); -1 uses one epoch",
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
        help="Select the ranks, k_ratios or bit widths only once",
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
        default=0.5,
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
        default=1,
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
        default=0,
        help="Max activation samples stored per layer (0 = no cap)",
    )
    gencomp.add_argument(
        "--error_propagation",
        action="store_true",
        help="Estimate each layer's error on the input propagated through the earlier layers compressed with the default rank, instead of the captured activation (powersgd with gencomp_a only)",
    )

    accordion = parser.add_argument_group("Accordion setup")
    # Accordion's k_ratios for ResNet-18 on CIFAR-100 (Agarwal et al., 2021, Table 4)
    accordion.add_argument(
        "--accordion_k_low",
        type=float,
        default=0.25,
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
    # LEGACY's layer groups (LEGACY paper §5, p. 7): small layers have fewer than 10^4 elements, as in its ResNet18/CIFAR code's group_splits '10000' (https://github.com/LEGACY-compression/LEGACY/blob/e52e0ca5b61ba64eeeca2cbcf3ebc6c02c538fcc/models/cnn-lstm/run.py#L24-L25).
    # The k_ratios are S70 L9.9 in fractions instead of percent: the paper's strategy with the highest ResNet-18/CIFAR-100 accuracy (Fig. 3c) and the lowest Transformer-XL perplexity (Figs. 3e and 4c).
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

    args = parser.parse_args()

    if args.comp_scheme != "none":
        if args.adaptive_comp_framework is None:
            parser.error(
                "--adaptive_comp_framework must be set unless --comp_scheme is none"
            )
        if (
            args.adaptive_comp_framework in ["legacy", "accordion"]
            and args.comp_scheme != "topk"
        ):
            parser.error(
                f"{args.adaptive_comp_framework} works with --comp_scheme topk only"
            )
        if (
            args.adaptive_comp_framework in ["gencomp_a", "gencomp_g"]
            and args.error_measure is None
        ):
            parser.error(
                f"--error_measure must be set for {args.adaptive_comp_framework}"
            )
    if args.error_propagation and (
        args.comp_scheme != "powersgd" or args.adaptive_comp_framework != "gencomp_a"
    ):
        parser.error(
            "--error_propagation works with --comp_scheme powersgd and gencomp_a only"
        )

    if args.acc_iter is None:
        args.acc_iter = -1 if args.adaptive_comp_framework == "accordion" else 10
    return args


args = parse_args()
args.local_rank = int(os.environ["LOCAL_RANK"])
args.cuda = not args.no_cuda and torch.cuda.is_available()
torch.distributed.init_process_group(backend=args.dist_backend)
args.world_size = torch.distributed.get_world_size()
args.distributed = args.world_size > 1
args.local_rank = torch.distributed.get_rank()
rank = args.local_rank
local_rank = args.local_rank % torch.cuda.device_count()
root = rank == 0

assert args.batch_size % args.world_size == 0, (
    f"The global batch size must split evenly over the workers (batch_size: {args.batch_size}, world_size: {args.world_size})"
)
local_batch_size = args.batch_size // args.world_size

if root:
    print(args)

group_name = f"ResNet18_{args.dataset}_{args.comp_scheme}"
run_name = (
    f"{group_name}"
    f"{'' if args.adaptive_comp_framework is None else '_' + args.adaptive_comp_framework}"
    f"{'' if args.error_measure is None else '_' + args.error_measure}"
    f"{'_oneshot' if args.one_shot_dp else ''}"
    f"{'_error_propagation' if args.error_propagation else ''}"
)
checkpoint_path = os.path.join(args.checkpoint_dir, f"{run_name}_seed{args.seed}.pt")
if root:
    run = wandb.init(
        project=os.environ.get("WANDB_PROJECT", "GenComp"),
        group=group_name,
        name=run_name,
        config=vars(args),
    )

if args.cuda:
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.cuda.manual_seed(args.seed)

cudnn.benchmark = True

verbose = 1 if root else 0

# Horovod: limit # of CPU threads to be used per worker.
torch.set_num_threads(4)

is_cifar100 = args.dataset == "cifar100"
if is_cifar100:
    transform_mean, transform_std = CIFAR100_TRAIN_MEAN, CIFAR100_TRAIN_STD
else:
    transform_mean, transform_std = CIFAR10_TRAIN_MEAN, CIFAR10_TRAIN_STD

kwargs = {"num_workers": 0, "pin_memory": True} if args.cuda else {}
transform_train = transforms.Compose(
    [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(transform_mean, transform_std),
    ]
)

if is_cifar100:
    train_dataset = datasets.CIFAR100(
        root=args.dataset_dir, train=True, download=False, transform=transform_train
    )
else:
    train_dataset = datasets.CIFAR10(
        root=args.dataset_dir, train=True, download=False, transform=transform_train
    )

train_sampler = torch.utils.data.distributed.DistributedSampler(
    train_dataset, num_replicas=args.world_size, rank=rank
)
train_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=local_batch_size, sampler=train_sampler, **kwargs
)

if args.adjust_freq < 0:
    args.adjust_freq = len(train_loader)
    if root:
        print(
            f"[Config] adjust_freq resolved to len(train_loader) = {args.adjust_freq}",
            flush=True,
        )
        wandb.config.update({"adjust_freq": args.adjust_freq}, allow_val_change=True)

# One epoch is Accordion's window: its code sums each epoch's gradients for every decision (https://github.com/uw-mad-dash/Accordion/blob/82046df3484ec6160ce3488bcd2009feaebe4f80/main_bash_topk.py#L464-L469)
if args.acc_iter < 0:
    args.acc_iter = len(train_loader)
    if root:
        print(
            f"[Config] acc_iter resolved to len(train_loader) = {args.acc_iter}",
            flush=True,
        )
        wandb.config.update({"acc_iter": args.acc_iter}, allow_val_change=True)

transform_test = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(transform_mean, transform_std),
    ]
)

if is_cifar100:
    val_dataset = datasets.CIFAR100(
        root=args.dataset_dir, train=False, download=False, transform=transform_test
    )
else:
    val_dataset = datasets.CIFAR10(
        root=args.dataset_dir, train=False, download=False, transform=transform_test
    )
val_loader = torch.utils.data.DataLoader(
    val_dataset, batch_size=args.val_batch_size, **kwargs
)

num_classes = 100 if is_cifar100 else 10
model = resnet18_psgd(num_classes=num_classes)

if args.cuda:
    model.cuda()

if args.resume:
    if os.path.isfile(checkpoint_path):
        map_location = f"cuda:{local_rank}" if args.cuda else "cpu"
        model.load_state_dict(torch.load(checkpoint_path, map_location=map_location))
        if root:
            print(f"Resumed model weights from {checkpoint_path}")
    elif root:
        print(
            f"--resume set but no checkpoint found at {checkpoint_path}; starting fresh"
        )

optimizer = optim.SGD(
    model.parameters(), lr=args.base_lr, momentum=args.momentum, weight_decay=args.wd
)

state = None
if args.distributed:
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    state = register_compression(model, optimizer, train_loader, args)


def adjust_learning_rate(epoch):
    """Sets the learning rate of the step decay schedule: base LR times 0.2 at epoch 60, 120 and 160."""
    if epoch < 60:
        lr_adj = 1.0
    elif epoch < 120:
        lr_adj = 2e-1
    elif epoch < 160:
        lr_adj = 4e-2
    else:
        lr_adj = 8e-3
    for param_group in optimizer.param_groups:
        param_group["lr"] = args.base_lr * lr_adj


def reset_epoch_counters(state):
    """Zeroes the per-epoch communication counters of the state that it has."""
    for name in [
        "bytes_comm_epoch",
        "bytes_uncompressed_epoch",
        "epoch_numel_before_compression",
        "epoch_numel_after_compression",
    ]:
        if hasattr(state, name):
            setattr(state, name, 0)
    for name in [
        "comm_time_epoch_s",
        "iter_comm_time_s",
        "last_iter_comm_time_s",
        "compression_time_epoch_s",
        "iter_compression_time_s",
        "last_iter_compression_time_s",
    ]:
        if hasattr(state, name):
            setattr(state, name, 0.0)


def train(epoch):
    model.train()
    criterion = torch.nn.CrossEntropyLoss()
    train_loss = Metric("train_loss")
    train_accuracy = Metric("train_accuracy")
    adjust_learning_rate(epoch)
    if state is not None:
        reset_epoch_counters(state)
    step_timer = get_step_timer()
    if step_timer is not None:
        step_timer.reset_epoch()

    with tqdm(
        total=len(train_loader),
        desc="TEpoch #{}".format(epoch + 1),
        disable=not verbose,
        ncols=NCOLS_SCREEN,
    ) as t:
        throughput = 0.0
        for batch_idx, (data, target) in enumerate(train_loader):
            if args.cuda:
                data, target = data.cuda(), target.cuda()
            optimizer.zero_grad()

            if step_timer is not None:
                step_timer.fwd_begin()
            output = model(data)
            if step_timer is not None:
                step_timer.fwd_end()

            train_accuracy.update(accuracy(output, target))
            loss = criterion(output, target)
            train_loss.update(loss)
            t.set_postfix(
                {
                    "loss": train_loss.avg.item(),
                    "accuracy": 100.0 * train_accuracy.avg.item(),
                }
            )
            if step_timer is not None:
                step_timer.bwd_begin()
            loss.backward()
            if step_timer is not None:
                step_timer.bwd_end()
            optimizer.step()
            if step_timer is not None:
                # state.iter is the iteration the communication hook compares with the start of compression; without a state, the flat iteration count
                iter_global = (
                    state.iter
                    if state is not None
                    else epoch * len(train_loader) + batch_idx
                )
                step_timer.step_end_and_flush(epoch, batch_idx, iter_global)
            if args.log_memory:
                log_memory(
                    epoch * len(train_loader) + batch_idx + 1,
                    torch.cuda.current_device(),
                    results_dir,
                )
            t.update(1)
            throughput += (
                t.format_dict["rate"] if t.format_dict["rate"] is not None else 0.0
            )

        avg_throughput = throughput / (batch_idx + 1)
    return train_loss.avg, train_accuracy.avg, avg_throughput


def validate(epoch):
    model.eval()
    criterion = torch.nn.CrossEntropyLoss()
    val_loss = Metric("val_loss")
    val_accuracy = Metric("val_accuracy")
    with tqdm(
        total=len(val_loader),
        desc="Validate Epoch  #{}".format(epoch + 1),
        disable=not verbose,
        ncols=NCOLS_SCREEN,
    ) as t:
        with torch.no_grad():
            for data, target in val_loader:
                if args.cuda:
                    data, target = data.cuda(), target.cuda()
                output = model(data)
                val_loss.update(criterion(output, target))

                val_accuracy.update(accuracy(output, target))
                t.set_postfix(
                    {
                        "loss": val_loss.avg.item(),
                        "accuracy": 100.0 * val_accuracy.avg.item(),
                    }
                )
                t.update(1)
    return val_loss.avg, val_accuracy.avg


def accuracy(output, target):
    # get the index of the max log-probability
    pred = output.max(1, keepdim=True)[1]
    return pred.eq(target.view_as(pred)).cpu().float().mean()


# Horovod: average metrics from distributed training.
class Metric(object):
    def __init__(self, name):
        self.name = name
        self.sum = torch.tensor(0.0)
        self.n = torch.tensor(0.0)

    def update(self, val):
        self.sum += val.detach().cpu()
        self.n += 1

    @property
    def avg(self):
        return self.sum / self.n


def comm_metrics(state, numel_before_at_epoch_start, numel_after_at_epoch_start):
    """Returns the epoch's communication metrics, counted as the hook of each --comp_scheme defines them."""
    if state is None:
        return {
            "numel_communicated": 0,
            "numel_uncompressed": 0,
            "compression_ratio": 1.0,
            "communication_time_epoch_s": 0.0,
            "communication_time_cumulative_s": 0.0,
        }

    bytes_comm_epoch = getattr(state, "bytes_comm_epoch", 0)
    if args.comp_scheme in ["none", "powersgd"]:
        # The PowerSGD hooks and the timed allreduce count the epoch's communicated and uncompressed elements themselves
        numel_communicated = bytes_comm_epoch
        numel_uncompressed = getattr(
            state, "bytes_uncompressed_epoch", bytes_comm_epoch
        )
        compression_ratio = (
            numel_uncompressed / numel_communicated if numel_communicated > 0 else 1.0
        )
    else:
        # The top-k and QSGD hooks count the elements before and after compression over the whole run
        numel_uncompressed = (
            getattr(state, "total_numel_before_compression", 0)
            - numel_before_at_epoch_start
        )
        numel_communicated = (
            getattr(state, "total_numel_after_compression", 0)
            - numel_after_at_epoch_start
        )
        compression_ratio = (
            numel_uncompressed / numel_communicated if numel_communicated > 0 else 1.0
        )

    communication_time_epoch_s = float(getattr(state, "comm_time_epoch_s", 0.0))
    metrics = {
        "numel_communicated": numel_communicated,
        "numel_uncompressed": numel_uncompressed,
        "compression_ratio": compression_ratio,
        "communication_time_epoch_s": communication_time_epoch_s,
        "communication_time_cumulative_s": float(
            getattr(state, "comm_time_total_s", communication_time_epoch_s)
        ),
    }
    if args.comp_scheme == "topk":
        metrics["wire_numel_epoch"] = bytes_comm_epoch
    if args.comp_scheme == "qsgd":
        compression_time_epoch_s = float(
            getattr(state, "compression_time_epoch_s", 0.0)
        )
        metrics["compression_time_epoch_s"] = compression_time_epoch_s
        metrics["compression_time_cumulative_s"] = float(
            getattr(state, "compression_time_total_s", compression_time_epoch_s)
        )
        metrics["bytes_comm_epoch"] = bytes_comm_epoch
    return metrics


timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
results_dir = os.path.join(args.log_dir, f"run_{timestamp}")
if root:
    os.makedirs(results_dir, exist_ok=True)

if args.log_memory and args.distributed:
    shared = [results_dir]
    torch.distributed.broadcast_object_list(shared, src=0)
    results_dir = shared[0]
run_logger = RunLogger(results_dir)

# Rank 0 writes each step's timings to step_timings.csv; the other ranks only collect the epoch averages
if args.cuda:
    init_step_timer(
        torch.cuda.current_device(),
        csv_path=os.path.join(results_dir, "step_timings.csv") if root else None,
    )

# rank_history.jsonl goes into the run's results directory
if state is not None and hasattr(state, "log_dir"):
    state.log_dir = results_dir

start_time = time.time()
for epoch in range(0, args.epochs):
    epoch_start_time = time.time()
    if args.world_size > 1:
        train_sampler.set_epoch(epoch)

    numel_before_at_epoch_start = getattr(state, "total_numel_before_compression", 0)
    numel_after_at_epoch_start = getattr(state, "total_numel_after_compression", 0)

    train_loss, train_acc, throughput = train(epoch)
    val_loss, val_acc = validate(epoch)

    epoch_time = time.time() - epoch_start_time
    cumulative_time = time.time() - start_time
    if root:
        print(f"Epoch {epoch + 1} completed in {epoch_time:.2f} seconds.")

    if root:
        step_timer = get_step_timer()
        metrics = {
            "epoch": epoch + 1,
            "epoch_time": epoch_time,
            "cumulative_time": cumulative_time,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_accuracy": train_acc,
            "val_accuracy": val_acc,
            **comm_metrics(
                state, numel_before_at_epoch_start, numel_after_at_epoch_start
            ),
            "throughput": throughput,
            "lr": optimizer.param_groups[0]["lr"],
            **(step_timer.epoch_averages() if step_timer is not None else {}),
        }
        run_logger.log_epoch(**metrics)

        wandb_payload = dict(metrics)
        opt_compress_params_flat = _flatten_opt_compress_params(
            getattr(state, "opt_compress_param", []),
            float if args.comp_scheme == "topk" else int,
        )
        if opt_compress_params_flat:
            wandb_payload["compression.opt_params_per_layer_json"] = json.dumps(
                opt_compress_params_flat
            )
            wandb_payload["compression.opt_params_per_layer_hist"] = wandb.Histogram(
                opt_compress_params_flat
            )
            if args.log_layer_plots:
                wandb_payload["compression.opt_params_by_layer_hist"] = (
                    _build_layerwise_histogram(opt_compress_params_flat)
                )
                wandb_payload["compression.opt_params_by_layer_history"] = (
                    _append_layerwise_history(epoch + 1, opt_compress_params_flat)
                )
        run.log(wandb_payload)

total_time = time.time() - start_time
if root:
    print("total training time = " + str(total_time))

if root:
    if args.no_checkpoint:
        print("--no_checkpoint set; skipping checkpoint write")
    else:
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        model_to_save = model.module if args.distributed else model
        torch.save(model_to_save.state_dict(), checkpoint_path)
        print(f"Checkpoint saved to {checkpoint_path}")

    run_logger.save()

    config = vars(args).copy()
    config["total_training_time"] = total_time
    config["timestamp"] = timestamp
    with open(os.path.join(results_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    run.finish()
