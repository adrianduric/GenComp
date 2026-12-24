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
import os

os.environ["KMP_AFFINITY"] = "disabled"

import argparse
import json
import random
import time
from copy import deepcopy
from datetime import datetime

import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.nn.parallel
import torch.optim
import torch.utils.data
import torch.utils.data.distributed

import image_classification.logger as log

from image_classification.smoothing import LabelSmoothing
from image_classification.mixup import NLLMultiLabelSmooth, MixUpWrapper
from image_classification.dataloaders import *
from image_classification.training import *
from image_classification.utils import *
from image_classification.models import (
    resnet50,
    resnext101_32x4d,
    se_resnext101_32x4d,
    efficientnet_b0,
    efficientnet_b4,
    efficientnet_widese_b0,
    efficientnet_widese_b4,
)
from image_classification.optimizers import (
    get_optimizer,
    lr_cosine_policy,
    lr_linear_policy,
    lr_step_policy,
)
from image_classification.gpu_affinity import set_affinity, AffinityMode
import dllogger
import wandb
from run_logger import RunLogger


def available_models():
    models = {
        m.name: m
        for m in [
            resnet50,
            resnext101_32x4d,
            se_resnext101_32x4d,
            efficientnet_b0,
            efficientnet_b4,
            efficientnet_widese_b0,
            efficientnet_widese_b4,
        ]
    }
    return models


def get_run_name(args):
    return (
        f"ResNet50_ImageNet_{args.comp_scheme}"
        f"{'' if args.adaptive_comp_framework is None else '_' + args.adaptive_comp_framework}"
        f"{'' if args.error_measure is None else '_' + args.error_measure}"
        f"{'_oneshot' if args.one_shot_dp else ''}"
    )


def add_parser_arguments(parser, skip_arch=False):
    parser.add_argument("data", metavar="DIR", help="path to dataset")
    parser.add_argument(
        "--data_backend",
        metavar="BACKEND",
        default="dali-cpu",
        choices=DATA_BACKEND_CHOICES,
        help="data backend: "
        + " | ".join(DATA_BACKEND_CHOICES)
        + " (default: dali-cpu)",
    )
    parser.add_argument(
        "--interpolation",
        metavar="INTERPOLATION",
        default="bilinear",
        help="interpolation type for resizing images: bilinear, bicubic or triangular(DALI only)",
    )
    if not skip_arch:
        model_names = available_models().keys()
        parser.add_argument(
            "--arch",
            "-a",
            metavar="ARCH",
            default="resnet50",
            choices=model_names,
            help="model architecture: "
            + " | ".join(model_names)
            + " (default: resnet50)",
        )

    parser.add_argument(
        "-j",
        "--workers",
        default=5,
        type=int,
        metavar="N",
        help="number of data loading workers (default: 5)",
    )
    parser.add_argument(
        "--prefetch",
        default=2,
        type=int,
        metavar="N",
        help="number of samples prefetched by each loader",
    )
    parser.add_argument(
        "--epochs",
        default=90,
        type=int,
        metavar="N",
        help="number of total epochs to run",
    )
    parser.add_argument(
        "--run_epochs",
        default=-1,
        type=int,
        metavar="N",
        help="run only N epochs, used for checkpointing runs",
    )
    parser.add_argument(
        "--early_stopping_patience",
        default=-1,
        type=int,
        metavar="N",
        help="early stopping after N epochs without validation accuracy improving",
    )
    parser.add_argument(
        "--image_size", default=None, type=int, help="resolution of image"
    )
    parser.add_argument(
        "-b",
        "--batch_size",
        default=256,
        type=int,
        metavar="N",
        help="mini-batch size (default: 256) per gpu",
    )

    parser.add_argument(
        "--optimizer_batch_size",
        default=4096,
        type=int,
        metavar="N",
        help="size of a total batch size, for simulating bigger batches using gradient accumulation",
    )

    parser.add_argument(
        "--lr",
        "--learning_rate",
        default=4.096,
        type=float,
        metavar="LR",
        help="initial learning rate",
    )
    parser.add_argument(
        "--lr_schedule",
        default="cosine",
        type=str,
        metavar="SCHEDULE",
        choices=["step", "linear", "cosine"],
        help="Type of LR schedule: {}, {}, {}".format("step", "linear", "cosine"),
    )

    parser.add_argument("--end_lr", default=0, type=float)

    parser.add_argument(
        "--warmup", default=8, type=int, metavar="E", help="number of warmup epochs"
    )

    parser.add_argument(
        "--label_smoothing",
        default=0.1,
        type=float,
        metavar="S",
        help="label smoothing",
    )
    parser.add_argument(
        "--mixup", default=0.0, type=float, metavar="ALPHA", help="mixup alpha"
    )
    parser.add_argument(
        "--optimizer", default="sgd", type=str, choices=("sgd", "rmsprop")
    )

    parser.add_argument(
        "--momentum", default=0.875, type=float, metavar="M", help="momentum"
    )
    parser.add_argument(
        "--weight_decay",
        "--wd",
        default=3.0517578125e-05,
        type=float,
        metavar="W",
        help="weight decay",
    )
    parser.add_argument(
        "--bn_weight_decay",
        action="store_true",
        help="use weight_decay on batch normalization learnable parameters, (default: false)",
    )
    parser.add_argument(
        "--rmsprop_alpha",
        default=0.9,
        type=float,
        help="value of alpha parameter in rmsprop optimizer (default: 0.9)",
    )
    parser.add_argument(
        "--rmsprop_eps",
        default=1e-3,
        type=float,
        help="value of eps parameter in rmsprop optimizer (default: 1e-3)",
    )

    parser.add_argument(
        "--nesterov",
        action="store_true",
        help="use nesterov momentum, (default: false)",
    )

    parser.add_argument(
        "--print_freq",
        "-p",
        default=10,
        type=int,
        metavar="N",
        help="print frequency (default: 10)",
    )
    parser.add_argument(
        "--resume",
        default=None,
        type=str,
        metavar="PATH",
        help="path to latest checkpoint (default: none)",
    )
    parser.add_argument(
        "--static_loss_scale",
        type=float,
        default=1,
        help="Static loss scale, positive power of 2 values can improve amp convergence.",
    )
    parser.add_argument(
        "--dynamic_loss_scale",
        action="store_true",
        help="Use dynamic loss scaling.  If supplied, this argument supersedes "
        + "--static_loss_scale.",
    )
    parser.add_argument(
        "--prof", type=int, default=-1, metavar="N", help="Run only N iterations"
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Run model AMP (automatic mixed precision) mode.",
    )

    parser.add_argument(
        "--seed", default=None, type=int, help="random seed used for numpy and pytorch"
    )

    parser.add_argument(
        "--gather_checkpoints",
        action="store_true",
        help="Gather checkpoints throughout the training, without this flag only best and last checkpoints will be stored",
    )

    parser.add_argument(
        "--raport_file",
        default="experiment_raport.json",
        type=str,
        help="file in which to store JSON experiment raport",
    )

    parser.add_argument(
        "--evaluate", action="store_true", help="evaluate checkpoint/model"
    )
    parser.add_argument("--training_only", action="store_true", help="do not evaluate")

    parser.add_argument(
        "--no_checkpoints",
        action="store_false",
        dest="save_checkpoints",
        help="do not store any checkpoints, useful for benchmarking",
    )
    parser.add_argument(
        "--jit",
        type=str,
        default="no",
        choices=["no", "script"],
        help="no -> do not use torch.jit; script -> use torch.jit.script",
    )

    parser.add_argument("--checkpoint_filename", default="checkpoint.pth.tar", type=str)

    parser.add_argument(
        "--workspace",
        type=str,
        default="./",
        metavar="DIR",
        help="path to per-run log directory (rank_history.jsonl etc.)",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="./checkpoints",
        metavar="DIR",
        help="shared directory for saving checkpoints, kept off the log dir",
    )
    parser.add_argument(
        "--memory_format",
        type=str,
        default="nchw",
        choices=["nchw", "nhwc"],
        help="memory layout, nchw or nhwc",
    )
    parser.add_argument("--use_ema", default=None, type=float, help="use EMA")
    parser.add_argument(
        "--augmentation",
        type=str,
        default=None,
        choices=[None, "autoaugment"],
        help="augmentation method",
    )
    parser.add_argument(
        "--num_classes",
        type=int,
        default=None,
        required=False,
        help="number of classes",
    )

    parser.add_argument(
        "--gpu_affinity",
        type=str,
        default="none",
        required=False,
        choices=[am.name for am in AffinityMode],
    )

    parser.add_argument(
        "--comp_scheme",
        choices=["none", "powersgd"],
        required=True,
        help="gradient compression scheme",
    )
    parser.add_argument(
        "--adaptive_comp_framework",
        choices=["uniform", "gencomp_a", "gencomp_g"],
        default=None,
        help="how per-layer compression is chosen; required unless --comp_scheme is none",
    )
    parser.add_argument(
        "--error_measure",
        choices=["L2Norm", "CosSim", "KLDiv", "CSDiv", "MMD"],
        default=None,
        help="compression error measure for gencomp_a and gencomp_g",
    )
    parser.add_argument(
        "--powersgd_rank",
        type=int,
        default=4,
        help="default PowerSGD rank",
    )
    parser.add_argument(
        "--rank_step",
        type=int,
        default=1,
        help="Spacing between the candidate ranks from min_rank to max_rank; powersgd_rank must be one of them",
    )
    parser.add_argument(
        "--log_memory",
        action="store_true",
        help="Log PyTorch's CUDA memory counters on every rank after each training iteration, to memory_rank{rank}.csv in the run's results directory and to W&B (rank 0 and the maximum over the other ranks)",
    )
    parser.add_argument(
        "--log_layer_plots",
        action="store_true",
        help="Also log each layer's rank to W&B as a histogram with one bin per layer and as a table over the epochs",
    )

    parser.add_argument(
        "--start_compression",
        type=int,
        default=8,
        required=False,
        help="Low Rank Compression Starting Epoch",
    )

    parser.add_argument(
        "--adjust_freq",
        type=int,
        default=-1,
        help="iterations between profile selections; -1 means one epoch",
    )

    # --- Hook hyperparameters ---
    parser.add_argument(
        "--start_compression_iter",
        "--start_powersgd_iter",
        type=int,
        default=None,
        dest="start_compression_iter",
        help="Iterations of vanilla allreduce before compression starts. "
        "If set, overrides the epoch-based --start_compression flag.",
    )
    parser.add_argument(
        "--min_compression_rate",
        type=float,
        default=2.0,
        help="Min compression rate for a layer to be eligible",
    )
    parser.add_argument(
        "--no_error_feedback",
        action="store_false",
        dest="use_error_feedback",
        default=True,
        help="Disable error feedback",
    )
    parser.add_argument(
        "--no_warm_start",
        action="store_false",
        dest="warm_start",
        default=True,
        help="Disable warm-start of P/Q matrices",
    )
    parser.add_argument(
        "--orthogonalization_epsilon",
        type=float,
        default=0.0,
        help="Epsilon for Gram-Schmidt orthogonalization",
    )
    parser.add_argument(
        "--adjust_alpha",
        type=float,
        default=1.0,
        help="Error-budget multiplier for the DP solver",
    )
    parser.add_argument(
        "--adjust_beta",
        type=float,
        default=2.0,
        help="Upper rank multiplier: max_rank = ceil(base_rank * beta)",
    )
    parser.add_argument(
        "--adjust_gamma",
        type=float,
        default=0.5,
        help="Lower rank multiplier: min_rank = floor(base_rank * gamma)",
    )
    parser.add_argument(
        "--adjust_delta",
        type=float,
        default=1e-2,
        help="Gradient scaling factor for DP accumulation",
    )
    parser.add_argument(
        "--error_method_iter",
        type=int,
        default=5,
        help="Power iterations for low-rank approx in DP table",
    )
    parser.add_argument(
        "--acc_iter",
        type=int,
        default=10,
        help="Gradient accumulation window for the DP error table",
    )
    parser.add_argument(
        "--warmup_after_adjusting",
        action="store_true",
        default=False,
        help="Extra power iterations after a rank change",
    )
    parser.add_argument(
        "--one_shot_dp",
        action="store_true",
        default=False,
        help="Run DP rank adjustment only once",
    )
    parser.add_argument(
        "--no_snapshot",
        action="store_false",
        dest="use_snapshot",
        default=True,
        help="Disable parameter snapshots (saves memory)",
    )
    parser.add_argument(
        "--activation_cap",
        type=int,
        default=128,
        help="Max activation samples stored per layer (0 = no cap)",
    )


def prepare_for_training(args, model_args, model_arch, results_dir=None):
    args.distributed = False
    if "WORLD_SIZE" in os.environ:
        args.distributed = int(os.environ["WORLD_SIZE"]) > 1
        args.local_rank = int(os.environ["LOCAL_RANK"])
    else:
        args.local_rank = 0

    args.gpu = 0
    args.world_size = 1

    if args.distributed:
        args.gpu = args.local_rank % torch.cuda.device_count()
        torch.cuda.set_device(args.gpu)
        dist.init_process_group(backend="nccl", init_method="env://")
        args.world_size = torch.distributed.get_world_size()

    affinity = set_affinity(args.gpu, mode=args.gpu_affinity)
    _is_global_rank0 = int(os.environ.get("RANK", "0")) == 0
    if _is_global_rank0:
        print(f"Training process {args.local_rank} affinity: {affinity}")

    if args.seed is not None:
        if _is_global_rank0:
            print("Using seed = {}".format(args.seed))
        torch.manual_seed(args.seed + args.local_rank)
        torch.cuda.manual_seed(args.seed + args.local_rank)
        np.random.seed(seed=args.seed + args.local_rank)
        random.seed(args.seed + args.local_rank)

        def _worker_init_fn(id):
            # Worker process should inherit its affinity from parent
            os.sched_getaffinity(0)
            np.random.seed(seed=args.seed + args.local_rank + id)
            random.seed(args.seed + args.local_rank + id)

    else:

        def _worker_init_fn(id):
            # Worker process should inherit its affinity from parent
            os.sched_getaffinity(0)

    if args.static_loss_scale != 1.0:
        if not args.amp and _is_global_rank0:
            print("Warning: if --amp is not used, static_loss_scale will be ignored.")

    if args.optimizer_batch_size < 0:
        batch_size_multiplier = 1
    else:
        tbs = args.world_size * args.batch_size
        if args.optimizer_batch_size % tbs != 0 and _is_global_rank0:
            print(
                "Warning: simulated batch size {} is not divisible by actual batch size {}".format(
                    args.optimizer_batch_size, tbs
                )
            )
        batch_size_multiplier = int(args.optimizer_batch_size / tbs)
        if _is_global_rank0:
            print("BSM: {}".format(batch_size_multiplier))

    start_epoch = 0
    # optionally resume from a checkpoint
    if args.resume is not None:
        if os.path.isfile(args.resume):
            print("=> loading checkpoint '{}'".format(args.resume))
            checkpoint = torch.load(
                args.resume, map_location=lambda storage, loc: storage.cuda(args.gpu)
            )
            start_epoch = checkpoint["epoch"]
            best_prec1 = checkpoint["best_prec1"]
            model_state = checkpoint["state_dict"]
            optimizer_state = checkpoint["optimizer"]
            if "state_dict_ema" in checkpoint:
                model_state_ema = checkpoint["state_dict_ema"]
            print(
                "=> loaded checkpoint '{}' (epoch {})".format(
                    args.resume, checkpoint["epoch"]
                )
            )
            if start_epoch >= args.epochs:
                print(
                    f"Launched training for {args.epochs}, checkpoint already run {start_epoch}"
                )
                exit(1)
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))
            model_state = None
            model_state_ema = None
            optimizer_state = None
    else:
        model_state = None
        model_state_ema = None
        optimizer_state = None

    loss = nn.CrossEntropyLoss
    if args.mixup > 0.0:
        loss = lambda: NLLMultiLabelSmooth(args.label_smoothing)
    elif args.label_smoothing > 0.0:
        loss = lambda: LabelSmoothing(args.label_smoothing)

    memory_format = (
        torch.channels_last if args.memory_format == "nhwc" else torch.contiguous_format
    )
    model = model_arch(
        **{
            k: v
            if k != "pretrained"
            else v and (not args.distributed or dist.get_rank() == 0)
            for k, v in model_args.__dict__.items()
        }
    )

    image_size = (
        args.image_size
        if args.image_size is not None
        else model.arch.default_image_size
    )

    scaler = torch.cuda.amp.GradScaler(
        init_scale=args.static_loss_scale,
        growth_factor=2,
        backoff_factor=0.5,
        growth_interval=100 if args.dynamic_loss_scale else 1000000000,
        enabled=args.amp,
    )

    executor = Executor(
        model,
        loss(),
        cuda=True,
        memory_format=memory_format,
        amp=args.amp,
        scaler=scaler,
        divide_loss=batch_size_multiplier,
        ts_script=args.jit == "script",
    )

    # Create data loaders and optimizers as needed
    if args.data_backend == "pytorch":
        get_train_loader = get_pytorch_train_loader
        get_val_loader = get_pytorch_val_loader
    elif args.data_backend == "dali-gpu":
        get_train_loader = get_dali_train_loader(dali_cpu=False)
        get_val_loader = get_dali_val_loader()
    elif args.data_backend == "dali-cpu":
        get_train_loader = get_dali_train_loader(dali_cpu=True)
        get_val_loader = get_dali_val_loader()
    elif args.data_backend == "syntetic":
        get_val_loader = get_syntetic_loader
        get_train_loader = get_syntetic_loader
    elif args.data_backend == "webdataset":
        get_train_loader = get_webdataset_train_loader
        get_val_loader = get_webdataset_val_loader
    else:
        print("Bad databackend picked")
        exit(1)

    train_loader, train_loader_len = get_train_loader(
        args.data,
        image_size,
        args.batch_size,
        model_args.num_classes,
        args.mixup > 0.0,
        interpolation=args.interpolation,
        augmentation=args.augmentation,
        start_epoch=start_epoch,
        workers=args.workers,
        _worker_init_fn=_worker_init_fn,
        memory_format=memory_format,
        prefetch_factor=args.prefetch,
    )
    if args.mixup != 0.0:
        train_loader = MixUpWrapper(args.mixup, train_loader)

    val_loader, val_loader_len = get_val_loader(
        args.data,
        image_size,
        args.batch_size,
        model_args.num_classes,
        False,
        interpolation=args.interpolation,
        workers=args.workers,
        _worker_init_fn=_worker_init_fn,
        memory_format=memory_format,
        prefetch_factor=args.prefetch,
    )

    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        logger = log.Logger(
            args.print_freq,
            [
                dllogger.StdOutBackend(
                    dllogger.Verbosity.DEFAULT, step_format=log.format_step
                ),
            ],
            start_epoch=start_epoch - 1,
        )

        wandb.init(
            project=os.environ.get("WANDB_PROJECT", "GenComp"),
            group=f"ResNet50_ImageNet_{args.comp_scheme}",
            name=get_run_name(args),
            config=vars(args),
        )

    else:
        logger = log.Logger(args.print_freq, [], start_epoch=start_epoch - 1)

    logger.log_parameter(args.__dict__, verbosity=dllogger.Verbosity.DEFAULT)
    logger.log_parameter(
        {f"model.{k}": v for k, v in model_args.__dict__.items()},
        verbosity=dllogger.Verbosity.DEFAULT,
    )

    optimizer = get_optimizer(
        list(executor.model.named_parameters()),
        args.lr,
        args=args,
        state=optimizer_state,
    )

    if args.lr_schedule == "step":
        lr_policy = lr_step_policy(args.lr, [30, 60, 80], 0.1, args.warmup)
    elif args.lr_schedule == "cosine":
        lr_policy = lr_cosine_policy(
            args.lr, args.warmup, args.epochs, end_lr=args.end_lr
        )
    elif args.lr_schedule == "linear":
        lr_policy = lr_linear_policy(args.lr, args.warmup, args.epochs)

    if args.distributed:
        executor.distributed(
            args.gpu,
            train_loader_len,
            optimizer,
            train_loader,
            args.comp_scheme,
            args.adaptive_comp_framework,
            args.powersgd_rank,
            args.start_compression,
            args.adjust_freq,
            start_powersgd_iter=args.start_compression_iter,
            min_compression_rate=args.min_compression_rate,
            use_error_feedback=args.use_error_feedback,
            warm_start=args.warm_start,
            orthogonalization_epsilon=args.orthogonalization_epsilon,
            error_measure=args.error_measure,
            adjust_alpha=args.adjust_alpha,
            adjust_beta=args.adjust_beta,
            adjust_gamma=args.adjust_gamma,
            adjust_delta=args.adjust_delta,
            error_method_iter=args.error_method_iter,
            rank_step=args.rank_step,
            acc_iter=args.acc_iter,
            warmup_after_adjusting=args.warmup_after_adjusting,
            one_shot_DP=args.one_shot_dp,
            use_snapshot=args.use_snapshot,
            activation_cap=args.activation_cap,
            log_dir=results_dir or args.workspace,
        )

    if model_state is not None:
        executor.model.load_state_dict(model_state)

    trainer = Trainer(
        executor,
        optimizer,
        grad_acc_steps=batch_size_multiplier,
        ema=args.use_ema,
    )

    if (args.use_ema is not None) and (model_state_ema is not None):
        trainer.ema_executor.model.load_state_dict(model_state_ema)

    return (
        trainer,
        lr_policy,
        train_loader,
        train_loader_len,
        val_loader,
        logger,
        start_epoch,
    )


def main(args, model_args, model_arch):
    exp_start_time = time.time()
    global best_prec1
    best_prec1 = 0

    root = int(os.environ.get("RANK", "0")) == 0
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = os.path.join(args.workspace, f"run_{timestamp}")
    if root:
        os.makedirs(results_dir, exist_ok=True)
    run_logger = RunLogger(results_dir)

    (
        trainer,
        lr_policy,
        train_loader,
        train_loader_len,
        val_loader,
        logger,
        start_epoch,
    ) = prepare_for_training(args, model_args, model_arch, results_dir)

    # Every rank writes its memory CSV into rank 0's results directory, whose timestamp may differ from its own
    if args.log_memory and torch.distributed.is_initialized():
        shared = [results_dir]
        torch.distributed.broadcast_object_list(shared, src=0)
        results_dir = shared[0]

    # Per-run subdirectory: model_best.pth.tar / checkpoint.pth.tar use fixed
    # filenames, so runs sharing the checkpoint store need their own folder.
    checkpoint_dir = os.path.join(
        args.checkpoint_dir, f"{get_run_name(args)}_seed{args.seed}"
    )
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        os.makedirs(checkpoint_dir, exist_ok=True)

    train_loop(
        trainer,
        lr_policy,
        train_loader,
        train_loader_len,
        val_loader,
        logger,
        should_backup_checkpoint(args),
        start_epoch=start_epoch,
        end_epoch=min((start_epoch + args.run_epochs), args.epochs)
        if args.run_epochs != -1
        else args.epochs,
        early_stopping_patience=args.early_stopping_patience,
        best_prec1=best_prec1,
        prof=args.prof,
        skip_training=args.evaluate,
        skip_validation=args.training_only,
        save_checkpoints=args.save_checkpoints and not args.evaluate,
        checkpoint_dir=checkpoint_dir,
        checkpoint_filename=args.checkpoint_filename,
        run_logger=run_logger,
        log_layer_plots=args.log_layer_plots,
        memory_dir=results_dir if args.log_memory else None,
    )
    exp_duration = time.time() - exp_start_time
    if root:
        logger.end()
        print("Experiment ended, total time: {:.2f}".format(exp_duration))
        run_logger.save()
        config = vars(args).copy()
        config["total_training_time"] = exp_duration
        config["timestamp"] = timestamp
        with open(os.path.join(results_dir, "config.json"), "w") as f:
            json.dump(config, f, indent=2)


if __name__ == "__main__":
    epilog = [
        "Based on the architecture picked by --arch flag, you may use the following options:\n"
    ]
    for model, ep in available_models().items():
        model_help = "\n".join(ep.parser().format_help().split("\n")[2:])
        epilog.append(model_help)
    parser = argparse.ArgumentParser(
        description="PyTorch ImageNet Training",
        epilog="\n".join(epilog),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    add_parser_arguments(parser)

    args, rest = parser.parse_known_args()
    if args.comp_scheme != "none":
        if args.adaptive_comp_framework is None:
            parser.error(
                "--adaptive_comp_framework must be set unless --comp_scheme is none"
            )
        if args.adaptive_comp_framework != "uniform" and args.error_measure is None:
            parser.error(
                f"--error_measure must be set for {args.adaptive_comp_framework}"
            )

    model_arch = available_models()[args.arch]
    model_args, rest = model_arch.parser().parse_known_args(rest)
    if os.environ.get("RANK", "0") == "0":
        print(model_args)

    cudnn.benchmark = True

    main(args, model_args, model_arch)
