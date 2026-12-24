import logging
import time
import weakref

import numpy as np
import torch
import torch.distributed as dist

from . import default_hooks as default
from . import gencomp

from .step_timer import cuda_event_pair, get_step_timer

__all__ = ["TopKState", "topk_hook"]

logger = logging.getLogger(__name__)


class TopKState(object):
    __slots__ = [
        "process_group",
        "k_ratio",
        "k_ratio_default",
        "k_ratio_candidates",
        "start_topk_iter",
        "min_compression_rate",
        "index_el_count",
        "use_error_feedback",
        "error_dict",
        "gather_buffers",
        "iter",
        "iter_rel",
        "total_numel_before_compression",
        "total_numel_after_compression",
        "epoch_numel_before_compression",
        "epoch_numel_after_compression",
        "compression_stats_logging_frequency",
        "next_stats_report",
        "bytes_comm_epoch",
        "comm_time_epoch_s",
        "comm_time_total_s",
        "iter_comm_time_s",
        "last_iter_comm_time_s",
        "opt_compress_param",
        "tensor_numels",
        "numel_always_dense_per_iter",
        "profile_history",
        "log_dir",
        "acc_grad",
        "latest_param",
        "adjust_freq",
        "alpha",
        "delta",
        "tensors_to_adjust",
        "adjust_params",
        "error_measure",
        "adaptive_comp_framework",
        "acc_iter",
        "_model",
        "_optimizer",
        "_train_loader",
        "layer_inputs_by_param",
        "capturable_param_ids",
        "conv_kwargs_by_param",
        "snapshot_buffer",
        "use_snapshot",
        "activation_cap",
        "iter_capture_active",
        "update_compression_params",
        "compression_params_update_flag",
        "one_shot_DP",
        "accordion_mode",
        "accordion_k_low",
        "accordion_k_high",
        "accordion_eta",
        "accordion_acc_grad",
        "accordion_tensors_to_adjust",
        "accordion_norms",
        "legacy_mode",
        "legacy_splits",
        "legacy_k_ratios",
    ]

    def __init__(
        self,
        process_group,
        model,
        optimizer,
        train_loader,
        k_ratio: float = 0.1,
        k_ratio_candidates=None,
        start_topk_iter=1000,
        min_compression_rate=2.0,
        index_el_count=1.0,
        use_error_feedback=True,
        compression_stats_logging_frequency=10000,
        adjust_freq=100,
        adjust_alpha=1.0,
        adjust_delta=1e-2,
        error_measure="CSDiv",
        adaptive_comp_framework="gencomp_a",
        use_snapshot=True,
        activation_cap=0,
        update_compression_params=True,
        one_shot_DP=False,
        acc_iter=10,
        accordion_mode=None,
        accordion_k_low=None,
        accordion_k_high=None,
        accordion_eta=0.5,
        legacy_mode=None,
        legacy_splits=None,
        legacy_k_ratios=None,
        log_dir=None,
    ):
        logger.info(
            "TopK config: k_ratio = %s; start_topk_iter = %s; min_compression_rate = %s; "
            "use_error_feedback = %s; index_el_count = %s; compression_stats_logging_frequency = %s",
            k_ratio,
            start_topk_iter,
            min_compression_rate,
            use_error_feedback,
            index_el_count,
            compression_stats_logging_frequency,
        )

        self._model = weakref.ref(model)
        self._optimizer = weakref.ref(optimizer)
        self._train_loader = weakref.ref(train_loader)

        if not (0.0 < k_ratio <= 1.0):
            raise ValueError(f"k_ratio must be in (0, 1], got {k_ratio}")

        if use_error_feedback and start_topk_iter <= 1:
            raise ValueError(
                "Expect `start_topk_iter` > 1 if `use_error_feedback` is enabled, "
                "to avoid early DDP bucket-shape instability."
            )

        self.process_group = process_group

        self.k_ratio = k_ratio
        self.k_ratio_default = k_ratio
        self.k_ratio_candidates = (
            list(k_ratio_candidates)
            if k_ratio_candidates is not None
            else self._build_k_ratio_candidates(k_ratio=k_ratio)
        )

        self.start_topk_iter = start_topk_iter
        self.min_compression_rate = min_compression_rate
        self.index_el_count = index_el_count
        self.use_error_feedback = use_error_feedback

        self.error_dict = {}
        self.gather_buffers = {}
        self.iter = 0
        self.iter_rel = 0

        self.total_numel_before_compression = 0
        self.total_numel_after_compression = 0
        self.epoch_numel_before_compression = 0
        self.epoch_numel_after_compression = 0
        self.compression_stats_logging_frequency = max(
            1, compression_stats_logging_frequency
        )
        self.next_stats_report = 0
        self.bytes_comm_epoch = 0

        self.comm_time_epoch_s = 0.0
        self.comm_time_total_s = 0.0
        self.iter_comm_time_s = 0.0
        self.last_iter_comm_time_s = 0.0

        self.opt_compress_param = []
        self.tensor_numels = []
        self.numel_always_dense_per_iter = 0
        self.profile_history = []
        self.log_dir = log_dir
        self.acc_grad = []
        self.latest_param = []
        self.tensors_to_adjust = []
        self.adjust_params = []

        self.adjust_freq = adjust_freq
        self.alpha = adjust_alpha
        self.delta = adjust_delta
        self.error_measure = error_measure
        self.adaptive_comp_framework = adaptive_comp_framework
        self.acc_iter = acc_iter

        self.layer_inputs_by_param = {}
        self.capturable_param_ids = set()
        self.conv_kwargs_by_param = {}
        self.snapshot_buffer = []
        self.use_snapshot = use_snapshot
        self.activation_cap = activation_cap
        self.iter_capture_active = False
        self.compression_params_update_flag = update_compression_params
        self.update_compression_params = update_compression_params
        self.one_shot_DP = one_shot_DP

        # Accordion (Agarwal et al., 2021): "alone" compresses each layer with Accordion's k_ratio and runs no DP.
        assert accordion_mode in (None, "alone"), (
            f"Unknown accordion_mode (accordion_mode: {accordion_mode})"
        )
        if accordion_mode is not None:
            assert update_compression_params and not one_shot_DP, (
                f"Accordion re-detects critical regimes at every adjustment, so it needs cyclic selection (update_compression_params: {update_compression_params}, one_shot_DP: {one_shot_DP})"
            )
            assert accordion_k_low is not None and accordion_k_high is not None, (
                f"Accordion needs both k_ratios (accordion_k_low: {accordion_k_low}, accordion_k_high: {accordion_k_high})"
            )
        self.accordion_mode = accordion_mode
        self.accordion_k_low = accordion_k_low
        self.accordion_k_high = accordion_k_high
        self.accordion_eta = accordion_eta
        self.accordion_acc_grad = []
        self.accordion_tensors_to_adjust = []
        self.accordion_norms = []

        # LEGACY (Essoullami et al., 2026): "layer" gives each tensor the k_ratio of its size group (legacy_splits are the group thresholds, legacy_k_ratios has one more entry, for tensors above every threshold; no thresholds and one k_ratio is LEGACY's uniform top-k). It replaces the DP and its gradient accumulation.
        assert legacy_mode in (None, "layer"), (
            f"Unknown legacy_mode (legacy_mode: {legacy_mode})"
        )
        if legacy_mode is not None:
            assert accordion_mode is None, (
                f"LEGACY sets k_ratios by tensor size, without Accordion (accordion_mode: {accordion_mode})"
            )
            assert legacy_k_ratios and all(0.0 < k <= 1.0 for k in legacy_k_ratios), (
                f"LEGACY needs k_ratios in (0, 1] (legacy_k_ratios: {legacy_k_ratios})"
            )
            legacy_splits = [] if legacy_splits is None else legacy_splits
            assert len(legacy_k_ratios) == len(legacy_splits) + 1, (
                f"LEGACY by layer size needs one more k_ratio than size thresholds (legacy_splits: {legacy_splits}, legacy_k_ratios: {legacy_k_ratios})"
            )
        self.legacy_mode = legacy_mode
        self.legacy_splits = legacy_splits
        self.legacy_k_ratios = legacy_k_ratios

    @staticmethod
    def _build_k_ratio_candidates(k_ratio):
        multipliers = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]
        cands = [min(max(k_ratio * m, 1e-6), 1.0) for m in multipliers]
        seen, uniq = set(), []
        for c in cands:
            key = round(c, 6)
            if key not in seen:
                seen.add(key)
                uniq.append(c)
        return uniq

    def maybe_increase_iter(self, bucket):
        if bucket.is_last():
            self.iter += 1
            self.iter_rel = self.iter - self.start_topk_iter

        if self.iter == self.start_topk_iter:
            logger.info("Start to apply TopK after %s iterations.", self.iter)

    def compression_stats(self):
        compress_rate = (
            self.total_numel_before_compression / self.total_numel_after_compression
            if self.total_numel_after_compression > 0
            else 0
        )
        return (
            compress_rate,
            self.total_numel_before_compression,
            self.total_numel_after_compression,
        )

    @property
    def model(self):
        return self._model()

    @property
    def optimizer(self):
        return self._optimizer()

    @property
    def train_loader(self):
        return self._train_loader()


def topk_compress_decompress(
    tensor: torch.Tensor,
    k_ratio: float,
) -> torch.Tensor:
    """Dense copy of tensor that keeps its k_ratio fraction of largest-magnitude entries and zeroes the rest."""
    if not (0.0 < k_ratio <= 1.0):
        raise ValueError(f"k_ratio must be in (0, 1], got {k_ratio}")

    if k_ratio == 1.0:
        return tensor.clone()

    flat = tensor.reshape(-1)
    numel = flat.numel()

    k = max(1, int(k_ratio * numel))

    if k >= numel:
        return tensor.clone()

    _, topk_idx = torch.topk(flat.abs(), k, sorted=False)

    out = torch.zeros_like(flat)
    out[topk_idx] = flat[topk_idx]

    return out.view_as(tensor)


def topk_compress(
    tensor: torch.Tensor,
    k_ratio: float,
):
    """Returns (indices, values) of the top-k entries of a contiguous 1-D tensor by magnitude, which is what goes on the wire."""
    if not (0.0 < k_ratio <= 1.0):
        raise ValueError(f"k_ratio must be in (0, 1], got {k_ratio}")

    flat = tensor.reshape(-1)
    numel = flat.numel()

    k = max(1, int(k_ratio * numel))

    if k >= numel:
        idx = torch.arange(numel, device=flat.device, dtype=torch.int64)
        return idx, flat.clone()

    _, topk_idx = torch.topk(flat.abs(), k, sorted=False)

    return topk_idx, flat[topk_idx]


def estimate_topk_compressed_numel(
    numel: int,
    k_ratio: float,
    index_el_count: float = 1.0,
) -> float:
    """Sparse payload in element equivalents: k values plus k * index_el_count for the indices."""
    k = max(1, int(k_ratio * numel))
    return k * (1.0 + index_el_count)


def should_compress_topk(
    numel: int,
    k_ratio: float,
    min_compression_rate: float,
    index_el_count: float = 1.0,
):
    """Returns (should_compress, uncompressed_size, compressed_size), with compressed_size the sparse payload (values plus indices)."""
    uncompressed_size = numel
    compressed_size = estimate_topk_compressed_numel(
        numel=numel,
        k_ratio=k_ratio,
        index_el_count=index_el_count,
    )
    return (
        compressed_size * min_compression_rate < uncompressed_size,
        uncompressed_size,
        compressed_size,
    )


def find_compressible_modules(model, state: TopKState):
    """The modules whose weight top-k compresses at the default k_ratio."""

    def compresses(param):
        return should_compress_topk(
            numel=param.numel(),
            k_ratio=state.k_ratio_default,
            min_compression_rate=state.min_compression_rate,
            index_el_count=state.index_el_count,
        )[0]

    return gencomp.find_compressible_modules(model, compresses)


def accordion_k_ratios(state: TopKState, grad_sums):
    """Returns Accordion's k_ratio for each layer of grad_sums (one sum of raw gradients per layer): accordion_k_high in a critical regime, where the norm of the layer's sum changed by at least accordion_eta relative to the previous decision (always true at the first one), accordion_k_low elsewhere."""
    # The same rule as Accordion's run_auto_scale_gng (https://github.com/uw-mad-dash/Accordion/blob/82046df3484ec6160ce3488bcd2009feaebe4f80/auto_scale_topk.py#L14-L37)
    norms = [torch.norm(grad_sum).item() for grad_sum in grad_sums]
    old_norms = state.accordion_norms or [0.0] * len(norms)
    state.accordion_norms = norms
    return [
        state.accordion_k_high
        if old_norm == 0.0 or abs(old_norm - norm) / old_norm >= state.accordion_eta
        else state.accordion_k_low
        for old_norm, norm in zip(old_norms, norms)
    ]


def set_k_ratios(state: TopKState, k_ratios):
    """Writes a per-layer list of k_ratios, in the order of tensors_to_adjust, into the per-bucket state.opt_compress_param."""
    position = 0
    for bucket_k_ratios in state.opt_compress_param:
        bucket_k_ratios[:] = k_ratios[position : position + len(bucket_k_ratios)]
        position += len(bucket_k_ratios)


def legacy_layer_k_ratio(state: TopKState, numel):
    """Returns LEGACY's k_ratio for a tensor of numel elements: that of the first size group whose threshold numel is below, or the last k_ratio when numel reaches every threshold."""
    # The same rule as LEGACY's layer_size_classification (https://github.com/LEGACY-compression/LEGACY/blob/e52e0ca5b61ba64eeeca2cbcf3ebc6c02c538fcc/compressors/compressors_implimentation1.py#L91-L98), with k_ratios as fractions instead of percentages
    k_ratio = state.legacy_k_ratios[-1]
    for split, split_k_ratio in zip(state.legacy_splits, state.legacy_k_ratios):
        if numel < split:
            k_ratio = split_k_ratio
            break
    return k_ratio


def accumulate_accordion(
    state: TopKState, bucket_index, tensors_to_compress, input_tensor, iter_rel_shifted
):
    """On rank 0, sums the raw gradients over the last `acc_iter` iterations of each window; at the window's end they become the gradients Accordion decides from."""
    if iter_rel_shifted % state.adjust_freq == 0 and bucket_index == 0:
        state.accordion_tensors_to_adjust = [
            grad_sum
            for bucket_grad_sums in state.accordion_acc_grad
            for grad_sum in bucket_grad_sums
        ]
        state.accordion_acc_grad = []

    if iter_rel_shifted % state.adjust_freq >= state.adjust_freq - state.acc_iter:
        # The error-feedback residual added to input_tensor is subtracted again: Accordion's code sums each gradient (https://github.com/uw-mad-dash/Accordion/blob/82046df3484ec6160ce3488bcd2009feaebe4f80/main_bash_topk.py#L469) before its top-k adds the memory (https://github.com/uw-mad-dash/Accordion/blob/82046df3484ec6160ce3488bcd2009feaebe4f80/sparsify_gradient_topk.py#L95)
        if len(state.accordion_acc_grad) <= bucket_index:
            state.accordion_acc_grad.append([])
        for i, tensor in enumerate(tensors_to_compress):
            # Both slices come from the flat bucket buffers so their elements line up; the gradient view can carry the parameter's strides (channels_last)
            offset = flat_offset(tensor, input_tensor)
            raw_grad = input_tensor.narrow(0, offset, tensor.numel()).clone()
            if state.use_error_feedback:
                raw_grad.sub_(
                    state.error_dict[bucket_index].narrow(0, offset, tensor.numel())
                )
            if len(state.accordion_acc_grad[bucket_index]) > i:
                state.accordion_acc_grad[bucket_index][i].add_(raw_grad)
            else:
                state.accordion_acc_grad[bucket_index].append(raw_grad)


def profile_numels(state: TopKState):
    """Numel per iteration of the whole model, uncompressed and at the selected k_ratios, in the element-equivalents total_numel_after_compression counts (values plus indices), plus the always-dense tensors."""
    numel_compressible_dense = 0
    numel_compressible_comm = 0
    for b, bucket_k_ratios in enumerate(state.opt_compress_param):
        for l, k_ratio in enumerate(bucket_k_ratios):
            numel = state.tensor_numels[b][l]
            numel_compressible_dense += numel
            numel_compressible_comm += estimate_topk_compressed_numel(
                numel=numel,
                k_ratio=k_ratio,
                index_el_count=state.index_el_count,
            )
    always_dense = state.numel_always_dense_per_iter
    return (
        numel_compressible_dense + always_dense,
        numel_compressible_comm + always_dense,
    )


def flat_offset(tensor, buffer) -> int:
    """Element offset of a bucket-gradient view inside the flat bucket buffer."""
    return (tensor.data_ptr() - buffer.data_ptr()) // buffer.element_size()


def topk_hook(
    state: TopKState,
    bucket: dist.GradBucket,
) -> torch.futures.Future[torch.Tensor]:
    process_group = state.process_group
    group_to_use = process_group if process_group is not None else dist.group.WORLD

    input_tensor = bucket.buffer()
    device = input_tensor.device
    dtype = input_tensor.dtype

    bucket_index = bucket.index()
    input_tensor_cp = None
    total_length = input_tensor.shape[0]
    comm_time_s = 0.0

    # Region A: the hook's default-stream work before the collectives, so step_timer can compute backward time as bwd_total - hook_overhead - comm
    step_timer = get_step_timer()
    if step_timer is not None:
        _region_a_start, _region_a_end = cuda_event_pair()
        _region_a_start.record()

    def finalize_iteration_comm_timing(bucket_comm_time_s: float) -> None:
        state.iter_comm_time_s += bucket_comm_time_s
        if bucket.is_last():
            state.last_iter_comm_time_s = state.iter_comm_time_s
            state.comm_time_epoch_s += state.last_iter_comm_time_s
            state.comm_time_total_s += state.last_iter_comm_time_s
            state.iter_comm_time_s = 0.0

    tensors = bucket.gradients()
    params = bucket.parameters()

    if state.iter == 0 and bucket_index == 0 and dist.get_rank() == 0:
        gencomp.print_model_overview(state.model)

    if state.iter < state.start_topk_iter:
        for tensor in tensors:
            state.bytes_comm_epoch += tensor.numel()
            state.total_numel_before_compression += tensor.numel()
            state.total_numel_after_compression += tensor.numel()

        if step_timer is not None:
            _region_a_end.record()
            step_timer.add_compression_event_pair(_region_a_start, _region_a_end)
            _warmup_comm_start, _warmup_comm_end = cuda_event_pair()
            _warmup_comm_start.record()
        warmup_comm_start_s = time.perf_counter()
        warmup_fut = default._allreduce_fut(group_to_use, input_tensor)

        def finalize_warmup(fut):
            warmup_comm_time_s = time.perf_counter() - warmup_comm_start_s
            finalize_iteration_comm_timing(warmup_comm_time_s)
            if step_timer is not None:
                _warmup_comm_end.record()
                step_timer.add_comm_event_pair(_warmup_comm_start, _warmup_comm_end)
            state.maybe_increase_iter(bucket)
            return fut.value()

        return warmup_fut.then(finalize_warmup)

    iter_rel_shifted = gencomp.window_position(state)

    if state.use_error_feedback:
        if bucket_index in state.error_dict:
            input_tensor.add_(state.error_dict[bucket_index])
        else:
            logger.info(
                "A zero tensor of length %s that represents local error is created.",
                total_length,
            )
            state.error_dict[bucket_index] = torch.zeros(
                total_length, device=device, dtype=dtype
            )

        input_tensor_cp = torch.clone(input_tensor).detach()

    tensors_to_compress = []
    uncompressed_tensors = []
    params4tensors = []

    for tensor, param in zip(tensors, params):
        numel = tensor.numel()
        # LEGACY compresses every parameter, 1-D ones included (https://github.com/LEGACY-compression/LEGACY/blob/e52e0ca5b61ba64eeeca2cbcf3ebc6c02c538fcc/models/Transformer-XL/pytorch/train.py#L537-L551)
        if state.legacy_mode is not None:
            compress_test = (True, numel, None)
        elif param is None or param.ndim < 2:
            compress_test = (
                False,
                numel,
                None,
            )
        elif id(param) not in state.capturable_param_ids:
            compress_test = (
                False,
                numel,
                None,
            )  # no hook sees these, so DP has no activation to score
        else:
            compress_test = should_compress_topk(
                numel=numel,
                k_ratio=state.k_ratio,
                min_compression_rate=state.min_compression_rate,
                index_el_count=state.index_el_count,
            )
        state.total_numel_before_compression += compress_test[1]

        if compress_test[0]:
            tensors_to_compress.append(tensor)
            params4tensors.append(param)
        else:
            uncompressed_tensors.append(tensor)
            state.total_numel_after_compression += compress_test[1]
            state.bytes_comm_epoch += numel

    # LEGACY's schedule needs no gradient statistics, so it skips the accumulation
    if state.legacy_mode is None:
        gencomp.accumulate(
            state, bucket_index, tensors_to_compress, params4tensors, iter_rel_shifted
        )
    if (
        dist.get_rank() == 0
        and state.update_compression_params
        and state.accordion_mode is not None
    ):
        accumulate_accordion(
            state, bucket_index, tensors_to_compress, input_tensor, iter_rel_shifted
        )

    if state.iter_rel == 0:
        state.opt_compress_param.append([state.k_ratio for _ in tensors_to_compress])
        state.tensor_numels.append([tensor.numel() for tensor in tensors_to_compress])

        # Per-iteration numel of the tensors that are never compressed, for the profile history
        for tensor in uncompressed_tensors:
            state.numel_always_dense_per_iter += tensor.numel()

        if dist.get_rank() == 0:
            print("TopK tensor numels:", state.tensor_numels[-1])
            if bucket_index == 0:
                first_adjust_at = state.start_topk_iter + state.acc_iter + 1
                print(
                    f"[CompressionStart] method=TopK default=k_ratio={state.k_ratio} "
                    f"warmup_iters={state.start_topk_iter} first_adjust_at=iter{first_adjust_at}"
                )

    # Accordion decides each layer's k_ratio from the raw gradients summed over the window that just ended; that decision is the new profile and the DP below is skipped.
    if (
        iter_rel_shifted % state.adjust_freq == 0
        and dist.get_rank() == 0
        and bucket_index == 0
        and iter_rel_shifted > 0
        and state.accordion_mode is not None
    ):
        k_ratios = accordion_k_ratios(state, state.accordion_tensors_to_adjust)
        print(f"[Accordion]  k_ratios per layer: {k_ratios}")
        set_k_ratios(state, k_ratios)

    if (
        state.accordion_mode is None
        and state.legacy_mode is None
        and gencomp.runs_selection(state, iter_rel_shifted, bucket_index)
    ):
        candidates = state.k_ratio_candidates
        gencomp.select_profile(
            state,
            candidates,
            int(np.argmin(np.abs(np.array(candidates) - state.k_ratio))),
            compress=topk_compress_decompress,
            compressed_size=lambda tensor, k_ratio: estimate_topk_compressed_numel(
                numel=tensor.numel(),
                k_ratio=k_ratio,
                index_el_count=state.index_el_count,
            ),
            profile_numels=profile_numels,
            activations_by_id=state.layer_inputs_by_param,
            compressed_first=False,
            profile_name="k_ratio",
        )

    if gencomp.is_selection_step(state, iter_rel_shifted, bucket_index):
        gencomp.broadcast_profile(state)

    # LEGACY sets this bucket's k_ratios from tensor sizes; every rank computes the same ones, so nothing is broadcast.
    if state.legacy_mode == "layer":
        state.opt_compress_param[bucket_index] = [
            legacy_layer_k_ratio(state, numel)
            for numel in state.tensor_numels[bucket_index]
        ]

    # Only the (indices, values) of the compressible tensors go on the wire; the other tensors are all-reduced dense.
    world_size = group_to_use.size()

    idx_dtype = torch.int32 if total_length < 2**31 else torch.int64
    idx_parts = []
    val_parts = []
    compressed_spans = []

    for i, tensor in enumerate(tensors_to_compress):
        chosen_k_ratio = state.opt_compress_param[bucket_index][i]
        offset = flat_offset(tensor, input_tensor)

        # Top-k runs on the bucket-buffer slice, not on DDP's view: a channels_last view's reshape(-1) permutes the elements, so the indices would point at the wrong slots; a gradient that is not a view into the buffer stops here instead of crashing later on the GPU
        if not (0 <= offset and offset + tensor.numel() <= total_length):
            raise RuntimeError(
                f"[topk_hook] gradient {i} of bucket {bucket_index} is not a "
                f"view into the bucket buffer: offset={offset} "
                f"numel={tensor.numel()} buffer_numel={total_length} "
                f"shape={tuple(tensor.shape)} contiguous={tensor.is_contiguous()} "
                f"grad_ptr={tensor.data_ptr()} buf_ptr={input_tensor.data_ptr()}"
            )

        flat = input_tensor.narrow(0, offset, tensor.numel())
        idx, val = topk_compress(flat, chosen_k_ratio)
        idx_parts.append(idx + offset)
        val_parts.append(val)
        compressed_spans.append((offset, tensor.numel()))

        payload = estimate_topk_compressed_numel(
            numel=tensor.numel(),
            k_ratio=chosen_k_ratio,
            index_el_count=state.index_el_count,
        )
        state.total_numel_after_compression += payload
        # The uncompressed tensors were counted in the size-filter loop, so only the compressed payload is added here
        state.bytes_comm_epoch += payload

    if idx_parts:
        local_idx = torch.cat(idx_parts).to(idx_dtype)
        local_val = torch.cat(val_parts)
    else:
        local_idx = None
        local_val = None

    gencomp.report_compression_stats(bucket=bucket, state=state)

    # Error feedback e_{t+1} = (g + e) - C(g + e) with C the local selection, not the averaged one (Karimireddy et al.); written in place into the reused error_dict buffer, since a fresh buffer per step ran the GPU out of memory
    if state.use_error_feedback:
        residual = state.error_dict[bucket_index]
        residual.zero_()
        for _off, _numel in compressed_spans:
            residual[_off : _off + _numel] = input_tensor_cp[_off : _off + _numel]
        if local_idx is not None:
            residual.index_fill_(0, local_idx.long(), 0)

    # Small 1-D layers stay dense: an allreduce costs about 2x their size on the wire, an all-gather world_size x
    dense_spans = [
        (flat_offset(tensor, input_tensor), tensor.numel())
        for tensor in uncompressed_tensors
    ]
    # Every buffer element must be on exactly one path, since finalize zeroes the buffer first and an uncovered gradient would be zeroed silently; zip(tensors, params) in the size filter would cause it if DDP returned fewer parameters than gradients
    _covered = sum(n for _, n in compressed_spans) + sum(n for _, n in dense_spans)
    if _covered != total_length:
        raise RuntimeError(
            f"[topk_hook] bucket {bucket_index} spans do not tile the buffer: "
            f"covered={_covered} buffer_numel={total_length} "
            f"(compressed={len(compressed_spans)} dense={len(dense_spans)} "
            f"gradients={len(tensors)} params={len(params)}). finalize would "
            f"zero the uncovered elements instead of reducing them. If "
            f"gradients != params, the zip() in the size filter truncated."
        )

    dense_buffer = None
    if dense_spans:
        dense_buffer = torch.empty(
            sum(_n for _, _n in dense_spans), device=device, dtype=dtype
        )
        _pos = 0
        for _off, _numel in dense_spans:
            dense_buffer[_pos : _pos + _numel] = input_tensor[_off : _off + _numel]
            _pos += _numel
        # Divides before the collective, against fp16 overflow
        dense_buffer.div_(world_size)

    gathered = None
    send = None
    payload_bytes = 0
    idx_bytes_len = 0
    if local_val is not None:
        local_val = local_val.div_(world_size)

        # Indices and values travel in one collective: NCCL pairs collectives by issue order, so two all_gathers can be matched in the wrong order across ranks and deliver values into the index buffer, as seen on the cluster
        idx_bytes = local_idx.view(torch.uint8)
        val_bytes = local_val.view(torch.uint8)
        idx_bytes_len = idx_bytes.numel()
        payload_bytes = idx_bytes_len + val_bytes.numel()

        send = torch.empty(payload_bytes, device=device, dtype=torch.uint8)
        send[:idx_bytes_len].copy_(idx_bytes)
        send[idx_bytes_len:].copy_(val_bytes)

        # One output buffer per bucket, kept on state: NCCL writes it on its own stream, and a new allocation every iteration can get a block NCCL is still writing
        _want = world_size * payload_bytes
        _cached = state.gather_buffers.get(bucket_index)
        if _cached is None or _cached.numel() != _want or _cached.device != device:
            # Allocates or resizes on first use, a DDP bucket rebuild or a k_ratio change, after a synchronisation, since the old buffer may still be in flight
            if _cached is not None:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                logger.info(
                    "Gather buffer for bucket %s resized (%s -> %s bytes): "
                    "reallocating.",
                    bucket_index,
                    _cached.numel(),
                    _want,
                )
            _cached = torch.empty(_want, device=device, dtype=torch.uint8)
            state.gather_buffers[bucket_index] = _cached
        gathered = _cached

    # Keeps the in-flight Work handles, and through them the collectives' inputs, alive until finalize
    works = []

    if step_timer is not None:
        _region_a_end.record()
        step_timer.add_compression_event_pair(_region_a_start, _region_a_end)
        _comm_start, _comm_end = cuda_event_pair()
        _comm_start.record()
    comm_start_s = time.perf_counter()

    # finalize must not run before NCCL has filled the gather buffer, or it silently reduces last step's payload; torch.futures.collect_all() over the NCCL collectives broke this (it joins on the CPU without a stream dependency), so the collectives are issued here and chained below
    def finalize(_):
        nonlocal comm_time_s
        comm_time_s += time.perf_counter() - comm_start_s

        # Scatter-adding every rank's values, divided by world_size before sending, into their indices gives the mean; zero first, then scatter, then copy the dense buffer back
        input_tensor.zero_()
        if gathered is not None:
            per_rank = gathered.view(world_size, payload_bytes)
            gathered_idx = (
                per_rank[:, :idx_bytes_len].contiguous().view(idx_dtype).flatten()
            )
            gathered_val = (
                per_rank[:, idx_bytes_len:].contiguous().view(dtype).flatten()
            )
            idx_min = int(gathered_idx.min())
            idx_max = int(gathered_idx.max())
            if idx_min < 0 or idx_max >= total_length:
                raise RuntimeError(
                    f"[topk_hook] gathered indices out of range for bucket "
                    f"{bucket_index}: min={idx_min} max={idx_max} "
                    f"buffer_numel={total_length} gathered_numel="
                    f"{gathered_idx.numel()} local_numel={local_idx.numel()} "
                    f"iter={state.iter} k_ratios={state.opt_compress_param[bucket_index]}"
                )
            input_tensor.index_add_(0, gathered_idx.long(), gathered_val)
        _pos = 0
        for _off, _numel in dense_spans:
            input_tensor[_off : _off + _numel] = dense_buffer[_pos : _pos + _numel]
            _pos += _numel

        del works[:]

        finalize_iteration_comm_timing(comm_time_s)
        if step_timer is not None:
            _comm_end.record()
            step_timer.add_comm_event_pair(_comm_start, _comm_end)
        state.maybe_increase_iter(bucket)

        return input_tensor

    # All_gather for the sparse payload: every rank picks different positions, so matching slots cannot be summed
    if dense_buffer is not None:
        works.append(dist.all_reduce(dense_buffer, group=group_to_use, async_op=True))
    if gathered is not None:
        works.append(
            dist.all_gather_into_tensor(
                gathered, send, group=group_to_use, async_op=True
            )
        )

    if not works:
        tail = torch.futures.Future()
        tail.set_result([])
    elif dist.get_backend(group_to_use) == dist.Backend.NCCL:
        # On NCCL the collectives run in issue order on the process group's stream, so .then() on the last future orders finalize after all of them
        tail = works[-1].get_future()
    else:
        # gloo has no streams and completes out of issue order, so collect_all joins every future here; Work.wait() inside finalize would deadlock a gloo worker thread
        tail = torch.futures.collect_all([w.get_future() for w in works])

    return tail.then(finalize)
