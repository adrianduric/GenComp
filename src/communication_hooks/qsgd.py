import logging
import math
import time
import weakref

import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist

from . import default_hooks as default
from . import gencomp

__all__ = ["QSGDState", "qsgd_hook"]

logger = logging.getLogger(__name__)




class QSGDState(object):
    __slots__ = [
        "process_group",
        "quantization_bits",
        "quantization_bits_default",
        "quantization_bits_candidates",
        "start_qsgd_iter",
        "min_compression_rate",
        "iter",
        "iter_rel",
        "total_numel_before_compression",
        "total_numel_after_compression",
        "compression_stats_logging_frequency",
        "next_stats_report",
        "bytes_comm_epoch",
        "comm_time_epoch_s",
        "comm_time_total_s",
        "iter_comm_time_s",
        "last_iter_comm_time_s",
        "compression_time_epoch_s",
        "compression_time_total_s",
        "iter_compression_time_s",
        "last_iter_compression_time_s",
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
        "conv_kwargs_by_param",
        "snapshot_buffer",
        "use_snapshot",
        "activation_cap",
        "iter_capture_active",
        "update_compression_params",
        "one_shot_DP",
    ]

    def __init__(
        self,
        process_group,
        model,
        optimizer,
        train_loader,
        quantization_bits: int = 4,
        start_qsgd_iter=1000,
        min_compression_rate=2,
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
        log_dir=None,
    ):
        logger.info(
            "QSGD config: quantization_bits = %s; start_qsgd_iter = %s; min_compression_rate = %s; "
            "compression_stats_logging_frequency = %s",
            quantization_bits,
            start_qsgd_iter,
            min_compression_rate,
            compression_stats_logging_frequency,
        )

        self._model = weakref.ref(model)
        self._optimizer = weakref.ref(optimizer)
        self._train_loader = weakref.ref(train_loader)

        if start_qsgd_iter <= 1:
            raise ValueError(
                "Expect `start_qsgd_iter` > 1, to avoid early DDP bucket-shape instability."
            )

        self.process_group = process_group

        if quantization_bits < 2:
            raise ValueError(f"quantization_bits must be >= 2, got {quantization_bits}")
        self.quantization_bits = quantization_bits
        self.quantization_bits_default = quantization_bits
        self.quantization_bits_candidates = self._build_quantization_bits_candidates()

        self.start_qsgd_iter = start_qsgd_iter
        self.min_compression_rate = min_compression_rate

        self.iter = 0
        self.iter_rel = 0

        self.total_numel_before_compression = 0
        self.total_numel_after_compression = 0
        self.compression_stats_logging_frequency = max(
            1, compression_stats_logging_frequency
        )
        self.next_stats_report = 0
        self.bytes_comm_epoch = 0

        self.comm_time_epoch_s = 0.0
        self.comm_time_total_s = 0.0
        self.iter_comm_time_s = 0.0
        self.last_iter_comm_time_s = 0.0

        self.compression_time_epoch_s = 0.0
        self.compression_time_total_s = 0.0
        self.iter_compression_time_s = 0.0
        self.last_iter_compression_time_s = 0.0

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
        self.conv_kwargs_by_param = {}
        self.snapshot_buffer = []
        self.use_snapshot = use_snapshot
        self.activation_cap = activation_cap
        self.iter_capture_active = False
        self.update_compression_params = update_compression_params
        self.one_shot_DP = one_shot_DP

    @staticmethod
    def _build_quantization_bits_candidates():
        """Bit widths 2 to 8, L-GreCo's 1-bit-step candidate set [D/2, 2D] for D = 4."""
        return list(range(2, 9))

    def maybe_increase_iter(self, bucket):
        if bucket.is_last():
            self.iter += 1
            self.iter_rel = self.iter - self.start_qsgd_iter

        if self.iter == self.start_qsgd_iter:
            logger.info("Start to apply QSGD after %s iterations.", self.iter)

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


# Alistarh QSGD bucketing: split each tensor into fixed-size buckets and quantize each bucket independently with its own L2 norm. Reduces variance for heavy-tailed gradients where a single global norm would force tiny elements to be quantized at the scale of large outliers.
DEFAULT_BUCKET_SIZE = 512


def _bits_to_s(bits: int) -> int:
    """Bit width b -> the largest QSGD level s = 2**(b-1) - 1, whose 2s + 1 symbols fit in b bits."""
    return (1 << (bits - 1)) - 1


def qsgd_quantize(
    tensor: torch.Tensor, bits: int, bucket_size: int = DEFAULT_BUCKET_SIZE
):
    """Bucketed QSGD (Alistarh et al., 2017): quantizes each bucket of bucket_size elements with its own L2 norm and stochastic rounding; the last bucket is zero-padded."""
    s = _bits_to_s(bits)
    original_shape = tensor.shape
    flat = tensor.flatten()
    original_numel = flat.numel()

    pad = (bucket_size - original_numel % bucket_size) % bucket_size
    if pad > 0:
        flat = F.pad(flat, (0, pad))

    buckets = flat.reshape(-1, bucket_size)
    norms = buckets.norm(dim=1, keepdim=True)

    # Avoid division by zero for all-zero buckets; their quantized output stays zero regardless of `safe_norms`.
    safe_norms = torch.where(norms == 0, torch.ones_like(norms), norms)

    signs = buckets.sign()
    a = buckets.abs() / safe_norms
    l = (a * s).floor()
    p = (a * s) - l
    round_up = torch.bernoulli(p)
    quantized_levels = (l + round_up) / s
    quantized = quantized_levels * signs

    return quantized, norms.squeeze(-1), original_shape, original_numel


def qsgd_dequantize(quantized, norms, original_shape, original_numel):
    """Inverse of qsgd_quantize: rescales each bucket by its norm, drops the padding and restores the shape."""
    reconstructed = quantized * norms.unsqueeze(-1)
    flat = reconstructed.flatten()[:original_numel]
    return flat.reshape(original_shape)


def qsgd_compress_decompress(
    tensor: torch.Tensor, bits: int, bucket_size: int = DEFAULT_BUCKET_SIZE
) -> torch.Tensor:
    """Round-trip: bucketed-quantize then dequantize at `bits` per element. Returns a lossy copy."""
    q, norms, shape, numel = qsgd_quantize(tensor, bits, bucket_size=bucket_size)
    return qsgd_dequantize(q, norms, shape, numel)


def pack_bits(quantized_tensor: torch.Tensor, bit_width: int) -> torch.Tensor:
    """Packs unsigned integers of bit_width bits each into a uint8 buffer, with no padding between elements."""
    n = quantized_tensor.numel()
    n_bytes = math.ceil(
        n * bit_width / 8
    )
    bit_pos = (
        torch.arange(n, device=quantized_tensor.device) * bit_width
    )
    byte_idx, bit_offset = (
        bit_pos // 8,
        (bit_pos % 8).to(torch.int16),
    )

    packed_tensor = torch.zeros(
        n_bytes + 1, dtype=torch.int16, device=quantized_tensor.device
    )
    packed_tensor.scatter_add_(
        dim=0, index=byte_idx, src=(quantized_tensor << bit_offset) & 0xFF
    )
    packed_tensor.scatter_add_(
        dim=0, index=byte_idx + 1, src=quantized_tensor >> (8 - bit_offset)
    )
    return packed_tensor.to(torch.uint8)


def qsgd_encode(
    tensor: torch.Tensor, bit_width: int, bucket_size: int = DEFAULT_BUCKET_SIZE
):
    """QSGD-quantizes tensor with qsgd_quantize, the function the DP error table uses, and bit-packs its levels."""
    s = _bits_to_s(bit_width)
    quantized, norms, shape, numel = qsgd_quantize(
        tensor, bit_width, bucket_size
    )

    signed_level = torch.round(quantized * s).to(
        torch.int16
    )
    quantized_tensor = (signed_level + s).flatten()
    return pack_bits(quantized_tensor, bit_width), norms, shape, numel


def qsgd_decode_batched(
    packed_tensor: torch.Tensor,
    norms: torch.Tensor,
    shape,
    numel: int,
    bit_width: int,
    bucket_size: int = DEFAULT_BUCKET_SIZE,
) -> torch.Tensor:
    """Inverse of qsgd_encode for the payloads of all ranks at once, averaged over the ranks."""
    s = _bits_to_s(bit_width)
    world_size, n_buckets = norms.shape
    packed_tensor = packed_tensor.to(torch.int16)
    bit_pos = (
        torch.arange(n_buckets * bucket_size, device=packed_tensor.device) * bit_width
    )
    byte_idx, bit_offset = bit_pos // 8, (bit_pos % 8).to(torch.int16)
    lo = packed_tensor[:, byte_idx] >> bit_offset
    hi = packed_tensor[:, byte_idx + 1] << (8 - bit_offset)
    mask = (1 << bit_width) - 1
    quantized_tensor = (lo | hi) & mask

    signed_level = quantized_tensor.to(torch.float32) - s
    quantized = (signed_level / s).reshape(world_size, n_buckets, bucket_size)
    reconstructed = quantized * norms.unsqueeze(
        -1
    )
    flat = reconstructed.reshape(world_size, -1)[:, :numel]
    return flat.mean(dim=0).reshape(shape)


def packed_payload_bytes(
    numel: int, bit_width: int, bucket_size: int = DEFAULT_BUCKET_SIZE
) -> int:
    """Bytes one qsgd_encode payload sends: the packed codes, including pack_bits's guard byte, plus one fp32 norm per bucket."""
    n_buckets = math.ceil(numel / bucket_size)
    packed_bytes = math.ceil(n_buckets * bucket_size * bit_width / 8) + 1
    norms_bytes = n_buckets * 4
    return packed_bytes + norms_bytes


def estimate_qsgd_compressed_bits(
    numel: int,
    bits: int,
    bucket_size: int = 512,
) -> int:
    """Bits of the compressed tensor: bits per element plus one fp32 norm per bucket."""
    n_buckets = math.ceil(numel / bucket_size)
    compressed_bits = numel * bits + 32 * n_buckets

    return compressed_bits


def should_compress_qsgd(
    numel: int,
    bits: int,
    min_compression_rate: float,
):
    """Returns (should_compress, uncompressed_size, compressed_size), the sizes in bits."""
    uncompressed_bits = numel * 32
    compressed_bits = estimate_qsgd_compressed_bits(
        numel=numel,
        bits=bits,
    )
    return (
        compressed_bits * min_compression_rate < uncompressed_bits,
        uncompressed_bits,
        compressed_bits,
    )


def find_compressible_modules(model, state: QSGDState):
    """The modules whose weight QSGD compresses at the default bit width."""

    def compresses(param):
        return should_compress_qsgd(
            numel=param.numel(),
            bits=state.quantization_bits_default,
            min_compression_rate=state.min_compression_rate,
        )[0]

    return gencomp.find_compressible_modules(model, compresses)

def profile_numels(state: QSGDState):
    """Numel per iteration of the whole model, uncompressed and at the selected bit widths, as fp32-element equivalents (the compressed bits total_numel_after_compression counts, divided by 32), plus the always-dense tensors."""
    numel_compressible_dense = 0
    numel_compressible_comm = 0
    for b, bucket_bit_widths in enumerate(state.opt_compress_param):
        for l, bit_width in enumerate(bucket_bit_widths):
            numel = state.tensor_numels[b][l]
            numel_compressible_dense += numel
            numel_compressible_comm += (
                estimate_qsgd_compressed_bits(numel=numel, bits=bit_width) / 32
            )
    always_dense = state.numel_always_dense_per_iter
    return numel_compressible_dense + always_dense, numel_compressible_comm + always_dense


def qsgd_hook(
    state: QSGDState,
    bucket: dist.GradBucket,
) -> torch.futures.Future[torch.Tensor]:
    process_group = state.process_group
    group_to_use = process_group if process_group is not None else dist.group.WORLD

    input_tensor = bucket.buffer()
    device = input_tensor.device
    dtype = input_tensor.dtype

    bucket_index = bucket.index()
    comm_time_s = 0.0

    def finalize_iteration_comm_timing(bucket_comm_time_s: float) -> None:
        state.iter_comm_time_s += bucket_comm_time_s
        if bucket.is_last():
            state.last_iter_comm_time_s = state.iter_comm_time_s
            state.comm_time_epoch_s += state.last_iter_comm_time_s
            state.comm_time_total_s += state.last_iter_comm_time_s
            state.iter_comm_time_s = 0.0

    def finalize_iteration_compression_timing(bucket_compression_time_s: float) -> None:
        state.iter_compression_time_s += bucket_compression_time_s
        if bucket.is_last():
            state.last_iter_compression_time_s = state.iter_compression_time_s
            state.compression_time_epoch_s += state.last_iter_compression_time_s
            state.compression_time_total_s += state.last_iter_compression_time_s
            state.iter_compression_time_s = 0.0

    tensors = bucket.gradients()
    params = bucket.parameters()

    if state.iter == 0 and bucket_index == 0 and dist.get_rank() == 0:
        gencomp.print_model_overview(state.model)

    if state.iter < state.start_qsgd_iter:
        for tensor in tensors:
            state.bytes_comm_epoch += tensor.numel() * tensor.element_size()
            state.total_numel_before_compression += tensor.numel()
            state.total_numel_after_compression += tensor.numel()

        warmup_comm_start_s = time.perf_counter()
        warmup_fut = default._allreduce_fut(group_to_use, input_tensor)

        def finalize_warmup(fut):
            warmup_comm_time_s = time.perf_counter() - warmup_comm_start_s
            finalize_iteration_comm_timing(warmup_comm_time_s)
            state.maybe_increase_iter(bucket)
            return fut.value()

        return warmup_fut.then(finalize_warmup)

    iter_rel_shifted = gencomp.window_position(state)

    tensors_to_compress = []
    uncompressed_tensors = []
    params4tensors = []

    for tensor, param in zip(tensors, params):
        numel = tensor.numel()
        if param is None or param.ndim < 2:
            compress_test = (
                False,
                numel,
                None,
            )
        else:
            compress_test = should_compress_qsgd(
                numel=numel,
                bits=state.quantization_bits,
                min_compression_rate=state.min_compression_rate,
            )
        state.total_numel_before_compression += compress_test[1]

        if compress_test[0]:
            tensors_to_compress.append(tensor)
            params4tensors.append(param)
        else:
            uncompressed_tensors.append(tensor)
            state.total_numel_after_compression += compress_test[1]

    gencomp.accumulate(
        state, bucket_index, tensors_to_compress, params4tensors, iter_rel_shifted
    )

    if state.iter_rel == 0:
        state.opt_compress_param.append(
            [state.quantization_bits for _ in tensors_to_compress]
        )
        state.tensor_numels.append([tensor.numel() for tensor in tensors_to_compress])

        # Per-iteration numel of the tensors that are never compressed, for the profile history
        for tensor in uncompressed_tensors:
            state.numel_always_dense_per_iter += tensor.numel()

        if dist.get_rank() == 0:
            print("QSGD tensor numels:", state.tensor_numels[-1])
            if bucket_index == 0:
                first_adjust_at = state.start_qsgd_iter + state.acc_iter + 1
                print(
                    f"[CompressionStart] method=QSGD default_bits={state.quantization_bits} "
                    f"candidates_bits={state.quantization_bits_candidates} "
                    f"warmup_iters={state.start_qsgd_iter} first_adjust_at=iter{first_adjust_at}"
                )

    if gencomp.runs_selection(state, iter_rel_shifted, bucket_index):
        candidates = state.quantization_bits_candidates
        gencomp.select_profile(
            state,
            candidates,
            int(np.argmin(np.abs(np.array(candidates) - state.quantization_bits))),
            compress=qsgd_compress_decompress,
            compressed_size=lambda tensor, bit_width: estimate_qsgd_compressed_bits(
                numel=tensor.numel(), bits=bit_width
            ),
            profile_numels=profile_numels,
            activations_by_id=state.layer_inputs_by_param,
            compressed_first=False,
            profile_name="bit_width",
        )

    if gencomp.is_selection_step(state, iter_rel_shifted, bucket_index):
        gencomp.broadcast_profile(state)

    compression_time_s = 0.0

    # Bit-pack and all-gather the compressible tensors, and all-reduce the uncompressed ones separately in one dense buffer. The collectives are synchronous on purpose: decoding in a future callback would run GPU kernels on NCCL's watchdog thread, which is not stream-ordered against the main compute stream and corrupted state intermittently on the cluster.
    compress_start_s = time.perf_counter()
    world_size = group_to_use.size()
    packed_tensors, norms_tensors, shapes, numels, bits_list = [], [], [], [], []
    for i, tensor in enumerate(tensors_to_compress):
        chosen_bits = state.opt_compress_param[bucket_index][i]

        state.total_numel_after_compression += estimate_qsgd_compressed_bits(
            numel=tensor.numel(),
            bits=chosen_bits,
        )
        state.bytes_comm_epoch += packed_payload_bytes(tensor.numel(), chosen_bits)

        packed, norms, shape, numel = qsgd_encode(tensor, chosen_bits)
        packed_tensors.append(packed)
        norms_tensors.append(norms)
        shapes.append(shape)
        numels.append(numel)
        bits_list.append(chosen_bits)

    # One buffer for the packed codes and one for the norms of all compressible tensors, so a bucket needs 2 collectives instead of 2 per tensor
    packed_offsets, norms_offsets = [], []
    off = 0
    for p in packed_tensors:
        packed_offsets.append((off, off + p.numel()))
        off += p.numel()
    off = 0
    for n in norms_tensors:
        norms_offsets.append((off, off + n.numel()))
        off += n.numel()
    local_packed_all = (
        torch.cat(packed_tensors)
        if packed_tensors
        else torch.empty(0, dtype=torch.uint8, device=device)
    )
    local_norms_all = (
        torch.cat(norms_tensors)
        if norms_tensors
        else torch.empty(0, dtype=torch.float32, device=device)
    )
    compression_time_s += time.perf_counter() - compress_start_s

    gencomp.report_compression_stats(bucket=bucket, state=state)

    uncompressed_memory = (
        torch.cat([t.view(-1) for t in uncompressed_tensors])
        if uncompressed_tensors
        else torch.empty(0, device=device, dtype=dtype)
    )
    for t in uncompressed_tensors:
        state.bytes_comm_epoch += t.numel() * t.element_size()

    comm_start_s = time.perf_counter()
    gathered_packed_all = None
    gathered_norms_all = None
    if local_packed_all.numel() > 0:
        gathered_packed_all = torch.empty(
            world_size * local_packed_all.numel(),
            dtype=local_packed_all.dtype,
            device=device,
        )
        dist.all_gather_into_tensor(
            gathered_packed_all, local_packed_all, group=group_to_use
        )
        gathered_packed_all = gathered_packed_all.view(world_size, -1)
    if local_norms_all.numel() > 0:
        gathered_norms_all = torch.empty(
            world_size * local_norms_all.numel(),
            dtype=local_norms_all.dtype,
            device=device,
        )
        dist.all_gather_into_tensor(
            gathered_norms_all, local_norms_all, group=group_to_use
        )
        gathered_norms_all = gathered_norms_all.view(world_size, -1)
    if uncompressed_memory.numel() > 0:
        dist.all_reduce(uncompressed_memory, group=group_to_use)
        uncompressed_memory.div_(world_size)
    comm_time_s += time.perf_counter() - comm_start_s

    # Decode all ranks' payloads for a tensor in one vectorized call; a Python loop over the ranks dominated the cost here.
    decode_start_s = time.perf_counter()
    for i, tensor in enumerate(tensors_to_compress):
        p_start, p_end = packed_offsets[i]
        n_start, n_end = norms_offsets[i]
        decoded = qsgd_decode_batched(
            gathered_packed_all[:, p_start:p_end],
            gathered_norms_all[:, n_start:n_end],
            shapes[i],
            numels[i],
            bits_list[i],
        )
        tensor.copy_(decoded)

    idx = 0
    for t in uncompressed_tensors:
        t.copy_(uncompressed_memory[idx : idx + t.numel()].view_as(t))
        idx += t.numel()
    compression_time_s += time.perf_counter() - decode_start_s

    finalize_iteration_compression_timing(compression_time_s)
    finalize_iteration_comm_timing(comm_time_s)
    state.maybe_increase_iter(bucket)

    result_fut = torch.futures.Future()
    result_fut.set_result(input_tensor)
    return result_fut
