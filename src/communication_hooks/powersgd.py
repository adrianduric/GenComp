import functools
import logging
import time
import weakref

import numpy as np
import torch
import torch.distributed as dist

from . import default_hooks as default
from . import gencomp
from .step_timer import cuda_event_pair, get_step_timer

__all__ = ["PowerSGDState"]

logger = logging.getLogger(__name__)

class PowerSGDState(object):

    __slots__ = [
        "process_group",
        "matrix_approximation_rank",
        "start_powerSGD_iter",
        "min_compression_rate",
        "orthogonalization_epsilon",
        "use_error_feedback",
        "warm_start",
        "rng",
        "error_dict",
        "p_memory_dict",
        "q_memory_dict",
        "iter",
        "total_numel_before_compression",
        "total_numel_after_compression",
        "epoch_numel_before_compression",
        "epoch_numel_after_compression",
        "compression_stats_logging_frequency",
        "next_stats_report",
        "opt_compress_param",
        "tensors_shape_n",
        "tensors_shape_m",
        "acc_grad",
        "latest_param",
        "adjust_freq",
        "alpha",
        "beta",
        "gamma",
        "delta",
        "max_rank",
        "min_rank",
        "rank_step",
        "candidate_ranks",
        "rank_range",
        "iter_rel",
        "tensors_to_adjust",
        "snapshot_buffer",
        "layer_inputs_by_param",
        "conv_kwargs_by_param",
        "adjust_params",
        "warmup_after_adjusting",
        "error_measure",
        "adaptive_comp_framework",
        "error_method_iter",
        "acc_iter",
        "_model",
        "_optimizer",
        "_train_loader",
        "bytes_comm_epoch",
        "bytes_uncompressed_epoch",
        "comm_time_epoch_s",
        "comm_time_total_s",
        "iter_comm_time_s",
        "last_iter_comm_time_s",
        "numel_always_dense_per_iter",
        "iter_capture_active",
        "update_compression_params",
        "one_shot_DP",
        "use_snapshot",
        "activation_cap",
        "profile_history",
        "log_dir",
        "error_propagation",
        "model_input_batch",
    ]

    def __init__(
        self,
        process_group,
        model,
        optimizer,
        train_loader,
        matrix_approximation_rank=1,
        start_powerSGD_iter=1000,
        min_compression_rate=2,
        use_error_feedback=True,
        warm_start=True,
        orthogonalization_epsilon=0,
        random_seed=0,
        compression_stats_logging_frequency=10000,
        adjust_freq=100,
        adjust_alpha=1,
        adjust_beta=2,
        adjust_gamma=0.5,
        adjust_delta=1e-2,
        rank_step=1,
        warmup_after_adjusting=False,
        error_measure="CSDiv",
        adaptive_comp_framework="gencomp_a",
        error_method_iter=5,
        update_compression_params=True,
        one_shot_DP=False,
        use_snapshot=True,
        activation_cap=0,
        acc_iter=10,
        log_dir=None,
        error_propagation=False,
    ):
        logger.info(
            "PowerSGD config: matrix_approximation_rank = {}; start_powerSGD_iter = {}; "
            "min_compression_rate = {}; orthogonalization_epsilon = {}; use_error_feedback = {}; warm_start = {}; "
            "random_seed = {}; compression_stats_logging_frequency = {}".format(
                matrix_approximation_rank,
                start_powerSGD_iter,
                min_compression_rate,
                orthogonalization_epsilon,
                use_error_feedback,
                warm_start,
                random_seed,
                compression_stats_logging_frequency,
            )
        )

        self._model = weakref.ref(model)
        self._optimizer = weakref.ref(optimizer)
        self._train_loader = weakref.ref(train_loader)


        self.process_group = process_group
        self.matrix_approximation_rank = matrix_approximation_rank
        if (use_error_feedback or warm_start) and start_powerSGD_iter <= 1:
            raise ValueError(
                "Expect `start_powerSGD_iter` > 1 if `use_error_feedback` or `warm_start` is enabled, "
                "because PowerSGD can only be applied after the first two iterations in DDP."
            )
        self.start_powerSGD_iter = start_powerSGD_iter
        self.min_compression_rate = min_compression_rate
        self.use_error_feedback = use_error_feedback
        self.warm_start = warm_start
        self.orthogonalization_epsilon = orthogonalization_epsilon
        # Seeds Q's initialisation differently every iteration but in the same order on every replica, so all replicas project with the same Q
        self.rng = np.random.RandomState(random_seed)
        self.error_dict = {}
        self.p_memory_dict = {}
        self.q_memory_dict = {}
        self.iter = 0
        self.total_numel_before_compression = 0
        self.total_numel_after_compression = 0
        self.epoch_numel_before_compression = 0
        self.epoch_numel_after_compression = 0
        self.compression_stats_logging_frequency = max(
            1, compression_stats_logging_frequency
        )
        self.next_stats_report = 0
        self.opt_compress_param = []
        self.tensors_shape_n = []
        self.tensors_shape_m = []
        self.acc_grad = []
        self.latest_param = []
        self.tensors_to_adjust = []
        self.snapshot_buffer = []
        self.layer_inputs_by_param = {}
        self.conv_kwargs_by_param = {}
        self.adjust_params = []
        self.adjust_freq = adjust_freq
        self.alpha = adjust_alpha
        self.beta = adjust_beta
        self.gamma = adjust_gamma
        self.max_rank = int(np.ceil(self.matrix_approximation_rank * self.beta))
        self.min_rank = int(np.floor(self.matrix_approximation_rank * self.gamma))
        self.rank_step = max(1, int(rank_step))
        self.candidate_ranks = list(range(self.min_rank, self.max_rank + 1, self.rank_step))
        # Puts max_rank on the grid even when (max_rank - min_rank) is not a multiple of rank_step
        if self.candidate_ranks[-1] != self.max_rank:
            self.candidate_ranks.append(self.max_rank)
        self.rank_range = len(self.candidate_ranks)
        if self.matrix_approximation_rank not in self.candidate_ranks:
            raise ValueError(
                f"matrix_approximation_rank={self.matrix_approximation_rank} is not on the "
                f"candidate-rank grid {self.candidate_ranks} (min={self.min_rank}, "
                f"max={self.max_rank}, step={self.rank_step}). The default rank must lie on "
                f"the grid because static_error and the DP fallback index it directly."
            )
        self.delta = adjust_delta
        self.warmup_after_adjusting = warmup_after_adjusting
        self.error_measure = error_measure
        self.adaptive_comp_framework = adaptive_comp_framework
        self.error_method_iter = error_method_iter
        self.acc_iter = acc_iter
        self.bytes_comm_epoch = 0
        self.bytes_uncompressed_epoch = 0
        self.comm_time_epoch_s = 0.0
        self.comm_time_total_s = 0.0
        self.iter_comm_time_s = 0.0
        self.last_iter_comm_time_s = 0.0
        self.numel_always_dense_per_iter = 0
        self.iter_capture_active = False
        self.update_compression_params = update_compression_params
        self.one_shot_DP = one_shot_DP
        self.use_snapshot = use_snapshot
        self.activation_cap = activation_cap
        self.profile_history = []
        self.log_dir = log_dir

        if error_propagation and adaptive_comp_framework != "gencomp_a":
            raise ValueError(
                f"error_propagation=True requires adaptive_comp_framework 'gencomp_a', got '{adaptive_comp_framework}'."
            )
        self.error_propagation = error_propagation
        self.model_input_batch = None

    def maybe_increase_iter(self, bucket):
        if bucket.is_last():
            self.iter += 1
            self.iter_rel = self.iter - self.start_powerSGD_iter

        if self.iter == self.start_powerSGD_iter:
            logger.info(
                "Start to apply PowerSGD after {} iterations.".format(self.iter)
            )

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


def find_compressible_modules(model, state: PowerSGDState):
    """The modules whose weight PowerSGD compresses at the default rank."""

    def compresses(param):
        n, m = param.view(param.shape[0], -1).shape
        r = min(n, m, state.matrix_approximation_rank)
        return should_compress(n, m, r, state.min_compression_rate)[0]

    return gencomp.find_compressible_modules(model, compresses)

def orthogonalize(matrix, epsilon=0):
    """Orthogonalises the columns of matrix in place: Gram-Schmidt for rank <= 2 or half precision (QR does not support it), QR otherwise."""
    assert len(matrix.shape) == 2 and matrix.shape[1] <= matrix.shape[0]

    rank = matrix.shape[1]
    dtype = matrix.dtype

    if rank <= 2 or dtype in [torch.float16, torch.bfloat16]:
        orthogonalize_gram_schmidt(matrix, epsilon=epsilon)
    else:
        torch.linalg.qr(
            matrix,
            out=(
                matrix,
                torch.empty(rank, rank, device=matrix.device, dtype=dtype)
            )
        )


def orthogonalize_gram_schmidt(matrix, epsilon=0):
    num_cols = matrix.shape[1]
    for i in range(num_cols):
        col = matrix[:, i: i + 1]
        # Without epsilon, vanishing gradients can cause a division by zero
        if epsilon == 0:
            try:
                col /= torch.norm(col)
            except ZeroDivisionError:
                logger.error(
                    "The matrix to be orthogonalized has at least a column of all 0s. Please set a small value such as 1e-8 "
                    "as `orthogonalization_epsilon` in PowerSGD state."
                )
                col.fill_(0.0)
        else:
            col /= torch.norm(col) + epsilon
        if i + 1 < num_cols:
            rest = matrix[:, i + 1:]
            rest -= torch.sum(col * rest, dim=0) * col


def should_compress(
        num_rows, num_cols, matrix_approximation_rank, min_compression_rate
):
    uncompressed_size = num_rows * num_cols
    compressed_size = (num_rows + num_cols) * matrix_approximation_rank
    return (
        compressed_size * min_compression_rate < uncompressed_size,
        uncompressed_size,
        compressed_size,
    )


def build_prefix_inputs(state: PowerSGDState, tensors_to_adjust, adjust_params):
    """Returns {id(param): input} with the input each compressible layer gets when every earlier compressible layer is virtually updated with its default-rank compressed gradient (error propagation); one extra forward pass per DP solve."""
    import copy as _copy

    default_rank = state.matrix_approximation_rank
    adjust_idx_by_id = {id(p): j for j, p in enumerate(adjust_params)}

    with torch.no_grad():
        model_copy = _copy.deepcopy(state.model.module)

        orig_id_by_name = {n: id(p) for n, p in state.model.module.named_parameters()}

        prefix_inputs = {}
        handles = []
        for mod_name, module in model_copy.named_modules():
            w = getattr(module, "weight", None)
            if w is None:
                continue
            name = f"{mod_name}.weight" if mod_name else "weight"
            orig_id = orig_id_by_name.get(name)
            j = adjust_idx_by_id.get(orig_id)
            if j is None:
                continue

            tensor = tensors_to_adjust[j]
            n, m = tensor.shape
            r = min(n, m, default_rank)

            q = torch.randn(m, r, device="cuda")
            p = torch.empty(n, r, device="cuda")
            for _ in range(state.error_method_iter):
                orthogonalize(q)
                torch.matmul(tensor, q, out=p)
                orthogonalize(p)
                torch.matmul(tensor.t(), p, out=q)
            tensor_c = torch.matmul(p, q.t())

            param_snapshot = state.snapshot_buffer[j] if state.use_snapshot else adjust_params[j].detach()
            module.weight.data.copy_(gencomp.sgd(param_snapshot, tensor_c))

            # A factory per hook, so each hook closes over its own orig_id instead of the loop's last value
            def make_capture(orig_id):
                def cap(module, inputs, output):
                    prefix_inputs[orig_id] = inputs[0].detach()
                return cap

            handles.append(module.register_forward_hook(make_capture(orig_id)))

        X = state.model_input_batch.to(device=next(model_copy.parameters()).device)
        model_copy(X)

    for h in handles:
        h.remove()
    del model_copy
    return prefix_inputs


def low_rank_approximation(state: PowerSGDState, tensor, rank):
    """The (n, m) gradient after PowerSGD compression at rank, from error_method_iter power iterations; None for a rank above min(n, m, max_rank)."""
    n, m = tensor.shape
    if rank > min(n, m, state.max_rank):
        return None
    q = torch.randn(m, rank, device="cuda")
    p = torch.empty(n, rank, device="cuda")
    for _ in range(state.error_method_iter):
        orthogonalize(q)
        torch.matmul(tensor, q, out=p)
        orthogonalize(p)
        torch.matmul(tensor.t(), p, out=q)
    tensor_c = torch.empty(n, m, device="cuda")
    torch.matmul(p, q.t(), out=tensor_c)
    return tensor_c


def low_rank_size(state: PowerSGDState, tensor, rank):
    """Communicated numel rank * (n + m) of P and Q; a rank above min(n, m, max_rank) gets one more than that rank's size."""
    n, m = tensor.shape
    max_feasible_rank = min(n, m, state.max_rank)
    if rank <= max_feasible_rank:
        return rank * (n + m)
    return max_feasible_rank * (n + m) + 1


def profile_numels(state: PowerSGDState):
    """Numel per iteration of the whole model, uncompressed and at the selected ranks: n * m -> (n + m) * r for the compressible layers, plus the always-dense tensors (bias, BN, small tensors)."""
    numel_compressible_dense = 0
    numel_compressible_comm = 0
    for b, bucket_ranks in enumerate(state.opt_compress_param):
        for l, rank in enumerate(bucket_ranks):
            n = state.tensors_shape_n[b][l]
            m = state.tensors_shape_m[b][l]
            r = min(n, m, int(rank))
            numel_compressible_dense += n * m
            numel_compressible_comm += (n + m) * r
    always_dense = state.numel_always_dense_per_iter
    return numel_compressible_dense + always_dense, numel_compressible_comm + always_dense


def powerSGD_hook(
    state: PowerSGDState, bucket: dist.GradBucket
) -> torch.futures.Future[torch.Tensor]:
    process_group = state.process_group
    group_to_use = process_group if process_group is not None else dist.group.WORLD
    world_size = group_to_use.size()

    input_tensor = bucket.buffer()
    device = input_tensor.device
    dtype = input_tensor.dtype

    bucket_index = bucket.index()
    input_tensor_cp = None
    total_length = input_tensor.shape[0]
    comm_time_s = 0.0

    # Region A: the hook's default-stream work before the first collective, so step_timer can compute backward time as bwd_total - hook_overhead - comm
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

    if state.iter < state.start_powerSGD_iter:
        for tensor in tensors:
            matrix = tensor.view(tensor.shape[0], -1)
            n, m = matrix.shape
            state.bytes_comm_epoch += n * m
            state.bytes_uncompressed_epoch += n * m
            state.total_numel_before_compression += n * m
            state.total_numel_after_compression += n * m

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
                f"A zero tensor of length {total_length} that represents local error is created."
            )
            state.error_dict[bucket_index] = torch.zeros(
                total_length, device=device, dtype=dtype
            )
        input_tensor_cp = torch.clone(input_tensor).detach()

    tensors_to_compress, uncompressed_tensors = [], []
    params4tensors = []

    total_Ps_size = 0
    total_Qs_size = 0
    for i in range(len(tensors)):
        tensor = tensors[i]
        param = params[i]

        matrix = tensor.view(tensor.shape[0], -1)
        n, m = matrix.shape
        matrix_approximation_rank = min(n, m, state.matrix_approximation_rank)
        compress_test = should_compress(
            n, m, matrix_approximation_rank, state.min_compression_rate
        )
        state.total_numel_before_compression += compress_test[1]
        state.bytes_uncompressed_epoch += compress_test[
            1
        ]
        if compress_test[0]:
            tensors_to_compress.append(matrix)
            params4tensors.append(param)
            total_Ps_size += n * matrix_approximation_rank
            total_Qs_size += m * matrix_approximation_rank
        else:
            uncompressed_tensors.append(tensor)
            state.total_numel_after_compression += compress_test[1]
            state.bytes_comm_epoch += compress_test[1]

    uncompressed_tensors_memory = (
        torch.cat([tensor.view(-1) for tensor in uncompressed_tensors])
        if uncompressed_tensors
        else torch.tensor([], device=device, dtype=dtype)
    )

    need_randomize_qs = False
    if not state.warm_start or bucket_index not in state.p_memory_dict:
        need_randomize_qs = True
        if state.warm_start:
            logger.info(
                "Allocating contiguous memory of length {} for Ps, and of length {} for Qs.".format(
                    total_Ps_size, total_Qs_size
                )
            )
        state.p_memory_dict[bucket_index] = torch.empty(
            total_Ps_size, device=device, dtype=dtype
        )
        state.q_memory_dict[bucket_index] = torch.empty(
            total_Qs_size, device=device, dtype=dtype
        )

    gencomp.accumulate(
        state, bucket_index, tensors_to_compress, params4tensors, iter_rel_shifted
    )

    if state.iter_rel == 0:
        opt_compress_param = []
        tensors_shape_n = []
        tensors_shape_m = []

        for tensor in tensors_to_compress:
            opt_compress_param.append(state.matrix_approximation_rank)
            n, m = tensor.shape
            tensors_shape_n.append(n)
            tensors_shape_m.append(m)

        state.opt_compress_param.append(opt_compress_param)
        state.tensors_shape_n.append(tensors_shape_n)
        state.tensors_shape_m.append(tensors_shape_m)

        # Numel per iteration of the tensors that are never compressed, for the profile history
        for tensor in uncompressed_tensors:
            state.numel_always_dense_per_iter += tensor.numel()

        if dist.get_rank() == 0:
            print(f"[Init] Tensor shapes for bucket {bucket_index}:")
            print(f"       Ns: {tensors_shape_n}")
            print(f"       Ms: {tensors_shape_m}")
            if bucket_index == 0:
                first_adjust_at = state.start_powerSGD_iter + state.acc_iter + 1
                print(
                    f"[CompressionStart] method=PowerSGD default=rank={state.matrix_approximation_rank} "
                    f"warmup_iters={state.start_powerSGD_iter} first_adjust_at=iter{first_adjust_at}"
                )

    if gencomp.runs_selection(state, iter_rel_shifted, bucket_index):
        # With error_propagation the layer inputs come from build_prefix_inputs
        activations_by_id = state.layer_inputs_by_param
        if state.adaptive_comp_framework == "gencomp_a" and state.error_propagation:
            assert state.model_input_batch is not None, (
                "error_propagation: no input batch captured — check that "
                "iter_capture_active was set during the forward pass."
            )
            activations_by_id = build_prefix_inputs(
                state, state.tensors_to_adjust, state.adjust_params
            )
        gencomp.select_profile(
            state,
            state.candidate_ranks,
            state.candidate_ranks.index(state.matrix_approximation_rank),
            compress=functools.partial(low_rank_approximation, state),
            compressed_size=functools.partial(low_rank_size, state),
            profile_numels=profile_numels,
            activations_by_id=activations_by_id,
            compressed_first=True,
            profile_name="rank",
        )
        state.model_input_batch = None

    if gencomp.is_selection_step(state, iter_rel_shifted, bucket_index):
        state.model_input_batch = None
        comm_time_s += gencomp.broadcast_profile(state)

        bucket_idx = 0
        for bucket_state in state.opt_compress_param:
            total_Ps_size = 0
            total_Qs_size = 0
            for layer_idx in range(len(bucket_state)):
                n = state.tensors_shape_n[bucket_idx][layer_idx]
                m = state.tensors_shape_m[bucket_idx][layer_idx]
                matrix_approximation_rank = min(
                    n, m, state.opt_compress_param[bucket_idx][layer_idx]
                )
                total_Ps_size += n * matrix_approximation_rank
                total_Qs_size += m * matrix_approximation_rank

            state.p_memory_dict[bucket_idx] = torch.empty(
                total_Ps_size, device=device, dtype=dtype
            )
            state.q_memory_dict[bucket_idx] = torch.randn(
                total_Qs_size, device=device, dtype=dtype
            )
            bucket_idx += 1

            if state.warmup_after_adjusting:
                ps_w = []
                qs_w = []
                p_idx = 0
                q_idx = 0
                for layer_idx in range(len(tensors_to_compress)):
                    n = state.tensors_shape_n[bucket_index][layer_idx]
                    m = state.tensors_shape_m[bucket_index][layer_idx]
                    matrix_approximation_rank = min(
                        n, m, state.opt_compress_param[bucket_index][layer_idx]
                    )
                    ps_w.append(
                        state.p_memory_dict[bucket_index][
                            p_idx : p_idx + n * matrix_approximation_rank
                        ].view(n, matrix_approximation_rank)
                    )
                    qs_w.append(
                        state.q_memory_dict[bucket_index][
                            q_idx : q_idx + m * matrix_approximation_rank
                        ].view(m, matrix_approximation_rank)
                    )
                    p_idx += n * matrix_approximation_rank
                    q_idx += m * matrix_approximation_rank

                for tensor, q, p in zip(tensors_to_compress, qs_w, ps_w):
                    for k in range(state.error_method_iter):
                        orthogonalize(q)
                        torch.matmul(tensor, q, out=p)
                        orthogonalize(p)
                        torch.matmul(tensor.t(), p, out=q)

    ps = []
    qs = []
    p_idx = 0
    q_idx = 0

    i = 0
    for tensor in tensors_to_compress:
        n, m = tensor.shape
        matrix_approximation_rank = state.opt_compress_param[bucket_index][i]
        matrix_approximation_rank = min(n, m, matrix_approximation_rank)

        compress_test = should_compress(
            n, m, matrix_approximation_rank, state.min_compression_rate
        )
        state.total_numel_after_compression += compress_test[2]
        state.bytes_comm_epoch += compress_test[2]
        i += 1

        ps.append(
            state.p_memory_dict[bucket_index][
                p_idx : p_idx + n * matrix_approximation_rank
            ].view(n, matrix_approximation_rank)
        )
        qs.append(
            state.q_memory_dict[bucket_index][
                q_idx : q_idx + m * matrix_approximation_rank
            ].view(m, matrix_approximation_rank)
        )
        p_idx += n * matrix_approximation_rank
        q_idx += m * matrix_approximation_rank

    gencomp.report_compression_stats(bucket=bucket, state=state)

    if step_timer is not None:
        _region_a_end.record()
        step_timer.add_compression_event_pair(_region_a_start, _region_a_end)

    if step_timer is not None:
        _compress_start1, _compress_end1 = cuda_event_pair()
        _compress_start1.record()
    if not need_randomize_qs:
        for q in qs:
            orthogonalize(q, state.orthogonalization_epsilon)
    else:
        with torch.random.fork_rng(devices=[]):
            # Forks the RNG so global randomness is unaffected; the seed is shared by all replicas
            torch.manual_seed(state.rng.randint(1_000_000_000))
            for q in qs:
                q.copy_(torch.randn(*q.shape, device="cpu", dtype=dtype))
                orthogonalize(q, state.orthogonalization_epsilon)

    for tensor, q, p in zip(tensors_to_compress, qs, ps):
        torch.matmul(tensor, q, out=p)
    if step_timer is not None:
        _compress_end1.record()
        step_timer.add_compression_event_pair(_compress_start1, _compress_end1)

    if step_timer is not None:
        _uncompressed_comm_start, _uncompressed_comm_end = cuda_event_pair()
        _uncompressed_comm_start.record()
    uncompressed_allreduce_start_s = time.perf_counter()
    allreduce_contiguous_uncompressed_tensors_fut = dist.all_reduce(
        uncompressed_tensors_memory, group=group_to_use, async_op=True
    ).get_future()

    def unpack_uncompressed_tensors_and_allreduce_ps(fut):
        nonlocal comm_time_s
        uncompressed_wire_s = time.perf_counter() - uncompressed_allreduce_start_s
        comm_time_s += uncompressed_wire_s
        if step_timer is not None:
            _uncompressed_comm_end.record()
            step_timer.add_comm_event_pair(
                _uncompressed_comm_start, _uncompressed_comm_end
            )

        if step_timer is not None:
            _unpack_start, _unpack_end = cuda_event_pair()
            _unpack_start.record()
        uncompressed_tensors_memory = fut.value()[0].div_(world_size)
        idx = 0
        for tensor in uncompressed_tensors:
            tensor.copy_(
                uncompressed_tensors_memory[idx : idx + tensor.numel()].view_as(tensor)
            )
            idx += tensor.numel()
        if step_timer is not None:
            _unpack_end.record()
            step_timer.add_compression_event_pair(_unpack_start, _unpack_end)

        # No division by world_size: the Ps are orthogonalised next
        if step_timer is not None:
            _ps_comm_start, _ps_comm_end = cuda_event_pair()
            _ps_comm_start.record()
        ps_allreduce_start_s = time.perf_counter()
        ps_value = (
            dist.all_reduce(
                state.p_memory_dict[bucket_index], group=group_to_use, async_op=True
            )
            .get_future()
            .wait()[0]
        )
        ps_wire_s = time.perf_counter() - ps_allreduce_start_s
        comm_time_s += ps_wire_s
        if step_timer is not None:
            _ps_comm_end.record()
            step_timer.add_comm_event_pair(_ps_comm_start, _ps_comm_end)
        return ps_value

    def compute_qs(fut):
        nonlocal comm_time_s
        state.p_memory_dict[bucket_index] = fut.value()

        if step_timer is not None:
            _compress_start2, _compress_end2 = cuda_event_pair()
            _compress_start2.record()
        for p in ps:
            orthogonalize(p, state.orthogonalization_epsilon)

        for tensor, p, q in zip(tensors_to_compress, ps, qs):
            torch.matmul(tensor.t(), p, out=q)
        if step_timer is not None:
            _compress_end2.record()
            step_timer.add_compression_event_pair(_compress_start2, _compress_end2)

        if step_timer is not None:
            _qs_comm_start, _qs_comm_end = cuda_event_pair()
            _qs_comm_start.record()
        qs_allreduce_start_s = time.perf_counter()
        qs_value = (
            dist.all_reduce(
                state.q_memory_dict[bucket_index], group=group_to_use, async_op=True
            )
            .get_future()
            .wait()[0]
        )
        qs_wire_s = time.perf_counter() - qs_allreduce_start_s
        comm_time_s += qs_wire_s
        if step_timer is not None:
            _qs_comm_end.record()
            step_timer.add_comm_event_pair(_qs_comm_start, _qs_comm_end)
        return qs_value

    def decompress(fut):
        state.q_memory_dict[bucket_index] = fut.value().div_(world_size)

        if step_timer is not None:
            _decompress_start, _decompress_end = cuda_event_pair()
            _decompress_start.record()
        for p, q, tensor in zip(ps, qs, tensors_to_compress):
            torch.matmul(p, q.t(), out=tensor)

        if torch.cuda.is_available():
            torch.cuda.synchronize(device)

        if state.use_error_feedback:
            state.error_dict[bucket_index] = input_tensor_cp - input_tensor

        if step_timer is not None:
            _decompress_end.record()
            step_timer.add_compression_event_pair(_decompress_start, _decompress_end)

        if not state.warm_start:
            state.p_memory_dict.clear()
            state.q_memory_dict.clear()

        finalize_iteration_comm_timing(comm_time_s)
        state.maybe_increase_iter(bucket)

        return input_tensor

    return (
        allreduce_contiguous_uncompressed_tensors_fut.then(
            unpack_uncompressed_tensors_and_allreduce_ps
        )
        .then(compute_qs)
        .then(decompress)
    )
