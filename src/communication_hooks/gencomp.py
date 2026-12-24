import json
import logging
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from communication_hooks.distances import distance

logger = logging.getLogger(__name__)


# Number of integer error levels the DP discretises the error budget into
DPBUCKETS = 10000


def window_position(state):
    """Position of this iteration in the profile-selection cycle; a multiple of adjust_freq (above 0) is a selection step."""
    return state.iter_rel + (state.adjust_freq - state.acc_iter - 1)


def is_selection_step(state, iter_rel_shifted, bucket_index):
    """True in the first bucket of an iteration that ends a window: rank 0 selects the profile, then all ranks receive it."""
    return (
        iter_rel_shifted % state.adjust_freq == 0
        and bucket_index == 0
        and iter_rel_shifted > 0
    )


def runs_selection(state, iter_rel_shifted, bucket_index):
    """True where rank 0 runs the DP of this window."""
    return (
        dist.get_rank() == 0
        and state.update_compression_params
        and is_selection_step(state, iter_rel_shifted, bucket_index)
    )


def accumulate(
    state, bucket_index, tensors_to_compress, params4tensors, iter_rel_shifted
):
    """On rank 0, arms the activation capture, sums the compressible gradients over the last `acc_iter` iterations of each window, and snapshots the weights at the window's first accumulation step."""
    if dist.get_rank() != 0 or not state.update_compression_params:
        return

    if state.adaptive_comp_framework == "gencomp_a":
        capture_step = (state.adjust_freq - state.acc_iter - 1) % state.adjust_freq
        if (
            iter_rel_shifted % state.adjust_freq == capture_step
            and iter_rel_shifted >= 0
        ):
            if not state.iter_capture_active:
                state.layer_inputs_by_param = {}
            state.iter_capture_active = True
        else:
            state.iter_capture_active = False
    else:
        state.iter_capture_active = False

    if iter_rel_shifted % state.adjust_freq == 0 and bucket_index == 0:
        state.tensors_to_adjust = []
        state.adjust_params = []
        for bucket_idx, bucket_state in enumerate(state.acc_grad):
            for layer_idx in range(len(bucket_state)):
                state.tensors_to_adjust.append(state.acc_grad[bucket_idx][layer_idx])
                state.adjust_params.append(state.latest_param[bucket_idx][layer_idx])
        state.acc_grad = []
        state.latest_param = []

    if iter_rel_shifted % state.adjust_freq >= state.adjust_freq - state.acc_iter:
        if len(state.acc_grad) <= bucket_index:
            state.acc_grad.append([])
            state.latest_param.append([])

        if iter_rel_shifted % state.adjust_freq == state.adjust_freq - state.acc_iter:
            if bucket_index == 0:
                state.snapshot_buffer = []
            if state.use_snapshot:
                for p in params4tensors:
                    state.snapshot_buffer.append(p.detach().clone())

        for i, (tensor, param) in enumerate(zip(tensors_to_compress, params4tensors)):
            tensor_n = tensor.detach().clone().mul_(state.delta / state.acc_iter)
            if len(state.acc_grad[bucket_index]) > i:
                state.acc_grad[bucket_index][i].add_(tensor_n)
                state.latest_param[bucket_index][i] = param
            else:
                state.acc_grad[bucket_index].append(tensor_n)
                state.latest_param[bucket_index].append(param)


def sgd(param, grad):
    """One virtual SGD step with lr 1 and no momentum or weight decay; the gradient already carries the step size delta / acc_iter."""
    return param.data.add(grad.view_as(param).clone(), alpha=-1.0)


def layer_activations(state, adjust_params, activations_by_id):
    """Returns the captured input of every layer in adjust_params, in order, and stops with an error when one is missing."""
    activations = [activations_by_id.get(id(p)) for p in adjust_params]
    missing = sum(activation is None for activation in activations)
    assert missing == 0, (
        f"No activation captured for {missing}/{len(adjust_params)} layers"
    )
    state.layer_inputs_by_param.clear()
    return activations


def activation_error(state, param, param_snapshot, new_param, tensor_c, activation):
    """Error between the layer outputs of the weights updated with the uncompressed gradient (new_param) and with the compressed one (tensor_c)."""
    new_param_c = sgd(param_snapshot, tensor_c)
    X = activation.to(device=new_param.device, dtype=new_param.dtype)

    with torch.no_grad():
        if new_param.ndim == 2 and not activation.is_floating_point():
            ids = activation.view(-1).long().to(device=new_param.device)
            A = F.embedding(ids, new_param)
            A_c = F.embedding(ids, new_param_c)
        elif new_param.ndim == 2:
            A = X @ new_param.T
            A_c = X @ new_param_c.T
        elif new_param.ndim == 4:
            conv_kwargs = state.conv_kwargs_by_param[id(param)]
            A = F.conv2d(X, new_param, **conv_kwargs)
            A_c = F.conv2d(X, new_param_c, **conv_kwargs)
        else:
            raise NotImplementedError(
                f"Activation-aware error for param ndim={new_param.ndim} is not implemented."
            )

    # Reduce to (samples, features): conv outputs are average-pooled over space, sequence outputs (batch, seq_len, features) flatten time into the batch
    if len(A.shape) == 4:
        H, W = A.shape[-2:]
        A = F.avg_pool2d(A, kernel_size=(H, W)).flatten(start_dim=1)
        A_c = F.avg_pool2d(A_c, kernel_size=(H, W)).flatten(start_dim=1)
    elif len(A.shape) == 3:
        A = A.flatten(end_dim=1)
        A_c = A_c.flatten(end_dim=1)

    return distance[state.error_measure](A, A_c)


def error_table(
    state, candidates, compress, compressed_size, activations, compressed_first
):
    """Error and communicated size of every layer in state.tensors_to_adjust at every candidate, as two (layers, candidates) arrays."""
    tensors, params = state.tensors_to_adjust, state.adjust_params
    errors = np.zeros([len(tensors), len(candidates)])
    sizes = np.zeros([len(tensors), len(candidates)])

    for i, (tensor, param) in enumerate(zip(tensors, params)):
        if state.adaptive_comp_framework == "gencomp_a":
            param_snapshot = (
                state.snapshot_buffer[i] if state.use_snapshot else param.detach()
            )
            new_param = sgd(param_snapshot, tensor)

        for j, candidate in enumerate(candidates):
            sizes[i, j] = compressed_size(tensor, candidate)
            tensor_c = compress(tensor, candidate)
            if tensor_c is None:
                continue
            if state.adaptive_comp_framework == "gencomp_g":
                pair = (tensor_c, tensor) if compressed_first else (tensor, tensor_c)
                errors[i, j] = distance[state.error_measure](*pair)
            elif state.adaptive_comp_framework == "gencomp_a":
                errors[i, j] = activation_error(
                    state, param, param_snapshot, new_param, tensor_c, activations[i]
                )
            else:
                raise ValueError(
                    f"Unsupported adaptive_comp_framework: {state.adaptive_comp_framework}"
                )

    return errors, sizes


def check_error_table(state, errors, candidates):
    errors = np.where(errors < 0, 0.0, errors)

    nan_mask = np.isnan(errors)
    if nan_mask.any():
        print(f"[DP][ERROR] compression_errors has {int(nan_mask.sum())} NaN entries:")
        for li, vi in np.argwhere(nan_mask).tolist():
            print(f"  layer={li} candidate={candidates[vi]}")
        print("[DP][ERROR] dumping full compression_errors table:")
        print(errors)
        raise FloatingPointError(
            f"{state.error_measure} error table produced NaN entries; see dump above."
        )
    return errors


def discretise(errors, target_score):
    """Maps each error to an integer number of budget buckets in [1, DPBUCKETS], with target_score spread over DPBUCKETS buckets."""
    errors = np.minimum(errors, target_score + 1)
    errors = np.nan_to_num(
        errors, nan=target_score + 1, posinf=target_score + 1, neginf=0.0
    )
    bucket_size = max(target_score / DPBUCKETS, 1e-12)
    errors = np.minimum(np.maximum(np.ceil(errors / bucket_size), 1), DPBUCKETS)
    errors = np.nan_to_num(errors, nan=DPBUCKETS + 1, posinf=DPBUCKETS + 1, neginf=1)
    return errors.astype(int)


def solve_dp(errors, sizes):
    """DP over layers: DP[l][b] is the smallest total size of layers 0..l whose error buckets sum to less than b, and PD[l][b] the candidate index layer l takes in it."""
    num_layers, num_values = errors.shape
    DP = np.full((num_layers, DPBUCKETS + 1), float("inf"))
    PD = np.full((num_layers, DPBUCKETS + 1), -1)

    for bucket_idx in range(DPBUCKETS + 1):
        for val_idx in range(num_values):
            if (
                bucket_idx > errors[0, val_idx]
                and DP[0, bucket_idx] > sizes[0, val_idx]
            ):
                PD[0, bucket_idx] = val_idx
                DP[0, bucket_idx] = sizes[0, val_idx]

    for layer_idx in range(1, num_layers):
        for val_idx in range(num_values):
            comp_size = sizes[layer_idx][val_idx]
            comp_error = errors[layer_idx][val_idx]
            tmp = DP[layer_idx - 1][:-comp_error] + comp_size
            better = tmp < DP[layer_idx][comp_error:]
            if np.sum(better):
                DP[layer_idx][comp_error:][better] = tmp[better]
                PD[layer_idx][comp_error:][better] = val_idx

    return DP, PD


def backtrack(DP, PD, errors):
    """Returns the error bucket of the smallest total size and the candidate index of every layer in that solution."""
    opt_compression_error = np.argmin(DP[-1, :])
    total_error = opt_compression_error
    chosen = []
    for layer_idx in range(len(DP) - 1, -1, -1):
        chosen_idx = PD[layer_idx][total_error]
        chosen.append(chosen_idx)
        total_error -= errors[layer_idx, chosen_idx]
    chosen.reverse()
    return opt_compression_error, chosen


def write_profile(state, values):
    """Writes the flat list of per-layer values into state.opt_compress_param, which holds one list per bucket."""
    j = 0
    for bucket_state in state.opt_compress_param:
        for layer_idx in range(len(bucket_state)):
            bucket_state[layer_idx] = values[j]
            j += 1


def record_profile_history(
    state, profile_name, static_error, target_score, profile_numels, times
):
    """Appends this selection to state.profile_history and to <profile_name>_history.jsonl in state.log_dir."""
    numel_dense_all, numel_comm_all = profile_numels(state)
    gencomp_start, gencomp_end, dp_end = times
    entry = {
        "iter": state.iter,
        "iter_rel": state.iter_rel,
        "error_measure": state.error_measure,
        "adaptive_comp_framework": state.adaptive_comp_framework,
        "static_error": float(static_error),
        "target_score": float(target_score),
        f"opt_{profile_name}s": [
            v for bucket in state.opt_compress_param for v in bucket
        ],
        "numel_dense_per_iter": numel_dense_all,
        "numel_comm_per_iter": numel_comm_all,
        "compression_ratio": round(numel_dense_all / numel_comm_all, 4)
        if numel_comm_all > 0
        else 1.0,
        "dp_time_s": round(dp_end - gencomp_end, 4),
        "error_table_time_s": round(gencomp_end - gencomp_start, 4),
    }
    state.profile_history.append(entry)
    if state.log_dir is not None:
        os.makedirs(state.log_dir, exist_ok=True)
        with open(
            os.path.join(state.log_dir, f"{profile_name}_history.jsonl"), "a"
        ) as file:
            file.write(json.dumps(entry) + "\n")


def release_dp_buffers(state):
    """Frees every buffer the DP reads, once a one-shot DP has locked the profile."""
    state.acc_grad = []
    state.latest_param = []
    state.tensors_to_adjust = []
    state.adjust_params = []
    state.snapshot_buffer = []
    state.layer_inputs_by_param.clear()
    state.iter_capture_active = False


def select_profile(
    state,
    candidates,
    default_index,
    compress,
    compressed_size,
    profile_numels,
    activations_by_id,
    compressed_first,
    profile_name,
):
    """Selects every layer's candidate (rank, k_ratio or bit width) with the smallest total size whose summed error stays within adjust_alpha times the error of the default candidate, and writes it into state.opt_compress_param."""
    print(
        f"\n[DP] === Running DP algorithm at iter {state.iter} (iter_rel={state.iter_rel}) ==="
    )
    activations = None
    if state.adaptive_comp_framework == "gencomp_a":
        activations = layer_activations(state, state.adjust_params, activations_by_id)

    gencomp_start = time.time()
    print(
        f"[DP]  Computing error table | layers={len(state.tensors_to_adjust)} | measure='{state.error_measure}' ({state.adaptive_comp_framework}) | candidates={candidates}"
    )
    errors, sizes = error_table(
        state, candidates, compress, compressed_size, activations, compressed_first
    )
    state.layer_inputs_by_param.clear()
    state.snapshot_buffer = []
    state.tensors_to_adjust = []
    state.adjust_params = []
    gencomp_end = time.time()
    print(
        f"[DP]  Error table time ({state.error_measure}): {gencomp_end - gencomp_start:.2f}s"
    )

    errors = check_error_table(state, errors, candidates)
    err_min = errors.min()
    err_max = errors.max()
    is_lgreco_measure = (
        state.adaptive_comp_framework == "gencomp_g" and state.error_measure == "L2Norm"
    )
    if err_max > err_min and not is_lgreco_measure:
        errors = (errors - err_min) / (err_max - err_min)

    static_error = np.sum(errors[:, default_index])
    target_score = max(state.alpha * static_error, 1e-12)
    errors = discretise(errors, target_score)
    DP, PD = solve_dp(errors, sizes)

    opt_compression_error, chosen = backtrack(DP, PD, errors)
    write_profile(state, [candidates[i] for i in chosen])
    dp_end = time.time()
    logger.info("optimal compression parameters = %s", state.opt_compress_param)
    print(f"[DP]  Solver time: {dp_end - gencomp_end:.2f}s")
    print(f"[DP]  Optimal {profile_name}s per layer: {state.opt_compress_param}")
    if opt_compression_error > 2 * DPBUCKETS or opt_compression_error < 0.1:
        print(
            f"[DP][WARN] total_error={float(opt_compression_error):.1f} outside sensible range [0.1, {2 * DPBUCKETS}] (target_score={target_score:.3e}) — metric may be degenerate."
        )

    record_profile_history(
        state,
        profile_name,
        static_error,
        target_score,
        profile_numels,
        (gencomp_start, gencomp_end, dp_end),
    )

    if state.one_shot_DP:
        state.update_compression_params = False
        print(
            f"[DP]  one_shot_DP=True — {profile_name}s locked, DP will not run again."
        )
        release_dp_buffers(state)
    torch.cuda.empty_cache()


def broadcast_profile(state):
    """Sends rank 0's profile to all ranks and returns the time the broadcast took."""
    state.layer_inputs_by_param.clear()
    state.snapshot_buffer = []
    if not state.update_compression_params and dist.get_rank() == 0:
        print(
            "[DP]  update_compression_params=False — reusing the profile of the previous window."
        )
    broadcast_start_s = time.perf_counter()
    dist.broadcast_object_list(state.opt_compress_param, src=0)
    return time.perf_counter() - broadcast_start_s


def find_compressible_modules(model, compresses):
    """Returns the modules whose weight is at least 2-D and passes the scheme's size test `compresses(weight)`, and prints them on rank 0."""
    param_name_map = {id(p): name for name, p in model.named_parameters()}
    module_name_map = {id(m): name for name, m in model.named_modules()}
    compressible = []
    for module in model.modules():
        param = getattr(module, "weight", None)
        if param is None or param.ndim < 2 or not compresses(param):
            continue
        if dist.get_rank() == 0:
            module_name = module_name_map.get(id(module), "<unnamed_module>")
            param_name = param_name_map.get(id(param), "<unnamed_param>")
            print(
                f"Will compress module='{module_name}' param='{param_name}' shape={tuple(param.shape)}"
            )
        compressible.append(module)
    return compressible


def report_compression_stats(bucket, state):
    """Logs the compression counters every compression_stats_logging_frequency iterations, after the last bucket."""
    if bucket.is_last() and state.iter >= state.next_stats_report:
        stats = state.compression_stats()
        logger.info(
            "Compression stats: iter %s, total before %s, total after %s, rate %s",
            state.iter,
            stats[1],
            stats[2],
            stats[0],
        )
        if dist.get_rank() == 0:
            print(
                f"Compression stats: iter {state.iter}, total before compression {stats[1]}, total after compression {stats[2]}, rate {stats[0]}"
            )
        state.next_stats_report = state.iter + state.compression_stats_logging_frequency


def _dtype_nbytes(dtype: torch.dtype) -> int:
    """Bytes per element of a torch dtype."""
    return torch.tensor([], dtype=dtype).element_size()


def print_model_overview(model):
    """Prints every module and parameter of the model with its numel, then the totals per dtype."""
    print("[MODEL OVERVIEW] modules (name, class, param_count):")
    for m_name, module in model.named_modules():
        try:
            pcount = sum(p.numel() for p in module.parameters(recurse=False))
        except Exception:
            pcount = 0
        print(
            f"  module: '{m_name or '<root>'}'  class={module.__class__.__name__}  params={pcount}"
        )

    print("[MODEL OVERVIEW] parameters (name, shape, dtype, device, numel):")

    total_numel = 0
    total_bytes = 0
    dtype_numel = defaultdict(int)
    dtype_bytes = defaultdict(int)

    for name, p in model.named_parameters():
        numel = p.numel()
        nbytes = numel * p.element_size()

        total_numel += numel
        total_bytes += nbytes
        dtype_numel[p.dtype] += numel
        dtype_bytes[p.dtype] += nbytes

        print(
            f"  param: '{name}' shape={tuple(p.shape)} dtype={p.dtype} "
            f"device={p.device} numel={numel} bytes={nbytes / 1024:.2f} KB"
        )

    print("\n[MODEL TOTALS]")
    print(f"  Total parameters      : {total_numel:,}")
    print(f"  Total parameter bytes : {total_bytes / (1024**2):.2f} MB")

    print("\n[DTYPE BREAKDOWN]")
    for dtype in dtype_numel:
        print(
            f"  {dtype}: numel={dtype_numel[dtype]:,} "
            f"bytes={dtype_bytes[dtype] / (1024**2):.2f} MB "
            f"({_dtype_nbytes(dtype)} bytes/elem)"
        )
