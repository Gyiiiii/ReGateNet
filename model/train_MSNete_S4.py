import argparse
import contextlib
import inspect
import numpy as np
import pandas as pd
import os
import torch
import torch.nn as nn
import datetime
import time
import matplotlib.pyplot as plt
from torchinfo import summary
import yaml
import json

import sys
import copy

from ptflops import get_model_complexity_info

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib.utils import (
    MaskedMAELoss,
    print_log,
    seed_everything,
    set_cpu_num,
    CustomJSONEncoder,
)
from lib.metrics import RMSE_MAE_MAPE
from lib.data_prepare import get_dataloaders_from_index_data
# from model.MTL_STAEformer_0726_1 import STAEformer
from model.MSNete_S4 import TMTLSTformer
# from model.MTL_MTLSTformer import MTLSTformer
# from model.MTL_MTLSTformer_noTemporal import MTLSTformer
# from model.MTL_MTLSTformer_noSpatial import MTLSTformer
# from model.MTL_MTLSTformer_selfAttention import MTLSTformer


# from model.MTL_MTLSTformer_noSpatialTemporal import MTLSTformer
# from model.MTL_MTLSTformer_MLP import MTLSTformer
# ! X shape: (B, T, N, C)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP_ENABLED = DEVICE.type == "cuda"


def _make_grad_scaler(enabled: bool):
    """Build a GradScaler that works across torch versions.

    torch >= 2.3 exposes ``torch.amp.GradScaler(device, ...)``. Older releases
    only ship ``torch.cuda.amp.GradScaler``, whose first positional argument is
    ``init_scale``; passing ``"cuda"`` there stores a string and blows up later
    at the first ``scale()`` call with a confusing ``full()`` TypeError.
    """
    factory = getattr(torch.amp, "GradScaler", None)
    if factory is not None:
        try:
            has_device_arg = "device" in inspect.signature(factory).parameters
        except (TypeError, ValueError):
            has_device_arg = False
        if has_device_arg:
            return factory("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


grad_scaler = _make_grad_scaler(AMP_ENABLED)


def _is_cuda() -> bool:
    """Return whether the active training device is CUDA."""
    return DEVICE.type == "cuda"


def _finish_cuda_events(event_pairs) -> float:
    """
    Synchronize once and sum elapsed CUDA-event time.

    Returns
    -------
    float
        Total elapsed time in seconds.
    """
    if not event_pairs:
        return 0.0
    torch.cuda.synchronize()
    return sum(start.elapsed_time(end) for start, end in event_pairs) / 1000.0


def _timing_stats(total_seconds: float, num_batches: int, num_samples: int) -> dict:
    """Build consistent timing statistics."""
    return {
        "total_seconds": float(total_seconds),
        "num_batches": int(num_batches),
        "num_samples": int(num_samples),
        "ms_per_batch": (
            total_seconds * 1000.0 / num_batches if num_batches > 0 else float("nan")
        ),
        "ms_per_sample": (
            total_seconds * 1000.0 / num_samples if num_samples > 0 else float("nan")
        ),
    }


class _LimitedLoader:
    """Yield at most ``limit`` batches from a DataLoader.

    Used by ``--limit_batches`` to exercise the full train/val/test pipeline on
    a dataset that would otherwise need hours for a single epoch.
    """

    def __init__(self, loader, limit):
        self.loader = loader
        self.limit = max(1, int(limit))

    def __len__(self):
        return min(len(self.loader), self.limit)

    def __iter__(self):
        for index, batch in enumerate(self.loader):
            if index >= self.limit:
                break
            yield batch

    def __getattr__(self, name):
        return getattr(self.loader, name)


@torch.inference_mode()
def warmup_model(model, loader, warmup_steps: int = 3) -> None:
    """
    Warm up CUDA kernels before timing.

    Warm-up time is intentionally excluded from both pure-forward and
    end-to-end test timing.
    """
    if not _is_cuda() or warmup_steps <= 0:
        return

    try:
        x_batch, _ = next(iter(loader))
    except StopIteration:
        return

    x_batch = x_batch.to(DEVICE, non_blocking=True)
    for _ in range(warmup_steps):
        _ = model(x_batch)
    torch.cuda.synchronize()



def _unwrap_timed_model(model):
    """Return the underlying model when DataParallel/DDP wraps it."""
    return model.module if hasattr(model, "module") else model


def _module_timer_calls_for_key(timer_key: str, calls: dict, fallback: int) -> int:
    """Map a detailed timer name to its corresponding module call count."""
    if timer_key.startswith("temporal.flow"):
        return calls.get("temporal.flow", fallback)
    if timer_key.startswith("temporal.speed"):
        return calls.get("temporal.speed", fallback)
    if timer_key.startswith("cross.flow_from_speed"):
        return calls.get("cross.flow_from_speed", fallback)
    if timer_key.startswith("cross.speed_from_flow"):
        return calls.get("cross.speed_from_flow", fallback)
    if timer_key.startswith("spatial.flow.layer_"):
        layer_name = timer_key.split(".total_ms")[0]
        layer_name = layer_name.split(".attention_ms")[0]
        layer_name = layer_name.split(".ffn_ms")[0]
        return calls.get(layer_name, fallback)
    if timer_key.startswith("spatial.speed.layer_"):
        layer_name = timer_key.split(".total_ms")[0]
        layer_name = layer_name.split(".attention_ms")[0]
        layer_name = layer_name.split(".ffn_ms")[0]
        return calls.get(layer_name, fallback)
    return fallback


def format_module_timing(model, title: str = "Module Timing") -> str:
    """Format accumulated module timers for console and log output."""
    timed_model = _unwrap_timed_model(model)
    timers = timed_model.get_timers()
    calls = timed_model.get_timer_calls()

    model_calls = max(int(calls.get("model", 0)), 1)
    model_total = float(timers.get("model.total_ms", 0.0))

    lines = [
        f"\n--------- {title} ---------",
        f"Profiled forward batches: {calls.get('model', 0)}",
        f"{'Module':<52s} {'Total(ms)':>12s} {'Avg/call(ms)':>14s} {'Top-level %':>12s}",
        "-" * 94,
    ]

    for name, total_ms in timers.items():
        # avg_forward_ms is already derived from model.total_ms; avoid duplicate row.
        if name == "model.avg_forward_ms":
            continue

        total_ms = float(total_ms)
        call_count = _module_timer_calls_for_key(name, calls, model_calls)
        avg_ms = total_ms / max(call_count, 1)

        # Only stage.* rows are mutually exclusive top-level stages. Nested rows
        # overlap with their parents, so a percentage there would be misleading.
        if name.startswith("stage.") and model_total > 0:
            pct = f"{100.0 * total_ms / model_total:11.2f}%"
        elif name == "model.total_ms":
            pct = f"{100.0:11.2f}%"
        else:
            pct = " " * 12

        lines.append(
            f"{name:<52s} {total_ms:12.3f} {avg_ms:14.3f} {pct}"
        )

    lines.append(
        "Note: total_ms timers are inclusive. Child timers overlap with parent "
        "timers; do not sum all rows."
    )
    return "\n".join(lines) + "\n"


@torch.inference_mode()
def profile_module_times(
    model,
    loader,
    max_batches: int = 3,
    log=None,
    title: str = "Module Timing",
):
    """Run a short, separate inference pass and print every module timer.

    This pass is separate from normal validation timing so that the many CUDA
    synchronization points used by fine-grained timers do not contaminate the
    reported validation pure-forward time.
    """
    if max_batches is None or max_batches <= 0:
        return None

    timed_model = _unwrap_timed_model(model)
    required = ("set_timing", "reset_timers", "get_timers", "get_timer_calls")
    missing = [name for name in required if not hasattr(timed_model, name)]
    if missing:
        raise AttributeError(
            "The imported model is not the timer-enabled version. Missing: "
            + ", ".join(missing)
        )

    was_training = model.training
    model.eval()
    timed_model.set_timing(False)

    # One untimed warm-up batch for CUDA kernels and autocast caches.
    try:
        x_warm, _ = next(iter(loader))
    except StopIteration:
        return None

    x_warm = x_warm.to(DEVICE, non_blocking=True)
    with torch.autocast(
        device_type="cuda",
        dtype=torch.float16,
        enabled=AMP_ENABLED,
    ):
        _ = model(x_warm)
    if _is_cuda():
        torch.cuda.synchronize()

    timed_model.reset_timers()
    timed_model.set_timing(True)

    profiled_batches = 0
    try:
        for x_batch, _ in loader:
            x_batch = x_batch.to(DEVICE, non_blocking=True)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=AMP_ENABLED,
            ):
                _ = model(x_batch)

            profiled_batches += 1
            if profiled_batches >= max_batches:
                break
    finally:
        if _is_cuda():
            torch.cuda.synchronize()
        timed_model.set_timing(False)
        if was_training:
            model.train()

    report = format_module_timing(model, title=title)
    print_log(report, log=log, end="")
    return timed_model.get_timers()


@torch.inference_mode()
def eval_model(model, valset_loader, criterion):
    """
    Evaluate validation loss and measure pure forward time.

    Pure forward time contains only:
        out_batch = model(x_batch)

    It excludes data loading, host-to-device transfer, inverse transformation,
    loss calculation, and metric processing.
    """
    model.eval()
    batch_loss_list = []

    cuda_event_pairs = []
    cpu_forward_seconds = 0.0
    num_batches = 0
    num_samples = 0

    for x_batch, y_batch in valset_loader:
        x_batch = x_batch.to(DEVICE, non_blocking=True)
        y_batch = y_batch.to(DEVICE, non_blocking=True)

        if _is_cuda():
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=AMP_ENABLED,
            ):
                out_batch = model(x_batch)
            end_event.record()
            cuda_event_pairs.append((start_event, end_event))
        else:
            start_time = time.perf_counter()
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=AMP_ENABLED,
            ):
                out_batch = model(x_batch)
            cpu_forward_seconds += time.perf_counter() - start_time

        num_batches += 1
        num_samples += x_batch.shape[0]

        out_batch[..., 0] = SCALER1.inverse_transform(out_batch[..., 0])
        out_batch[..., 1] = SCALER2.inverse_transform(out_batch[..., 1])

        loss1 = criterion(out_batch[..., 0], y_batch[..., 0])
        loss2 = criterion(out_batch[..., 1], y_batch[..., 1])
        loss = loss1 + 2 * loss2
        batch_loss_list.append(loss.item())

    forward_seconds = (
        _finish_cuda_events(cuda_event_pairs) if _is_cuda() else cpu_forward_seconds
    )
    forward_stats = _timing_stats(
        forward_seconds,
        num_batches=num_batches,
        num_samples=num_samples,
    )

    return np.mean(batch_loss_list), forward_stats


@torch.inference_mode()
def predict(model, loader, measure_forward: bool = False):
    """
    Run prediction and optionally measure pure model-forward time.

    Parameters
    ----------
    measure_forward:
        When True, CUDA events (or perf_counter on CPU) measure only model(x).

    Returns
    -------
    y_true, y_pred, forward_stats
    """
    model.eval()
    y = []
    out = []

    cuda_event_pairs = []
    cpu_forward_seconds = 0.0
    num_batches = 0
    num_samples = 0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(DEVICE, non_blocking=True)
        y_batch = y_batch.to(DEVICE, non_blocking=True)

        if measure_forward and _is_cuda():
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=AMP_ENABLED,
            ):
                out_batch = model(x_batch)
            end_event.record()
            cuda_event_pairs.append((start_event, end_event))
        elif measure_forward:
            start_time = time.perf_counter()
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=AMP_ENABLED,
            ):
                out_batch = model(x_batch)
            cpu_forward_seconds += time.perf_counter() - start_time
        else:
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=AMP_ENABLED,
            ):
                out_batch = model(x_batch)

        num_batches += 1
        num_samples += x_batch.shape[0]

        out_batch[..., 0] = SCALER1.inverse_transform(out_batch[..., 0])
        out_batch[..., 1] = SCALER2.inverse_transform(out_batch[..., 1])

        out_batch = out_batch.cpu().numpy()
        y_batch = y_batch.cpu().numpy()
        out.append(out_batch)
        y.append(y_batch)

    if not out:
        raise RuntimeError("The prediction loader is empty.")

    out = np.vstack(out).squeeze()
    y = np.vstack(y).squeeze()

    if measure_forward:
        forward_seconds = (
            _finish_cuda_events(cuda_event_pairs)
            if _is_cuda()
            else cpu_forward_seconds
        )
    else:
        forward_seconds = 0.0

    forward_stats = _timing_stats(
        forward_seconds,
        num_batches=num_batches,
        num_samples=num_samples,
    )
    return y, out, forward_stats



def train_one_epoch(
    model,
    trainset_loader,
    optimizer,
    scheduler,
    criterion,
    clip_grad,
    log=None,
    log_every=50,
    epoch=None,
):
    """
    Train for one epoch and measure complete training-compute time.

    The reported training time includes:
        forward + inverse transform + loss + backward
        + gradient clipping + optimizer step

    Host-to-device transfer and DataLoader waiting are excluded because timing
    begins after each batch has been transferred to DEVICE.

    ``log_every`` prints a progress line every N batches (0 disables it).  On
    datasets with thousands of batches per epoch the end-of-epoch line alone
    makes a healthy run look frozen.
    """
    global cfg, global_iter_count, global_target_length

    model.train()
    batch_loss_list = []

    cuda_event_pairs = []
    cpu_train_seconds = 0.0
    num_batches = 0
    num_samples = 0

    total_batches = len(trainset_loader) if hasattr(trainset_loader, "__len__") else None
    progress_start = time.perf_counter()
    epoch_tag = f"Epoch {epoch}" if epoch is not None else "Epoch"

    for x_batch, y_batch in trainset_loader:
        x_batch = x_batch.to(DEVICE, non_blocking=True)
        y_batch = y_batch.to(DEVICE, non_blocking=True)

        if _is_cuda():
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        else:
            start_time = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=AMP_ENABLED,
        ):
            out_batch = model(x_batch)

        # 反归一化与损失使用FP32，避免数值精度问题
        out_batch = out_batch.float()

        out_batch[..., 0] = SCALER1.inverse_transform(
            out_batch[..., 0]
        )
        out_batch[..., 1] = SCALER2.inverse_transform(
            out_batch[..., 1]
        )

        loss1 = criterion(
            out_batch[..., 0],
            y_batch[..., 0].float(),
        )
        loss2 = criterion(
            out_batch[..., 1],
            y_batch[..., 1].float(),
        )

        loss = loss1 + 2 * loss2

        grad_scaler.scale(loss).backward()

        if clip_grad:
            grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                clip_grad,
            )

        grad_scaler.step(optimizer)
        grad_scaler.update()

        if _is_cuda():
            end_event.record()
            cuda_event_pairs.append((start_event, end_event))
        else:
            cpu_train_seconds += time.perf_counter() - start_time

        num_batches += 1
        num_samples += x_batch.shape[0]
        # Keep the loss on device and move it to host once per epoch: calling
        # .item() inside the loop forces a full device sync every batch and
        # serialises the CPU/GPU pipeline.
        batch_loss_list.append(loss.detach())

        if (
            log_every
            and total_batches
            and num_batches % log_every == 0
            and num_batches < total_batches
        ):
            elapsed = time.perf_counter() - progress_start
            per_batch = elapsed / num_batches
            eta = per_batch * (total_batches - num_batches)
            print_log(
                f"  [{epoch_tag}] {num_batches}/{total_batches} "
                f"({100.0 * num_batches / total_batches:.1f}%)  "
                f"loss={loss.detach().item():.4f}  "
                f"{per_batch:.3f} s/batch  ETA {eta / 60.0:.1f} min",
                log=log,
            )

    scheduler.step()

    train_seconds = (
        _finish_cuda_events(cuda_event_pairs) if _is_cuda() else cpu_train_seconds
    )
    train_stats = _timing_stats(
        train_seconds,
        num_batches=num_batches,
        num_samples=num_samples,
    )

    epoch_loss = (
        torch.stack(batch_loss_list).mean().item()
        if batch_loss_list
        else float("nan")
    )
    return epoch_loss, train_stats



def train(
    model,
    trainset_loader,
    valset_loader,
    optimizer,
    scheduler,
    criterion,
    clip_grad=0,
    max_epochs=200,
    early_stop=10,
    verbose=1,
    plot=False,
    log=None,
    save=None,
    module_timing_every=1,
    module_timing_batches=3,
    log_every=50,
):
    model = model.to(DEVICE)

    print_log(
        f"Training starts: {len(trainset_loader)} train batches/epoch, "
        f"{len(valset_loader) if valset_loader is not None else 0} val batches, "
        f"max_epochs={max_epochs}, early_stop={early_stop}. "
        f"Progress is logged every {log_every} batches.",
        log=log,
    )

    wait = 0
    min_val_loss = np.inf

    train_loss_list = []
    val_loss_list = []
    train_time_stats = []
    val_forward_stats = []

    best_epoch = -1
    best_state_dict = copy.deepcopy(model.state_dict())

    for epoch in range(max_epochs):
        train_loss, epoch_train_stats = train_one_epoch(
            model,
            trainset_loader,
            optimizer,
            scheduler,
            criterion,
            clip_grad,
            log=log,
            log_every=log_every,
            epoch=epoch + 1,
        )
        train_loss_list.append(train_loss)
        train_time_stats.append(epoch_train_stats)

        val_loss, epoch_val_forward_stats = eval_model(
            model,
            valset_loader,
            criterion,
        )
        val_loss_list.append(val_loss)
        val_forward_stats.append(epoch_val_forward_stats)

        # Fine-grained module timing is a separate short validation pass.
        # Set module_timing_every=0 to disable it.
        if (
            module_timing_every
            and module_timing_every > 0
            and (epoch + 1) % module_timing_every == 0
        ):
            profile_module_times(
                model,
                valset_loader,
                max_batches=module_timing_batches,
                log=log,
                title=f"Epoch {epoch + 1} Module Timing",
            )

        if (epoch + 1) % verbose == 0:
            print_log(
                datetime.datetime.now(),
                "Epoch",
                epoch + 1,
                " \tTrain Loss = %.5f" % train_loss,
                "Val Loss = %.5f" % val_loss,
                "Train Compute = %.2f s" % epoch_train_stats["total_seconds"],
                "Val Forward = %.2f s" % epoch_val_forward_stats["total_seconds"],
                log=log,
            )

        if val_loss < min_val_loss:
            wait = 0
            min_val_loss = val_loss
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= early_stop:
                break

    avg_train_seconds = np.mean(
        [stats["total_seconds"] for stats in train_time_stats]
    )
    avg_train_ms_batch = np.mean(
        [stats["ms_per_batch"] for stats in train_time_stats]
    )
    avg_val_forward_seconds = np.mean(
        [stats["total_seconds"] for stats in val_forward_stats]
    )
    avg_val_forward_ms_batch = np.mean(
        [stats["ms_per_batch"] for stats in val_forward_stats]
    )
    avg_val_forward_ms_sample = np.mean(
        [stats["ms_per_sample"] for stats in val_forward_stats]
    )

    timing_summary = (
        "\n--------- Timing Summary ---------\n"
        "Average training compute time "
        "(forward + backward + optimizer): "
        f"{avg_train_seconds:.3f} s/epoch "
        f"({avg_train_ms_batch:.3f} ms/batch)\n"
        "Average validation pure-forward time "
        "(model(x) only): "
        f"{avg_val_forward_seconds:.3f} s/pass "
        f"({avg_val_forward_ms_batch:.3f} ms/batch, "
        f"{avg_val_forward_ms_sample:.3f} ms/sample)\n"
    )
    print_log(timing_summary, log=log)

    model.load_state_dict(best_state_dict)

    train_y, train_out, _ = predict(
        model,
        trainset_loader,
        measure_forward=False,
    )
    val_y, val_out, _ = predict(
        model,
        valset_loader,
        measure_forward=False,
    )

    train_rmse, train_mae, train_mape = RMSE_MAE_MAPE(train_y, train_out)
    val_rmse, val_mae, val_mape = RMSE_MAE_MAPE(val_y, val_out)

    out_str = f"Early stopping at epoch: {epoch + 1}\n"
    out_str += f"Best at epoch {best_epoch + 1}:\n"
    out_str += "Train Loss = %.5f\n" % train_loss_list[best_epoch]
    out_str += "Train RMSE = %.5f, MAE = %.5f, MAPE = %.5f\n" % (
        train_rmse,
        train_mae,
        train_mape,
    )
    out_str += "Val Loss = %.5f\n" % val_loss_list[best_epoch]
    out_str += "Val RMSE = %.5f, MAE = %.5f, MAPE = %.5f" % (
        val_rmse,
        val_mae,
        val_mape,
    )
    print_log(out_str, log=log)

    if plot:
        plt.plot(range(0, epoch + 1), train_loss_list, "-", label="Train Loss")
        plt.plot(range(0, epoch + 1), val_loss_list, "-", label="Val Loss")
        plt.title("Epoch-Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.show()

    if save:
        save = os.path.abspath(save)
        save_parent = os.path.dirname(save)

        os.makedirs(save_parent, exist_ok=True)

        torch.save(best_state_dict, save)

        print_log(
            f"Best model successfully saved to: {save}",
            log=log,
        )

    return model


@torch.inference_mode()
def test_model(model, testset_loader, dataset, log=None):
    """
    Report two distinct test-time measurements:

    1. Pure inference time:
       only model(x), measured with CUDA events on GPU.

    2. End-to-end test time:
       DataLoader iteration + device transfer + model forward
       + inverse transform + GPU-to-CPU transfer + NumPy stacking
       + all aggregate/per-step metric calculations.

    File saving and console/log printing are excluded from end-to-end time.
    """
    model.eval()
    print_log("--------- Test ---------", log=log)

    warmup_model(model, testset_loader, warmup_steps=3)

    profile_module_times(
        model,
        testset_loader,
        max_batches=10,
        log=log,
        title="Test Module Timing",
    )

    # ---- C-series diagnostics: report replaced modules ----
    prior_mode = getattr(model, "time_prior_mode", None)
    if prior_mode == "inside":
        print_log(
            "[Prior] time_prior is a sub-module of bis4d: ablating the cross "
            "layer removes the prior with it.",
            log=log,
        )
    elif prior_mode == "outside":
        print_log(
            "[Prior] time_prior applied outside the cross layer (legacy layout).",
            log=log,
        )
    elif prior_mode == "none":
        print_log("[Prior] time_prior disabled.", log=log)
    if getattr(model, "no_flow_temporal", False):
        print_log("[C1] Flow temporal encoder replaced with identity.", log=log)
    if getattr(model, "no_speed_temporal", False):
        print_log("[C2] Speed temporal encoder replaced with identity.", log=log)
    if getattr(model, "no_flow_spatial", False):
        print_log("[C3] Flow spatial stack replaced with identity.", log=log)
    if getattr(model, "no_speed_spatial", False):
        print_log("[C4] Speed spatial stack replaced with identity.", log=log)
    if getattr(model, "cross_only_s2f", False):
        print_log("[C5] Flow->speed cross layer replaced with identity.", log=log)
    if getattr(model, "cross_only_f2s", False):
        print_log("[C6] Speed->flow cross layer replaced with identity.", log=log)
    if getattr(model, "cross2_d_state", None) is not None:
        print_log(
            f"[C7] inter2 d_state set to {model.cross2_d_state}.", log=log
        )
    if getattr(model, "s4_dt_scales_speed", None) is not None:
        print_log(
            f"[SpeedScales] speed dt_scales = {model.s4_dt_scales_speed}.",
            log=log,
        )

    if _is_cuda():
        torch.cuda.synchronize()
    e2e_start = time.perf_counter()

    y_true, y_pred, pure_forward_stats = predict(
        model,
        testset_loader,
        measure_forward=True,
    )

    rmse_all1, mae_all1, mape_all1 = RMSE_MAE_MAPE(
        y_true[:, :, :, 0],
        y_pred[:, :, :, 0],
    )
    out_str1 = "Flow All Steps RMSE = %.5f, MAE = %.5f, MAPE = %.5f\n" % (
        rmse_all1,
        mae_all1,
        mape_all1,
    )

    rmse_all2, mae_all2, mape_all2 = RMSE_MAE_MAPE(
        y_true[:, :, :, 1],
        y_pred[:, :, :, 1],
    )
    out_str2 = "Speed All Steps RMSE = %.5f, MAE = %.5f, MAPE = %.5f\n" % (
        rmse_all2,
        mae_all2,
        mape_all2,
    )

    out_steps = y_pred.shape[1]

    for i in range(out_steps):
        rmse, mae, mape = RMSE_MAE_MAPE(
            y_true[:, i, :, 0],
            y_pred[:, i, :, 0],
        )
        out_str1 += "Flow Step %d RMSE = %.5f, MAE = %.5f, MAPE = %.5f\n" % (
            i + 1,
            rmse,
            mae,
            mape,
        )

    for i in range(out_steps):
        rmse, mae, mape = RMSE_MAE_MAPE(
            y_true[:, i, :, 1],
            y_pred[:, i, :, 1],
        )
        out_str2 += "Speed Step %d RMSE = %.5f, MAE = %.5f, MAPE = %.5f\n" % (
            i + 1,
            rmse,
            mae,
            mape,
        )

    if _is_cuda():
        torch.cuda.synchronize()
    e2e_seconds = time.perf_counter() - e2e_start

    print_log(out_str1, log=log, end="")
    print_log(out_str2, log=log, end="")

    timing_str = (
        "\n--------- Test Timing ---------\n"
        "Pure inference time (model(x) only): "
        f"{pure_forward_stats['total_seconds']:.3f} s total, "
        f"{pure_forward_stats['ms_per_batch']:.3f} ms/batch, "
        f"{pure_forward_stats['ms_per_sample']:.3f} ms/sample\n"
        "End-to-end test time "
        "(data loading + transfer + forward + inverse transform "
        "+ CPU conversion + metrics): "
        f"{e2e_seconds:.3f} s\n"
    )
    print_log(timing_str, log=log)

    date = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    np.save("./{}_true.npy".format(dataset + date), y_true)
    np.save("./{}_pred.npy".format(dataset + date), y_pred)


if __name__ == "__main__":
    # -------------------------- set running environment ------------------------- #

    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dataset", type=str, default="pems08")
    # parser.add_argument("-d", "--dataset", type=str, default="Manchester")
    parser.add_argument("-g", "--gpu_num", type=int, default=0)
    parser.add_argument(
        "--cross_type",
        type=str,
        default=None,
        choices=["attention", "mambaml", "bis4d", "xmod"],
        help="Cross-task interaction module; overrides the yaml config.",
    )
    parser.add_argument(
        "--bis4d_mode",
        type=str,
        default=None,
        choices=["full", "uni", "nogate", "nocross"],
        help="CrossTaskBiS4DLayer ablation mode; overrides the yaml config.",
    )
    parser.add_argument(
        "--time_prior_mode",
        type=str,
        default=None,
        choices=["auto", "inside", "outside", "none"],
        help=(
            "Where the time-of-day prior lives. 'auto' folds it into the "
            "bis4d cross layer (inside) and keeps it model-level for other "
            "cross types; 'inside' makes bis4d+prior one ablatable module; "
            "'outside' reproduces checkpoints saved before the merge; "
            "'none' removes the prior."
        ),
    )
    parser.add_argument(
        "--max_epochs", type=int, default=None, help="Override cfg max_epochs."
    )
    parser.add_argument(
        "--early_stop", type=int, default=None, help="Override cfg early_stop."
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Override cfg batch_size (PEMSBAY needs a smaller batch than PEMS08).",
    )
    parser.add_argument(
        "--limit_batches",
        type=int,
        default=None,
        help=(
            "Only run the first N batches of every split. Intended for a quick "
            "end-to-end smoke test; the resulting metrics are meaningless."
        ),
    )
    parser.add_argument(
        "--log_every",
        type=int,
        default=None,
        help="Print a progress line every N train batches (0 disables).",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Fixed random seed for fair comparison."
    )
    parser.add_argument(
        "--in_steps",
        type=int,
        default=None,
        help="Override cfg in_steps (input window length) for scaling experiments.",
    )
    # ---- C-series switches (task-specific ablations) ----
    parser.add_argument(
        "--no_flow_temporal", action="store_true",
        help="C1: replace the flow MS-S4 temporal encoder with identity.",
    )
    parser.add_argument(
        "--no_speed_temporal", action="store_true",
        help="C2: replace the speed MS-S4 temporal encoder with identity.",
    )
    parser.add_argument(
        "--no_flow_spatial", action="store_true",
        help="C3: replace the flow GALiT spatial stack with identity.",
    )
    parser.add_argument(
        "--no_speed_spatial", action="store_true",
        help="C4: replace the speed GALiT spatial stack with identity.",
    )
    parser.add_argument(
        "--cross_only_s2f", action="store_true",
        help="C5: keep only the speed->flow cross layer (inter1).",
    )
    parser.add_argument(
        "--cross_only_f2s", action="store_true",
        help="C6: keep only the flow->speed cross layer (inter2).",
    )
    parser.add_argument(
        "--cross2_d_state", type=int, default=None,
        help="C7: d_state for inter2 (asymmetric cross capacity).",
    )
    parser.add_argument(
        "--speed_dt_scales", type=str, default=None,
        help="Comma-separated dt_scales for the speed MS-S4 encoder, e.g. '2,4,8'.",
    )
    args = parser.parse_args()

    seed_everything(args.seed)
    set_cpu_num(1)
    GPU_ID = args.gpu_num
    os.environ["CUDA_VISIBLE_DEVICES"] = f"{GPU_ID}"
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    dataset = args.dataset
    dataset = dataset.upper()
    data_path = f"../data/{dataset}"
    model_name = "MSNete_S4"

    # 优先在当前模块同目录下查找 model_name.yaml，再回退到当前工作目录
    here = os.path.dirname(__file__)
    candidate_paths = [
        os.path.join(here, f"{model_name}.yaml"),
        os.path.join(os.getcwd(), f"{model_name}.yaml"),
    ]
    config_path = None
    for p in candidate_paths:
        if os.path.exists(p):
            config_path = p
            break
    if config_path is None:
        raise FileNotFoundError(f"Cannot find config file {model_name}.yaml. Tried: {candidate_paths}")
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    cfg = cfg[dataset]

    # CLI overrides for cross-module comparison runs.
    if args.cross_type:
        cfg["model_args"]["cross_type"] = args.cross_type
    if args.bis4d_mode:
        if cfg["model_args"].get("cross_type", args.cross_type) != "bis4d":
            raise ValueError("--bis4d_mode requires --cross_type bis4d")
        cfg["model_args"]["bis4d_mode"] = args.bis4d_mode
    if args.time_prior_mode:
        cfg["model_args"]["time_prior_mode"] = args.time_prior_mode
    if args.max_epochs:
        cfg["max_epochs"] = args.max_epochs
    if args.early_stop:
        cfg["early_stop"] = args.early_stop
    if args.batch_size:
        cfg["batch_size"] = args.batch_size
    if args.log_every is not None:
        cfg["log_every"] = args.log_every
    if args.in_steps:
        cfg["in_steps"] = args.in_steps
        cfg["model_args"]["in_steps"] = args.in_steps
    # ---- C-series overrides (flag -> model_args, default OFF = B0) ----
    if args.no_flow_temporal:
        cfg["model_args"]["no_flow_temporal"] = True
    if args.no_speed_temporal:
        cfg["model_args"]["no_speed_temporal"] = True
    if args.no_flow_spatial:
        cfg["model_args"]["no_flow_spatial"] = True
    if args.no_speed_spatial:
        cfg["model_args"]["no_speed_spatial"] = True
    if args.cross_only_s2f:
        cfg["model_args"]["cross_only_s2f"] = True
    if args.cross_only_f2s:
        cfg["model_args"]["cross_only_f2s"] = True
    if args.cross2_d_state is not None:
        cfg["model_args"]["cross2_d_state"] = args.cross2_d_state
    if args.speed_dt_scales:
        cfg["model_args"]["s4_dt_scales_speed"] = [
            float(s) for s in args.speed_dt_scales.split(",")
        ]
    cross_type = cfg["model_args"].get("cross_type", "attention")
    model_name = (
        "MSNete_S4" if cross_type == "attention" else f"MSNete_S4-{cross_type}"
    )
    bis4d_mode = cfg["model_args"].get("bis4d_mode")
    if cross_type == "bis4d" and bis4d_mode and bis4d_mode != "nogate":
        model_name = f"{model_name}-{bis4d_mode}"
    # ---- time-prior placement suffix ----
    # "inside" is the default for bis4d, so it keeps the legacy run name;
    # only the two deviating layouts get a suffix.
    prior_mode = cfg["model_args"].get("time_prior_mode")
    prior_tag = {"outside": "priorout", "none": "priornone"}
    if prior_mode in prior_tag:
        model_name = f"{model_name}-{prior_tag[prior_mode]}"
    # ---- C-series name suffixes ----
    if cfg["model_args"].get("no_flow_temporal"):
        model_name = f"{model_name}-c1noflowtemp"
    if cfg["model_args"].get("no_speed_temporal"):
        model_name = f"{model_name}-c2nospdtemp"
    if cfg["model_args"].get("no_flow_spatial"):
        model_name = f"{model_name}-c3noflowspat"
    if cfg["model_args"].get("no_speed_spatial"):
        model_name = f"{model_name}-c4nospdspat"
    if cfg["model_args"].get("cross_only_s2f"):
        model_name = f"{model_name}-c5onlys2f"
    if cfg["model_args"].get("cross_only_f2s"):
        model_name = f"{model_name}-c6onlyf2s"
    if cfg["model_args"].get("cross2_d_state") is not None:
        model_name = (
            f"{model_name}-c7cross2ds{cfg['model_args']['cross2_d_state']}"
        )
    if args.speed_dt_scales:
        model_name = f"{model_name}-speeddt{args.speed_dt_scales.replace(',', '')}"
    if args.in_steps:
        model_name = f"{model_name}-T{args.in_steps}"

    # -------------------------------- load model -------------------------------- #

    model = TMTLSTformer(**cfg["model_args"])

    # ------------------------------- make log file ------------------------------ #

    now = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    model_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(model_dir)

    log_path = os.path.join(project_root, "logs")
    os.makedirs(log_path, exist_ok=True)

    log_file = os.path.join(
        log_path,
        f"{model_name}-{dataset}-{now}.log",
    )

    log = open(log_file, "a", encoding="utf-8")
    log.seek(0)
    log.truncate()

    # ------------------------------- environment -------------------------------- #

    print_log(
        f"[env] torch {torch.__version__} | cuda {torch.version.cuda} | "
        f"device {DEVICE} | amp {AMP_ENABLED}",
        log=log,
    )

    # ------------------------------- load dataset ------------------------------- #

    print_log(dataset, log=log)
    (
        trainset_loader,
        valset_loader,
        testset_loader,
        SCALER1, SCALER2
    ) = get_dataloaders_from_index_data(
        dataset,
        steps_per_day=cfg.get("model_args")["steps_per_day"],
        val_ratio=cfg.get("val_size"),
        test_ratio=cfg.get("val_size"),
        lag=cfg.get("in_steps"),
        horizon=cfg.get("out_steps"),
        tod=cfg.get("time_of_day"),
        dow=cfg.get("day_of_week"),
        batch_size=cfg.get("batch_size", 64),
        log=log,
    )
    if args.limit_batches:
        trainset_loader = _LimitedLoader(trainset_loader, args.limit_batches)
        if valset_loader is not None:
            valset_loader = _LimitedLoader(valset_loader, args.limit_batches)
        testset_loader = _LimitedLoader(testset_loader, args.limit_batches)
        print_log(
            f"[smoke] --limit_batches={args.limit_batches}: every split truncated "
            f"to {args.limit_batches} batches. Metrics are not comparable.",
            log=log,
        )
    print_log(log=log)

    # --------------------------- set model saving path -------------------------- #

    # train_MSNete.py所在目录：SFFSNet/model
    model_dir = os.path.dirname(os.path.abspath(__file__))

    # 项目根目录：SFFSNet
    project_root = os.path.dirname(model_dir)

    # 固定保存到：SFFSNet/saved_models
    save_path = os.path.join(project_root, "saved_models")
    os.makedirs(save_path, exist_ok=True)

    save = os.path.join(
        save_path,
        f"{model_name}-{dataset}-{now}.pt",
    )

    print_log(f"Model save path: {save}", log=log)

    # ---------------------- set loss, optimizer, scheduler ---------------------- #

    if dataset in ("PEMS08", "MANCHESTER", "PEMS04", "PEMSBAY"):
        criterion = nn.HuberLoss()
    else:
        raise ValueError("Unsupported dataset.")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=cfg.get("weight_decay", 0),
        eps=cfg.get("eps", 1e-8),
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=cfg["milestones"],
        gamma=cfg.get("lr_decay_rate", 0.1),
        
    )

    # --------------------------- print model structure -------------------------- #

    print_log("---------", model_name, "---------", log=log)
    print_log(
        json.dumps(cfg, ensure_ascii=False, indent=4, cls=CustomJSONEncoder), log=log
    )
    print_log(
        summary(
            model,
            [
                cfg["batch_size"],
                cfg["in_steps"],
                cfg["num_nodes"],
                next(iter(trainset_loader))[0].shape[-1],
            ],
            verbose=0,  # avoid print twice
        ),
        log=log,
    )


    # **添加 FLOPs 计算**
    with torch.cuda.device(0):  # 如果使用 GPU
        flops, params = get_model_complexity_info(
            model,
            input_res=(cfg["in_steps"], cfg["num_nodes"], 4),
            as_strings=True,
            print_per_layer_stat=False,
            verbose=False
        )

    # 打印 FLOPs 和参数数量
    print_log(f"[FLOPs] {flops}", log=log)
    print_log(f"[Params] {params}", log=log)


    # --------------------------- train and test model --------------------------- #

    print_log(f"Loss: {criterion._get_name()}", log=log)
    print_log(log=log)

    model = train(
        model,
        trainset_loader,
        valset_loader,
        optimizer,
        scheduler,
        criterion,
        clip_grad=cfg.get("clip_grad"),
        max_epochs=cfg.get("max_epochs", 100),
        early_stop=cfg.get("early_stop", 15),
        verbose=1,
        log=log,
        save=save,
        module_timing_every=cfg.get("module_timing_every", 1),
        module_timing_batches=cfg.get("module_timing_batches", 3),
        log_every=cfg.get("log_every", 50),
    )

    print_log(f"Saved Model: {save}", log=log)

    test_model(model, testset_loader, dataset, log=log)

    log.close()
    # os.system("/usr/bin/shutdown")  # 加上之后自动服务器自动关机