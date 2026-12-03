"""TMTLSTformer with an MS-Mamba-style multi-scale S4 temporal encoder.

This file is self-contained except for PyTorch.

Temporal multi-scale design
---------------------------
Each task owns one ``MSS4TemporalLayer``. Every layer contains three independent
S4 branches by default. All branches receive the same sequence, but each branch
uses a differently scaled SSM step-size initialization range:

    scale 1: [dt_min,     dt_max]
    scale 2: [2*dt_min,   2*dt_max]
    scale 4: [4*dt_min,   4*dt_max]

The three shape-preserving outputs are fused by an equal arithmetic mean, then
processed by residual connections, LayerNorm and an FFN. This mirrors the
parallel multi-scale construction used by MS-Mamba while replacing every Mamba
branch with S4.

S4 backend
-----------
``s4_backend='auto'`` first tries the project's ``model.S4.S4Block``. If that
module cannot be imported (for example, because SciPy or PyTorch Lightning is
missing), the code automatically uses the included pure-PyTorch S4D block.
Set ``s4_backend='project'`` to require the project implementation, or
``s4_backend='local_s4d'`` to always use the included implementation.

Time-of-day prior placement
---------------------------
``time_prior_mode`` controls where the learnable per-slot fusion weight lives:

- ``auto`` (default): ``inside`` for ``cross_type='bis4d'``, ``outside`` for
  every other cross-task implementation.
- ``inside``: the weight is a parameter of ``CrossTaskBiS4DLayer`` and the
  blend happens at the end of that layer, so the cross-task path and its
  time-of-day gating are ablated as one module (replacing the layer with
  ``_IdentityCrossLayer`` removes both).
- ``outside``: legacy layout, the fusion runs in ``TMTLSTformer.forward``
  and ``TMTLSTformer.time_prior`` keeps the ``(steps_per_day, 2, 2)`` matrix
  (needed to load checkpoints saved before the merge).
- ``none``: no time prior, the cross layer output is used as-is.

``inside`` and ``outside`` are numerically identical when their parameters
match; ``__main__`` asserts this.

Fine-grained timers
-------------------
The model exposes ``set_timing``, ``reset_timers``, ``get_timers`` and
``get_timer_calls`` and is compatible with the profiling functions previously
used in ``train_MSNete_S4.py``. Timing is disabled by default because accurate
CUDA event timing introduces synchronization overhead.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Optional project S4 backend
# =============================================================================

_PROJECT_S4_BLOCK = None
_PROJECT_S4_IMPORT_ERROR: Optional[BaseException] = None

try:
    from model.S4 import S4Block as _PROJECT_S4_BLOCK  # type: ignore
except (ImportError, ModuleNotFoundError) as exc:
    # The local S4D fallback below removes the SciPy / Lightning dependency.
    _PROJECT_S4_IMPORT_ERROR = exc

# 9-13 运行时 model.S4 不可用，强制使用本地 S4D 后端（与日志参数表匹配）。
# 若导入成功也会在此覆盖回 None，确保复现一致性。
_PROJECT_S4_BLOCK = None

# Optional CUDA selective-scan kernel for the cross-task Mamba layers. When
# unavailable (for example CPU-only environments), a pure-PyTorch recurrence
# with identical semantics is used instead.
try:
    from mamba_ssm.ops.selective_scan_interface import (
        selective_scan_fn as _SELECTIVE_SCAN_FN,
    )
except (ImportError, ModuleNotFoundError):
    _SELECTIVE_SCAN_FN = None


# =============================================================================
# Timing helpers
# =============================================================================

TimerHandle = Optional[Tuple[Any, ...]]


def _start_timer(enabled: bool, reference: torch.Tensor) -> TimerHandle:
    if not enabled:
        return None

    if torch.is_tensor(reference) and reference.is_cuda:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        return ("cuda", start, end, reference.device)

    return ("cpu", time.perf_counter())


def _stop_timer(handle: TimerHandle) -> float:
    """Stop a timer and return elapsed milliseconds."""
    if handle is None:
        return 0.0

    if handle[0] == "cuda":
        _, start, end, device = handle
        end.record()
        torch.cuda.synchronize(device=device)
        return float(start.elapsed_time(end))

    _, start_time = handle
    return float((time.perf_counter() - start_time) * 1000.0)


# =============================================================================
# Pure-PyTorch diagonal S4 implementation
# =============================================================================

class S4DKernel(nn.Module):
    """Diagonal S4 convolution kernel.

    This is a compact S4D parameterization. It represents a stable diagonal
    continuous-time state matrix A and discretizes it with a trainable per-
    channel step size Delta. The convolution kernel is generated for the input
    sequence length and applied by FFT in ``LocalS4DBlock``.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        dt_min: float = 1e-3,
        dt_max: float = 1e-1,
    ):
        super().__init__()

        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if d_state < 2 or d_state % 2 != 0:
            raise ValueError(
                f"local S4D requires an even d_state >= 2, got {d_state}"
            )
        if not (0.0 < dt_min < dt_max):
            raise ValueError(
                f"require 0 < dt_min < dt_max, got {dt_min}, {dt_max}"
            )

        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.n_complex = self.d_state // 2

        # Log-uniform Delta initialization, independently for every channel.
        log_dt = torch.empty(self.d_model).uniform_(
            math.log(dt_min), math.log(dt_max)
        )
        self.log_dt = nn.Parameter(log_dt)

        # Stable diagonal A = -exp(log_A_real) + i*A_imag.
        self.log_A_real = nn.Parameter(
            torch.full((self.d_model, self.n_complex), math.log(0.5))
        )

        frequencies = math.pi * torch.arange(
            self.n_complex, dtype=torch.float32
        )
        self.A_imag = nn.Parameter(
            frequencies.unsqueeze(0).repeat(self.d_model, 1)
        )

        # Complex output projection C stored as real/imaginary pairs so it is a
        # standard real-valued parameter for optimizers and checkpoints.
        c = torch.randn(self.d_model, self.n_complex, 2) / math.sqrt(
            self.n_complex
        )
        self.C = nn.Parameter(c)

    def forward(
        self,
        length: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if length <= 0:
            raise ValueError(f"length must be positive, got {length}")

        # Kernel construction is intentionally FP32/complex64 for numerical
        # stability, including when the surrounding model uses AMP FP16.
        log_dt = self.log_dt.float().to(device=device)
        log_A_real = self.log_A_real.float().to(device=device)
        A_imag = self.A_imag.float().to(device=device)
        C = torch.view_as_complex(self.C.float().contiguous()).to(device=device)

        dt = torch.exp(log_dt)  # (H,)
        A = -torch.exp(log_A_real) + 1j * A_imag  # (H, N/2)
        dtA = dt[:, None] * A

        # Zero-order hold discretization folds (exp(dt A)-1)/A into C.
        #
        # ``torch.expm1`` has no CUDA kernel for complex dtypes (it only exists
        # on CPU), so expm1 is evaluated on the real and imaginary parts:
        #
        #   expm1(x + iy) = [expm1(x) cos y - 2 sin^2(y/2)] + i [exp(x) sin y]
        #
        # The ``-2 sin^2(y/2)`` form avoids the cancellation that ``cos y - 1``
        # would suffer for small y. This matches complex expm1 to float32
        # precision and behaves identically on CPU and CUDA.
        a_real = dtA.real
        a_imag = dtA.imag
        half_imag = 0.5 * a_imag
        expm1_real = (
            torch.expm1(a_real) * torch.cos(a_imag)
            - 2.0 * torch.sin(half_imag) ** 2
        )
        expm1_imag = torch.exp(a_real) * torch.sin(a_imag)
        C_bar = C * torch.complex(expm1_real, expm1_imag) / A

        positions = torch.arange(length, device=device, dtype=torch.float32)
        exponentials = torch.exp(dtA.unsqueeze(-1) * positions)  # H,N,L
        kernel = 2.0 * torch.einsum("hn,hnl->hl", C_bar, exponentials).real
        return kernel.to(dtype=dtype)


class LocalS4DBlock(nn.Module):
    """Shape-preserving S4D block for ``(batch, length, channels)`` input."""

    def __init__(
        self,
        d_model: int,
        dropout: float = 0.0,
        transposed: bool = False,
        d_state: int = 64,
        dt_min: float = 1e-3,
        dt_max: float = 1e-1,
        **_: Any,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.transposed = bool(transposed)

        self.kernel = S4DKernel(
            d_model=d_model,
            d_state=d_state,
            dt_min=dt_min,
            dt_max=dt_max,
        )
        self.D = nn.Parameter(torch.ones(d_model))
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.output_linear = nn.Conv1d(d_model, d_model, kernel_size=1)

    def forward(self, u: torch.Tensor, **_: Any):
        if u.ndim != 3:
            raise ValueError(
                f"S4 input must have shape (B,L,D) or (B,D,L), got {u.shape}"
            )

        if not self.transposed:
            u = u.transpose(-1, -2)  # (B,D,L)

        if u.shape[-2] != self.d_model:
            raise ValueError(
                f"expected channel dimension {self.d_model}, got {u.shape[-2]}"
            )

        original_dtype = u.dtype
        # CUDA half FFT has length restrictions. Compute FFT convolution in
        # FP32 and cast back so arbitrary traffic sequence lengths are valid.
        u_fft_input = u.float() if u.dtype in (torch.float16, torch.bfloat16) else u
        length = u_fft_input.shape[-1]

        kernel = self.kernel(
            length,
            device=u_fft_input.device,
            dtype=u_fft_input.dtype,
        )

        fft_length = 2 * length
        k_f = torch.fft.rfft(kernel, n=fft_length)
        u_f = torch.fft.rfft(u_fft_input, n=fft_length)
        y = torch.fft.irfft(u_f * k_f.unsqueeze(0), n=fft_length)[..., :length]
        y = y + u_fft_input * self.D.float()[None, :, None]

        y = self.activation(y)
        y = self.dropout(y)
        y = self.output_linear(y)
        y = y.to(dtype=original_dtype)

        if not self.transposed:
            y = y.transpose(-1, -2)  # (B,L,D)
        return y, None


class S4Branch(nn.Module):
    """Backend-neutral S4 branch used by one temporal scale."""

    def __init__(
        self,
        d_model: int,
        dropout: float,
        d_state: int,
        mode: str,
        dt_min: float,
        dt_max: float,
        backend: str = "auto",
    ):
        super().__init__()

        backend = backend.lower()
        if backend not in {"auto", "project", "local_s4d"}:
            raise ValueError(
                "s4_backend must be one of: auto, project, local_s4d; "
                f"got {backend!r}"
            )

        use_project = backend == "project" or (
            backend == "auto" and _PROJECT_S4_BLOCK is not None
        )

        if use_project:
            if _PROJECT_S4_BLOCK is None:
                raise ImportError(
                    "s4_backend='project' was requested, but model.S4.S4Block "
                    "could not be imported. Original error: "
                    f"{_PROJECT_S4_IMPORT_ERROR!r}"
                )
            self.backend_name = "project"
            self.block = _PROJECT_S4_BLOCK(
                d_model=d_model,
                dropout=dropout,
                transposed=False,
                mode=mode,
                d_state=d_state,
                dt_min=dt_min,
                dt_max=dt_max,
            )
        else:
            if mode.lower() != "s4d":
                raise ValueError(
                    "The included local backend implements mode='s4d'. "
                    f"Received mode={mode!r}. Install project S4 dependencies "
                    "or set s4_mode='s4d'."
                )
            self.backend_name = "local_s4d"
            self.block = LocalS4DBlock(
                d_model=d_model,
                dropout=dropout,
                transposed=False,
                d_state=d_state,
                dt_min=dt_min,
                dt_max=dt_max,
            )

    @staticmethod
    def _extract_output(result: Any) -> torch.Tensor:
        if isinstance(result, tuple):
            if not result:
                raise RuntimeError("S4 block returned an empty tuple")
            result = result[0]
        if not torch.is_tensor(result):
            raise TypeError(f"S4 block must return a Tensor, got {type(result)!r}")
        return result

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._extract_output(self.block(x))


# =============================================================================
# MS-Mamba-style multi-scale S4 temporal layer
# =============================================================================

class MSS4TemporalLayer(nn.Module):
    """Parallel multi-scale S4 temporal encoder.

    Input/output:
        ``(B, T, N, D) -> (B, T, N, D)``

    The implementation follows the MS-Mamba temporal multi-scale pattern:

    * identical input sequence for every scale;
    * independent state-space parameters for every branch;
    * scale-specific Delta initialization ranges;
    * no temporal pooling or sequence-length change;
    * parallel outputs fused after all branches;
    * residual + normalization + FFN after scale fusion.
    """

    def __init__(
        self,
        hidden_dim: int,
        dropout: float = 0.0,
        d_state: int = 64,
        mode: str = "s4d",
        dt_min: float = 1e-3,
        dt_max: float = 1e-1,
        dt_scales: Sequence[float] = (1.0, 2.0, 4.0),
        learnable_scale_weights: bool = False,
        feed_forward_dim: int = 256,
        s4_backend: str = "auto",
        enable_timing: bool = False,
    ):
        super().__init__()

        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        if d_state <= 0:
            raise ValueError(f"d_state must be positive, got {d_state}")
        if not dt_scales:
            raise ValueError("dt_scales must contain at least one scale")
        if any(float(scale) <= 0.0 for scale in dt_scales):
            raise ValueError(f"all dt_scales must be positive, got {dt_scales}")
        if not (0.0 < dt_min < dt_max):
            raise ValueError(
                f"require 0 < dt_min < dt_max, got {dt_min}, {dt_max}"
            )

        self.hidden_dim = int(hidden_dim)
        self.d_state = int(d_state)
        self.mode = mode
        self.dt_min = float(dt_min)
        self.dt_max = float(dt_max)
        self.dt_scales = tuple(float(scale) for scale in dt_scales)
        self.learnable_scale_weights = bool(learnable_scale_weights)
        self.s4_backend = s4_backend
        self.enable_timing = bool(enable_timing)

        self.s4_branches = nn.ModuleList(
            [
                S4Branch(
                    d_model=self.hidden_dim,
                    dropout=dropout,
                    d_state=self.d_state,
                    mode=self.mode,
                    dt_min=self.dt_min * scale,
                    dt_max=self.dt_max * scale,
                    backend=self.s4_backend,
                )
                for scale in self.dt_scales
            ]
        )

        if self.learnable_scale_weights:
            self.scale_logits = nn.Parameter(torch.zeros(len(self.dt_scales)))
        else:
            self.register_parameter("scale_logits", None)

        self.ffn = nn.Sequential(
            nn.Linear(self.hidden_dim, feed_forward_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feed_forward_dim, self.hidden_dim),
        )
        self.ln1 = nn.LayerNorm(self.hidden_dim)
        self.ln2 = nn.LayerNorm(self.hidden_dim)
        self.dropout = nn.Dropout(dropout)

        self.reset_timers()

    @property
    def num_scales(self) -> int:
        return len(self.s4_branches)

    @property
    def backend_names(self) -> Tuple[str, ...]:
        return tuple(branch.backend_name for branch in self.s4_branches)

    def reset_timers(self) -> None:
        self.timer_ms_s4 = 0.0
        self.timer_s4_scales = [0.0 for _ in self.dt_scales]
        self.timer_scale_fusion = 0.0
        self.timer_ms_s4_ffn = 0.0
        self.timer_ms_s4_calls = 0
        self.timer_s4_scale_calls = [0 for _ in self.dt_scales]

    def _fuse_scales(self, outputs: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(outputs) != len(self.s4_branches):
            raise RuntimeError("S4 scale-output count mismatch")

        # Equal arithmetic mean is the direct counterpart of the default
        # MS-Mamba scale fusion and does not add trainable fusion parameters.
        if self.scale_logits is None:
            fused = outputs[0]
            for output in outputs[1:]:
                fused = fused + output
            return fused / float(len(outputs))

        stacked = torch.stack(tuple(outputs), dim=0)
        weights = torch.softmax(self.scale_logits, dim=0).to(
            device=stacked.device,
            dtype=stacked.dtype,
        )
        view_shape = (len(outputs),) + (1,) * (stacked.ndim - 1)
        return (stacked * weights.view(view_shape)).sum(dim=0)

    def forward(self, x: torch.Tensor, dim: int = 1) -> torch.Tensor:
        total_timer = _start_timer(self.enable_timing, x)

        if x.ndim != 4:
            raise ValueError(f"expected (B,T,N,D), got {tuple(x.shape)}")

        x_bn = x.transpose(dim, -2)
        B, N, T, D = x_bn.shape
        if D != self.hidden_dim:
            raise ValueError(
                f"expected hidden_dim={self.hidden_dim}, got last dimension {D}"
            )

        x_seq = x_bn.reshape(B * N, T, D)
        scale_outputs = []

        for index, branch in enumerate(self.s4_branches):
            timer = _start_timer(self.enable_timing, x_seq)
            y_scale = branch(x_seq)
            self.timer_s4_scales[index] += _stop_timer(timer)
            if self.enable_timing:
                self.timer_s4_scale_calls[index] += 1

            if y_scale.shape != x_seq.shape:
                raise RuntimeError(
                    "Every S4 scale must preserve the temporal shape. "
                    f"Expected {tuple(x_seq.shape)}, got {tuple(y_scale.shape)}"
                )
            scale_outputs.append(y_scale)

        timer = _start_timer(self.enable_timing, x_seq)
        y = self._fuse_scales(scale_outputs)
        self.timer_scale_fusion += _stop_timer(timer)

        timer = _start_timer(self.enable_timing, y)
        y = self.dropout(y)
        y = self.ln1(x_seq + y)
        z = self.ffn(y)
        z = self.dropout(z)
        z = self.ln2(y + z)
        self.timer_ms_s4_ffn += _stop_timer(timer)

        z = z.reshape(B, N, T, D).transpose(dim, -2)

        self.timer_ms_s4 += _stop_timer(total_timer)
        if self.enable_timing:
            self.timer_ms_s4_calls += 1
        return z


# =============================================================================
# Attention and spatial blocks
# =============================================================================

class AttentionLayer(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 8,
        enable_timing: bool = False,
    ):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}"
            )

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.enable_timing = enable_timing

        self.W_Q = nn.Linear(hidden_dim, hidden_dim)
        self.W_K = nn.Linear(hidden_dim, hidden_dim)
        self.W_V = nn.Linear(hidden_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, hidden_dim)
        self.reset_timers()

    def reset_timers(self) -> None:
        self.timer_attn = 0.0
        self.timer_attn_calls = 0

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        timer = _start_timer(self.enable_timing, query)

        batch_size = query.shape[0]
        query = self.W_Q(query)
        key = self.W_K(key)
        value = self.W_V(value)

        query = torch.cat(torch.split(query, self.head_dim, dim=-1), dim=0)
        key = torch.cat(torch.split(key, self.head_dim, dim=-1), dim=0)
        value = torch.cat(torch.split(value, self.head_dim, dim=-1), dim=0)

        score = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(
            self.head_dim
        )
        score = torch.softmax(score, dim=-1)
        out = torch.matmul(score, value)
        out = torch.cat(torch.split(out, batch_size, dim=0), dim=-1)
        out = self.fc(out)

        self.timer_attn += _stop_timer(timer)
        if self.enable_timing:
            self.timer_attn_calls += 1
        return out


def rowwise_l2_norm(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / x.norm(p=2, dim=-1, keepdim=True).clamp_min(eps)


class GALiTSpatialLayer(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 8,
        attn_type: str = "cos",
        alpha: float = 0.1,
        use_pullback: bool = True,
        enable_timing: bool = False,
    ):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}"
            )

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.attn_type = attn_type
        self.alpha = alpha
        self.use_pullback = use_pullback
        self.enable_timing = enable_timing

        self.W_V = nn.Linear(hidden_dim, hidden_dim)

        self.W_Q = None
        self.W_K = None
        self.w = None
        self.W_M = None

        if attn_type == "w-cos":
            self.w = nn.Parameter(torch.ones(hidden_dim))
        elif attn_type == "m-cos":
            self.W_M = nn.Linear(hidden_dim, hidden_dim, bias=True)
        elif attn_type == "qk-cos":
            self.W_Q = nn.Linear(hidden_dim, hidden_dim, bias=True)
            self.W_K = nn.Linear(hidden_dim, hidden_dim, bias=True)
        elif attn_type != "cos":
            raise ValueError(f"Unknown attn_type: {attn_type}")

        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.reset_timers()

    def reset_timers(self) -> None:
        self.timer_spatial_attn = 0.0
        self.timer_spatial_attn_calls = 0

    def _make_qk(self, z: torch.Tensor):
        if self.attn_type == "cos":
            return z, z
        if self.attn_type == "w-cos":
            assert self.w is not None
            return z * self.w, z * self.w
        if self.attn_type == "m-cos":
            assert self.W_M is not None
            q = self.W_M(z)
            return q, q
        if self.attn_type == "qk-cos":
            assert self.W_Q is not None and self.W_K is not None
            return self.W_Q(z), self.W_K(z)
        raise RuntimeError("unreachable")

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        z_hat0: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del key  # self-attention construction uses query for Q/K.
        timer = _start_timer(self.enable_timing, query)

        z = query
        v = self.W_V(value)
        q, k = self._make_qk(z)

        *prefix, n_nodes, hidden_dim = q.shape
        heads, head_dim = self.num_heads, self.head_dim

        q = q.view(*prefix, n_nodes, heads, head_dim).transpose(-3, -2)
        k = k.view(*prefix, n_nodes, heads, head_dim).transpose(-3, -2)
        v = v.view(*prefix, n_nodes, heads, head_dim).transpose(-3, -2)

        q = rowwise_l2_norm(q)
        k = rowwise_l2_norm(k)

        kv = torch.matmul(k.transpose(-1, -2), v)
        sum_k = k.sum(dim=-2)
        sum_v = v.sum(dim=-2)

        numerator = torch.matmul(q, kv) + sum_v.unsqueeze(-2)
        denominator = (
            (q * sum_k.unsqueeze(-2)).sum(dim=-1, keepdim=True)
            + float(n_nodes)
        )
        out = numerator / denominator

        out = out.transpose(-3, -2).contiguous().view(
            *prefix, n_nodes, hidden_dim
        )
        out = self.out_proj(out)

        if self.use_pullback and z_hat0 is not None:
            out = (1.0 - self.alpha) * out + self.alpha * z_hat0

        self.timer_spatial_attn += _stop_timer(timer)
        if self.enable_timing:
            self.timer_spatial_attn_calls += 1
        return out


class SelfAttentionLayer(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        feed_forward_dim: int = 2048,
        num_heads: int = 8,
        dropout: float = 0.0,
        ifnode: bool = False,
        enable_timing: bool = False,
    ):
        super().__init__()
        if not ifnode:
            raise ValueError(
                "This model configures SelfAttentionLayer only for node-wise "
                "GALiT spatial attention, so ifnode must be True."
            )

        self.enable_timing = enable_timing
        self.attn = GALiTSpatialLayer(
            hidden_dim,
            num_heads,
            attn_type="cos",
            alpha=0.1,
            use_pullback=True,
            enable_timing=enable_timing,
        )
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_dim, feed_forward_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feed_forward_dim, hidden_dim),
        )
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.reset_timers()

    def reset_timers(self) -> None:
        self.timer_selfattn = 0.0
        self.timer_selfattn_ffn = 0.0
        self.timer_selfattn_calls = 0

    def forward(self, x: torch.Tensor, dim: int = -2) -> torch.Tensor:
        total_timer = _start_timer(self.enable_timing, x)

        x = x.transpose(dim, -2)
        residual = x
        out = self.attn(x, x, x)
        out = self.dropout1(out)
        out = self.ln1(residual + out)

        timer = _start_timer(self.enable_timing, out)
        residual = out
        out = self.feed_forward(out)
        out = self.dropout2(out)
        out = self.ln2(residual + out)
        self.timer_selfattn_ffn += _stop_timer(timer)

        out = out.transpose(dim, -2)

        self.timer_selfattn += _stop_timer(total_timer)
        if self.enable_timing:
            self.timer_selfattn_calls += 1
        return out


# =============================================================================
# Cross-task interaction layers (attention baseline + Mamba/S4 variants)
# =============================================================================

class CrossTaskAttentionLayer(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        feed_forward_dim: int = 2048,
        num_heads: int = 8,
        dropout: float = 0.0,
        enable_timing: bool = False,
    ):
        super().__init__()
        self.enable_timing = enable_timing
        self.attn = AttentionLayer(
            hidden_dim,
            num_heads,
            enable_timing=enable_timing,
        )
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_dim, feed_forward_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feed_forward_dim, hidden_dim),
        )
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.reset_timers()

    def reset_timers(self) -> None:
        self.timer_cross = 0.0
        self.timer_cross_ffn = 0.0
        self.timer_cross_calls = 0

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        total_timer = _start_timer(self.enable_timing, query)

        query = query.transpose(1, -2)
        key = key.transpose(1, -2)
        value = value.transpose(1, -2)

        residual = query
        out = self.attn(query, key, value)
        out = self.dropout1(out)
        out = self.ln1(residual + out)

        timer = _start_timer(self.enable_timing, out)
        residual = out
        out = self.feed_forward(out)
        out = self.dropout2(out)
        out = self.ln2(residual + out)
        self.timer_cross_ffn += _stop_timer(timer)

        out = out.transpose(1, -2)

        self.timer_cross += _stop_timer(total_timer)
        if self.enable_timing:
            self.timer_cross_calls += 1
        return out


# =============================================================================
# Cross-task Mamba replacements (drop-in for CrossTaskAttentionLayer)
# =============================================================================
# All variants keep the original layer contract:
#     forward(query, key, value): (B,T,N,D)^3 -> (B,T,N,D)
# and reuse the LN + FFN wrapper of CrossTaskAttentionLayer so that any of
# them can replace it through TMTLSTformer(cross_type=...).
# The source signal is value; key and value coincide in this model.


def _aligned_diag_scan(u, delta, A, B, C):
    """Selective diagonal SSM scan with aligned readout.

    u, delta: (P, D, T);  A: (D, E);  B, C: (P, E, T)
    Returns y: (P, D, T) with y_t = C_t . h_t,
        h_t = exp(delta_t * A) * h_{t-1} + delta_t * B_t * u_t.

    Uses the CUDA selective-scan kernel when available, otherwise a pure
    PyTorch recurrence with identical (Euler) discretization. T is small for
    traffic forecasting, so the recurrence is cheap.
    """
    orig_dtype = u.dtype
    if _SELECTIVE_SCAN_FN is not None and u.is_cuda:
        return _SELECTIVE_SCAN_FN(
            u=u.to(torch.float32).contiguous(),
            delta=delta.to(torch.float32).contiguous(),
            A=A.to(torch.float32).contiguous(),
            B=B.to(torch.float32).contiguous(),
            C=C.to(torch.float32).contiguous(),
            D=None,
            z=None,
            delta_bias=None,
            delta_softplus=False,
            return_last_state=False,
        ).to(orig_dtype)

    u32 = u.float()
    delta32 = delta.float()
    A32 = A.float()
    B32 = B.float()
    C32 = C.float()

    # Parallel cumulative form of the recurrence (exact up to fp32 rounding;
    # the clamp only truncates per-step decay below ~1e-13):
    #   log_a_t = delta_t * A                (<= 0, log of the decay factor)
    #   c_t     = cumsum_t log_a_t
    #   h_t     = exp(c_t) * cumsum_s<=t( exp(-c_s) * dBu_s )
    log_a = delta32.unsqueeze(-1) * A32.unsqueeze(0).unsqueeze(2)   # (P,D,T,E)
    dBu = (delta32 * u32).unsqueeze(-1) * B32.transpose(1, 2).unsqueeze(1)
    c = torch.clamp(log_a.cumsum(dim=2), min=-30.0)
    state = torch.exp(c) * (torch.exp(-c) * dBu).cumsum(dim=2)      # (P,D,T,E)
    y = torch.einsum("pdte,pet->pdt", state, C32)
    return y.to(orig_dtype)


def _init_delta_bias(linear: nn.Linear, dt_min: float, dt_max: float) -> None:
    """Initialize a linear layer so softplus(bias) ~ log-U[dt_min, dt_max]."""
    dt = torch.exp(
        torch.empty(linear.bias.shape[0]).uniform_(
            math.log(dt_min), math.log(dt_max)
        )
    )
    inv_softplus_dt = dt + torch.log(-torch.expm1(-dt))
    nn.init.zeros_(linear.weight)
    with torch.no_grad():
        linear.bias.copy_(inv_softplus_dt)


def _init_stable_a_log(state_dim: int, hidden_dim: int) -> torch.Tensor:
    a = torch.arange(1, state_dim + 1, dtype=torch.float32)
    return nn.Parameter(torch.log(a).unsqueeze(0).repeat(hidden_dim, 1))


class _MambaMLCrossCore(nn.Module):
    """MambaML-style cross core.

    The source task writes the scanned signal u and the controls delta/B,
    the query task generates the read-out C. One aligned readout per source
    timestep (query and source share the time axis here).
    """

    def __init__(
        self,
        hidden_dim: int,
        state_dim: int = 8,
        dt_min: float = 1e-3,
        dt_max: float = 1e-1,
    ):
        super().__init__()
        self.f_in = nn.Linear(hidden_dim, hidden_dim)
        self.f_delta = nn.Linear(hidden_dim, hidden_dim)
        self.f_B = nn.Linear(hidden_dim, state_dim)
        self.f_C = nn.Linear(hidden_dim, state_dim)
        self.f_out = nn.Linear(hidden_dim, hidden_dim)
        self.A_log = _init_stable_a_log(state_dim, hidden_dim)
        _init_delta_bias(self.f_delta, dt_min, dt_max)

    def forward(self, query: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        u = self.f_in(source).transpose(1, 2)                     # (P,D,T)
        delta = F.softplus(self.f_delta(source)).transpose(1, 2) + 1e-4
        b_token = self.f_B(source).transpose(1, 2)                # (P,E,T)
        c_token = self.f_C(query).transpose(1, 2)                 # (P,E,T)
        A = -torch.exp(self.A_log.float())                        # (D,E)
        y = _aligned_diag_scan(u, delta, A, b_token, c_token)
        return self.f_out(y.transpose(1, 2))                      # (P,T,D)


class _XModCrossCore(nn.Module):
    """Cross-modulation core: scan the query sequence; the source task
    modulates the selective-scan parameters delta and B through feature
    concatenation."""

    def __init__(
        self,
        hidden_dim: int,
        state_dim: int = 8,
        dt_min: float = 1e-3,
        dt_max: float = 1e-1,
    ):
        super().__init__()
        self.f_in = nn.Linear(hidden_dim, hidden_dim)
        self.f_delta = nn.Linear(hidden_dim * 2, hidden_dim)
        self.f_B = nn.Linear(hidden_dim * 2, state_dim)
        self.f_C = nn.Linear(hidden_dim, state_dim)
        self.f_out = nn.Linear(hidden_dim, hidden_dim)
        self.A_log = _init_stable_a_log(state_dim, hidden_dim)
        _init_delta_bias(self.f_delta, dt_min, dt_max)

    def forward(self, query: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        u = self.f_in(query).transpose(1, 2)                      # (P,D,T)
        z = torch.cat([query, source], dim=-1)                    # (P,T,2D)
        delta = F.softplus(self.f_delta(z)).transpose(1, 2) + 1e-4
        b_token = self.f_B(z).transpose(1, 2)                     # (P,E,T)
        c_token = self.f_C(query).transpose(1, 2)                 # (P,E,T)
        A = -torch.exp(self.A_log.float())                        # (D,E)
        y = _aligned_diag_scan(u, delta, A, b_token, c_token)
        return self.f_out(y.transpose(1, 2))                      # (P,T,D)


class CrossTaskMambaMLLayer(nn.Module):
    """Scheme 1: MambaML bidirectional cross-task selective SSM.

    Keeps cross-attention's Q/K/V semantics: the query task generates the
    read-out C while the source task provides the scanned signal and write
    controls. Forward + backward scans restore non-causality.
    """

    def __init__(
        self,
        hidden_dim: int,
        feed_forward_dim: int = 2048,
        num_heads: int = 8,           # kept for interface compatibility
        dropout: float = 0.0,
        state_dim: int = 8,
        dt_min: float = 1e-3,
        dt_max: float = 1e-1,
        enable_timing: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.feed_forward_dim = feed_forward_dim
        self.num_heads = num_heads
        self.enable_timing = enable_timing

        self.cross_forward = _MambaMLCrossCore(hidden_dim, state_dim, dt_min, dt_max)
        self.cross_backward = _MambaMLCrossCore(hidden_dim, state_dim, dt_min, dt_max)
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_dim, feed_forward_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feed_forward_dim, hidden_dim),
        )
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.reset_timers()

    def reset_timers(self) -> None:
        self.timer_cross = 0.0
        self.timer_cross_ffn = 0.0
        self.timer_cross_calls = 0

    def _mix(self, q_seq: torch.Tensor, s_seq: torch.Tensor) -> torch.Tensor:
        y_f = self.cross_forward(q_seq, s_seq)
        y_b = self.cross_backward(q_seq.flip(1), s_seq.flip(1)).flip(1)
        return y_f + y_b

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        total_timer = _start_timer(self.enable_timing, query)
        query = query.transpose(1, -2)
        value = value.transpose(1, -2)
        bsz, nodes, steps, hidden = query.shape
        q_seq = query.reshape(bsz * nodes, steps, hidden)
        s_seq = value.reshape(bsz * nodes, steps, hidden)

        residual = q_seq
        out = self._mix(q_seq, s_seq)
        out = self.dropout1(out)
        out = self.ln1(residual + out)

        timer = _start_timer(self.enable_timing, out)
        residual = out
        out = self.feed_forward(out)
        out = self.dropout2(out)
        out = self.ln2(residual + out)
        self.timer_cross_ffn += _stop_timer(timer)

        out = out.reshape(bsz, nodes, steps, hidden).transpose(1, -2)
        self.timer_cross += _stop_timer(total_timer)
        if self.enable_timing:
            self.timer_cross_calls += 1
        return out


def _build_time_prior_init(steps_per_day: int) -> torch.Tensor:
    """Build the ``(steps_per_day, 2, 2)`` time-of-day prior matrix.

    Layout follows the original two-task design:

    - ``[t, 0, 1]``: weight of the speed->flow signal when updating flow,
    - ``[t, 1, 0]``: weight of the flow->speed signal when updating speed,
    - ``[t, 0, 0]`` and ``[t, 1, 1]``: kept at 1.0 so that checkpoints saved
      before the prior was folded into the cross-task layer still load.

    The schedule encodes the observation that flow anticipates speed in the
    morning peak, while speed anticipates flow in the evening peak.
    """
    steps_per_day = int(steps_per_day)
    if steps_per_day <= 0:
        raise ValueError(f"steps_per_day must be positive, got {steps_per_day}")

    init = torch.zeros(steps_per_day, 2, 2, dtype=torch.float32)
    for t in range(steps_per_day):
        hour = (t / float(steps_per_day)) * 24.0
        w_f_to_s = 0.3
        w_s_to_f = 0.3
        if 5.0 <= hour < 10.0:
            w_f_to_s = 0.6
            w_s_to_f = 0.2
        elif 17.0 <= hour < 21.0:
            w_f_to_s = 0.2
            w_s_to_f = 0.6

        init[t, 0, 0] = 1.0
        init[t, 1, 1] = 1.0
        init[t, 1, 0] = w_f_to_s
        init[t, 0, 1] = w_s_to_f
    return init


class CrossTaskBiS4DLayer(nn.Module):
    """Scheme 2: channel-concat bidirectional S4D cross-task fusion.

    Concatenates the two task features, compresses them, and runs a S4D scan
    in both directions over the full window.  The fused sequence is added
    directly to the query residual (no gate).  3-seed ablation showed that
    removing the sigmoid gate yields better RMSE/MAE with 27 % fewer
    parameters and ~2x faster convergence, so ``nogate`` is the default.

    ``mode`` selects the ablation variant:

    - ``nogate`` (default): bidirectional scan + query/source concat, no gate.
    - ``full``   : adds a sigmoid cross gate on top of ``nogate``.
    - ``uni``    : forward scan only (drops the backward branch).
    - ``nocross``: ``in_proj`` consumes only the query (source ignored).

    Time-of-day prior
    -----------------
    ``use_time_prior=True`` folds the learnable per-slot fusion weight into
    this layer, so the cross-task module owns both the fusion and its
    time-of-day gating as a single unit.  The blend

        ``out = (1 - w_t) * query + w_t * cross_out``

    is applied after the residual/FFN stack and is numerically identical to
    the former model-level fusion.  Ablating the module (replacing it with
    ``_IdentityCrossLayer``) therefore removes the prior together with the
    cross-task path instead of leaving a dangling gate behind.
    """

    ABLATION_MODES = ("full", "uni", "nogate", "nocross")

    def __init__(
        self,
        hidden_dim: int,
        feed_forward_dim: int = 2048,
        num_heads: int = 8,           # kept for interface compatibility
        dropout: float = 0.0,
        d_state: int = 16,
        dt_min: float = 1e-3,
        dt_max: float = 1e-1,
        s4_backend: str = "auto",
        enable_timing: bool = False,
        mode: str = "nogate",
        use_time_prior: bool = False,
        prior_init: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        mode = mode.lower()
        if mode not in self.ABLATION_MODES:
            raise ValueError(
                f"bis4d mode must be one of {self.ABLATION_MODES}, got {mode!r}"
            )
        self.hidden_dim = hidden_dim
        self.feed_forward_dim = feed_forward_dim
        self.num_heads = num_heads
        self.enable_timing = enable_timing
        self.mode = mode

        # Flag read by TMTLSTformer.forward: the layer consumes ``tod_idx``.
        self.accepts_tod = True
        self.use_time_prior = bool(use_time_prior)
        if self.use_time_prior:
            if prior_init is None:
                raise ValueError(
                    "use_time_prior=True requires prior_init of shape "
                    "(steps_per_day,)"
                )
            prior_vec = torch.as_tensor(prior_init, dtype=torch.float32).flatten()
            if prior_vec.numel() == 0:
                raise ValueError("prior_init must not be empty")
            self.time_prior: Optional[nn.Parameter] = nn.Parameter(prior_vec.clone())
        else:
            self.time_prior = None

        concat_factor = 1 if mode == "nocross" else 2
        self.in_proj = nn.Linear(hidden_dim * concat_factor, hidden_dim)
        self.s4_forward = S4Branch(
            hidden_dim, dropout, d_state, "s4d", dt_min, dt_max, s4_backend
        )
        self.s4_backward = (
            None
            if mode == "uni"
            else S4Branch(
                hidden_dim, dropout, d_state, "s4d", dt_min, dt_max, s4_backend
            )
        )
        self.gate = (
            None
            if mode == "nogate"
            else nn.Linear(hidden_dim * 2, hidden_dim)
        )
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_dim, feed_forward_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feed_forward_dim, hidden_dim),
        )
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.reset_timers()

    def reset_timers(self) -> None:
        self.timer_cross = 0.0
        self.timer_cross_ffn = 0.0
        self.timer_cross_calls = 0

    def _mix(self, q_seq: torch.Tensor, s_seq: torch.Tensor) -> torch.Tensor:
        if self.mode == "nocross":
            z = self.in_proj(q_seq)
        else:
            z = self.in_proj(torch.cat([q_seq, s_seq], dim=-1))
        y = self.s4_forward(z)
        if self.s4_backward is not None:
            y_b = self.s4_backward(z.flip(1)).flip(1)
            y = y + y_b
        if self.gate is not None:
            gate = torch.sigmoid(self.gate(torch.cat([q_seq, y], dim=-1)))
            y = gate * y
        return y

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        tod_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        total_timer = _start_timer(self.enable_timing, query)
        query_in = query
        query = query.transpose(1, -2)
        value = value.transpose(1, -2)
        bsz, nodes, steps, hidden = query.shape
        q_seq = query.reshape(bsz * nodes, steps, hidden)
        s_seq = value.reshape(bsz * nodes, steps, hidden)

        residual = q_seq
        out = self._mix(q_seq, s_seq)
        out = self.dropout1(out)
        out = self.ln1(residual + out)

        timer = _start_timer(self.enable_timing, out)
        residual = out
        out = self.feed_forward(out)
        out = self.dropout2(out)
        out = self.ln2(residual + out)
        self.timer_cross_ffn += _stop_timer(timer)

        out = out.reshape(bsz, nodes, steps, hidden).transpose(1, -2)

        # Time-of-day gated blend, owned by the cross-task module itself.
        if self.time_prior is not None:
            if tod_idx is None:
                raise ValueError(
                    "tod_idx is required when the cross-task layer owns a "
                    "time prior (use_time_prior=True)"
                )
            if tod_idx.shape != (bsz, steps, nodes):
                raise ValueError(
                    "tod_idx must be shaped (B, T, N), got "
                    f"{tuple(tod_idx.shape)}"
                )
            w = self.time_prior[tod_idx].to(dtype=out.dtype).unsqueeze(-1)
            out = (1.0 - w) * query_in + w * out

        self.timer_cross += _stop_timer(total_timer)
        if self.enable_timing:
            self.timer_cross_calls += 1
        return out


class CrossTaskXModLayer(nn.Module):
    """Scheme 4: source cross-modulates the query task's selective SSM.

    The scan runs over the query sequence; delta and B are generated from
    the concatenation [query, source] so the source task steers how the
    query task's states evolve.
    """

    def __init__(
        self,
        hidden_dim: int,
        feed_forward_dim: int = 2048,
        num_heads: int = 8,           # kept for interface compatibility
        dropout: float = 0.0,
        state_dim: int = 8,
        dt_min: float = 1e-3,
        dt_max: float = 1e-1,
        enable_timing: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.feed_forward_dim = feed_forward_dim
        self.num_heads = num_heads
        self.enable_timing = enable_timing

        self.cross_forward = _XModCrossCore(hidden_dim, state_dim, dt_min, dt_max)
        self.cross_backward = _XModCrossCore(hidden_dim, state_dim, dt_min, dt_max)
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_dim, feed_forward_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feed_forward_dim, hidden_dim),
        )
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.reset_timers()

    def reset_timers(self) -> None:
        self.timer_cross = 0.0
        self.timer_cross_ffn = 0.0
        self.timer_cross_calls = 0

    def _mix(self, q_seq: torch.Tensor, s_seq: torch.Tensor) -> torch.Tensor:
        y_f = self.cross_forward(q_seq, s_seq)
        y_b = self.cross_backward(q_seq.flip(1), s_seq.flip(1)).flip(1)
        return y_f + y_b

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        total_timer = _start_timer(self.enable_timing, query)
        query = query.transpose(1, -2)
        value = value.transpose(1, -2)
        bsz, nodes, steps, hidden = query.shape
        q_seq = query.reshape(bsz * nodes, steps, hidden)
        s_seq = value.reshape(bsz * nodes, steps, hidden)

        residual = q_seq
        out = self._mix(q_seq, s_seq)
        out = self.dropout1(out)
        out = self.ln1(residual + out)

        timer = _start_timer(self.enable_timing, out)
        residual = out
        out = self.feed_forward(out)
        out = self.dropout2(out)
        out = self.ln2(residual + out)
        self.timer_cross_ffn += _stop_timer(timer)

        out = out.reshape(bsz, nodes, steps, hidden).transpose(1, -2)
        self.timer_cross += _stop_timer(total_timer)
        if self.enable_timing:
            self.timer_cross_calls += 1
        return out


# =============================================================================
# Complete two-task model
# =============================================================================

class _IdentityLayer(nn.Module):
    """Pass-through placeholder used by single-factor ablations (C1-C4).

    Exposes the same ``timer_*`` attributes as the layers it replaces so the
    timing profiler can emit 0.000 ms rows without special-casing this type.
    """

    def __init__(self, dt_scales: Sequence[float] = (1.0, 2.0, 4.0)) -> None:
        super().__init__()
        # spatial-layer compatibility (used by attn_layers_s1/s2)
        self.timer_selfattn = 0.0
        self.timer_selfattn_ffn = 0.0
        self.timer_selfattn_calls = 0
        class _NoAttn:
            timer_spatial_attn = 0.0
        self.attn = _NoAttn()
        # temporal-layer compatibility (used by temporal_pre_flow/speed)
        self.timer_ms_s4 = 0.0
        self.timer_scale_fusion = 0.0
        self.timer_ms_s4_ffn = 0.0
        self.timer_ms_s4_calls = 0
        self.dt_scales = tuple(float(s) for s in dt_scales)
        self.timer_s4_scales = [0.0 for _ in self.dt_scales]
        self.timer_s4_scale_calls = [0 for _ in self.dt_scales]

    def forward(self, x: torch.Tensor, dim: int = 1) -> torch.Tensor:
        return x


class _IdentityCrossLayer(nn.Module):
    """Pass-through placeholder replacing a cross-task layer (C5/C6).

    Provides ``timer_cross`` so the cross timing rows can still be emitted
    (all zero).
    """

    def __init__(self) -> None:
        super().__init__()
        self.timer_cross = 0.0
        self.timer_cross_ffn = 0.0
        self.timer_cross_calls = 0

    def forward(
        self,
        query: torch.Tensor,
        source: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        return query


class TMTLSTformer(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        in_steps: int = 12,
        out_steps: int = 12,
        steps_per_day: int = 288,
        input_dim: int = 3,
        output_dim: int = 1,
        input_emb_dim: int = 24,
        tod_emb_dim: int = 24,
        dow_emb_dim: int = 24,
        adaptive_emb_dim: int = 80,
        feed_forward_dim: int = 256,
        cross_feed_forward_dim: int = 64,
        cross_heads: int = 4,
        cross_type: str = "attention",
        temporal_type: str = "mss4d",
        cross_state_dim: int = 8,
        bis4d_d_state: int = 16,
        bis4d_mode: str = "nogate",
        num_heads: int = 4,
        num_layers: int = 3,
        dropout: float = 0.1,
        # MS-S4 parameters
        s4_d_state: int = 64,
        s4_mode: str = "s4d",
        s4_dt_min: float = 1e-3,
        s4_dt_max: float = 1e-1,
        s4_dt_scales: Sequence[float] = (1.0, 2.0, 4.0),
        s4_learnable_scale_weights: bool = False,
        s4_backend: str = "auto",
        ablation: Optional[str] = None,
        # ---- time-prior placement ----
        # "auto": inside for cross_type="bis4d", outside otherwise.
        # "inside": the prior is a sub-module of CrossTaskBiS4DLayer, so
        #           ablating the cross layer removes it as well.
        # "outside": legacy behaviour (prior fusion lives in TMTLSTformer).
        # "none": no time prior at all.
        time_prior_mode: str = "auto",
        # ---- C-series switches (all default OFF = B0) ----
        no_flow_temporal: bool = False,      # C1
        no_speed_temporal: bool = False,     # C2
        no_flow_spatial: bool = False,       # C3
        no_speed_spatial: bool = False,      # C4
        cross_only_s2f: bool = False,        # C5
        cross_only_f2s: bool = False,        # C6
        cross2_d_state: Optional[int] = None,  # C7
        s4_dt_scales_speed: Optional[Sequence[float]] = None,  # Speed scales
        enable_timing: bool = False,
    ):
        super().__init__()

        self.num_nodes = num_nodes
        self.in_steps = in_steps
        self.out_steps = out_steps
        self.steps_per_day = steps_per_day
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.input_emb_dim = input_emb_dim
        self.tod_emb_dim = tod_emb_dim
        self.dow_emb_dim = dow_emb_dim
        self.adaptive_emb_dim = adaptive_emb_dim
        self.hidden_dim = (
            input_emb_dim + tod_emb_dim + dow_emb_dim + adaptive_emb_dim
        )
        self.cross_feed_forward_dim = cross_feed_forward_dim
        self.cross_heads = cross_heads
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.enable_timing = enable_timing

        if temporal_type != "mss4d":
            raise ValueError(
                f"temporal_type must be 'mss4d', got {temporal_type!r}"
            )

        ablation = None if ablation is None else str(ablation).lower()
        self.ablation = ablation
        self.no_flow_temporal = bool(no_flow_temporal)       # C1
        self.no_speed_temporal = bool(no_speed_temporal)     # C2
        self.no_flow_spatial = bool(no_flow_spatial)         # C3
        self.no_speed_spatial = bool(no_speed_spatial)       # C4
        self.cross_only_s2f = bool(cross_only_s2f)           # C5
        self.cross_only_f2s = bool(cross_only_f2s)           # C6
        self.cross2_d_state = (
            None if cross2_d_state is None else int(cross2_d_state)
        )
        self.s4_dt_scales_speed = (
            None if s4_dt_scales_speed is None
            else tuple(float(s) for s in s4_dt_scales_speed)
        )

        if self.hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"hidden_dim={self.hidden_dim} must be divisible by num_heads={num_heads}"
            )
        if self.hidden_dim % self.cross_heads != 0:
            raise ValueError(
                f"hidden_dim={self.hidden_dim} must be divisible by cross_heads={cross_heads}"
            )

        self.input_fc1 = nn.Linear(3, input_emb_dim)
        self.input_fc2 = nn.Linear(3, input_emb_dim)

        self.tod_embedding = nn.Embedding(steps_per_day, tod_emb_dim)
        self.dow_embedding = nn.Embedding(7, dow_emb_dim)
        self.adaptive_embedding = nn.init.xavier_uniform_(
            nn.Parameter(torch.empty(in_steps, num_nodes, adaptive_emb_dim))
        )

        temporal_kwargs = dict(
            hidden_dim=self.hidden_dim,
            dropout=dropout,
            d_state=s4_d_state,
            mode=s4_mode,
            dt_min=s4_dt_min,
            dt_max=s4_dt_max,
            dt_scales=s4_dt_scales,
            learnable_scale_weights=s4_learnable_scale_weights,
            feed_forward_dim=feed_forward_dim,
            s4_backend=s4_backend,
            enable_timing=enable_timing,
        )

        # Two task-specific MS-S4 encoders. With three scales this is six S4
        # branches in total, matching the original two-task MS-Mamba layout.
        speed_temporal_kwargs = dict(temporal_kwargs)
        if self.s4_dt_scales_speed is not None:  # Speed dt_scales experiment
            speed_temporal_kwargs["dt_scales"] = self.s4_dt_scales_speed
        self.temporal_pre_flow = MSS4TemporalLayer(**temporal_kwargs)
        self.temporal_pre_speed = MSS4TemporalLayer(**speed_temporal_kwargs)
        if self.no_flow_temporal and ablation != "no_temporal":  # C1
            self.temporal_pre_flow = _IdentityLayer()
        if self.no_speed_temporal and ablation != "no_temporal":  # C2
            self.temporal_pre_speed = _IdentityLayer()

        self.attn_layers_s1 = nn.ModuleList(
            [
                SelfAttentionLayer(
                    self.hidden_dim,
                    feed_forward_dim,
                    num_heads,
                    dropout,
                    True,
                    enable_timing=enable_timing,
                )
                for _ in range(num_layers)
            ]
        )
        self.attn_layers_s2 = nn.ModuleList(
            [
                SelfAttentionLayer(
                    self.hidden_dim,
                    feed_forward_dim,
                    num_heads,
                    dropout,
                    True,
                    enable_timing=enable_timing,
                )
                for _ in range(num_layers)
            ]
        )
        if self.no_flow_spatial and ablation != "no_spatial":  # C3
            self.attn_layers_s1 = nn.ModuleList(
                [_IdentityLayer() for _ in range(num_layers)]
            )
        if self.no_speed_spatial and ablation != "no_spatial":  # C4
            self.attn_layers_s2 = nn.ModuleList(
                [_IdentityLayer() for _ in range(num_layers)]
            )

        cross_type = cross_type.lower()
        if cross_type not in ("attention", "mambaml", "bis4d", "xmod"):
            raise ValueError(
                f"cross_type must be one of attention/mambaml/bis4d/xmod, "
                f"got {cross_type!r}"
            )
        self.cross_type = cross_type

        # ---- resolve where the time prior lives ----
        prior_mode = str(time_prior_mode).lower()
        if prior_mode == "auto":
            prior_mode = "inside" if cross_type == "bis4d" else "outside"
        if prior_mode not in ("inside", "outside", "none"):
            raise ValueError(
                "time_prior_mode must be one of auto/inside/outside/none, "
                f"got {time_prior_mode!r}"
            )
        if prior_mode == "inside" and cross_type != "bis4d":
            raise ValueError(
                "time_prior_mode='inside' is only implemented for "
                f"cross_type='bis4d', got {cross_type!r}"
            )
        self.time_prior_mode = prior_mode
        self.time_prior_in_cross = prior_mode == "inside"

        cross_kwargs = dict(
            hidden_dim=self.hidden_dim,
            feed_forward_dim=cross_feed_forward_dim,
            num_heads=cross_heads,
            dropout=dropout,
            enable_timing=enable_timing,
        )
        if cross_type == "attention":
            cross_layer_cls = CrossTaskAttentionLayer
            cross_extra: Dict[str, object] = {}
        elif cross_type == "mambaml":
            cross_layer_cls = CrossTaskMambaMLLayer
            cross_extra = dict(
                state_dim=cross_state_dim,
                dt_min=s4_dt_min,
                dt_max=s4_dt_max,
            )
        elif cross_type == "bis4d":
            cross_layer_cls = CrossTaskBiS4DLayer
            cross_extra = dict(
                d_state=bis4d_d_state,
                dt_min=s4_dt_min,
                dt_max=s4_dt_max,
                s4_backend=s4_backend,
                mode=bis4d_mode,
            )
        else:  # "xmod"
            cross_layer_cls = CrossTaskXModLayer
            cross_extra = dict(
                state_dim=cross_state_dim,
                dt_min=s4_dt_min,
                dt_max=s4_dt_max,
            )

        cross_extra1 = dict(cross_extra)
        cross_extra2 = dict(cross_extra)
        if self.cross2_d_state is not None:  # C7
            cross_extra2["d_state"] = self.cross2_d_state

        # Time-of-day prior schedule, shared by both placements.
        prior_matrix = _build_time_prior_init(self.steps_per_day)

        if prior_mode == "inside":
            # The prior becomes a sub-module of each cross-task layer, so a
            # single ablation (identity replacement) removes cross + prior.
            cross_extra1["use_time_prior"] = True
            cross_extra1["prior_init"] = prior_matrix[:, 0, 1].clone()
            cross_extra2["use_time_prior"] = True
            cross_extra2["prior_init"] = prior_matrix[:, 1, 0].clone()

        self.cross_task_inter1 = cross_layer_cls(**cross_kwargs, **cross_extra1)
        self.cross_task_inter2 = cross_layer_cls(**cross_kwargs, **cross_extra2)
        if self.cross_only_s2f and ablation != "no_cross":  # C5
            self.cross_task_inter2 = _IdentityCrossLayer()
        if self.cross_only_f2s and ablation != "no_cross":  # C6
            self.cross_task_inter1 = _IdentityCrossLayer()

        if prior_mode == "outside":
            self.time_prior: Optional[nn.Parameter] = nn.Parameter(prior_matrix)
        else:
            # "inside" keeps it in the cross layer, "none" drops it entirely.
            self.time_prior = None

        self.output_fc1 = nn.Linear(
            in_steps * self.hidden_dim,
            out_steps * output_dim,
        )
        self.output_fc2 = nn.Linear(
            in_steps * self.hidden_dim,
            out_steps * output_dim,
        )

        self.reset_timers()

    # -------------------------------------------------------------------------
    # Timer API used by train_MSNete_S4.py
    # -------------------------------------------------------------------------

    def set_timing(self, enabled: bool = True) -> None:
        for module in self.modules():
            if hasattr(module, "enable_timing"):
                module.enable_timing = bool(enabled)

    def reset_timers(self) -> None:
        self.timer_model_total = 0.0
        self.timer_input_embedding = 0.0
        self.timer_temporal_flow = 0.0
        self.timer_temporal_speed = 0.0
        self.timer_f2fdl = 0.0
        self.timer_s2sdl = 0.0
        self.timer_cross_task_stage = 0.0
        self.timer_time_prior_fusion = 0.0
        self.timer_spatial_flow = 0.0
        self.timer_spatial_speed = 0.0
        self.timer_output = 0.0
        self.timer_model_calls = 0

        for module in self.modules():
            if module is self:
                continue
            reset = getattr(module, "reset_timers", None)
            if callable(reset):
                reset()

    @staticmethod
    def _avg(total: float, calls: int) -> float:
        return total / calls if calls > 0 else 0.0

    @staticmethod
    def _cross_timer_rows(prefix: str, layer: nn.Module) -> Dict[str, float]:
        rows = {
            f"{prefix}.total_ms": layer.timer_cross,
            f"{prefix}.ffn_ms": layer.timer_cross_ffn,
        }
        attn = getattr(layer, "attn", None)
        rows[f"{prefix}.attention_ms"] = getattr(attn, "timer_attn", 0.0)
        return rows

    def get_timers(self) -> Dict[str, float]:
        timers: Dict[str, float] = {
            "model.total_ms": self.timer_model_total,
            "model.avg_forward_ms": self._avg(
                self.timer_model_total, self.timer_model_calls
            ),
            "stage.input_embedding_ms": self.timer_input_embedding,
            "stage.temporal_flow_ms": self.timer_temporal_flow,
            "stage.temporal_speed_ms": self.timer_temporal_speed,
            "stage.flow_deep_ms": self.timer_f2fdl,
            "stage.speed_deep_ms": self.timer_s2sdl,
            "stage.cross_task_ms": self.timer_cross_task_stage,
            "stage.time_prior_fusion_ms": self.timer_time_prior_fusion,
            "stage.spatial_flow_ms": self.timer_spatial_flow,
            "stage.spatial_speed_ms": self.timer_spatial_speed,
            "stage.output_heads_ms": self.timer_output,
            "temporal.flow.total_ms": self.temporal_pre_flow.timer_ms_s4,
            "temporal.flow.fusion_ms": self.temporal_pre_flow.timer_scale_fusion,
            "temporal.flow.ffn_ms": self.temporal_pre_flow.timer_ms_s4_ffn,
            "temporal.speed.total_ms": self.temporal_pre_speed.timer_ms_s4,
            "temporal.speed.fusion_ms": self.temporal_pre_speed.timer_scale_fusion,
            "temporal.speed.ffn_ms": self.temporal_pre_speed.timer_ms_s4_ffn,
            **self._cross_timer_rows("cross.flow_from_speed", self.cross_task_inter1),
            **self._cross_timer_rows("cross.speed_from_flow", self.cross_task_inter2),
        }

        for index, scale in enumerate(self.temporal_pre_flow.dt_scales):
            timers[f"temporal.flow.scale_{scale:g}_s4_ms"] = (
                self.temporal_pre_flow.timer_s4_scales[index]
            )
        for index, scale in enumerate(self.temporal_pre_speed.dt_scales):
            timers[f"temporal.speed.scale_{scale:g}_s4_ms"] = (
                self.temporal_pre_speed.timer_s4_scales[index]
            )

        for index, layer in enumerate(self.attn_layers_s1):
            timers[f"spatial.flow.layer_{index}.total_ms"] = layer.timer_selfattn
            timers[f"spatial.flow.layer_{index}.attention_ms"] = (
                layer.attn.timer_spatial_attn
            )
            timers[f"spatial.flow.layer_{index}.ffn_ms"] = (
                layer.timer_selfattn_ffn
            )

        for index, layer in enumerate(self.attn_layers_s2):
            timers[f"spatial.speed.layer_{index}.total_ms"] = layer.timer_selfattn
            timers[f"spatial.speed.layer_{index}.attention_ms"] = (
                layer.attn.timer_spatial_attn
            )
            timers[f"spatial.speed.layer_{index}.ffn_ms"] = (
                layer.timer_selfattn_ffn
            )

        return timers

    def get_timer_calls(self) -> Dict[str, int]:
        calls: Dict[str, int] = {
            "model": self.timer_model_calls,
            "temporal.flow": self.temporal_pre_flow.timer_ms_s4_calls,
            "temporal.speed": self.temporal_pre_speed.timer_ms_s4_calls,
            # "deep.flow": self.f2fdl.timer_deep_calls,
            # "deep.speed": self.s2sdl.impl.timer_deep_calls,
            "cross.flow_from_speed": self.cross_task_inter1.timer_cross_calls,
            "cross.speed_from_flow": self.cross_task_inter2.timer_cross_calls,
        }
        for index, layer in enumerate(self.attn_layers_s1):
            calls[f"spatial.flow.layer_{index}"] = layer.timer_selfattn_calls
        for index, layer in enumerate(self.attn_layers_s2):
            calls[f"spatial.speed.layer_{index}"] = layer.timer_selfattn_calls
        return calls

    def print_timers(self) -> None:
        print("\n========== Model timing (accumulated ms) ==========")
        for name, value in self.get_timers().items():
            print(f"{name:<52s}: {value:12.3f}")
        print("===================================================\n")

    # -------------------------------------------------------------------------
    # Forward
    # -------------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        model_timer = _start_timer(self.enable_timing, x)

        if x.ndim != 4:
            raise ValueError(f"expected x shaped (B,T,N,C), got {tuple(x.shape)}")
        if x.shape[1] != self.in_steps:
            raise ValueError(
                f"input length must equal in_steps={self.in_steps}, got {x.shape[1]}"
            )
        if x.shape[2] != self.num_nodes:
            raise ValueError(
                f"node count must equal num_nodes={self.num_nodes}, got {x.shape[2]}"
            )
        if x.shape[-1] < 3:
            raise ValueError(
                "Input requires at least flow, speed and time-of-day channels"
            )

        batch_size = x.shape[0]

        timer = _start_timer(self.enable_timing, x)

        if x.shape[-1] > 3:
            flow_raw = x[..., [0, 2, 3]]
            speed_raw = x[..., [1, 2, 3]]
        else:
            pad = torch.zeros_like(x[..., :1])
            flow_raw = torch.cat([x[..., [0, 2]], pad], dim=-1)
            speed_raw = torch.cat([x[..., [1, 2]], pad], dim=-1)

        x1 = self.input_fc1(flow_raw)
        x2 = self.input_fc2(speed_raw)

        features = []
        if self.tod_emb_dim > 0:
            tod_idx = (
                (x[..., 2] * self.steps_per_day)
                .long()
                .clamp(0, self.steps_per_day - 1)
            )
            features.append(self.tod_embedding(tod_idx))

        if self.dow_emb_dim > 0:
            dow = x[..., 3] if x.shape[-1] > 3 else torch.zeros_like(x[..., 2])
            dow_idx = dow.long().clamp(0, 6)
            features.append(self.dow_embedding(dow_idx))

        adaptive = self.adaptive_embedding.expand(
            batch_size, *self.adaptive_embedding.shape
        )
        features.append(adaptive)

        context = torch.cat(features, dim=-1)
        x1 = torch.cat([x1, context], dim=-1)
        x2 = torch.cat([x2, context], dim=-1)

        self.timer_input_embedding += _stop_timer(timer)

        timer = _start_timer(self.enable_timing, x1)
        x1 = self.temporal_pre_flow(x1, dim=1)
        self.timer_temporal_flow += _stop_timer(timer)

        timer = _start_timer(self.enable_timing, x2)
        x2 = self.temporal_pre_speed(x2, dim=1)
        self.timer_temporal_speed += _stop_timer(timer)

        x1_cross_input = x1
        x2_cross_input = x2

        tod_idx = (x[..., 2] * float(self.steps_per_day)).long()
        tod_idx = tod_idx.clamp(0, self.steps_per_day - 1)

        timer = _start_timer(self.enable_timing, x1_cross_input)
        if self.time_prior_in_cross:
            # bis4d owns the time prior: one call returns the gated result.
            x1 = self.cross_task_inter1(
                x1_cross_input,
                x2_cross_input,
                x2_cross_input,
                tod_idx=tod_idx,
            )
            x2 = self.cross_task_inter2(
                x2_cross_input,
                x1_cross_input,
                x1_cross_input,
                tod_idx=tod_idx,
            )
        else:
            x1_cross_out = self.cross_task_inter1(
                x1_cross_input,
                x2_cross_input,
                x2_cross_input,
            )
            x2_cross_out = self.cross_task_inter2(
                x2_cross_input,
                x1_cross_input,
                x1_cross_input,
            )
            if self.time_prior is not None:
                prior = self.time_prior[tod_idx]
                w01 = prior[..., 0, 1].to(dtype=x1.dtype).unsqueeze(-1)
                w10 = prior[..., 1, 0].to(dtype=x2.dtype).unsqueeze(-1)
                x1 = (1.0 - w01) * x1_cross_input + w01 * x1_cross_out
                x2 = (1.0 - w10) * x2_cross_input + w10 * x2_cross_out
            else:
                x1, x2 = x1_cross_out, x2_cross_out
        self.timer_cross_task_stage += _stop_timer(timer)

        timer = _start_timer(self.enable_timing, x1)
        for layer in self.attn_layers_s1:
            x1 = layer(x1, dim=2)
        self.timer_spatial_flow += _stop_timer(timer)

        timer = _start_timer(self.enable_timing, x2)
        for layer in self.attn_layers_s2:
            x2 = layer(x2, dim=2)
        self.timer_spatial_speed += _stop_timer(timer)

        timer = _start_timer(self.enable_timing, x1)

        out1 = x1.transpose(1, 2).reshape(
            batch_size,
            self.num_nodes,
            self.in_steps * self.hidden_dim,
        )
        out1 = self.output_fc1(out1).view(
            batch_size,
            self.num_nodes,
            self.out_steps,
            self.output_dim,
        )
        out1 = out1.transpose(1, 2)

        out2 = x2.transpose(1, 2).reshape(
            batch_size,
            self.num_nodes,
            self.in_steps * self.hidden_dim,
        )
        out2 = self.output_fc2(out2).view(
            batch_size,
            self.num_nodes,
            self.out_steps,
            self.output_dim,
        )
        out2 = out2.transpose(1, 2)

        output = torch.cat([out1, out2], dim=-1)
        self.timer_output += _stop_timer(timer)

        self.timer_model_total += _stop_timer(model_timer)
        if self.enable_timing:
            self.timer_model_calls += 1
        return output


# Backward-compatible aliases.
S4TemporalLayer = MSS4TemporalLayer
MSNete = TMTLSTformer


if __name__ == "__main__":
    # Lightweight shape/timer/gradient smoke test for every cross_type,
    # using the dependency-free local S4D.
    sample = torch.randn(2, 12, 5, 4)
    sample[..., 2] = torch.rand(2, 12, 5)
    sample[..., 3] = torch.randint(0, 7, (2, 12, 5)).float()

    def _build(cross_type: str, **overrides) -> TMTLSTformer:
        return TMTLSTformer(
            num_nodes=5,
            in_steps=12,
            out_steps=12,
            input_emb_dim=8,
            tod_emb_dim=4,
            dow_emb_dim=4,
            adaptive_emb_dim=8,
            feed_forward_dim=32,
            cross_feed_forward_dim=16,
            cross_heads=4,
            cross_type=cross_type,
            num_heads=4,
            num_layers=1,
            s4_d_state=16,
            s4_backend="local_s4d",
            enable_timing=True,
            **overrides,
        )

    for cross_type in ("attention", "mambaml", "bis4d", "xmod"):
        print(f"\n===== smoke test cross_type={cross_type} =====")
        model = _build(cross_type)

        prediction = model(sample)
        loss = prediction.float().mean()
        loss.backward()
        param_count = sum(p.numel() for p in model.parameters())
        cross_count = sum(
            p.numel()
            for m in (model.cross_task_inter1, model.cross_task_inter2)
            for p in m.parameters()
        )
        print("output shape:", tuple(prediction.shape))
        print(
            f"time_prior_mode: {model.time_prior_mode}, "
            f"total params: {param_count}, cross layers params: {cross_count}"
        )
        print(f"loss: {loss.item():.6f}")
        model.print_timers()

    # ------------------------------------------------------------------
    # bis4d prior placement: "inside" must be numerically identical to the
    # legacy "outside" fusion while carrying the same parameter count.
    # ------------------------------------------------------------------
    print("\n===== equivalence check: inside vs outside =====")
    inside = _build("bis4d", time_prior_mode="inside").eval()
    outside = _build("bis4d", time_prior_mode="outside").eval()

    shared = {
        k: v.clone()
        for k, v in inside.state_dict().items()
        if not k.endswith("time_prior")
    }
    outside.load_state_dict(shared, strict=False)

    steps = outside.steps_per_day
    matrix = torch.zeros(steps, 2, 2)
    matrix[:, 0, 0] = 1.0
    matrix[:, 1, 1] = 1.0
    matrix[:, 0, 1] = inside.cross_task_inter1.time_prior.detach()
    matrix[:, 1, 0] = inside.cross_task_inter2.time_prior.detach()
    outside.time_prior.data.copy_(matrix)

    with torch.no_grad():
        y_inside = inside(sample)
        y_outside = outside(sample)

    max_diff = (y_inside - y_outside).abs().max().item()
    n_inside = sum(p.numel() for p in inside.parameters())
    n_outside = sum(p.numel() for p in outside.parameters())
    dead_diag = 2 * steps
    print(f"max |inside - outside| = {max_diff:.3e}")
    print(
        f"params: inside={n_inside}, outside={n_outside} "
        f"(delta={n_outside - n_inside}, expected {dead_diag} unused diagonal)"
    )
    assert max_diff == 0.0, "inside placement changed the numerics"
    # The legacy (steps_per_day, 2, 2) matrix carries two diagonal entries that
    # forward() never reads; folding it into two (steps_per_day,) vectors drops
    # exactly those dead parameters.
    assert n_outside - n_inside == dead_diag, "unexpected parameter delta"

    # The folded prior must still be trainable.
    inside.train()
    inside(sample).float().mean().backward()
    grad_ok = all(
        layer.time_prior is not None and layer.time_prior.grad is not None
        for layer in (inside.cross_task_inter1, inside.cross_task_inter2)
    )
    print(f"prior receives gradient: {grad_ok}")
    assert grad_ok, "folded time prior is not receiving gradients"

    # Whole-module ablation: replacing bis4d with identity must also drop
    # the prior, leaving exactly zero cross/prior parameters.
    print("\n===== ablation check: bis4d + prior replaced by identity =====")
    ablated = _build("bis4d", cross_only_s2f=True, cross_only_f2s=True).eval()
    cross_params = sum(
        p.numel()
        for m in (ablated.cross_task_inter1, ablated.cross_task_inter2)
        for p in m.parameters()
    )
    with torch.no_grad():
        y_ablated = ablated(sample)
    print(f"cross+prior params after ablation: {cross_params}")
    print("output shape:", tuple(y_ablated.shape))
    assert cross_params == 0, "identity replacement must remove all cross params"

