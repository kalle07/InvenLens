"""KV-cache and first-load GPU/RAM placement estimates from GGUF metadata."""

from __future__ import annotations

import math
from typing import Any, Mapping

from ..config import VRAM_SAFETY_MARGIN_MIB
from .metadata import _as_int


_INITIAL_VRAM_GIB = 16.0
_INITIAL_RAM_GIB = 8.0
_INITIAL_RAM_SAFETY_MARGIN_MIB = 2_048.0
_INITIAL_CONTEXT_TOKENS = 16_384
_INITIAL_RUNTIME_BUFFER_MIB = 1_536  # compute buffers and llama.cpp runtime overhead
_INITIAL_SAFETY_MARGIN_MIB = VRAM_SAFETY_MARGIN_MIB


def _quantized_cache_bytes_per_value(cache_type: str) -> float:
    """Return approximate storage bytes per KV element for a llama cache type."""
    normalized = str(cache_type).strip().lower()
    block_formats = {
        "q4_0": (18, 32),
        "q4_1": (20, 32),
        "q5_0": (22, 32),
        "q5_1": (24, 32),
        "q8_0": (34, 32),
        "q8_1": (36, 32),
        "q4_k": (144, 256),
        "q5_k": (176, 256),
        "q6_k": (210, 256),
    }
    if normalized in block_formats:
        block_bytes, block_values = block_formats[normalized]
        return block_bytes / block_values
    return {
        "f16": 2.0,
        "bf16": 2.0,
        "f32": 4.0,
    }.get(normalized, 34 / 32)  # Unknown types use the default q8_0 estimate.

def _estimate_kv_cache_mib(
    *,
    n_ctx: int,
    block_count: int | None,
    full_attention_layer_count: int | None,
    full_attention_interval: int | None,
    attention_head_count: int | None,
    attention_head_count_kv: int | None,
    embedding_length: int | None,
    key_length: int | None,
    value_length: int | None,
    type_k: str = "q8_0",
    type_v: str = "q8_0",
) -> float | None:
    """Estimate KV cache from GGUF attention geometry and the selected context."""
    kv_heads = attention_head_count_kv or attention_head_count
    if not kv_heads or kv_heads <= 0:
        return None

    if key_length is None or key_length <= 0:
        if not embedding_length or not attention_head_count:
            return None
        if embedding_length % attention_head_count:
            return None
        key_length = embedding_length // attention_head_count
    if value_length is None or value_length <= 0:
        value_length = key_length

    # Hybrid/recurrent architectures only allocate the conventional attention
    # KV cache for full-attention layers. Otherwise every transformer block is
    # used as the conservative layer count.
    kv_layers = full_attention_layer_count
    if not kv_layers and block_count and full_attention_interval and full_attention_interval > 1:
        kv_layers = math.ceil(block_count / full_attention_interval)
    kv_layers = kv_layers or block_count
    if not kv_layers or kv_layers <= 0:
        return None

    key_bytes = kv_heads * key_length * _quantized_cache_bytes_per_value(type_k)
    value_bytes = kv_heads * value_length * _quantized_cache_bytes_per_value(type_v)
    return (n_ctx * kv_layers * (key_bytes + value_bytes)) / (1024**2)

def _file_size_gpu_guess(
    *,
    file_size_bytes: int,
    block_count: int | None,
    is_moe: bool,
    moe_layer_count: int | None,
    moe_layer_count_source: str | None,
    n_ctx: int,
    full_attention_layer_count: int | None = None,
    full_attention_interval: int | None = None,
    attention_head_count: int | None = None,
    attention_head_count_kv: int | None = None,
    embedding_length: int | None = None,
    key_length: int | None = None,
    value_length: int | None = None,
    gpu_vram_gib: float = _INITIAL_VRAM_GIB,
    memory_budget_kind: str = "vram",
    memory_safety_margin_mib: float | None = None,
) -> dict[str, Any]:
    """Estimate GGUF weights plus context/runtime needs against VRAM or host RAM."""
    file_size_mib = file_size_bytes / (1024**2)
    budget_kind = str(memory_budget_kind or "vram").strip().casefold()
    if budget_kind not in {"vram", "system_ram"}:
        raise ValueError(f"Unsupported placement memory budget: {budget_kind!r}.")
    assumed_memory_mib = float(gpu_vram_gib) * 1024
    if not math.isfinite(assumed_memory_mib) or assumed_memory_mib <= 0:
        raise ValueError("The placement memory budget must be a positive finite value.")
    safety_margin_mib = (
        float(memory_safety_margin_mib)
        if memory_safety_margin_mib is not None
        else (_INITIAL_RAM_SAFETY_MARGIN_MIB if budget_kind == "system_ram" else float(_INITIAL_SAFETY_MARGIN_MIB))
    )
    if not math.isfinite(safety_margin_mib) or safety_margin_mib < 0:
        raise ValueError("The placement memory safety margin must be finite and non-negative.")

    kv_attention_layers = full_attention_layer_count
    if not kv_attention_layers and block_count and full_attention_interval and full_attention_interval > 1:
        kv_attention_layers = math.ceil(block_count / full_attention_interval)
    kv_attention_layers = kv_attention_layers or block_count
    kv_cache_mib = _estimate_kv_cache_mib(
        n_ctx=n_ctx,
        block_count=block_count,
        full_attention_layer_count=full_attention_layer_count,
        full_attention_interval=full_attention_interval,
        attention_head_count=attention_head_count,
        attention_head_count_kv=attention_head_count_kv,
        embedding_length=embedding_length,
        key_length=key_length,
        value_length=value_length,
    )
    # When metadata is incomplete, retain a conservative 1 GiB KV/context
    # allowance instead of treating the KV cache as zero.
    context_runtime_mib = (
        (kv_cache_mib if kv_cache_mib is not None else 1024.0)
        + _INITIAL_RUNTIME_BUFFER_MIB
    )
    required_total_mib = file_size_mib + context_runtime_mib
    weight_budget_mib = max(
        0.0,
        assumed_memory_mib - safety_margin_mib - context_runtime_mib,
    )
    all_file_bytes_fit = required_total_mib + safety_margin_mib <= assumed_memory_mib
    common = {
        "method": "GGUF file size + metadata-derived KV cache + runtime/safety reserve",
        "confidence": "medium" if kv_cache_mib is not None else "low",
        "model_file_mib": round(file_size_mib, 2),
        "context_tokens": n_ctx,
        "kv_attention_layers_used": kv_attention_layers,
        "estimated_kv_cache_mib": round(kv_cache_mib, 2) if kv_cache_mib is not None else None,
        "context_runtime_allowance_mib": round(context_runtime_mib, 2),
        "estimated_total_requirement_mib": round(required_total_mib, 2),
        "assumed_memory_budget_gib": round(assumed_memory_mib / 1024, 2),
        "memory_budget_kind": budget_kind,
        "runtime_buffer_mib": _INITIAL_RUNTIME_BUFFER_MIB,
        "safety_margin_mib": round(safety_margin_mib, 2),
        "all_file_weights_may_fit": all_file_bytes_fit,
    }

    if budget_kind == "system_ram":
        if all_file_bytes_fit:
            note = (
                "The GGUF file plus estimated KV cache and runtime buffers fits the currently "
                f"available system RAM with a {safety_margin_mib / 1024:.1f} GiB safety reserve. "
                "Keep N_GPU_LAYERS=0; model weights remain on the CPU. For Intel UHD, optional "
                "KQV offload remains controlled separately."
            )
        else:
            note = (
                "The GGUF file plus estimated KV cache, runtime buffers and safety reserve "
                "exceeds currently available system RAM. Keep N_GPU_LAYERS=0; consider freeing "
                "RAM, reducing N_CTX, or using a smaller model. This estimate does not assume "
                "that Windows paging will make the load safe."
            )
        return {
            **common,
            "assumed_vram_gib": 0.0,
            "assumed_system_ram_gib": round(assumed_memory_mib / 1024, 2),
            "estimated_gpu_weight_budget_mib": 0.0,
            "suggested_n_gpu_layers": 0,
            "suggested_cpu_moe": False,
            "suggested_n_cpu_moe": 0,
            "moe_layer_count": moe_layer_count if is_moe else None,
            "moe_layer_count_source": moe_layer_count_source if is_moe else None,
            "moe_offload_fraction": None,
            "note": note,
        }

    assumed_vram_gib = assumed_memory_mib / 1024
    if is_moe:
        if all_file_bytes_fit:
            suggested_n_cpu_moe = 0
            offload_basis = "all MoE expert weights fit with the estimated context and safety reserve"
            confidence = "medium"
            offload_fraction: float | None = 0.0
        elif moe_layer_count is not None and moe_layer_count > 0:
            suggested_n_cpu_moe = min(
                moe_layer_count,
                max(1, math.ceil(moe_layer_count * 0.75)),
            )
            offload_basis = (
                f"75% of {moe_layer_count} detected MoE layers "
                f"(source: {moe_layer_count_source or 'GGUF/tensor metadata'})"
            )
            confidence = "low"
            offload_fraction = 0.75
        else:
            suggested_n_cpu_moe = 20
            offload_basis = (
                "MoE is confirmed but no reliable MoE layer count is available; "
                "using the 20-layer minimum starting heuristic"
            )
            confidence = "very_low"
            offload_fraction = None

        size_assessment = (
            f"GGUF weights plus estimated context/runtime use {required_total_mib / 1024:.2f} GiB "
            f"of {assumed_vram_gib:.2f} GiB VRAM before the "
            f"{safety_margin_mib:g} MiB safety reserve."
            if all_file_bytes_fit else
            f"GGUF weights plus estimated context/runtime use {required_total_mib / 1024:.2f} GiB "
            f"of {assumed_vram_gib:.2f} GiB VRAM before the safety reserve; "
            "all expert weights are unlikely to fit."
        )
        return {
            **common,
            "assumed_vram_gib": round(assumed_vram_gib, 2),
            "assumed_system_ram_gib": None,
            "estimated_gpu_weight_budget_mib": round(weight_budget_mib, 2),
            "all_file_weights_may_fit": all_file_bytes_fit,
            "suggested_n_gpu_layers": -1,
            "suggested_cpu_moe": False,
            "suggested_n_cpu_moe": suggested_n_cpu_moe,
            "moe_layer_count": moe_layer_count,
            "moe_layer_count_source": moe_layer_count_source,
            "moe_offload_fraction": offload_fraction,
            "note": (
                f"{size_assessment} Initial placement: N_GPU_LAYERS=-1, "
                f"CPU_MOE=False, N_CPU_MOE={suggested_n_cpu_moe}; {offload_basis}. "
                "CPU_MOE remains OFF because it forces every MoE layer onto the CPU. "
                "Measured llama.cpp allocations guide later reload recommendations."
            ),
        }

    if all_file_bytes_fit:
        suggested_layers = -1
        note = (
            "The GGUF file plus estimated KV cache and runtime buffers fits the rough GPU budget. "
            "Start with all layers on GPU; measured llama.cpp allocations will refine this."
        )
    elif block_count and file_size_mib > 0:
        estimated_fraction = min(1.0, weight_budget_mib / file_size_mib)
        suggested_layers = max(
            0,
            min(block_count, int(math.floor(block_count * estimated_fraction))),
        )
        note = (
            "The combined file-size/context estimate exceeds VRAM. GPU-layer count is scaled "
            "against the remaining weight budget; layer sizes are not uniform."
        )
    else:
        suggested_layers = -1
        note = (
            "The combined estimate exceeds VRAM, but block_count is missing. "
            "The file size alone cannot estimate N_GPU_LAYERS."
        )

    return {
        **common,
        "assumed_vram_gib": round(assumed_vram_gib, 2),
        "assumed_system_ram_gib": None,
        "estimated_gpu_weight_budget_mib": round(weight_budget_mib, 2),
        "suggested_n_gpu_layers": suggested_layers,
        "suggested_cpu_moe": False,
        "suggested_n_cpu_moe": 0,
        "moe_layer_count": None,
        "moe_layer_count_source": None,
        "moe_offload_fraction": None,
        "note": note,
    }

def estimate_placement_for_context(
    model_info: Mapping[str, Any],
    *,
    n_ctx: int,
    gpu_vram_gib: float,
) -> dict[str, Any]:
    """Recalculate first-load placement for a user-selected context.

    The legacy ``gpu_vram_gib`` argument carries the active memory budget.
    The budget kind and safety margin are inherited from the initial estimate,
    so CPU/UHD modes continue using host RAM rather than being reinterpreted
    as VRAM. Successful llama.cpp allocations refine later recommendations.
    """
    file_size_bytes = _as_int(model_info.get("model_file_size_bytes"))
    context_limit = _as_int(model_info.get("training_context_length"))
    selected_context = _as_int(n_ctx)
    if file_size_bytes is None or file_size_bytes <= 0:
        raise ValueError("Valid GGUF file size is required for placement recalculation.")
    if context_limit is None or selected_context is None or not 256 <= selected_context <= context_limit:
        raise ValueError("Selected N_CTX must be within the GGUF n_ctx_train limit.")

    initial_guess = model_info.get("file_size_gpu_guess")
    initial_guess = initial_guess if isinstance(initial_guess, Mapping) else {}
    return _file_size_gpu_guess(
        file_size_bytes=file_size_bytes,
        block_count=_as_int(model_info.get("block_count")),
        is_moe=bool(model_info.get("is_moe")),
        moe_layer_count=_as_int(model_info.get("moe_layer_count")),
        moe_layer_count_source=(
            str(model_info.get("moe_layer_count_source"))
            if model_info.get("moe_layer_count_source") else None
        ),
        n_ctx=selected_context,
        full_attention_layer_count=_as_int(model_info.get("full_attention_layer_count")),
        full_attention_interval=_as_int(model_info.get("full_attention_interval")),
        attention_head_count=_as_int(model_info.get("attention_head_count")),
        attention_head_count_kv=_as_int(model_info.get("attention_head_count_kv")),
        embedding_length=_as_int(model_info.get("embedding_length")),
        key_length=_as_int(model_info.get("key_length")),
        value_length=_as_int(model_info.get("value_length")),
        gpu_vram_gib=float(gpu_vram_gib),
        memory_budget_kind=str(initial_guess.get("memory_budget_kind") or "vram"),
        memory_safety_margin_mib=(
            float(initial_guess["safety_margin_mib"])
            if initial_guess.get("safety_margin_mib") is not None else None
        ),
    )
