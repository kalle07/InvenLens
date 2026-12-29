"""Apply a confirmed compute-device choice before llama.cpp initializes."""

from __future__ import annotations

import os
import re
from typing import Any, MutableMapping


def _cuda_visibility_value(device: dict[str, Any]) -> str:
    """Return a stable CUDA UUID when possible, otherwise its device index."""
    device_id = str(device.get("device_id") or "")
    match = re.match(r"^cuda:(GPU-[^:]+|MIG-[^:]+)$", device_id, re.IGNORECASE)
    if match:
        return match.group(1)

    index = device.get("backend_index")
    if index is None:
        match = re.match(r"^cuda:(?:index:)?(\d+)$", device_id, re.IGNORECASE)
        if match:
            index = int(match.group(1))
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError("The selected CUDA device has no valid UUID or device index.")
    return str(index)


def _force_knowledge_models_to_cpu(device: dict[str, Any]) -> bool:
    """Keep Knowledge models on CPU for CPU-only and Intel UHD selections."""
    backend = str(device.get("backend") or "cpu").casefold()
    if backend == "cpu":
        return True

    vendor = str(device.get("vendor") or "").casefold()
    name = str(device.get("name") or "")
    description = str(device.get("description") or "")
    device_text = f"{name} {description}".casefold()
    return vendor == "intel" and re.search(r"\buhd\b", device_text) is not None


def _force_knowledge_models_to_gpu(device: dict[str, Any]) -> bool:
    """Use the selected dedicated CUDA/Vulkan GPU for both Knowledge models."""
    backend = str(device.get("backend") or "").casefold()
    if backend not in {"cuda", "vulkan"}:
        return False

    device_class = str(device.get("device_class") or "").casefold()
    if device_class in {"cpu", "integrated"}:
        return False

    # Dedicated/unknown non-integrated accelerators use GPU placement. Older
    # saved inventories may not have device_class, so integrated metadata is
    # also checked explicitly.
    return not bool(device.get("integrated"))


def build_device_environment(
    device: dict[str, Any],
    *,
    base_environment: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    """Build environment masks so only the selected backend/device is visible.

    CUDA's standard CUDA_VISIBLE_DEVICES accepts a GPU UUID or physical index.
    llama.cpp's Vulkan backend uses GGML_VK_VISIBLE_DEVICES with Vulkan device
    indices. Empty masks hide devices from the unselected backend. CPU mode
    hides both accelerator backends.
    """
    environment = dict(os.environ if base_environment is None else base_environment)
    backend = str(device.get("backend") or "cpu").casefold()

    # Always replace inherited masks: user-shell settings must not override the
    # explicit selection saved by InvenLens.
    environment.pop("CUDA_VISIBLE_DEVICES", None)
    environment.pop("GGML_VK_VISIBLE_DEVICES", None)

    index = device.get("backend_index")
    if backend == "cuda":
        environment["CUDA_VISIBLE_DEVICES"] = _cuda_visibility_value(device)
        environment["GGML_VK_VISIBLE_DEVICES"] = ""
    elif backend == "vulkan":
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError("The selected Vulkan device has no valid backend index.")
        environment["CUDA_VISIBLE_DEVICES"] = ""
        environment["GGML_VK_VISIBLE_DEVICES"] = str(index)
    elif backend == "cpu":
        environment["CUDA_VISIBLE_DEVICES"] = ""
        environment["GGML_VK_VISIBLE_DEVICES"] = ""
    else:
        raise ValueError(f"Unsupported compute backend: {backend!r}")

    # These lightweight values let the first-load estimator use the selected
    # device's memory budget instead of accidentally summing every GPU in the
    # machine. CUDA is queried live by UUID; Vulkan uses this discovery snapshot.
    environment["INVENLENS_COMPUTE_DEVICE_BACKEND"] = backend
    environment["INVENLENS_COMPUTE_DEVICE_ID"] = str(device.get("device_id") or backend)
    environment["INVENLENS_COMPUTE_DEVICE_INDEX"] = (
        str(index) if isinstance(index, int) and not isinstance(index, bool) else ""
    )
    force_knowledge_cpu = _force_knowledge_models_to_cpu(device)
    force_knowledge_gpu = (
        not force_knowledge_cpu and _force_knowledge_models_to_gpu(device)
    )
    environment["INVENLENS_FORCE_KNOWLEDGE_CPU"] = "1" if force_knowledge_cpu else "0"
    environment["INVENLENS_FORCE_KNOWLEDGE_GPU"] = "1" if force_knowledge_gpu else "0"
    use_system_ram_budget = backend == "cpu" or force_knowledge_cpu
    environment["INVENLENS_COMPUTE_DEVICE_USE_SYSTEM_RAM_BUDGET"] = (
        "1" if use_system_ram_budget else "0"
    )
    free_bytes = device.get("free_memory_bytes")
    total_bytes = device.get("total_memory_bytes")
    environment["INVENLENS_COMPUTE_DEVICE_FREE_MEMORY_MIB"] = (
        str(int(free_bytes) // (1024 * 1024))
        if isinstance(free_bytes, (int, float)) and free_bytes >= 0 else ""
    )
    environment["INVENLENS_COMPUTE_DEVICE_TOTAL_MEMORY_MIB"] = (
        str(int(total_bytes) // (1024 * 1024))
        if isinstance(total_bytes, (int, float)) and total_bytes >= 0 else ""
    )
    return environment


def apply_device_environment(
    device: dict[str, Any],
    *,
    environ: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    """Apply the selected device masks to the current process environment."""
    target = os.environ if environ is None else environ
    configured = build_device_environment(device, base_environment=target)
    target.clear()
    target.update(configured)
    return {
        "backend": str(device.get("backend") or "cpu").casefold(),
        "device_id": target.get("INVENLENS_COMPUTE_DEVICE_ID", "cpu"),
        "CUDA_VISIBLE_DEVICES": target.get("CUDA_VISIBLE_DEVICES", ""),
        "GGML_VK_VISIBLE_DEVICES": target.get("GGML_VK_VISIBLE_DEVICES", ""),
        "force_knowledge_cpu": target.get("INVENLENS_FORCE_KNOWLEDGE_CPU", "0"),
        "force_knowledge_gpu": target.get("INVENLENS_FORCE_KNOWLEDGE_GPU", "0"),
        "use_system_ram_budget": target.get(
            "INVENLENS_COMPUTE_DEVICE_USE_SYSTEM_RAM_BUDGET", "0"
        ),
    }
