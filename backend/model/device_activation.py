"""Apply a confirmed compute-device choice before llama.cpp initializes."""

from __future__ import annotations

import os
import json
from typing import Any, MutableMapping


def _device_priority(device: dict[str, Any]) -> tuple[int, int, str]:
    """Prefer discrete adapters when selecting the backend available to Knowledge."""
    device_class = str(device.get("device_class") or "").casefold()
    rank = {"discrete": 0, "integrated": 2, "other": 3}.get(device_class, 3)
    backend_rank = {"cuda": 0, "vulkan": 1}.get(str(device.get("backend") or "").casefold(), 9)
    return rank, backend_rank, str(device.get("device_id") or "")


def _active_accelerator_backend(
    device: dict[str, Any], device_inventory: dict[str, Any] | None,
) -> str:
    """Choose the sole accelerator backend exposed to this llama.cpp process."""
    backend = str(device.get("backend") or "cpu").casefold()
    if backend in {"cuda", "vulkan"}:
        return backend
    inventory_devices = (device_inventory or {}).get("devices", [])
    candidates = [
        item for item in inventory_devices
        if isinstance(item, dict) and item.get("backend") in {"cuda", "vulkan"}
        and isinstance(item.get("backend_index"), int)
        and int(item["backend_index"]) >= 0
    ]
    if not candidates:
        return ""
    return str(min(candidates, key=_device_priority).get("backend") or "").casefold()


def _knowledge_device_inventory(
    device_inventory: dict[str, Any] | None,
    selected_device: dict[str, Any],
    active_backend: str,
) -> list[dict[str, Any]]:
    """Expose CPU and all devices from the one active GGML accelerator backend."""
    cpu = {
        "device_id": "cpu", "backend": "cpu", "backend_index": None,
        "device_index": None, "name": "CPU", "description": "CPU execution",
        "vendor": "System", "device_class": "cpu",
    }
    if not active_backend:
        return [cpu]
    candidates = [
        dict(item) for item in (device_inventory or {}).get("devices", [])
        if isinstance(item, dict) and item.get("backend") == active_backend
        and isinstance(item.get("backend_index"), int)
        and int(item["backend_index"]) >= 0
    ]
    if selected_device.get("backend") == active_backend and not any(
        item.get("device_id") == selected_device.get("device_id") for item in candidates
    ):
        candidates.append(dict(selected_device))
    candidates.sort(key=lambda item: int(item.get("backend_index", 0)))
    for item in candidates:
        # llama.cpp's main_gpu addresses devices within the visible backend.
        item["device_index"] = int(item["backend_index"])
    return [cpu, *candidates]


def build_device_environment(
    device: dict[str, Any],
    *,
    base_environment: MutableMapping[str, str] | None = None,
    device_inventory: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Expose one llama.cpp accelerator backend and pin each model by main_gpu.

    All devices from the selected backend remain visible so Knowledge can use
    a different physical GPU from the chat model. The other backend is hidden
    because llama.cpp's main_gpu index is backend-local; mixing CUDA and Vulkan
    ordinals in one process would make per-model selection ambiguous.
    """
    environment = dict(os.environ if base_environment is None else base_environment)
    backend = str(device.get("backend") or "cpu").casefold()
    if backend not in {"cuda", "vulkan", "cpu"}:
        raise ValueError(f"Unsupported compute backend: {backend!r}")

    active_backend = _active_accelerator_backend(device, device_inventory)
    environment.pop("CUDA_VISIBLE_DEVICES", None)
    environment.pop("GGML_VK_VISIBLE_DEVICES", None)
    if active_backend == "cuda":
        environment["GGML_VK_VISIBLE_DEVICES"] = ""
    elif active_backend == "vulkan":
        environment["CUDA_VISIBLE_DEVICES"] = ""
    else:
        environment["CUDA_VISIBLE_DEVICES"] = ""
        environment["GGML_VK_VISIBLE_DEVICES"] = ""

    index = device.get("backend_index")
    if backend in {"cuda", "vulkan"} and (
        isinstance(index, bool) or not isinstance(index, int) or index < 0
    ):
        raise ValueError(f"The selected {backend.upper()} device has no valid backend index.")

    environment["INVENLENS_COMPUTE_DEVICE_BACKEND"] = backend
    environment["INVENLENS_COMPUTE_DEVICE_ID"] = str(device.get("device_id") or backend)
    environment["INVENLENS_COMPUTE_DEVICE_INDEX"] = (
        str(index) if isinstance(index, int) and not isinstance(index, bool) else ""
    )
    environment["INVENLENS_LLAMA_ACCELERATOR_BACKEND"] = active_backend
    available_devices = _knowledge_device_inventory(
        device_inventory, device, active_backend,
    )
    environment["INVENLENS_AVAILABLE_COMPUTE_DEVICES"] = json.dumps(
        available_devices, ensure_ascii=False, separators=(",", ":")
    )

    # Knowledge placement is now independently selected per model. Keep these
    # legacy flags explicitly disabled so old installs cannot force a device.
    environment["INVENLENS_FORCE_KNOWLEDGE_CPU"] = "0"
    environment["INVENLENS_FORCE_KNOWLEDGE_GPU"] = "0"
    use_system_ram_budget = backend == "cpu" or str(device.get("device_class") or "").casefold() == "integrated"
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
    device_inventory: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Apply the selected device masks to the current process environment."""
    target = os.environ if environ is None else environ
    configured = build_device_environment(
        device, base_environment=target, device_inventory=device_inventory
    )
    target.clear()
    target.update(configured)
    return {
        "backend": str(device.get("backend") or "cpu").casefold(),
        "device_id": target.get("INVENLENS_COMPUTE_DEVICE_ID", "cpu"),
        "CUDA_VISIBLE_DEVICES": target.get("CUDA_VISIBLE_DEVICES", ""),
        "GGML_VK_VISIBLE_DEVICES": target.get("GGML_VK_VISIBLE_DEVICES", ""),
        "accelerator_backend": target.get("INVENLENS_LLAMA_ACCELERATOR_BACKEND", ""),
        "available_device_count": str(len(_knowledge_device_inventory(
            device_inventory, device, target.get("INVENLENS_LLAMA_ACCELERATOR_BACKEND", "")
        ))),
        "use_system_ram_budget": target.get(
            "INVENLENS_COMPUTE_DEVICE_USE_SYSTEM_RAM_BUDGET", "0"
        ),
    }
