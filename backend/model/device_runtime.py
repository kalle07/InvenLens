"""Per-model compute-device selection for the shared llama.cpp runtime."""

from __future__ import annotations

import json
import os
from typing import Any


def available_model_devices() -> list[dict[str, Any]]:
    """Return CPU and accelerator devices exposed by the active llama.cpp backend."""
    raw = os.environ.get("INVENLENS_AVAILABLE_COMPUTE_DEVICES", "")
    try:
        parsed = json.loads(raw) if raw else []
    except (TypeError, ValueError):
        parsed = []
    devices = [item for item in parsed if isinstance(item, dict)] if isinstance(parsed, list) else []
    cpu = next((dict(item) for item in devices if item.get("backend") == "cpu"), None)
    if cpu is None:
        cpu = {
            "device_id": "cpu", "backend": "cpu", "backend_index": None,
            "name": "CPU", "description": "CPU execution", "vendor": "System",
            "device_class": "cpu", "free_memory_bytes": None, "total_memory_bytes": None,
        }
    accelerators = []
    for raw_item in devices:
        if raw_item.get("backend") not in {"cuda", "vulkan"}:
            continue
        item = dict(raw_item)
        index = item.get("device_index", item.get("backend_index"))
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            continue
        item["device_index"] = index
        accelerators.append(item)
    accelerators.sort(key=lambda item: (str(item.get("backend") or ""), int(item["device_index"])))
    return [cpu, *accelerators]


def default_model_device() -> dict[str, Any]:
    """Return the startup-selected application device, or CPU as a safe fallback."""
    wanted = os.environ.get("INVENLENS_COMPUTE_DEVICE_ID", "cpu").strip()
    for device in available_model_devices():
        if str(device.get("device_id") or "") == wanted:
            return device
    return next((item for item in available_model_devices() if item.get("backend") == "cpu"), {
        "device_id": "cpu", "backend": "cpu", "backend_index": None,
        "name": "CPU", "description": "CPU execution", "device_class": "cpu",
    })


def resolve_model_device(device_id: str | None = None) -> dict[str, Any]:
    """Resolve one explicit Knowledge model device against the startup inventory."""
    wanted = str(device_id or "").strip()
    if not wanted:
        return default_model_device()
    for device in available_model_devices():
        if str(device.get("device_id") or "") == wanted:
            return device
    raise ValueError(
        f"Compute device '{wanted}' is not available in the active llama.cpp backend. "
        "Refresh the device list or select another device."
    )


def model_device_constructor_options(
    device: dict[str, Any], llama_cpp_module: Any,
) -> dict[str, Any]:
    """Return llama.cpp constructor arguments that pin one model to one device."""
    backend = str(device.get("backend") or "cpu").casefold()
    if backend == "cpu":
        return {
            "n_gpu_layers": 0,
            "offload_kqv": False,
            "op_offload": False,
        }
    if backend not in {"cuda", "vulkan"}:
        raise ValueError(f"Unsupported model device backend: {backend!r}.")
    index = device.get("device_index", device.get("backend_index"))
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError(f"Selected {backend.upper()} device has no valid device index.")
    # LLAMA_SPLIT_MODE_NONE pins every offloaded layer to main_gpu instead of
    # spreading the model over all visible accelerators.
    split_mode = getattr(llama_cpp_module, "LLAMA_SPLIT_MODE_NONE", 0)
    return {"main_gpu": int(index), "split_mode": split_mode}


def _public_device_name(item: dict[str, Any]) -> str:
    """Return one concise hardware name, avoiding generic backend duplicates."""
    backend = str(item.get("backend") or "cpu").casefold()
    if backend == "cpu":
        return "CPU"

    name = str(item.get("name") or "").strip()
    description = str(item.get("description") or "").strip()

    def is_generic(value: str) -> bool:
        normalized = value.casefold().replace("_", " ").strip()
        if normalized in {backend, f"ggml {backend}"}:
            return True
        return normalized.startswith(backend) and normalized[len(backend):].strip(" #0123456789") == ""

    if not name or is_generic(name):
        if description and not is_generic(description):
            return description
        index = item.get("device_index", item.get("backend_index"))
        suffix = f" {index}" if isinstance(index, int) and not isinstance(index, bool) else ""
        backend_label = "CUDA" if backend == "cuda" else backend.title()
        return f"{backend_label} device{suffix}"
    return name


def public_model_devices() -> list[dict[str, Any]]:
    """Return compact UI-safe device records without internal memory snapshots."""
    devices = available_model_devices()
    labels = [_public_device_name(item) for item in devices]
    label_counts = {label: labels.count(label) for label in set(labels)}
    result = []
    for item, display_name in zip(devices, labels):
        backend = str(item.get("backend") or "cpu")
        if label_counts[display_name] > 1 and backend != "cpu":
            index = item.get("device_index", item.get("backend_index"))
            if isinstance(index, int) and not isinstance(index, bool):
                backend_label = "CUDA" if backend == "cuda" else backend.title()
                display_name = f"{display_name} ({backend_label} {index})"
        description = str(item.get("description") or item.get("name") or "Device")
        result.append({
            "device_id": str(item.get("device_id") or "cpu"),
            "backend": backend,
            "name": display_name,
            "display_name": display_name,
            "description": description,
            "device_index": item.get("device_index"),
            "device_class": str(item.get("device_class") or ""),
        })
    return result
