"""Best-effort GPU free-memory probes for initial GGUF placement estimates."""

from __future__ import annotations

import csv
import io
import json
import os
import re
import shutil
import subprocess
from collections.abc import Mapping
from typing import Any

from ..resource_limits import available_memory_bytes

_MIB = 1024 * 1024
_PROBE_TIMEOUT_SECONDS = 5


def uses_system_ram_budget(environ: Mapping[str, str] | None = None) -> bool:
    """Return whether the selected placement keeps model weights in host RAM."""
    source = os.environ if environ is None else environ
    backend = str(source.get("INVENLENS_COMPUTE_DEVICE_BACKEND", "")).strip().casefold()
    use_ram = str(
        source.get("INVENLENS_COMPUTE_DEVICE_USE_SYSTEM_RAM_BUDGET", "")
    ).strip().casefold()
    return backend == "cpu" or use_ram in {"1", "true", "yes", "on"}


def detect_available_ram_mib() -> float | None:
    """Return psutil's currently available physical RAM in MiB, when measurable."""
    try:
        available = available_memory_bytes()
    except Exception:
        return None
    if available is None or available <= 0:
        return None
    return available / _MIB


def _run(command: list[str]) -> str:
    """Run an optional GPU utility without exposing its errors to the UI."""
    return subprocess.check_output(
        command,
        text=True,
        stderr=subprocess.DEVNULL,
        timeout=_PROBE_TIMEOUT_SECONDS,
    )


def _nvidia_free_vram() -> tuple[int, int] | None:
    """Return free NVIDIA memory, restricted to the selected CUDA GPU if set."""
    executable = shutil.which("nvidia-smi")
    if not executable:
        return None

    selected_backend = os.environ.get("INVENLENS_COMPUTE_DEVICE_BACKEND", "").casefold()
    if selected_backend and selected_backend != "cuda":
        return None

    if selected_backend == "cuda":
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        tokens = {item.strip().casefold() for item in visible.split(",") if item.strip()}
        if not tokens:
            return None
        output = _run([
            executable,
            "--query-gpu=index,uuid,memory.free",
            "--format=csv,noheader,nounits",
        ])
        selected_values: list[int] = []
        for row in csv.reader(io.StringIO(output), skipinitialspace=True):
            if len(row) < 3:
                continue
            index = row[0].strip().casefold()
            uuid = row[1].strip().casefold()
            if index not in tokens and uuid not in tokens:
                continue
            try:
                free_mib = int(row[2].strip())
            except ValueError:
                continue
            if free_mib >= 0:
                selected_values.append(free_mib)
        return (sum(selected_values), len(selected_values)) if selected_values else None

    # Legacy path for callers outside the InvenLens device-selection startup.
    output = _run([
        executable,
        "--query-gpu=memory.free",
        "--format=csv,noheader,nounits",
    ])
    values: list[int] = []
    for line in output.splitlines():
        value = line.strip()
        if not value:
            continue
        try:
            free_mib = int(value)
        except ValueError:
            # Skip unsupported / N/A device rows without discarding valid GPUs.
            continue
        if free_mib >= 0:
            values.append(free_mib)

    return (sum(values), len(values)) if values else None


def _numeric_bytes(value: Any) -> int | None:
    """Convert a ROCm memory field to a byte count."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        return int(value) if value >= 0 else None
    if isinstance(value, str):
        value = value.strip().replace(",", "")
        if not value:
            return None
        try:
            parsed = int(value, 0)
        except ValueError:
            try:
                parsed = int(value)
            except ValueError:
                return None
        return parsed if parsed >= 0 else None
    return None


def _normalized_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


_TOTAL_KEYS = {
    "vramtotalmemoryb",
    "vramtotal",
    "totalvram",
    "vramtotalmemory",
}
_USED_KEYS = {
    "vramtotalusedmemoryb",
    "vramused",
    "usedvram",
    "vramusedmemory",
}


def _rocm_device_memory(node: Mapping[str, Any]) -> tuple[int, int] | None:
    """Read one ROCm card's (total bytes, used bytes), if both are present."""
    values = {_normalized_key(key): value for key, value in node.items()}
    total = used = None
    for key in _TOTAL_KEYS:
        if key in values:
            total = _numeric_bytes(values[key])
            if total is not None:
                break
    for key in _USED_KEYS:
        if key in values:
            used = _numeric_bytes(values[key])
            if used is not None:
                break
    if total is None or used is None or total < used:
        return None
    return total, used


def _collect_rocm_devices(data: Any) -> list[tuple[int, int]]:
    """Collect per-card memory fields from known and nested ROCm JSON layouts."""
    devices: list[tuple[int, int]] = []

    def visit(node: Any) -> None:
        if isinstance(node, Mapping):
            memory = _rocm_device_memory(node)
            if memory is not None:
                devices.append(memory)
                return
            for child in node.values():
                visit(child)
        elif isinstance(node, list):
            for child in node:
                visit(child)

    visit(data)
    return devices


def _amd_free_vram() -> tuple[int, int] | None:
    """Return (free MiB, GPU count) from AMD's rocm-smi, when available."""
    executable = shutil.which("rocm-smi")
    if not executable:
        return None

    output = _run([
        executable,
        "--showmeminfo",
        "vram",
        "--json",
    ])
    devices = _collect_rocm_devices(json.loads(output))
    if not devices:
        return None

    free_bytes = sum(max(0, total - used) for total, used in devices)
    return free_bytes // _MIB, len(devices)


def _selected_device_snapshot() -> int | None:
    """Return the startup free-memory snapshot for the selected accelerator."""
    raw_value = os.environ.get("INVENLENS_COMPUTE_DEVICE_FREE_MEMORY_MIB", "").strip()
    try:
        value = int(raw_value)
    except ValueError:
        return None
    return value if value >= 0 else None


def detect_free_vram() -> dict[str, Any]:
    """Probe free VRAM for the selected device, or combine vendors in legacy mode.

    A selected CUDA device is queried live by UUID/index, with its startup
    discovery reading as fallback. A selected Vulkan device uses its GGML
    startup memory reading because vendor utilities can report unrelated GPUs.
    CPU mode has no GPU budget. Without an InvenLens device selection, retain
    the original best-effort NVIDIA/AMD aggregation.
    """
    selected_backend = os.environ.get("INVENLENS_COMPUTE_DEVICE_BACKEND", "").casefold()
    if selected_backend == "cpu":
        return {
            "free_vram_mib": None,
            "gpu_count": 0,
            "sources": ["CPU selected; GPU placement is disabled"],
            "selected_backend": "cpu",
        }

    if selected_backend == "vulkan":
        free_mib = _selected_device_snapshot()
        if free_mib is not None:
            return {
                "free_vram_mib": free_mib,
                "gpu_count": 1,
                "sources": ["Selected Vulkan device (startup GGML memory reading)"],
                "selected_backend": "vulkan",
            }
        return {
            "free_vram_mib": None,
            "gpu_count": 0,
            "sources": [],
            "selected_backend": "vulkan",
        }

    if selected_backend == "cuda":
        try:
            result = _nvidia_free_vram()
        except Exception:
            result = None
        if result is not None:
            free_mib, gpu_count = result
            return {
                "free_vram_mib": free_mib,
                "gpu_count": gpu_count,
                "sources": ["Selected NVIDIA GPU (nvidia-smi)"],
                "selected_backend": "cuda",
            }
        free_mib = _selected_device_snapshot()
        if free_mib is not None:
            return {
                "free_vram_mib": free_mib,
                "gpu_count": 1,
                "sources": ["Selected CUDA device (startup memory reading; live probe unavailable)"],
                "selected_backend": "cuda",
            }
        return {
            "free_vram_mib": None,
            "gpu_count": 0,
            "sources": [],
            "selected_backend": "cuda",
        }

    readings: list[tuple[str, int, int]] = []
    for name, probe in (("NVIDIA (nvidia-smi)", _nvidia_free_vram), ("AMD (rocm-smi)", _amd_free_vram)):
        try:
            result = probe()
        except Exception:
            # GPU utilities are best-effort only; never block GGUF inspection.
            continue
        if result is None:
            continue
        free_mib, gpu_count = result
        if free_mib >= 0 and gpu_count > 0:
            readings.append((name, free_mib, gpu_count))

    total_free_mib = sum(item[1] for item in readings)
    if not readings or total_free_mib <= 0:
        return {
            "free_vram_mib": None,
            "gpu_count": 0,
            "sources": [],
            "selected_backend": "",
        }

    return {
        "free_vram_mib": total_free_mib,
        "gpu_count": sum(item[2] for item in readings),
        "sources": [item[0] for item in readings],
        "selected_backend": "",
    }

