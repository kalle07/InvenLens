"""Parse backend-independent device and host allocation facts from llama.cpp logs."""

from __future__ import annotations

import re


_LABEL_PATTERN = r"[A-Za-z][A-Za-z0-9_-]*"


def _numeric_values(text: str, pattern: str) -> list[float]:
    return [float(value) for value in re.findall(pattern, text, re.IGNORECASE)]


def _sum_mib(text: str, pattern: str) -> float:
    return sum(_numeric_values(text, pattern))


def _last_int(text: str, pattern: str) -> int | None:
    matches = re.findall(pattern, text, re.IGNORECASE)
    return int(matches[-1]) if matches else None


def _is_host_memory_label(label: str) -> bool:
    """Classify explicit CPU/host labels without maintaining a GPU backend list."""
    normalized = label.strip().casefold()
    return (
        normalized == "host"
        or normalized.startswith("cpu")
        or normalized.endswith("_host")
        or normalized.endswith("-host")
    )


def _memory_buffer_totals(
    text: str,
    buffer_kind_pattern: str,
) -> tuple[float, float]:
    """Return (device MiB, host MiB), taking the largest repeat per label.

    llama.cpp can print a reservation more than once while reserving scheduler
    graphs. Keep the maximum per label, then sum distinct device/host labels.
    Any indexed or named non-host backend is treated as device memory; CPU,
    CPU_Mapped and *_Host labels are always kept out of the device budget.
    """
    pattern = re.compile(
        rf"(?P<label>{_LABEL_PATTERN})\s+(?:{buffer_kind_pattern})\s+"
        rf"buffer size\s*=\s*(?P<mib>[\d.]+)\s*MiB",
        re.IGNORECASE,
    )
    device_values: dict[str, float] = {}
    host_values: dict[str, float] = {}
    for match in pattern.finditer(text):
        label = match.group("label")
        value = float(match.group("mib"))
        target = host_values if _is_host_memory_label(label) else device_values
        key = label.casefold()
        target[key] = max(target.get(key, 0.0), value)
    return sum(device_values.values()), sum(host_values.values())


def _max_per_device(text: str, buffer_kind_pattern: str) -> float:
    """Sum the largest reported allocation per non-host device label."""
    return _memory_buffer_totals(text, buffer_kind_pattern)[0]


def _sum_per_host(text: str, buffer_kind_pattern: str) -> float:
    """Sum host allocations for a buffer kind, separately from device VRAM."""
    return _memory_buffer_totals(text, buffer_kind_pattern)[1]



def _device_info(text: str) -> tuple[float | None, float | None, str | None]:
    """Return free/total device memory and names for any non-host backend."""
    free_by_device: dict[str, float] = {}
    names: dict[str, str] = {}
    pattern = re.compile(
        rf"using device (?P<label>{_LABEL_PATTERN})\s*\((?P<name>.*?)\).*?"
        rf"-\s*(?P<free>[\d.]+)\s*MiB free",
        re.IGNORECASE,
    )
    for match in pattern.finditer(text):
        label = match.group("label")
        if _is_host_memory_label(label):
            continue
        key = label.casefold()
        free_by_device[key] = float(match.group("free"))
        names[key] = match.group("name").strip()

    total_match = re.search(
        r"Total VRAM:\s*([\d.]+)\s*MiB", text, re.IGNORECASE
    )
    total_vram = float(total_match.group(1)) if total_match else None
    free_vram = sum(free_by_device.values()) if free_by_device else None
    device_name = ", ".join(names[key] for key in sorted(names)) or None
    return free_vram, total_vram, device_name


def _model_parameter_label(text: str) -> str | None:
    match = re.search(r"model params\s*=\s*([\d.]+\s*[BKMT]?)", text, re.IGNORECASE)
    if match:
        return re.sub(r"\s+", "", match.group(1)).lower()

    value = _last_int(text, r"\bgeneral\.parameter_count\b[^\n=]*=\s*(\d+)")
    return str(value) if value is not None else None
