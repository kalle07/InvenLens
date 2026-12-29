"""Persist the user's preferred compute device between InvenLens starts."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any

PREFERENCE_FILENAME = "compute_device.json"
PREFERENCE_SCHEMA_VERSION = 1


def preference_path(settings_directory: Path) -> Path:
    """Return the canonical compute-device preference file path."""
    return Path(settings_directory) / PREFERENCE_FILENAME


def load_preferred_device(settings_directory: Path) -> dict[str, Any] | None:
    """Load a previously confirmed device preference, or return None."""
    path = preference_path(settings_directory)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None

    if not isinstance(payload, dict) or payload.get("schema_version") != PREFERENCE_SCHEMA_VERSION:
        return None
    device_id = payload.get("device_id")
    if not isinstance(device_id, str) or not device_id.strip():
        return None
    return {
        "device_id": device_id,
        "backend": str(payload.get("backend") or ""),
        "name": str(payload.get("name") or ""),
    }


def save_preferred_device(settings_directory: Path, device: dict[str, Any]) -> Path:
    """Atomically persist one explicitly selected compute device."""
    device_id = device.get("device_id")
    if not isinstance(device_id, str) or not device_id.strip():
        raise ValueError("A valid device_id is required to save a compute-device preference.")

    directory = Path(settings_directory)
    directory.mkdir(parents=True, exist_ok=True)
    destination = preference_path(directory)
    payload = {
        "schema_version": PREFERENCE_SCHEMA_VERSION,
        "device_id": device_id,
        "backend": str(device.get("backend") or ""),
        "name": str(device.get("description") or device.get("name") or ""),
    }

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f"{destination.name}.",
            suffix=".tmp",
            dir=directory,
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, destination)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return destination


def resolve_startup_device(
    inventory: dict[str, Any],
    preference: dict[str, Any] | None,
) -> tuple[dict[str, Any], str]:
    """Restore an available preference, otherwise use the current recommendation.

    A missing remembered device is not deleted. This allows the user to reconnect
    an external GPU and have the saved preference become valid again later.
    """
    devices = [
        device for device in inventory.get("devices", [])
        if (
            isinstance(device, dict)
            and isinstance(device.get("device_id"), str)
            and device.get("backend") in {"cuda", "vulkan", "cpu"}
        )
    ]
    by_id = {device["device_id"]: device for device in devices}

    preferred_id = preference.get("device_id") if isinstance(preference, dict) else None
    if isinstance(preferred_id, str) and preferred_id in by_id:
        return by_id[preferred_id], "remembered"

    recommended_id = inventory.get("recommended_device_id")
    if isinstance(recommended_id, str) and recommended_id in by_id:
        return by_id[recommended_id], "recommended"

    cpu = next((device for device in devices if device.get("backend") == "cpu"), None)
    if cpu is not None:
        return cpu, "cpu_fallback"

    return {
        "device_id": "cpu",
        "backend": "cpu",
        "name": "CPU",
        "description": "CPU execution (always available)",
        "vendor": "Unknown",
        "integrated": False,
        "device_class": "cpu",
        "free_memory_bytes": None,
        "total_memory_bytes": None,
        "free_memory_gib": None,
        "total_memory_gib": None,
        "source": "fallback",
    }, "cpu_fallback"
