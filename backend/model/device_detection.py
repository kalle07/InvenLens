"""Discover the llama.cpp backends and compute devices available at startup.

This module is deliberately isolated from model loading. Vulkan/CUDA backend
libraries are inspected in a short-lived helper process so a later device mask
can be applied before the main application initializes llama.cpp.
"""

from __future__ import annotations

import csv
import ctypes
import importlib.util
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

_PROBE_TIMEOUT_SECONDS = 8
_BYTES_PER_GIB = 1024**3


def _package_library_directory() -> Path | None:
    """Find the llama_cpp/lib folder in source and PyInstaller onedir builds."""
    candidates: list[Path] = []
    try:
        spec = importlib.util.find_spec("llama_cpp")
    except (ImportError, ModuleNotFoundError, ValueError):
        spec = None

    if spec is not None:
        for package_path in spec.submodule_search_locations or ():
            candidates.append(Path(package_path) / "lib")
        if spec.origin:
            candidates.append(Path(spec.origin).resolve().parent / "lib")

    bundle_root = getattr(sys, "_MEIPASS", None)
    if bundle_root:
        candidates.append(Path(bundle_root) / "llama_cpp" / "lib")

    executable_dir = Path(sys.executable).resolve().parent
    candidates.extend((
        executable_dir / "_internal" / "llama_cpp" / "lib",
        executable_dir / "llama_cpp" / "lib",
    ))

    seen: set[str] = set()
    for candidate in candidates:
        key = os.path.normcase(str(candidate))
        if key in seen:
            continue
        seen.add(key)
        if candidate.is_dir():
            return candidate.resolve()
    return None


def _backend_library_files(lib_dir: Path | None) -> dict[str, str | None]:
    """Return the detected CUDA/Vulkan plugin filenames without loading them."""
    found = {"cuda": None, "vulkan": None}
    if lib_dir is None:
        return found

    try:
        files = sorted(path for path in lib_dir.iterdir() if path.is_file())
    except OSError:
        return found

    for path in files:
        name = path.name.casefold()
        for backend in found:
            if name == f"ggml-{backend}.dll" or name == f"libggml-{backend}.so" or name == f"libggml-{backend}.dylib":
                found[backend] = path.name
    return found


def _parse_memory_mib(value: str) -> int | None:
    """Parse an nvidia-smi memory column into MiB, excluding N/A values."""
    clean = value.strip().replace("MiB", "").strip()
    if not clean or clean.casefold() in {"n/a", "[n/a]", "not supported"}:
        return None
    try:
        parsed = int(clean)
    except ValueError:
        return None
    return parsed if parsed >= 0 else None


def _classify_vendor(name: str, description: str) -> str:
    """Infer a display vendor from the device name and description."""
    value = f"{name} {description}".casefold()
    if any(token in value for token in ("nvidia", "geforce", "quadro", "tesla")):
        return "NVIDIA"
    if any(token in value for token in ("amd", "radeon", "advanced micro devices")):
        return "AMD"
    if "intel" in value or any(token in value for token in ("iris xe", "uhd graphics", "arc graphics")):
        return "Intel"
    return "Unknown"


def _is_integrated_device(name: str, description: str) -> bool:
    """Identify integrated graphics, including Intel Arc iGPU naming."""
    value = f"{name} {description}".casefold()
    if any(token in value for token in (
        "integrated", "intel uhd", "intel iris", "iris xe", "radeon 780m",
        "radeon 760m", "radeon 680m", "radeon 660m", "radeon graphics", "apu",
    )):
        return True

    # Intel now uses "Arc Graphics" for some integrated GPUs too. Discrete
    # Arc boards have recognizable A/B-series or Arc Pro A-series model IDs.
    if "intel" in value and "arc" in value:
        return not bool(re.search(
            r"\barc(?:\s*\(tm\))?(?:\s+pro)?\s+[ab]\d{2,4}[a-z]?\b",
            value,
        ))
    return False


def _classify_device_class(
    backend: str,
    vendor: str,
    name: str,
    description: str,
    integrated: bool,
) -> str:
    """Classify a device for discrete-GPU-first recommendation ranking."""
    if backend == "cpu":
        return "cpu"
    # The CUDA backend is NVIDIA-specific even when GGML exposes only a
    # generic name such as "CUDA0" instead of the physical GPU model.
    if backend == "cuda":
        return "discrete"
    if integrated:
        return "integrated"

    value = f"{name} {description}".casefold()
    if vendor in {"NVIDIA", "AMD"}:
        return "discrete"
    if vendor == "Intel" and "arc" in value:
        return "discrete"
    return "other"


def _device_priority_rank(device: dict[str, Any]) -> int:
    """Rank dedicated GPUs first, CPU-only second, and other Vulkan devices last."""
    device_class = device.get("device_class")
    if device_class is None:
        backend = str(device.get("backend") or "").casefold()
        name = str(device.get("name") or "")
        description = str(device.get("description") or name)
        vendor = str(device.get("vendor") or _classify_vendor(name, description))
        integrated = bool(device.get("integrated")) or _is_integrated_device(
            name, description
        )
        device_class = _classify_device_class(
            backend, vendor, name, description, integrated
        )
    # Do not let an unclassified Vulkan adapter outrank the CPU merely
    # because it reports a large shared-memory pool. Only known dedicated
    # NVIDIA/AMD GPUs and discrete Intel Arc boards belong in tier 1.
    return {"discrete": 0, "cpu": 1, "integrated": 2, "other": 3}.get(
        str(device_class), 3
    )


def _make_device(
    *,
    backend: str,
    index: int | None,
    name: str,
    description: str,
    free_bytes: int | None,
    total_bytes: int | None,
    stable_id: str | None = None,
    source: str,
) -> dict[str, Any]:
    """Build a JSON-safe device record shared by all discovery methods."""
    vendor = _classify_vendor(name, description)
    integrated = _is_integrated_device(name, description)
    device_class = _classify_device_class(
        backend, vendor, name, description, integrated
    )
    device_id = stable_id or f"{backend}:{index if index is not None else 'unknown'}:{name.casefold()}"
    return {
        "device_id": device_id,
        "backend": backend,
        "backend_index": index,
        "name": name,
        "description": description,
        "vendor": vendor,
        "integrated": integrated,
        "device_class": device_class,
        "free_memory_bytes": free_bytes,
        "total_memory_bytes": total_bytes,
        "free_memory_gib": round(free_bytes / _BYTES_PER_GIB, 3) if free_bytes is not None else None,
        "total_memory_gib": round(total_bytes / _BYTES_PER_GIB, 3) if total_bytes is not None else None,
        "source": source,
    }


def _run_nvidia_smi() -> list[dict[str, Any]]:
    """Enumerate NVIDIA devices and per-GPU memory through nvidia-smi."""
    executable = shutil.which("nvidia-smi")
    if not executable:
        return []

    command = [
        executable,
        "--query-gpu=index,uuid,name,memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ]
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=_PROBE_TIMEOUT_SECONDS,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )

    devices: list[dict[str, Any]] = []
    for row in csv.reader(io.StringIO(completed.stdout), skipinitialspace=True):
        if len(row) < 5:
            continue
        try:
            index = int(row[0].strip())
        except ValueError:
            continue
        uuid = row[1].strip()
        name = row[2].strip() or f"NVIDIA GPU {index}"
        free_mib = _parse_memory_mib(row[3])
        total_mib = _parse_memory_mib(row[4])
        devices.append(_make_device(
            backend="cuda",
            index=index,
            name=name,
            description=name,
            free_bytes=free_mib * 1024**2 if free_mib is not None else None,
            total_bytes=total_mib * 1024**2 if total_mib is not None else None,
            stable_id=f"cuda:{uuid}" if uuid and uuid.casefold() not in {"n/a", "[n/a]"} else f"cuda:index:{index}",
            source="nvidia-smi",
        ))
    return devices


def _decode_native_string(value: bytes | None) -> str:
    return value.decode("utf-8", errors="replace") if value else ""


def _vulkan_physical_device_names() -> list[str]:
    """Read physical Vulkan adapter names through the Windows Vulkan loader.

    GGML's generic backend API can report names such as ``VULKAN0`` and a
    description of just ``Vulkan``. The Vulkan loader exposes the actual
    physical-device model names. This runs only inside the isolated startup
    probe process and does not initialize llama.cpp in the main process.
    """
    if os.name != "nt" or not hasattr(ctypes, "WinDLL"):
        return []

    class VkApplicationInfo(ctypes.Structure):
        _fields_ = [
            ("sType", ctypes.c_uint32),
            ("pNext", ctypes.c_void_p),
            ("pApplicationName", ctypes.c_char_p),
            ("applicationVersion", ctypes.c_uint32),
            ("pEngineName", ctypes.c_char_p),
            ("engineVersion", ctypes.c_uint32),
            ("apiVersion", ctypes.c_uint32),
        ]

    class VkInstanceCreateInfo(ctypes.Structure):
        _fields_ = [
            ("sType", ctypes.c_uint32),
            ("pNext", ctypes.c_void_p),
            ("flags", ctypes.c_uint32),
            ("pApplicationInfo", ctypes.POINTER(VkApplicationInfo)),
            ("enabledLayerCount", ctypes.c_uint32),
            ("ppEnabledLayerNames", ctypes.POINTER(ctypes.c_char_p)),
            ("enabledExtensionCount", ctypes.c_uint32),
            ("ppEnabledExtensionNames", ctypes.POINTER(ctypes.c_char_p)),
        ]

    instance = ctypes.c_void_p()
    try:
        loader = ctypes.WinDLL("vulkan-1.dll")
        create_instance = loader.vkCreateInstance
        enumerate_devices = loader.vkEnumeratePhysicalDevices
        get_properties = loader.vkGetPhysicalDeviceProperties
        destroy_instance = loader.vkDestroyInstance

        create_instance.argtypes = [
            ctypes.POINTER(VkInstanceCreateInfo), ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        create_instance.restype = ctypes.c_int32
        enumerate_devices.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        enumerate_devices.restype = ctypes.c_int32
        get_properties.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        get_properties.restype = None
        destroy_instance.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        destroy_instance.restype = None

        app_info = VkApplicationInfo(
            0, None, b"InvenLens device probe", 1,
            b"InvenLens", 1, 1 << 22,
        )
        create_info = VkInstanceCreateInfo(
            1, None, 0, ctypes.pointer(app_info), 0, None, 0, None,
        )
        if create_instance(ctypes.byref(create_info), None, ctypes.byref(instance)) != 0:
            return []

        count = ctypes.c_uint32()
        if enumerate_devices(instance, ctypes.byref(count), None) != 0 or count.value == 0:
            return []
        handles = (ctypes.c_void_p * count.value)()
        if enumerate_devices(instance, ctypes.byref(count), handles) != 0:
            return []

        names: list[str] = []
        for handle in handles[:count.value]:
            # VkPhysicalDeviceProperties begins with five uint32 fields
            # followed by deviceName[256]. Allocate the complete native
            # structure buffer while reading only this stable prefix.
            properties = ctypes.create_string_buffer(4096)
            get_properties(handle, ctypes.byref(properties))
            raw_name = properties.raw[20:276].split(b"\0", 1)[0]
            name = raw_name.decode("utf-8", errors="replace").strip()
            names.append(name)
        return names
    except (OSError, AttributeError, TypeError, ValueError):
        return []
    finally:
        if instance.value:
            try:
                destroy_instance(instance, None)
            except (OSError, AttributeError, TypeError):
                pass


def _apply_vulkan_physical_names(
    devices: list[dict[str, Any]], physical_names: list[str],
) -> None:
    """Replace generic GGML Vulkan labels when enumeration order matches."""
    vulkan_devices = [item for item in devices if item.get("backend") == "vulkan"]
    if not vulkan_devices or not physical_names:
        return
    indices = sorted(
        int(item.get("backend_index", -1)) for item in vulkan_devices
        if isinstance(item.get("backend_index"), int)
        and not isinstance(item.get("backend_index"), bool)
    )
    # Only apply ordinal matching when both APIs expose the same complete,
    # zero-based adapter list. Avoid assigning the wrong model name if GGML
    # filtered an unsupported physical device.
    if indices != list(range(len(vulkan_devices))) or len(physical_names) != len(vulkan_devices):
        return
    for item in vulkan_devices:
        index = int(item["backend_index"])
        physical_name = str(physical_names[index] or "").strip()
        if not physical_name:
            continue
        item["backend_device_name"] = item.get("name")
        item["name"] = physical_name
        item["description"] = physical_name
        vendor = _classify_vendor(physical_name, physical_name)
        integrated = _is_integrated_device(physical_name, physical_name)
        item["vendor"] = vendor
        item["integrated"] = integrated
        item["device_class"] = _classify_device_class(
            "vulkan", vendor, physical_name, physical_name, integrated,
        )


def _ggml_backend_devices(lib_dir: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Enumerate loaded GGML devices, including Vulkan, through the C backend API.

    This is called by the isolated startup probe process, never by the main
    application process. Loading backend DLLs here therefore cannot lock the
    main app into an early Vulkan/CUDA device visibility configuration.
    """
    errors: list[str] = []
    base_path = next((p for p in lib_dir.iterdir() if p.name.casefold() in {"ggml-base.dll", "libggml-base.so", "libggml-base.dylib"}), None)
    ggml_path = next((p for p in lib_dir.iterdir() if p.name.casefold() in {"ggml.dll", "libggml.so", "libggml.dylib"}), None)
    if base_path is None or ggml_path is None:
        return [], ["GGML core libraries were not found beside llama_cpp."]

    dll_directory_handle = None
    try:
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            dll_directory_handle = os.add_dll_directory(str(lib_dir))
        base_library = ctypes.CDLL(str(base_path))
        ggml_library = ctypes.CDLL(str(ggml_path))
        libraries = (base_library, ggml_library)

        def resolve_function(name: str):
            for library in libraries:
                try:
                    return getattr(library, name)
                except AttributeError:
                    continue
            raise AttributeError(f"GGML API function not found: {name}")

        load_all = resolve_function("ggml_backend_load_all_from_path")
        device_count = resolve_function("ggml_backend_dev_count")
        device_get = resolve_function("ggml_backend_dev_get")
        device_name = resolve_function("ggml_backend_dev_name")
        device_description = resolve_function("ggml_backend_dev_description")
        device_memory = resolve_function("ggml_backend_dev_memory")
        try:
            # Newer GGML builds expose a hardware GUID. Use it for stable
            # preferences so enumeration-order changes do not lose a choice.
            device_guid = resolve_function("ggml_backend_dev_guid")
        except AttributeError:
            device_guid = None

        load_all.argtypes = [ctypes.c_char_p]
        load_all.restype = None
        device_count.argtypes = []
        device_count.restype = ctypes.c_size_t
        device_get.argtypes = [ctypes.c_size_t]
        device_get.restype = ctypes.c_void_p
        device_name.argtypes = [ctypes.c_void_p]
        device_name.restype = ctypes.c_char_p
        device_description.argtypes = [ctypes.c_void_p]
        device_description.restype = ctypes.c_char_p
        device_memory.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        device_memory.restype = None
        if device_guid is not None:
            device_guid.argtypes = [ctypes.c_void_p]
            device_guid.restype = ctypes.c_char_p

        load_all(os.fsencode(str(lib_dir)))
        devices: list[dict[str, Any]] = []
        for ordinal in range(int(device_count())):
            pointer = device_get(ordinal)
            if not pointer:
                continue
            name = _decode_native_string(device_name(pointer)).strip()
            description = _decode_native_string(device_description(pointer)).strip()
            if not name:
                continue

            normalized = name.casefold()
            if normalized == "cpu" or normalized.startswith("cpu-"):
                backend = "cpu"
                backend_index = None
            elif normalized.startswith("cuda"):
                backend = "cuda"
                match = re.search(r"(\d+)$", name)
                backend_index = int(match.group(1)) if match else ordinal
            elif normalized.startswith("vulkan"):
                backend = "vulkan"
                match = re.search(r"(\d+)$", name)
                backend_index = int(match.group(1)) if match else ordinal
            else:
                # Other GGML accelerator backends may be reported by the same
                # API. Preserve them in inventory without making assumptions
                # about how they should be selected or masked.
                backend = "other"
                backend_index = ordinal

            free = ctypes.c_size_t()
            total = ctypes.c_size_t()
            try:
                device_memory(pointer, ctypes.byref(free), ctypes.byref(total))
                free_bytes = int(free.value) if total.value > 0 else None
                total_bytes = int(total.value) if total.value > 0 else None
            except (OSError, ValueError, TypeError):
                free_bytes = total_bytes = None

            if backend == "cpu":
                continue
            guid = _decode_native_string(device_guid(pointer)).strip() if device_guid else ""
            if guid and backend in {"cuda", "vulkan"}:
                stable_id = f"{backend}:guid:{guid.casefold()}"
            elif backend_index is not None and backend in {"cuda", "vulkan"}:
                stable_key = re.sub(r"\s+", " ", description.casefold()).strip()
                stable_id = f"{backend}:{stable_key or backend_index}:{backend_index}"
            else:
                stable_id = f"{backend}:{ordinal}:{name.casefold()}"
            devices.append(_make_device(
                backend=backend,
                index=backend_index,
                name=name,
                description=description or name,
                free_bytes=free_bytes,
                total_bytes=total_bytes,
                stable_id=stable_id,
                source="ggml-backend-api",
            ))
        needs_vulkan_names = any(
            item.get("backend") == "vulkan"
            and re.fullmatch(r"vulkan\s*\d*", str(item.get("name") or ""), re.IGNORECASE)
            and str(item.get("description") or "").strip().casefold() in {"", "vulkan", "ggml vulkan"}
            for item in devices
        )
        if needs_vulkan_names:
            _apply_vulkan_physical_names(devices, _vulkan_physical_device_names())
        return devices, errors
    except (AttributeError, OSError, TypeError, ValueError) as exc:
        errors.append(f"GGML device enumeration failed: {exc}")
        return [], errors
    finally:
        if dll_directory_handle is not None:
            dll_directory_handle.close()


def _deduplicate_devices(devices: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the most detailed record when nvidia-smi and GGML see the same GPU."""
    merged: dict[str, dict[str, Any]] = {}
    for device in devices:
        key = device["device_id"]
        previous = merged.get(key)
        if previous is None:
            merged[key] = device
            continue
        for field in ("free_memory_bytes", "total_memory_bytes"):
            if previous.get(field) is None and device.get(field) is not None:
                previous[field] = device[field]
        if previous.get("source") != device.get("source"):
            previous["source"] = f"{previous['source']} + {device['source']}"
    return list(merged.values())


def _recommended_device(devices: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Prefer external GPUs, then CPU-only, then integrated graphics.

    Known dedicated NVIDIA/AMD GPUs and discrete Intel Arc boards form the
    first tier. CPU-only is second. Integrated graphics such as Intel UHD are
    third, and other/unclassified Vulkan adapters are fourth. Memory values
    rank devices only within the dedicated-GPU tier, so shared system memory
    cannot move an integrated or unknown Vulkan adapter ahead of the CPU.
    Devices reporting zero free memory are skipped; unknown readings remain
    eligible as a fallback.
    """
    gpu_devices = [
        device for device in devices
        if device.get("backend") in {"cuda", "vulkan", "cpu"}
    ]
    available = [
        device for device in gpu_devices
        if device.get("backend") == "cpu"
        or device.get("free_memory_bytes") is None
        or device.get("free_memory_bytes", 0) > 0
    ]
    if not available:
        return None
    return min(
        available,
        key=lambda device: (
            _device_priority_rank(device),
            device.get("free_memory_bytes") is None,
            -(device.get("free_memory_bytes") or 0),
            -(device.get("total_memory_bytes") or 0),
            str(device.get("device_id") or ""),
        ),
    )


def detect_compute_devices() -> dict[str, Any]:
    """Detect installed backends, enumerate GPUs and recommend a default.

    Failures in optional tooling or backend enumeration are returned as
    diagnostics. CPU is always available as a safe fallback.
    """
    lib_dir = _package_library_directory()
    backend_files = _backend_library_files(lib_dir)
    installed_backends = {
        "cuda": backend_files["cuda"] is not None,
        "vulkan": backend_files["vulkan"] is not None,
        "cpu": True,
    }
    errors: list[str] = []
    devices: list[dict[str, Any]] = []

    if installed_backends["cuda"]:
        try:
            devices.extend(_run_nvidia_smi())
        except (OSError, subprocess.SubprocessError, csv.Error) as exc:
            errors.append(f"nvidia-smi enumeration failed: {exc}")

    # GGML's backend API enumerates Vulkan and provides a fallback for CUDA
    # when nvidia-smi is unavailable. It runs only in the probe child process.
    needs_ggml = installed_backends["vulkan"] or (
        installed_backends["cuda"] and not any(d["backend"] == "cuda" for d in devices)
    )
    if needs_ggml and lib_dir is not None:
        ggml_devices, ggml_errors = _ggml_backend_devices(lib_dir)
        errors.extend(ggml_errors)
        devices.extend(
            device for device in ggml_devices
            if device["backend"] == "vulkan"
            or (device["backend"] == "cuda" and not any(d["backend"] == "cuda" for d in devices))
        )
    elif needs_ggml and lib_dir is None:
        errors.append("llama_cpp library directory could not be located for GGML enumeration.")

    # Do not advertise a CUDA GPU unless the installed llama.cpp package has
    # its CUDA backend plugin, or a Vulkan device unless its Vulkan plugin exists.
    devices = [
        device for device in devices
        if (device["backend"] != "cuda" or installed_backends["cuda"])
        and (device["backend"] != "vulkan" or installed_backends["vulkan"])
    ]
    devices = _deduplicate_devices(devices)

    cpu_device = _make_device(
        backend="cpu",
        index=None,
        name="CPU",
        description="CPU execution (always available)",
        free_bytes=None,
        total_bytes=None,
        stable_id="cpu",
        source="fallback",
    )
    devices.append(cpu_device)
    devices.sort(key=lambda device: (
        device["backend"] == "cpu",
        device["backend"],
        device.get("backend_index") if device.get("backend_index") is not None else -1,
        device["name"].casefold(),
    ))

    recommended = _recommended_device(devices)
    return {
        "schema_version": 1,
        "library_directory": str(lib_dir) if lib_dir else None,
        "installed_backends": installed_backends,
        "backend_libraries": backend_files,
        "devices": devices,
        "recommended_device_id": recommended["device_id"] if recommended else "cpu",
        "recommended_device": recommended or cpu_device,
        "errors": errors,
    }


def cpu_fallback_inventory(error: str | None = None) -> dict[str, Any]:
    """Build a safe CPU-only inventory when the isolated probe cannot run."""
    cpu = _make_device(
        backend="cpu",
        index=None,
        name="CPU",
        description="CPU execution (always available)",
        free_bytes=None,
        total_bytes=None,
        stable_id="cpu",
        source="fallback",
    )
    return {
        "schema_version": 1,
        "library_directory": None,
        "installed_backends": {"cuda": False, "vulkan": False, "cpu": True},
        "backend_libraries": {"cuda": None, "vulkan": None},
        "devices": [cpu],
        "recommended_device_id": "cpu",
        "recommended_device": cpu,
        "errors": [error] if error else [],
    }
