"""GGUF model loading, configurable diagnostics, and optional MTP initialization."""

from __future__ import annotations

import logging
import os
import re
import sys
import tempfile
import threading
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Callable, Any

import llama_cpp
from llama_cpp import Llama

from ..config import (
    CPU_MOE, ENABLE_SPECULATIVE_MTP, KV_UNIFIED, LAZY_MODE,
    MOE_CACHE_CPU_SHARE, MOE_CACHE_SIZE,
    MTP_DRAFT_N_MAX, MTP_DRAFT_P_MIN, N_CPU_MOE, N_GPU_LAYERS,
    LLAMA_LOAD_LOG_DIR, N_THREADS, N_THREADS_BATCH, OFFLOAD_KQV, SAVE_LLAMA_LOAD_LOG,
    TYPE_K, TYPE_V, VERBOSITY, KV_CACHE_TYPE_IDS, kv_cache_type_id,
)
from ..diagnostics.logs import extract_backend_events, format_model_parameter_check
from ..diagnostics.gpu import _memory_buffer_totals
from ..model_load_profiles import build_chat_model_load_options
from ..storage.paths import APP_DATA_DIR
from ..diagnostics.recommendations import estimate_optimal_parameters


RUNTIME_LOG_PATH = APP_DATA_DIR / "logs" / "invenlens-runtime.log"
_NATIVE_LOAD_CAPTURE_LOCK = threading.RLock()


class _LlamaLogCapture(logging.Handler):
    """Capture Python-bridged llama.cpp log records for one model load.

    llama-cpp-python forwards its native logging callback through its logger.
    Those records may use a StreamHandler whose stream was bound before the
    per-load file-descriptor redirection. This handler captures callback
    records without changing logger levels, existing handlers, or propagation.
    """

    def __init__(self) -> None:
        super().__init__(level=logging.NOTSET)
        self.lines: list[str] = []
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = self.format(record)
        except Exception:
            self.handleError(record)
            return
        self.lines.extend(line for line in message.splitlines() if line.strip())


def _attach_llama_log_capture(
) -> tuple[_LlamaLogCapture, list[logging.Logger]]:
    """Attach a temporary capture handler to llama-cpp-python loggers.

    Normal child loggers propagate to ``llama_cpp``. Also attach directly to
    existing non-propagating descendants so custom llama-cpp-python logging
    configurations remain measurable.
    """
    capture = _LlamaLogCapture()
    namespace_logger = logging.getLogger("llama_cpp")
    targets = [namespace_logger]
    for name, candidate in logging.root.manager.loggerDict.items():
        if (
            isinstance(candidate, logging.Logger)
            and name.startswith("llama_cpp.")
            and not candidate.propagate
        ):
            targets.append(candidate)

    for logger in targets:
        logger.addHandler(capture)
    return capture, targets


def _open_runtime_log_capture(
    log_path: str | os.PathLike[str] | None = None,
) -> tuple[Any, int] | None:
    """Open the persistent windowed log and remember its current end offset.

    Holding a separate read handle lets the loader collect only messages
    appended during this Llama() constructor call, even when native output is
    routed through a StreamHandler that was bound before per-load redirection.
    """
    if log_path is None:
        log_path = RUNTIME_LOG_PATH
    stream = None
    try:
        stream = Path(log_path).open("rb")
        stream.seek(0, os.SEEK_END)
        return stream, stream.tell()
    except OSError:
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass
        return None


def _read_runtime_log_capture(capture: tuple[Any, int] | None) -> str:
    """Read only the bytes appended to a previously opened runtime log."""
    if capture is None:
        return ""
    stream, start_offset = capture
    try:
        stream.seek(0, os.SEEK_END)
        end_offset = stream.tell()
        if end_offset < start_offset:
            # The file was truncated during model initialization. Do not
            # accidentally treat the new file's earlier content as this load.
            return ""
        stream.seek(start_offset)
        return stream.read(end_offset - start_offset).decode(
            "utf-8", errors="replace"
        )
    except OSError:
        return ""
    finally:
        try:
            stream.close()
        except OSError:
            pass


def _flush_stream(stream: Any) -> None:
    """Flush a possibly detached runtime stream without interrupting loading."""
    if stream is None:
        return
    try:
        stream.flush()
    except (AttributeError, OSError, ValueError):
        pass


def _validate_runtime_capture(lines: list[str]) -> dict[str, Any]:
    """Validate device or host allocation evidence for one model load."""
    log_text = "\n".join(lines)
    device_model_mib, host_model_mib = _memory_buffer_totals(log_text, r"model")
    device_kv_mib, host_kv_mib = _memory_buffer_totals(log_text, r"KV")
    has_device_model_buffer = device_model_mib > 0.0
    has_host_model_buffer = host_model_mib > 0.0
    cpu_only_placement = bool(
        has_host_model_buffer
        and not has_device_model_buffer
        and (
            re.search(r"offloaded\s+0/\d+\s+layers\s+to\s+GPU", log_text, re.IGNORECASE)
            or not re.search(r"using device\s+[A-Za-z][A-Za-z0-9_-]*\s*\(", log_text, re.IGNORECASE)
        )
    )
    has_kv_allocation = bool(
        device_kv_mib > 0.0
        or host_kv_mib > 0.0
        or re.search(r"llama_kv_cache:\s*size\s*=", log_text, re.IGNORECASE)
    )
    has_context = bool(
        re.search(r"llama_context:\s+n_ctx_seq\s*=\s*\d+", log_text, re.IGNORECASE)
    )
    has_model_buffer = has_device_model_buffer or has_host_model_buffer
    missing = []
    if not has_model_buffer:
        missing.append("model buffer allocation")
    if not has_kv_allocation:
        missing.append("KV cache allocation")
    if not has_context:
        missing.append("sequence context")
    return {
        "gpu_model_buffer_found": has_device_model_buffer,
        "host_model_buffer_found": has_host_model_buffer,
        "model_buffer_allocation_found": has_model_buffer,
        "cpu_only_placement_detected": cpu_only_placement,
        "kv_cache_allocation_found": has_kv_allocation,
        "sequence_context_found": has_context,
        "missing_measurements": missing,
        "complete_for_fixed_context_vram_analysis": not missing,
    }


def _merge_captured_log_lines(
    file_descriptor_lines: list[str],
    python_logger_lines: list[str],
) -> list[str]:
    """Merge fd and Python-logger captures without double-counting echoes.

    The two channels can contain the same message when a logger handler writes
    to a redirected stream and also propagates its LogRecord. Keep the maximum
    occurrence count per exact line, preserving the fd-capture order and then
    appending logger-only messages in their original order.
    """
    remaining = Counter(file_descriptor_lines)
    merged = list(file_descriptor_lines)
    for line in python_logger_lines:
        if remaining[line] > 0:
            remaining[line] -= 1
        else:
            merged.append(line)
    return merged


def _merge_capture_sources(
    file_descriptor_lines: list[str],
    python_logger_lines: list[str],
    runtime_log_lines: list[str],
) -> list[str]:
    """Merge per-load sources, preserving order from the richest complete log."""
    sources = [
        lines for lines in (
            runtime_log_lines,
            file_descriptor_lines,
            python_logger_lines,
        ) if lines
    ]
    if not sources:
        return []

    def source_score(lines: list[str]) -> tuple[bool, int]:
        validation = _validate_runtime_capture(lines)
        return (
            bool(validation["complete_for_fixed_context_vram_analysis"]),
            len(lines),
        )

    # The windowed runtime log is first in the source list, so it wins ties.
    # A complete source is preferred over a longer but partial stream. Other
    # sources only supplement messages missing from that ordered primary copy.
    primary = max(sources, key=source_score)
    merged = list(primary)
    for source in sources:
        if source is not primary:
            merged = _merge_captured_log_lines(merged, source)
    return merged


class SpeculativeMTPInitializationError(RuntimeError):
    """Raised when native llama.cpp construction fails with MTP enabled."""


def build_model_kwargs(
    model_path: str | os.PathLike[str],
    runtime_settings: dict[str, object] | None = None,
) -> dict[str, object]:
    """Build llama-cpp-python initialization arguments for a selected GGUF.

    ``runtime_settings`` contains the values chosen from the inspected GGUF.
    Context size is mandatory and has no global fallback; other options retain
    their configured defaults when omitted.
    """
    selected_path = os.fspath(model_path)
    settings = runtime_settings or {}
    if "n_ctx" not in settings:
        raise ValueError("n_ctx must be supplied explicitly from GGUF metadata.")
    if "training_context_length" not in settings:
        raise ValueError("training_context_length (GGUF n_ctx_train) is required; no context fallback is used.")
    try:
        selected_context = int(settings["n_ctx"])
        training_context_limit = int(settings["training_context_length"])
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("n_ctx and training_context_length must be valid integers.") from exc
    if training_context_limit < 256:
        raise ValueError("GGUF n_ctx_train must be at least 256; no context fallback is used.")
    if selected_context < 256 or selected_context > training_context_limit:
        raise ValueError(
            f"N_CTX must be between 256 and the GGUF maximum n_ctx_train "
            f"({training_context_limit:,}); received {selected_context:,}."
        )

    def option(name: str, default: object) -> object:
        return settings.get(name, default)

    type_k = str(option("type_k", TYPE_K))
    type_v = str(option("type_v", TYPE_V))
    # CPU_MOE means force all MoE layers to CPU. It is independent of
    # N_CPU_MOE (partial offload count) and the expert-cache settings.
    cpu_moe = bool(option("cpu_moe", CPU_MOE))
    n_cpu_moe = int(option("n_cpu_moe", N_CPU_MOE))
    moe_cache_size_gib = float(
        option("moe_cache_size_gib", MOE_CACHE_SIZE / 1024**3)
    )
    moe_cache_cpu_share = float(
        option("moe_cache_cpu_share", MOE_CACHE_CPU_SHARE)
    )
    model_kwargs: dict[str, object] = {
        "model_path": selected_path,
        "n_gpu_layers": int(option("n_gpu_layers", N_GPU_LAYERS)),
        "n_ctx": selected_context,
        # llama-cpp-python's C API expects integer GGMLType IDs here.
        # Keep the human-readable names in config/diagnostics, convert only
        # at the constructor boundary.
        "type_k": kv_cache_type_id(type_k),
        "type_v": kv_cache_type_id(type_v),
        "kv_unified": bool(option("kv_unified", KV_UNIFIED)),
        "offload_kqv": bool(option("offload_kqv", OFFLOAD_KQV)),
        "cpu_moe": cpu_moe,
        "n_cpu_moe": n_cpu_moe,
        "moe_cache_size": int(moe_cache_size_gib * 1024**3),
        "moe_cache_cpu_share": moe_cache_cpu_share,
        "n_threads": N_THREADS,
        # Resolve both loading policies from the installed llama-cpp-python
        # enum namespaces. These are separate constructor parameters.
        **build_chat_model_load_options(llama_cpp),
        "lazy_mode": getattr(
            llama_cpp.llama_lazy_mode,
            f"LLAMA_LAZY_MODE_{LAZY_MODE}",
        ),
        # Keep native logging enabled so messages can be saved and checked.
        "verbose": True,
        "verbosity": VERBOSITY,
        # Do not set chat_format: use the GGUF-embedded chat template.
    }

    # The launcher sets this before importing/initializing llama.cpp. Only
    # CPU-only placement receives an explicit batch-thread count; accelerator
    # loads retain llama.cpp's backend-specific default.
    selected_backend = os.environ.get(
        "INVENLENS_COMPUTE_DEVICE_BACKEND", ""
    ).strip().casefold()
    if selected_backend == "cpu":
        model_kwargs["n_gpu_layers"] = 0
        model_kwargs["n_threads_batch"] = N_THREADS_BATCH
        # CPU-only means every compute path stays on the host. Do not rely on
        # llama.cpp defaults or user GPU-offload preferences in this mode.
        model_kwargs["offload_kqv"] = False
        model_kwargs["op_offload"] = False
    elif selected_backend in {"cuda", "vulkan"}:
        raw_index = os.environ.get("INVENLENS_COMPUTE_DEVICE_INDEX", "").strip()
        try:
            main_gpu = int(raw_index)
        except ValueError as exc:
            raise ValueError(
                "The selected application GPU has no valid llama.cpp device index."
            ) from exc
        if main_gpu < 0:
            raise ValueError("The selected application GPU index cannot be negative.")
        # Only the selected backend is exposed at startup, and main_gpu pins
        # chat to the exact device chosen in the desktop selector.
        model_kwargs["main_gpu"] = main_gpu
        model_kwargs["split_mode"] = getattr(llama_cpp, "LLAMA_SPLIT_MODE_NONE", 0)

    return model_kwargs


def _save_native_load_log(
    clean_lines: list[str],
    *,
    log_dir: str | os.PathLike[str] | None = None,
    enabled: bool | None = None,
) -> Path | None:
    """Save captured native llama.cpp output to a timestamped text file."""
    if enabled is None:
        enabled = SAVE_LLAMA_LOAD_LOG
    if not enabled:
        return None
    if log_dir is None:
        log_dir = LLAMA_LOAD_LOG_DIR

    directory = Path(log_dir)
    directory.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_path = directory / f"llama_load_{timestamp}.txt"
    content = "\n".join(clean_lines)
    if content:
        content += "\n"

    log_path.write_text(content, encoding="utf-8", newline="\n")
    return log_path


def _verbosity_description(value: int | str | bool) -> str:
    """Describe the configured native llama.cpp log severity."""
    names = {
        0: "OUTPUT",
        1: "ERROR",
        2: "WARNING",
        3: "INFO",
        4: "TRACE",
        5: "DEBUG",
    }
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value} ({names.get(value, 'UNKNOWN')})"
    return repr(value)


def load_model_with_diagnostics(
    model_kwargs: dict,
    *,
    runtime_settings: dict[str, object] | None = None,
    quiet_on_error: bool = False,
    analysis_callback: Callable[[dict[str, Any]], None] | None = None,
    model_info: dict[str, Any] | None = None,
) -> Llama:
    """Load the model, save native logs, and print concise diagnostics."""

    if runtime_settings is None:
        raise ValueError("Inspected GGUF runtime settings are required before model loading.")
    training_context_limit = runtime_settings.get("training_context_length")
    if not isinstance(training_context_limit, int) or training_context_limit < 256:
        raise ValueError("Valid GGUF n_ctx_train metadata is required before model loading.")
    selected_context = int(model_kwargs.get("n_ctx", 0))
    if selected_context < 256 or selected_context > training_context_limit:
        raise ValueError(
            f"N_CTX {selected_context:,} exceeds the valid GGUF n_ctx_train "
            f"limit {training_context_limit:,}."
        )

    print("\nLoading model...")

    with _NATIVE_LOAD_CAPTURE_LOCK:
        with tempfile.TemporaryFile(mode="w+b") as log_file:
            original_python_stdout = sys.stdout
            original_python_stderr = sys.stderr
            _flush_stream(original_python_stdout)
            _flush_stream(original_python_stderr)
            runtime_log_capture = _open_runtime_log_capture()

            python_capture_stream = os.fdopen(
                os.dup(log_file.fileno()),
                "w",
                encoding="utf-8",
                errors="replace",
                buffering=1,
            )
            llama_log_capture, captured_loggers = _attach_llama_log_capture()

            model = None
            load_error = None
            saved_descriptors: dict[int, int] = {}

            try:
                # Capture native C writes through descriptors when available.
                # A windowed PyInstaller process can have absent or detached
                # standard descriptors, so descriptor redirection is best-effort.
                for descriptor in (1, 2):
                    saved_descriptor = None
                    try:
                        saved_descriptor = os.dup(descriptor)
                        os.dup2(log_file.fileno(), descriptor)
                        saved_descriptors[descriptor] = saved_descriptor
                    except OSError:
                        if saved_descriptor is not None:
                            try:
                                os.close(saved_descriptor)
                            except OSError:
                                pass

                # The Python stream and logger captures remain active even when
                # native descriptor redirection is unavailable in a frozen build.
                sys.stdout = python_capture_stream
                sys.stderr = python_capture_stream

                try:
                    model = Llama(**model_kwargs)
                except Exception as exc:
                    load_error = exc

            finally:
                _flush_stream(python_capture_stream)
                _flush_stream(original_python_stdout)
                _flush_stream(original_python_stderr)
                sys.stdout = original_python_stdout
                sys.stderr = original_python_stderr
                for descriptor, saved_descriptor in saved_descriptors.items():
                    try:
                        os.dup2(saved_descriptor, descriptor)
                    except OSError:
                        pass
                    finally:
                        try:
                            os.close(saved_descriptor)
                        except OSError:
                            pass
                python_capture_stream.close()
                for logger in captured_loggers:
                    logger.removeHandler(llama_log_capture)
                llama_log_capture.close()

            log_file.seek(0)
            log_text = log_file.read().decode("utf-8", errors="replace")

            # Read the persistent application log only after flushing its original
            # streams. The held reader exposes exactly the current load's appended
            # bytes, not previous chat/embedder/reranker initialization records.
            _flush_stream(original_python_stdout)
            _flush_stream(original_python_stderr)
            runtime_log_text = _read_runtime_log_capture(runtime_log_capture)

    # Merge descriptor, llama-cpp-python callback, and current runtime-log
    # delta captures. The global capture lock keeps process-wide native output
    # and descriptor redirection isolated when different model roles load.
    fd_lines = extract_backend_events(log_text)
    logger_text = "\n".join(llama_log_capture.lines)
    logger_lines = extract_backend_events(logger_text)
    runtime_lines = extract_backend_events(runtime_log_text)
    captured_lines = _merge_capture_sources(
        fd_lines,
        logger_lines,
        runtime_lines,
    )

    # Extract every captured message. VERBOSITY controls what llama.cpp emits;
    # the complete per-load output is saved to a TXT file, never printed raw.
    clean_lines = []
    for line in captured_lines:
        line = re.sub(r"^[\x00-\x1f]+", "", line).strip()
        if line:
            clean_lines.append(line)

    # Save native output before propagating a failed MTP attempt so its
    # initialization diagnostics remain available without a second load.
    try:
        log_path = _save_native_load_log(clean_lines)
    except OSError as exc:
        log_path = None
        print(f"WARNING: Could not save native llama.cpp load log: {exc}")

    # Failed MTP attempts skip the success-style console summary; their
    # complete native output has already been saved above.
    if load_error is not None and quiet_on_error:
        if log_path is not None:
            print(f"Failed MTP attempt log saved: {log_path}")
        raise load_error

    log_source_label = "captured llama.cpp load log"

    # Raw native lines are never printed. Parameter verification and VRAM
    # analysis still inspect the complete captured log.
    print("\n" + "=" * 65)
    print("IMPORTANT LLAMA.CPP DIAGNOSTICS")
    print("=" * 65)
    print(f"Native verbosity: {_verbosity_description(VERBOSITY)}")
    captured_log_text = "\n".join(clean_lines)
    for line in format_model_parameter_check(
        model_kwargs,
        captured_log_text,
        log_source_label=log_source_label,
        include_matched_lines=False,
    ):
        print(line)

    print("-" * 65)
    if log_path is not None:
        print(f"Native llama.cpp load log saved: {log_path}")
    else:
        print("Native llama.cpp load-log saving is disabled.")
    print("=" * 65)

    # Print estimates on every initialization attempt, even when loading
    # fails. Partial logs may still provide useful allocation information.
    cache_names = {value: name for name, value in KV_CACHE_TYPE_IDS.items()}
    active_settings = dict(runtime_settings or {})
    active_settings.setdefault("load_succeeded", load_error is None and model is not None)
    active_settings["n_ctx"] = int(model_kwargs["n_ctx"])
    active_settings.setdefault("n_gpu_layers", model_kwargs.get("n_gpu_layers", N_GPU_LAYERS))
    active_settings.setdefault("type_k", cache_names.get(model_kwargs.get("type_k"), TYPE_K))
    active_settings.setdefault("type_v", cache_names.get(model_kwargs.get("type_v"), TYPE_V))
    active_settings.setdefault("kv_unified", model_kwargs.get("kv_unified", KV_UNIFIED))
    active_settings.setdefault("cpu_moe", model_kwargs.get("cpu_moe", CPU_MOE))
    active_settings.setdefault("n_cpu_moe", model_kwargs.get("n_cpu_moe", N_CPU_MOE))
    active_settings.setdefault("moe_cache_size", model_kwargs.get("moe_cache_size", MOE_CACHE_SIZE))
    active_settings.setdefault(
        "moe_cache_cpu_share",
        model_kwargs.get("moe_cache_cpu_share", MOE_CACHE_CPU_SHARE),
    )
    capture_validation = _validate_runtime_capture(clean_lines)
    load_report = estimate_optimal_parameters(
        clean_lines,
        model_path=model_kwargs.get("model_path"),
        runtime_settings=active_settings,
        model_info=model_info,
    )
    if isinstance(load_report, dict):
        load_report["native_log_path"] = str(log_path) if log_path is not None else None
        load_report["native_capture_validation"] = capture_validation
        load_report["native_capture_line_counts"] = {
            "file_descriptors": len(fd_lines),
            "python_logger": len(logger_lines),
            "runtime_log_delta": len(runtime_lines),
            "merged": len(clean_lines),
        }
        load_report["load_succeeded"] = load_error is None and model is not None
        load_report["load_error"] = (
            f"{type(load_error).__name__}: {load_error}" if load_error is not None else None
        )
        if analysis_callback is not None:
            try:
                analysis_callback(load_report)
            except Exception as callback_error:
                print(
                    "WARNING: Could not publish measured load analysis: "
                    f"{type(callback_error).__name__}: {callback_error}"
                )

    if load_error is not None:
        raise load_error

    if model is None:
        raise RuntimeError("Model initialization failed.")

    return model


def load_model_with_optional_mtp(
    model_kwargs: dict,
    *,
    enable_speculative_mtp: bool | None = None,
    mtp_draft_n_max: int | None = None,
    mtp_draft_p_min: float | None = None,
    runtime_settings: dict[str, object] | None = None,
    analysis_callback: Callable[[dict[str, Any]], None] | None = None,
    mtp_status_callback: Callable[[str, str | None], None] | None = None,
    model_info: dict[str, Any] | None = None,
) -> Llama:
    """Load once, optionally enabling MTP during that single initialization.

    Preflight incompatibilities (missing classes or invalid SpecConfig) fall
    back to one ordinary load because no model construction has started yet.
    If the actual MTP-enabled Llama constructor fails, do not retry: llama.cpp
    may already have loaded the main model weights before MTP initialization
    failed, so an automatic normal retry would load the model a second time.
    """

    mtp_enabled = (
        ENABLE_SPECULATIVE_MTP
        if enable_speculative_mtp is None
        else bool(enable_speculative_mtp)
    )
    draft_n_max = MTP_DRAFT_N_MAX if mtp_draft_n_max is None else int(mtp_draft_n_max)
    draft_p_min = MTP_DRAFT_P_MIN if mtp_draft_p_min is None else float(mtp_draft_p_min)

    def report_mtp_status(status: str, message: str | None = None) -> None:
        if mtp_status_callback is None:
            return
        try:
            mtp_status_callback(status, message)
        except Exception as callback_error:
            print(f"WARNING: Could not publish MTP runtime status: {callback_error}")

    if not mtp_enabled:
        report_mtp_status("disabled")
        print("Speculative MTP: disabled for this model load.")
        return load_model_with_diagnostics(model_kwargs, runtime_settings=runtime_settings, analysis_callback=analysis_callback, model_info=model_info)

    try:
        from llama_cpp.llama_speculative import SpecConfig, SpeculativeType
    except (ImportError, AttributeError):
        message = "This llama-cpp-python build does not expose the speculative MTP API."
        report_mtp_status("api_unavailable", message)
        print(
            f"{message} Loading normally without MTP."
        )
        return load_model_with_diagnostics(model_kwargs, runtime_settings=runtime_settings, analysis_callback=analysis_callback, model_info=model_info)

    try:
        speculative_config = SpecConfig(
            spec_type=SpeculativeType.DRAFT_MTP,
            draft_n_max=draft_n_max,
            draft_p_min=draft_p_min,
        )
    except (TypeError, ValueError, AttributeError) as config_error:
        message = (
            "This llama-cpp-python build cannot construct the requested "
            f"SpecConfig: {type(config_error).__name__}: {config_error}"
        )
        report_mtp_status("configuration_unsupported", message)
        print(f"{message} Loading normally without MTP.")
        return load_model_with_diagnostics(model_kwargs, runtime_settings=runtime_settings, analysis_callback=analysis_callback, model_info=model_info)

    mtp_model_kwargs = dict(model_kwargs)
    mtp_model_kwargs["speculative"] = speculative_config

    try:
        model = load_model_with_diagnostics(
            mtp_model_kwargs,
            runtime_settings=runtime_settings,
            quiet_on_error=True,
            analysis_callback=analysis_callback,
            model_info=model_info,
        )
    except Exception as mtp_error:
        failure_message = (
            "Speculative MTP initialization failed. Automatic retry without MTP "
            "was suppressed to prevent loading the main model weights twice. "
            "MTP has been disabled automatically for the next inspection of this "
            "unchanged GGUF in the current app session. You can still re-enable "
            "it manually. "
            f"MTP initialization error: {type(mtp_error).__name__}: {mtp_error}"
        )
        report_mtp_status("initialization_failed", failure_message)
        raise SpeculativeMTPInitializationError(
            failure_message
        ) from mtp_error

    report_mtp_status("initialized")
    print(
        "Speculative MTP: ON "
        f"(draft_n_max={draft_n_max}, draft_p_min={draft_p_min})."
    )
    return model
