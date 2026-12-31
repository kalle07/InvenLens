#!/usr/bin/env python3
"""Run the InvenLens pytest suite one recorded batch at a time.

Examples (from the project root):
    python tools/run_test_batches.py --start
    python tools/run_test_batches.py --list
    python tools/run_test_batches.py --next
    python tools/run_test_batches.py --retry-failed
    python tools/run_test_batches.py --batch chat-prompt-001
    python tools/run_test_batches.py --status
    python tools/run_test_batches.py --report

Each execution command runs exactly one batch. Results, JUnit XML and logs are
stored under .test-runner/runs/<run-id>/; the directory is safe to delete.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from typing import Any, Iterable, Sequence

SCHEMA_VERSION = 1
DEFAULT_BATCH_SIZE = 25
DEFAULT_TIMEOUT_SECONDS = 600
STATE_DIRECTORY = ".test-runner"

# Keep related tests together while ensuring every newly added test is still
# included automatically. New/unmapped test files go into the "other" group.
CATEGORY_DEFINITIONS: tuple[tuple[str, str, frozenset[str]], ...] = (
    (
        "chat-prompt",
        "Chat, prompts and conversation",
        frozenset({
            "test_chat", "test_chat_attachments", "test_chat_knowledge_copy",
            "test_chat_lazy_reload_ui", "test_chat_library_frontend",
            "test_chat_reload_integration", "test_system_prompt_editor_sync",
            "test_tool_calls", "test_openai_api",
        }),
    ),
    (
        "model-runtime",
        "Chat model lifecycle and runtime",
        frozenset({
            "test_cpu_thread_defaults", "test_default_model_startup",
            "test_interrupts", "test_model_downloads", "test_model_fingerprint",
            "test_model_lifecycle", "test_model_load_profiles", "test_model_loader",
            "test_model_locations", "test_model_paths", "test_model_replacement_status",
            "test_mtp_runtime", "test_post_download_model_initialization",
            "test_resource_limits", "test_unload_all_models", "test_gguf_inspector",
        }),
    ),
    (
        "devices",
        "Device discovery, selection and GPU memory",
        frozenset({
            "test_desktop_device_probe", "test_desktop_window_drag",
            "test_device_activation", "test_device_detection", "test_device_preferences",
            "test_device_runtime", "test_gpu_memory_probe",
        }),
    ),
    (
        "knowledge-ui-api",
        "Knowledge models, API and GUI",
        frozenset({
            "test_embedder_switch_release_order", "test_embedding_progress_ui",
            "test_knowledge", "test_knowledge_device_policy", "test_knowledge_dialog_layout",
            "test_knowledge_duplicate_frontend", "test_knowledge_embedder_errors",
            "test_knowledge_model_controls", "test_knowledge_native_dialog",
            "test_knowledge_queue_checkbox_selection", "test_knowledge_routes_bulk",
            "test_knowledge_source_identity_cleanup", "test_knowledge_source_pdf_open",
            "test_knowledge_store_database", "test_knowledge_store_ops_facade",
            "test_knowledge_tree_selection_ui", "test_knowledge_upload",
            "test_multi_embedder_gui", "test_multi_embedder_gui_api",
            "test_multi_embedder_registry", "test_snippet_size_settings",
            "test_storage_maintenance_ui",
        }),
    ),
    (
        "ingestion-pdf",
        "Document ingestion, parsing and refresh",
        frozenset({
            "test_ingestion_modes", "test_knowledge_library_refresh_behavior",
            "test_pdf_batch_processing", "test_pdf_parser_import_modes",
            "test_refresh_all_documents", "test_user_input_guards",
        }),
    ),
    (
        "retrieval-vectors",
        "Retrieval, plagiarism and vector storage",
        frozenset({
            "test_plagiarism_check", "test_retrieval_context_transfer_routes",
            "test_retrieval_contexts", "test_retrieval_top_k_controls",
            "test_vector_concurrency",
        }),
    ),
    (
        "sessions-storage",
        "Sessions, persistence and storage paths",
        frozenset({
            "test_session_library", "test_session_management_package",
            "test_session_persistence_package", "test_session_transfers_package",
            "test_storage_paths",
        }),
    ),
    (
        "frontend-integration",
        "Frontend contracts, rendering and browser integration",
        frozenset({
            "test_diagnostic_message_routing", "test_frontend_backend_wiring",
            "test_frontend_load_analysis", "test_frontend_refactor",
            "test_incremental_markdown_frontend", "test_math_rendering_frontend",
        }),
    ),
    (
        "diagnostics-inspection",
        "Diagnostics and GGUF inspection",
        frozenset({"test_diagnostics", "test_diagnostics_profiles"}),
    ),
    (
        "test-infrastructure",
        "Test runner and test infrastructure",
        frozenset({"test_test_batch_runner"}),
    ),
    (
        "architecture-packaging",
        "Architecture, audit and installer packaging",
        frozenset({
            "test_architecture_audit", "test_backend_package_layout",
            "test_build_cleanup", "test_codebase_audit", "test_installer_packaging",
            "test_invenlens_branding", "test_phase7_step2_architecture",
            "test_phase7_step3_architecture", "test_phase8_step1_model_package",
            "test_phase8_step2_chat_package", "test_phase8_step3_storage_api_models",
            "test_runtime_file_logging", "test_runtime_temp", "test_shutdown_cleanup",
        }),
    ),
)
CATEGORY_BY_FILE = {
    filename: (slug, label)
    for slug, label, filenames in CATEGORY_DEFINITIONS
    for filename in filenames
}


def project_root() -> Path:
    """Resolve the repository root from this script's stable location."""
    return Path(__file__).resolve().parents[1]


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _run_id(now: datetime | None = None) -> str:
    value = now or datetime.now().astimezone()
    return value.strftime("%Y%m%d-%H%M%S")


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read runner state file {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"Runner state file is not a JSON object: {path}")
    return value


def _category_for_nodeid(nodeid: str) -> tuple[str, str]:
    test_path = nodeid.split("::", 1)[0].replace("\\", "/")
    stem = Path(test_path).stem
    return CATEGORY_BY_FILE.get(stem, ("other", "Other / newly added tests"))


def build_batches(nodeids: Iterable[str], max_items: int = DEFAULT_BATCH_SIZE) -> list[dict[str, Any]]:
    """Group all collected node IDs into deterministic, bounded-size batches."""
    if max_items < 1:
        raise ValueError("max_items must be at least 1")

    grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
    for nodeid in nodeids:
        category = _category_for_nodeid(nodeid)
        grouped[category].append(nodeid)

    category_order = [slug for slug, _label, _files in CATEGORY_DEFINITIONS]
    category_order.append("other")
    batches: list[dict[str, Any]] = []
    for slug in category_order:
        matches = [(key, values) for key, values in grouped.items() if key[0] == slug]
        if not matches:
            continue
        (_slug, label), values = matches[0]
        ordered = sorted(set(values))
        for offset in range(0, len(ordered), max_items):
            batch_number = offset // max_items + 1
            batch_id = f"{slug}-{batch_number:03d}"
            batches.append({
                "id": batch_id,
                "category": slug,
                "label": label,
                "status": "pending",
                "test_count": min(max_items, len(ordered) - offset),
                "nodeids": ordered[offset : offset + max_items],
                "attempts": [],
            })
    return batches


def collect_nodeids(root: Path, output_path: Path) -> tuple[list[str], int, str]:
    """Collect tests in an isolated Python process and persist the exact node IDs."""
    collector_code = '''\nimport json
import os
from pathlib import Path
import pytest

class _InvenLensCollector:
    def pytest_collection_finish(self, session):
        nodeids = [item.nodeid for item in session.items]
        Path(os.environ["INVENLENS_COLLECTION_OUTPUT"]).write_text(
            json.dumps(nodeids, ensure_ascii=False), encoding="utf-8"
        )

exit_code = pytest.main(
    ["--collect-only", "-q", "--disable-warnings", "--no-header", "--no-summary"],
    plugins=[_InvenLensCollector()],
)
raise SystemExit(int(exit_code))
'''
    env = os.environ.copy()
    current_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(root) + (os.pathsep + current_pythonpath if current_pythonpath else "")
    env["INVENLENS_COLLECTION_OUTPUT"] = str(output_path)
    env.setdefault("PYTHONUTF8", "1")
    try:
        completed = subprocess.run(
            [sys.executable, "-c", collector_code],
            cwd=root,
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
    except OSError as exc:
        raise RuntimeError(f"Could not start pytest collection: {exc}") from exc

    output = completed.stdout or ""
    if completed.returncode != 0:
        tail = "\n".join(output.splitlines()[-80:])
        raise RuntimeError(
            f"Pytest collection failed with exit code {completed.returncode}.\n{tail}"
        )
    if not output_path.is_file():
        raise RuntimeError("Pytest finished collection but did not return its node IDs.")
    try:
        nodeids = json.loads(output_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read collected pytest node IDs: {exc}") from exc
    if not isinstance(nodeids, list) or not all(isinstance(item, str) for item in nodeids):
        raise RuntimeError("Pytest collection returned an invalid node-ID list.")
    return nodeids, completed.returncode, output


def _state_root(root: Path) -> Path:
    return root / STATE_DIRECTORY


def _runs_root(root: Path) -> Path:
    return _state_root(root) / "runs"


def _current_run_id(root: Path) -> str:
    pointer = _state_root(root) / "latest-run.json"
    if not pointer.is_file():
        raise RuntimeError("No test run exists yet. Start one with --start.")
    payload = load_json(pointer)
    run_id = payload.get("run_id")
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9._-]+", run_id):
        raise RuntimeError("The latest-run pointer contains an invalid run ID.")
    if not (_runs_root(root) / run_id / "manifest.json").is_file():
        raise RuntimeError(f"The latest test run '{run_id}' is missing its manifest.")
    return run_id


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        # os.kill(pid, 0) is not consistently supported by Windows Python.
        # OpenProcess provides a read-only existence check without signalling it.
        try:
            import ctypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.restype = ctypes.c_void_p
            kernel32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
            handle = kernel32.OpenProcess(0x1000, 0, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if handle:
                kernel32.CloseHandle(handle)
                return True
            return ctypes.get_last_error() == 5  # ERROR_ACCESS_DENIED means the PID exists.
        except (AttributeError, OSError):
            return True  # Fail closed: never steal a lock when PID state is uncertain.
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _lock_is_active(root: Path) -> bool:
    lock_dir = _state_root(root) / "execution.lock"
    if not lock_dir.is_dir():
        return False
    owner_path = lock_dir / "owner.json"
    try:
        owner = json.loads(owner_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        # An incomplete lock is treated as active to avoid concurrent runners.
        return True
    if owner.get("hostname") != socket.gethostname():
        return True
    try:
        return _pid_is_alive(int(owner.get("pid", 0)))
    except (TypeError, ValueError):
        return True


@contextmanager
def execution_lock(root: Path):
    """Prevent two runner processes from mutating the same active run."""
    state_root = _state_root(root)
    state_root.mkdir(parents=True, exist_ok=True)
    lock_dir = state_root / "execution.lock"
    try:
        lock_dir.mkdir()
    except FileExistsError:
        if _lock_is_active(root):
            raise RuntimeError(
                "Another test batch runner is active. Wait for it to finish. "
                "If it crashed, verify that no runner process remains and remove "
                f"the stale lock directory: {lock_dir}"
            )
        shutil.rmtree(lock_dir, ignore_errors=True)
        try:
            lock_dir.mkdir()
        except FileExistsError as exc:
            raise RuntimeError("Could not acquire the test-runner lock.") from exc
    owner = {"pid": os.getpid(), "hostname": socket.gethostname(), "created_at": _timestamp()}
    try:
        atomic_write_json(lock_dir / "owner.json", owner)
        yield
    finally:
        shutil.rmtree(lock_dir, ignore_errors=True)


def load_current_manifest(root: Path) -> tuple[Path, dict[str, Any]]:
    run_id = _current_run_id(root)
    run_dir = _runs_root(root) / run_id
    manifest = load_json(run_dir / "manifest.json")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError(
            "The test-run manifest version is not supported. Start a new run with --start."
        )
    # A process closed while a batch was running leaves a durable running marker.
    # Recover it as interrupted instead of silently treating it as pending/passed.
    changed = False
    active_runner = _lock_is_active(root)
    for batch in manifest.get("batches", []):
        if batch.get("status") == "running" and not active_runner:
            batch["status"] = "interrupted"
            attempts = batch.get("attempts") or []
            if attempts and attempts[-1].get("status") == "running":
                attempts[-1]["status"] = "interrupted"
                attempts[-1]["finished_at"] = _timestamp()
                attempts[-1]["note"] = "Previous runner process ended before recording a result."
            changed = True
    if changed:
        atomic_write_json(run_dir / "manifest.json", manifest)
        write_run_reports(run_dir, manifest)
    return run_dir, manifest


def _run_counts(manifest: dict[str, Any]) -> Counter[str]:
    return Counter(batch.get("status", "unknown") for batch in manifest.get("batches", []))


def _find_batch(manifest: dict[str, Any], batch_id: str) -> dict[str, Any]:
    for batch in manifest.get("batches", []):
        if batch.get("id") == batch_id:
            return batch
    raise RuntimeError(f"Unknown batch ID '{batch_id}'. Use --list to see available IDs.")


def choose_next_batch(manifest: dict[str, Any], *, failed: bool = False) -> dict[str, Any] | None:
    eligible = {"failed", "timed_out", "interrupted"} if failed else {"pending"}
    for batch in manifest.get("batches", []):
        if batch.get("status") in eligible:
            return batch
    return None


def _parse_junit(path: Path) -> dict[str, int] | None:
    if not path.is_file():
        return None
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError):
        return None
    cases = list(root.iter("testcase"))
    if not cases:
        return {
            "tests": int(root.attrib.get("tests", "0") or 0),
            "failures": int(root.attrib.get("failures", "0") or 0),
            "errors": int(root.attrib.get("errors", "0") or 0),
            "skipped": int(root.attrib.get("skipped", "0") or 0),
        }
    failures = errors = skipped = 0
    for case in cases:
        failures += len(case.findall("failure"))
        errors += len(case.findall("error"))
        skipped += len(case.findall("skipped"))
    return {
        "tests": len(cases),
        "failures": failures,
        "errors": errors,
        "skipped": skipped,
    }


def _junit_totals(manifest: dict[str, Any]) -> dict[str, int]:
    """Aggregate the latest recorded JUnit counts for completed batch attempts."""
    totals = Counter()
    for batch in manifest.get("batches", []):
        attempts = batch.get("attempts", [])
        if not attempts:
            continue
        counts = attempts[-1].get("junit_counts")
        if not isinstance(counts, dict):
            continue
        for key in ("tests", "failures", "errors", "skipped"):
            totals[key] += int(counts.get(key, 0) or 0)
    totals["passed"] = max(
        0, totals.get("tests", 0) - totals.get("failures", 0)
        - totals.get("errors", 0) - totals.get("skipped", 0)
    )
    return {key: int(totals.get(key, 0)) for key in ("tests", "passed", "failures", "errors", "skipped")}


def _summary_markdown(manifest: dict[str, Any]) -> str:
    counts = _run_counts(manifest)
    batches = manifest.get("batches", [])
    lines = [
        f"# InvenLens test run {manifest.get('run_id', '')}",
        "",
        f"Created: {manifest.get('created_at', 'unknown')}",
        f"Collected tests: {manifest.get('collected_count', 0)}",
        f"Batch size: {manifest.get('max_items', DEFAULT_BATCH_SIZE)}",
        f"Latest recorded JUnit totals: {_junit_totals(manifest)}",
        "",
        "## Batch status",
        "",
        "| Status | Batches |",
        "|---|---:|",
    ]
    for status in ("passed", "failed", "timed_out", "interrupted", "running", "pending"):
        lines.append(f"| {status.replace('_', ' ').title()} | {counts.get(status, 0)} |")
    lines.extend(["", "## Results", "", "| Batch | Tests | Status | Duration | Attempts |", "|---|---:|---|---:|---:|"])
    for batch in batches:
        attempts = batch.get("attempts", [])
        last = attempts[-1] if attempts else {}
        duration = last.get("duration_seconds")
        duration_text = f"{duration:.1f}s" if isinstance(duration, (int, float)) else "—"
        lines.append(
            f"| `{batch.get('id')}` | {batch.get('test_count', 0)} | "
            f"{batch.get('status', 'unknown')} | {duration_text} | {len(attempts)} |"
        )
    lines.extend([
        "",
        "## Failed / interrupted batches",
        "",
    ])
    problem_batches = [
        batch for batch in batches
        if batch.get("status") in {"failed", "timed_out", "interrupted"}
    ]
    if problem_batches:
        for batch in problem_batches:
            attempts = batch.get("attempts", [])
            latest = attempts[-1] if attempts else {}
            lines.append(
                f"- `{batch.get('id')}`: {batch.get('status')}; "
                f"log: `{latest.get('log_path', 'not recorded')}`"
            )
    else:
        lines.append("- None recorded.")
    lines.append("")
    return "\n".join(lines)


def write_run_reports(run_dir: Path, manifest: dict[str, Any]) -> None:
    atomic_write_json(run_dir / "manifest.json", manifest)
    (run_dir / "summary.md").write_text(_summary_markdown(manifest), encoding="utf-8")
    summary = {
        "run_id": manifest.get("run_id"),
        "collected_count": manifest.get("collected_count", 0),
        "batch_count": len(manifest.get("batches", [])),
        "status_counts": dict(_run_counts(manifest)),
        "junit_totals": _junit_totals(manifest),
        "batches": [
            {
                "id": batch.get("id"),
                "status": batch.get("status"),
                "test_count": batch.get("test_count"),
                "attempts": len(batch.get("attempts", [])),
            }
            for batch in manifest.get("batches", [])
        ],
    }
    atomic_write_json(run_dir / "summary.json", summary)


def start_run(root: Path, max_items: int) -> tuple[Path, dict[str, Any]]:
    if max_items < 1 or max_items > 500:
        raise ValueError("--max-items must be between 1 and 500")
    state_root = _state_root(root)
    state_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="collect-", dir=state_root) as temp:
        output_path = Path(temp) / "nodeids.json"
        nodeids, collection_exit_code, collection_output = collect_nodeids(root, output_path)
        if not nodeids:
            raise RuntimeError("Pytest collection returned zero tests; no run was created.")
        if len(set(nodeids)) != len(nodeids):
            raise RuntimeError("Pytest returned duplicate node IDs; refusing to create an ambiguous run.")
        batches = build_batches(nodeids, max_items=max_items)
        if not batches:
            raise RuntimeError("No runnable test batches could be created.")
        base_run_id = _run_id()
        run_id = base_run_id
        suffix = 1
        while (_runs_root(root) / run_id).exists():
            suffix += 1
            run_id = f"{base_run_id}-{suffix:02d}"
        run_dir = _runs_root(root) / run_id
        (run_dir / "logs").mkdir(parents=True, exist_ok=True)
        (run_dir / "results").mkdir(parents=True, exist_ok=True)
        test_files = sorted({item.split("::", 1)[0] for item in nodeids})
        assigned_files = {
            item.split("::", 1)[0]
            for batch in batches
            for item in batch["nodeids"]
        }
        if assigned_files != set(test_files):
            raise RuntimeError("Internal batching error: one or more collected files were not assigned.")
        unclassified = sorted({
            Path(path).stem for path in test_files
            if Path(path).stem not in CATEGORY_BY_FILE
        })
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "created_at": _timestamp(),
            "root_name": root.name,
            "python_executable": sys.executable,
            "python_version": sys.version.split()[0],
            "pytest_version": _pytest_version(root),
            "collection_exit_code": collection_exit_code,
            "collected_count": len(nodeids),
            "test_file_count": len(test_files),
            "max_items": max_items,
            "timeout_default_seconds": DEFAULT_TIMEOUT_SECONDS,
            "unclassified_test_files": unclassified,
            "batches": batches,
        }
        (run_dir / "collection.log").write_text(collection_output, encoding="utf-8")
        write_run_reports(run_dir, manifest)
        atomic_write_json(state_root / "latest-run.json", {"run_id": run_id})
    return run_dir, manifest


def _pytest_version(root: Path) -> str:
    try:
        completed = subprocess.run(
            [sys.executable, "-c", "import pytest; print(pytest.__version__)"],
            cwd=root,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
    except OSError:
        return "unavailable"
    return completed.stdout.strip() if completed.returncode == 0 else "unavailable"


def _terminate_process_tree(process: subprocess.Popen[str]) -> None:
    """Stop pytest and child processes spawned by its Node/browser tests."""
    if process.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except OSError:
            process.terminate()
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            process.terminate()
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            process.kill()
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                process.kill()
        process.wait()


def _stream_process_output(
    process: subprocess.Popen[str],
    log_path: Path,
    started: float,
    timeout_seconds: int,
) -> tuple[str, int | None, str]:
    """Stream output to the terminal/log while enforcing a wall-clock timeout."""
    if process.stdout is None:
        raise RuntimeError("Pytest process stdout was not captured.")
    lines: queue.Queue[str | None] = queue.Queue()

    def read_output() -> None:
        try:
            for line in process.stdout:
                lines.put(line)
        finally:
            lines.put(None)

    reader = threading.Thread(target=read_output, name="pytest-output-reader", daemon=True)
    reader.start()
    status = "failed"
    output_parts: list[str] = []
    timed_out = False
    interrupted = False
    with log_path.open("w", encoding="utf-8", newline="") as log_file:
        stream_finished = False
        try:
            while not stream_finished:
                if timeout_seconds and time.monotonic() - started > timeout_seconds and process.poll() is None:
                    timed_out = True
                    _terminate_process_tree(process)
                try:
                    line = lines.get(timeout=0.1)
                except queue.Empty:
                    if process.poll() is not None and not reader.is_alive() and lines.empty():
                        break
                    continue
                if line is None:
                    stream_finished = True
                    continue
                output_parts.append(line)
                log_file.write(line)
                log_file.flush()
                print(line, end="", flush=True)
        except KeyboardInterrupt:
            interrupted = True
            _terminate_process_tree(process)
        reader.join(timeout=5)
        if process.poll() is None:
            _terminate_process_tree(process)
        return_code = process.poll()
        if timed_out:
            status = "timed_out"
            note = f"\n[TEST RUNNER] Batch timed out after {timeout_seconds} seconds.\n"
            output_parts.append(note)
            log_file.write(note)
            print(note, end="")
        elif interrupted:
            status = "interrupted"
            note = "\n[TEST RUNNER] Interrupted by user.\n"
            output_parts.append(note)
            log_file.write(note)
            print(note, end="")
        else:
            status = "passed" if return_code == 0 else "failed"
    return status, return_code, "".join(output_parts)


def _run_one_batch(
    root: Path,
    run_dir: Path,
    manifest: dict[str, Any],
    batch: dict[str, Any],
    timeout_seconds: int,
) -> int:
    if batch.get("status") == "running":
        raise RuntimeError(f"Batch {batch['id']} is already marked as running.")
    if batch.get("status") == "passed":
        raise RuntimeError(f"Batch {batch['id']} already passed. Use --force to run it again.")

    attempts = batch.setdefault("attempts", [])
    attempt_number = len(attempts) + 1
    attempt_tag = f"attempt-{attempt_number:02d}"
    log_path = run_dir / "logs" / f"{batch['id']}-{attempt_tag}.log"
    junit_path = run_dir / "results" / f"{batch['id']}-{attempt_tag}.xml"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    junit_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        sys.executable, "-m", "pytest", "-q", "-ra", "--tb=short",
        f"--junitxml={junit_path}", *batch["nodeids"],
    ]
    env = os.environ.copy()
    current_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(root) + (os.pathsep + current_pythonpath if current_pythonpath else "")
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")

    attempt: dict[str, Any] = {
        "number": attempt_number,
        "status": "running",
        "started_at": _timestamp(),
        "timeout_seconds": timeout_seconds,
        "command": command,
        "log_path": log_path.relative_to(run_dir).as_posix(),
        "junit_path": junit_path.relative_to(run_dir).as_posix(),
    }
    attempts.append(attempt)
    batch["status"] = "running"
    write_run_reports(run_dir, manifest)

    print(f"\n[{batch['id']}] {batch['label']}")
    print(f"Tests in this batch: {batch['test_count']}")
    print(f"Attempt: {attempt_number}")
    print(f"Timeout: {'disabled' if timeout_seconds == 0 else f'{timeout_seconds}s'}")
    print(f"Log: {log_path}")
    print("Running one batch only...\n")

    start = time.monotonic()
    status = "failed"
    return_code: int | None = None
    output = ""
    process: subprocess.Popen[str] | None = None
    try:
        popen_options: dict[str, Any] = {}
        if os.name == "nt":
            popen_options["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_options["start_new_session"] = True
        process = subprocess.Popen(
            command,
            cwd=root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            **popen_options,
        )
        status, return_code, output = _stream_process_output(
            process, log_path, start, timeout_seconds
        )
    except OSError as exc:
        status = "failed"
        return_code = None
        output = f"[TEST RUNNER] Could not start pytest: {exc}\n"
        log_path.write_text(output, encoding="utf-8")

    duration = time.monotonic() - start

    junit_counts = _parse_junit(junit_path)
    attempt.update({
        "status": status,
        "finished_at": _timestamp(),
        "duration_seconds": round(duration, 3),
        "exit_code": return_code,
        "junit_counts": junit_counts,
    })
    batch["status"] = status
    batch["last_result"] = {
        "status": status,
        "attempt": attempt_number,
        "duration_seconds": round(duration, 3),
        "exit_code": return_code,
        "junit_counts": junit_counts,
    }
    write_run_reports(run_dir, manifest)

    print(f"\nBatch result: {status.upper()} ({duration:.1f}s)")
    if junit_counts:
        print(
            "JUnit: {tests} tests, {failures} failures, {errors} errors, {skipped} skipped".format(
                **junit_counts
            )
        )
    print(f"Saved log: {log_path}")
    print(f"Saved report: {run_dir / 'summary.md'}")
    return 0 if status == "passed" else (130 if status == "interrupted" else 1)


def print_batches(manifest: dict[str, Any], *, show_status: bool) -> None:
    print(f"Run: {manifest.get('run_id')} | collected tests: {manifest.get('collected_count')}")
    print(f"Batches: {len(manifest.get('batches', []))} | maximum tests per batch: {manifest.get('max_items')}")
    for batch in manifest.get("batches", []):
        status = f" [{batch.get('status')}]" if show_status else ""
        print(f"  {batch['id']:<30} {batch['test_count']:>3} tests  {batch['label']}{status}")
    if manifest.get("unclassified_test_files"):
        print("Unclassified files (still included in 'other' batches):")
        for filename in manifest["unclassified_test_files"]:
            print(f"  - {filename}")


def print_status(manifest: dict[str, Any]) -> None:
    counts = _run_counts(manifest)
    total = len(manifest.get("batches", []))
    completed = counts.get("passed", 0)
    print(f"Run {manifest.get('run_id')}: {completed}/{total} batches passed")
    for status in ("pending", "running", "passed", "failed", "timed_out", "interrupted"):
        if counts.get(status):
            print(f"  {status}: {counts[status]}")
    junit = _junit_totals(manifest)
    if junit["tests"]:
        print(
            f"Latest recorded test cases: {junit['passed']} passed, "
            f"{junit['failures']} failed, {junit['errors']} errors, "
            f"{junit['skipped']} skipped ({junit['tests']} total)"
        )
    pending = choose_next_batch(manifest)
    failed = choose_next_batch(manifest, failed=True)
    if pending:
        print(f"Next pending: {pending['id']} ({pending['test_count']} tests)")
    elif failed:
        print(f"No pending batches. Failed/interrupted batch to retry: {failed['id']}")
    else:
        print("All batches have passed. Review summary.md for the complete record.")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect the InvenLens test suite and execute exactly one batch per invocation.",
        epilog=(
            "Typical sequence: --start, then repeat --next. "
            "Use --retry-failed after fixing a failing test. No command runs all batches."
        ),
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--start", action="store_true", help="collect tests and create a fresh run; does not execute tests")
    action.add_argument("--list", action="store_true", help="list batches in the current run")
    action.add_argument("--status", action="store_true", help="show current run progress")
    action.add_argument("--next", action="store_true", help="execute the next pending batch only")
    action.add_argument("--retry-failed", action="store_true", help="execute one failed, timed-out or interrupted batch")
    action.add_argument("--batch", metavar="BATCH_ID", help="execute one named batch")
    action.add_argument("--report", action="store_true", help="print the saved Markdown report")
    parser.add_argument("--max-items", type=int, default=DEFAULT_BATCH_SIZE, help=f"maximum pytest items per batch when using --start (default: {DEFAULT_BATCH_SIZE})")
    parser.add_argument("--timeout-seconds", type=int, default=DEFAULT_TIMEOUT_SECONDS, help=f"per-batch timeout; use 0 to disable (default: {DEFAULT_TIMEOUT_SECONDS})")
    parser.add_argument("--force", action="store_true", help="allow rerunning a batch that already passed")
    parser.add_argument("--root", type=Path, default=project_root(), help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.root.resolve()
    if not (root / "tests").is_dir() or not (root / "backend").is_dir():
        print(f"Error: {root} does not look like the InvenLens project root.", file=sys.stderr)
        return 2
    if args.force and not args.batch:
        print("Error: --force is only valid together with --batch.", file=sys.stderr)
        return 2
    if args.timeout_seconds < 0:
        print("Error: --timeout-seconds cannot be negative.", file=sys.stderr)
        return 2

    try:
        if args.start:
            with execution_lock(root):
                run_dir, manifest = start_run(root, args.max_items)
            print(f"Created test run: {manifest['run_id']}")
            print(f"Collected {manifest['collected_count']} tests from {manifest['test_file_count']} files.")
            print(f"Created {len(manifest['batches'])} batches (maximum {args.max_items} tests each).")
            print(f"Run data: {run_dir}")
            print("No tests were executed. Run --next to execute exactly one batch.")
            if manifest.get("unclassified_test_files"):
                print(f"Note: {len(manifest['unclassified_test_files'])} new/unmapped test file(s) were included in 'other' batches.")
            return 0

        # Read-only views do not acquire the execution lock. An active batch is
        # left marked running; a dead process is recovered as interrupted.
        if args.list or args.status or args.report:
            run_dir, manifest = load_current_manifest(root)
            if args.list:
                print_batches(manifest, show_status=False)
            elif args.status:
                print_status(manifest)
            else:
                report = run_dir / "summary.md"
                print(report.read_text(encoding="utf-8"))
                print(f"Report file: {report}")
            return 0

        # Acquire the global lock first, then re-read state. This prevents two
        # simultaneous --next invocations from selecting the same pending batch.
        with execution_lock(root):
            run_dir, manifest = load_current_manifest(root)
            if args.next:
                batch = choose_next_batch(manifest)
                if batch is None:
                    failed_batch = choose_next_batch(manifest, failed=True)
                    if failed_batch:
                        raise RuntimeError(
                            f"No pending batches remain. Use --retry-failed to rerun {failed_batch['id']} one at a time."
                        )
                    print_status(manifest)
                    return 0
            elif args.retry_failed:
                batch = choose_next_batch(manifest, failed=True)
                if batch is None:
                    print("No failed, timed-out or interrupted batches need a retry.")
                    return 0
            else:
                batch = _find_batch(manifest, args.batch)
                if batch.get("status") == "passed" and not args.force:
                    raise RuntimeError(f"{args.batch} already passed. Add --force to run it again.")

            return _run_one_batch(root, run_dir, manifest, batch, args.timeout_seconds)
    except (RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
