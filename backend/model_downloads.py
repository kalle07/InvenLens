"""Optional downloads for the three recommended InvenLens GGUF files."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import logging
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
from typing import BinaryIO, Callable
from urllib.parse import urlsplit

from .model_paths import KNOWLEDGE_MODELS_DIR, LLM_MODELS_DIR


# Full-file checksums are used only to verify these three downloads. Normal
# model startup and identity checks read only the first 100 KiB.
TRUSTED_DEFAULT_MODEL_SHA256_BY_FILENAME: dict[str, str] = {
    "lfm3-1.7b-q8_0.gguf": "8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6",
    "bge-m3.f16.gguf": "a8d0847ea726e827a3318974f04b2895f5b59481bf6441357a21f38425d0ceff",
    "bge-reranker-v2-m3-fp16.gguf": "5df93be121c09c43432102ad2b9569d369ccb85c209ca7583e8ccd28f0e41b88",
}


@dataclass(frozen=True, slots=True)
class SuggestedModel:
    """A model suggested in the InvenLens first-run control window."""

    key: str
    title: str
    filename: str
    source_url: str
    estimated_size_bytes: int
    size_label: str
    destination_dir: Path

    @property
    def destination(self) -> Path:
        return self.destination_dir / self.filename

    @property
    def download_url(self) -> str:
        """Convert a Hugging Face model-card URL into its file-download URL."""
        return self.source_url.replace("/blob/", "/resolve/") + "?download=true"


GB = 1000**3

SUGGESTED_MODELS: dict[str, SuggestedModel] = {
    "chat": SuggestedModel(
        key="chat",
        title="Chat model · LFM3 1.7B Q8_0",
        filename="LFM3-1.7B-Q8_0.gguf",
        source_url=(
            "https://huggingface.co/kalle07/embedder_collection/"
            "blob/main/LFM3-1.7B-Q8_0.gguf"
        ),
        estimated_size_bytes=round(1.85 * GB),
        size_label="about 1.85 GB",
        destination_dir=LLM_MODELS_DIR,
    ),
    "embedder": SuggestedModel(
        key="embedder",
        title="Embedding model · BGE-M3 F16",
        filename="bge-m3.F16.gguf",
        source_url=(
            "https://huggingface.co/kalle07/embedder_collection/"
            "blob/main/bge-m3.F16.gguf"
        ),
        estimated_size_bytes=round(1.16 * GB),
        size_label="about 1.16 GB",
        destination_dir=KNOWLEDGE_MODELS_DIR,
    ),
    "reranker": SuggestedModel(
        key="reranker",
        title="Reranker · BGE-Reranker-v2-M3 FP16",
        filename="bge-reranker-v2-m3-FP16.gguf",
        source_url=(
            "https://huggingface.co/kalle07/embedder_collection/"
            "blob/main/bge-reranker-v2-m3-FP16.gguf"
        ),
        estimated_size_bytes=round(1.16 * GB),
        size_label="about 1.16 GB",
        destination_dir=KNOWLEDGE_MODELS_DIR,
    ),
}

ProgressCallback = Callable[[int, int], None]
ProcessCallback = Callable[[subprocess.Popen[str] | None], None]
PhaseCallback = Callable[[str], None]
_IS_WINDOWS = os.name == "nt"

_CURL_METADATA_MARKER = "__INVENLENS_CURL_META__"
_DOWNLOAD_POLL_INTERVAL_SECONDS = 0.20


def find_system_curl() -> str | None:
    """Find the operating system curl executable without bundling another copy."""
    # Prefer Windows' own curl.exe so the transfer uses the same Schannel and
    # Windows certificate store as the built-in curl used in PowerShell. A
    # reduced PyInstaller PATH must not make us silently choose another curl
    # shipped by Git or a development environment first.
    if _IS_WINDOWS:
        system_root = os.environ.get("SystemRoot") or os.environ.get("WINDIR")
        if system_root:
            candidate = Path(system_root) / "System32" / "curl.exe"
            if candidate.is_file():
                return str(candidate)
        candidates = ("curl.exe", "curl")
    else:
        candidates = ("curl", "curl.exe")

    for candidate in candidates:
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    return None


def _curl_command(
    executable: str,
    url: str,
    destination: Path,
) -> list[str]:
    """Build a safe argument-vector for a verified HTTPS transfer."""
    write_out = (
        f"\n{_CURL_METADATA_MARKER}"
        "%{http_code}\t%{size_download}\t%{url_effective}\t%{content_type}\n"
    )
    return [
        executable,
        "--location",
        "--fail",
        "--silent",
        "--show-error",
        "--retry", "3",
        "--retry-delay", "2",
        "--connect-timeout", "30",
        "--speed-limit", "1",
        "--speed-time", "120",
        "--proto", "=https",
        "--proto-redir", "=https",
        "--user-agent", "InvenLens/1.0 (local GGUF model downloader)",
        "--header", "Accept: application/octet-stream",
        "--output", str(destination),
        "--write-out", write_out,
        "--", url,
    ]


def _parse_curl_metadata(stdout: str) -> tuple[int | None, int | None, str | None, str | None]:
    """Parse curl's final write-out record without exposing signed URL queries."""
    marker_index = stdout.rfind(_CURL_METADATA_MARKER)
    if marker_index < 0:
        return None, None, None, None
    record = stdout[marker_index + len(_CURL_METADATA_MARKER):].strip().split("\t", 3)
    if len(record) != 4:
        return None, None, None, None
    try:
        status = int(record[0]) if record[0] else None
    except ValueError:
        status = None
    try:
        downloaded = int(float(record[1])) if record[1] else None
    except ValueError:
        downloaded = None
    try:
        final_host = urlsplit(record[2]).hostname
    except ValueError:
        final_host = None
    content_type = record[3].strip() or None
    return status, downloaded, final_host, content_type


def _read_curl_stderr(stream: BinaryIO) -> str:
    """Read captured stderr after curl exits, returning a bounded diagnostic."""
    try:
        stream.seek(0)
        raw = stream.read(32 * 1024)
    except (OSError, AttributeError):
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace").strip()
    return str(raw).strip()


def _terminate_process(process: subprocess.Popen[str]) -> None:
    """Terminate curl during cancellation and ensure it cannot outlive the GUI."""
    if process.poll() is not None:
        return
    try:
        process.terminate()
    except OSError:
        pass
    try:
        process.wait(timeout=3)
    except (subprocess.TimeoutExpired, OSError):
        try:
            process.kill()
        except OSError:
            pass
        try:
            process.wait(timeout=3)
        except (subprocess.TimeoutExpired, OSError):
            pass


def _run_curl_download(
    model: SuggestedModel,
    partial: Path,
    *,
    cancel_event: threading.Event,
    progress_callback: ProgressCallback | None,
    process_callback: ProcessCallback | None,
    phase_callback: PhaseCallback | None,
) -> tuple[int, int | None, str | None, str | None]:
    """Run system curl and monitor the partial file for live progress."""
    executable = find_system_curl()
    if not executable:
        if _IS_WINDOWS:
            install_hint = "Install or enable Windows curl.exe (normally C:\\Windows\\System32\\curl.exe)."
        else:
            install_hint = "Install curl using your Linux distribution's package manager (for example: sudo apt install curl)."
        raise RuntimeError(f"System curl was not found. {install_hint}")

    source_host = urlsplit(model.download_url).hostname or "unknown host"
    logging.getLogger("invenlens.downloads").info(
        "Starting system curl for suggested model %s from %s. "
        "HTTPS certificate verification and HTTPS-only redirects are enabled; retries=3.",
        model.key, source_host,
    )

    command = _curl_command(executable, model.download_url, partial)
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    if phase_callback is not None:
        phase_callback("connecting")
    with tempfile.TemporaryFile(mode="w+b") as stderr_file:
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=stderr_file,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=creationflags,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"System curl could not be started ({executable!r}). "
                "Check that curl is installed and executable."
            ) from exc
        except OSError as exc:
            raise RuntimeError(f"Could not start system curl: {type(exc).__name__}: {exc}") from exc

        try:
            if process_callback is not None:
                process_callback(process)
            if phase_callback is not None:
                phase_callback("downloading")
            if cancel_event.is_set():
                _terminate_process(process)
                raise DownloadCancelledError("Download cancelled before the transfer started.")

            last_reported_size = -1
            if progress_callback is not None:
                progress_callback(0, model.estimated_size_bytes)
            while process.poll() is None:
                if cancel_event.is_set():
                    _terminate_process(process)
                    raise DownloadCancelledError("Download cancelled.")
                try:
                    downloaded = partial.stat().st_size if partial.exists() else 0
                except OSError:
                    downloaded = 0
                if progress_callback is not None and downloaded != last_reported_size:
                    progress_callback(downloaded, model.estimated_size_bytes)
                    last_reported_size = downloaded
                time.sleep(_DOWNLOAD_POLL_INTERVAL_SECONDS)

            stdout, _ = process.communicate(timeout=5)
            stderr = _read_curl_stderr(stderr_file)
            http_status, curl_downloaded, final_host, content_type = _parse_curl_metadata(stdout or "")
            if cancel_event.is_set():
                raise DownloadCancelledError("Download cancelled.")
            if process.returncode != 0:
                diagnostic = stderr or f"curl exited with code {process.returncode}."
                status_text = f" HTTP status {http_status}." if http_status else ""
                host_text = f" Final host: {final_host}." if final_host else ""
                raise RuntimeError(
                    f"curl could not download {model.filename}.{status_text}{host_text} "
                    f"{diagnostic}"
                )
            if http_status is None or curl_downloaded is None:
                raise RuntimeError(
                    f"curl completed without verifiable HTTP/download metadata for {model.filename}. "
                    "The file was not installed."
                )
            if not 200 <= http_status < 300:
                raise RuntimeError(
                    f"curl returned HTTP {http_status} while downloading {model.filename}. "
                    f"Final host: {final_host or 'unknown'}. {stderr}".strip()
                )
            actual_size = partial.stat().st_size if partial.exists() else 0
            if actual_size <= 0:
                raise RuntimeError(
                    f"curl reported success but did not create a download file for {model.filename}."
                )
            if curl_downloaded is not None and curl_downloaded != actual_size:
                raise RuntimeError(
                    f"curl reported {curl_downloaded:,} downloaded bytes but the partial file contains "
                    f"{actual_size:,} bytes for {model.filename}."
                )
            if progress_callback is not None:
                progress_callback(actual_size, actual_size)
            if phase_callback is not None:
                phase_callback("verifying")
            logging.getLogger("invenlens.downloads").info(
                "System curl completed %s: HTTP %s, %s bytes, final host %s, content type %s.",
                model.key, http_status or "unknown", actual_size, final_host or "unknown",
                content_type or "unknown",
            )
            return actual_size, http_status, final_host, content_type
        finally:
            if process.poll() is None:
                _terminate_process(process)
            # Drain/close the small --write-out pipe even on cancellation so
            # no child pipe handle is left behind in the long-lived Tk process.
            try:
                process.communicate(timeout=1)
            except (subprocess.TimeoutExpired, OSError):
                pass
            stdout_pipe = getattr(process, "stdout", None)
            if stdout_pipe is not None:
                try:
                    stdout_pipe.close()
                except OSError:
                    pass
            if process_callback is not None:
                process_callback(None)


class DownloadCancelledError(RuntimeError):
    """Raised when a InvenLens model download is cancelled by the user."""


def suggested_model(key: str) -> SuggestedModel:
    """Return a configured model or raise a clear error for an unknown key."""
    try:
        return SUGGESTED_MODELS[key]
    except KeyError as exc:
        raise ValueError(f"Unknown suggested model: {key!r}") from exc


def download_suggested_model(
    key: str,
    *,
    cancel_event: threading.Event,
    progress_callback: ProgressCallback | None = None,
    process_callback: ProcessCallback | None = None,
    phase_callback: PhaseCallback | None = None,
) -> Path:
    """Download one GGUF to its model folder using a temporary partial file.

    The transfer is performed by the system curl executable so Windows uses
    Schannel/system trust and Linux uses its configured curl TLS backend. HTTPS
    verification remains enabled for all redirects. The final file is published
    atomically only after GGUF header and trusted full-file SHA-256 verification.
    Existing files are never overwritten.
    """
    model = suggested_model(key)
    destination = model.destination
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        raise FileExistsError(f"The model already exists: {destination}")

    partial = destination.with_name(destination.name + ".part")
    partial.unlink(missing_ok=True)
    try:
        if cancel_event.is_set():
            raise DownloadCancelledError("Download cancelled before it started.")

        actual_size, _http_status, _final_host, _content_type = _run_curl_download(
            model,
            partial,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
            process_callback=process_callback,
            phase_callback=phase_callback,
        )

        if cancel_event.is_set():
            raise DownloadCancelledError("Download cancelled before finalizing the file.")

        full_digest = hashlib.sha256()
        with partial.open("rb") as downloaded_file:
            while True:
                if cancel_event.is_set():
                    raise DownloadCancelledError("Download cancelled during file verification.")
                chunk = downloaded_file.read(4 * 1024 * 1024)
                if not chunk:
                    break
                full_digest.update(chunk)


        with partial.open("rb") as downloaded_file:
            if downloaded_file.read(4) != b"GGUF":
                raise RuntimeError(
                    f"The downloaded file is not a valid GGUF file: {model.filename}"
                )

        expected_sha256 = TRUSTED_DEFAULT_MODEL_SHA256_BY_FILENAME.get(
            model.filename.casefold()
        )
        actual_sha256 = full_digest.hexdigest()
        if expected_sha256 is None:
            raise RuntimeError(
                f"No trusted full-file SHA-256 is configured for default model {model.filename}."
            )
        if actual_sha256 != expected_sha256:
            raise RuntimeError(
                f"Full SHA-256 verification failed for {model.filename}. "
                f"Expected {expected_sha256}, received {actual_sha256}. "
                "The incomplete or modified file was not installed."
            )

        if cancel_event.is_set():
            raise DownloadCancelledError("Download cancelled before installing the verified model.")
        if phase_callback is not None:
            phase_callback("installing")
        if destination.exists():
            raise FileExistsError(f"The model appeared during download: {destination}")
        os.replace(partial, destination)
        return destination
    finally:
        try:
            partial.unlink(missing_ok=True)
        except OSError:
            # A transient scanner lock must not mask the original transfer error.
            pass
