"""Launch InvenLens's Tkinter control window and background local web server."""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import webbrowser
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from typing import Any, TextIO

import uvicorn

from backend.local_import_helper import helper_state_root, write_import_helper_base_url
from backend.model_downloads import (
    DownloadCancelledError,
    SUGGESTED_MODELS,
    download_suggested_model,
    suggested_model,
)
from backend.model_locations import known_model_locations, remember_model_location
from backend.model.device_activation import apply_device_environment
from backend.model.device_preferences import (
    load_preferred_device,
    resolve_startup_device,
    save_preferred_device,
)
from backend.storage.paths import APP_DATA_DIR


HOST = "127.0.0.1"
PORT = 7777
RUNTIME_LOG_MAX_BYTES = 5 * 1024 * 1024
DEVICE_PROBE_TIMEOUT_SECONDS = 25
WINDOW_WIDTH = 610
WINDOW_HEIGHT = 970
_RUNTIME_LOG_STREAM: TextIO | None = None


def _bundled_resource_path(relative_path: str) -> Path:
    """Resolve a read-only app asset in source mode and PyInstaller onedir mode."""
    bundle_root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return bundle_root / relative_path


# Gentle dark palette coordinated with the browser interface.
COLORS = {
    "window": "#171B22",
    "panel": "#202630",
    "panel_alt": "#252D39",
    "border": "#343E4D",
    "text": "#E7ECF3",
    "muted": "#9AA7B7",
    "accent": "#A7B2FF",
    "accent_hover": "#B8C1FF",
    "accent_text": "#171B29",
    "success": "#83C9A1",
    "warning": "#E7BE78",
    "danger": "#D98C91",
}


def _windows_pid_is_running(pid: int) -> bool:
    """Check a Windows process without sending it a signal or terminating it."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    synchronize = 0x00100000
    error_invalid_parameter = 87
    wait_object_0 = 0x00000000
    wait_timeout = 0x00000102

    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    handle = kernel32.OpenProcess(synchronize, False, pid)
    if not handle:
        # ERROR_INVALID_PARAMETER means the PID no longer exists. Other errors
        # (especially access denied) are treated as alive to avoid deleting
        # temporary files belonging to a process we cannot inspect.
        return ctypes.get_last_error() != error_invalid_parameter

    try:
        result = kernel32.WaitForSingleObject(handle, 0)
        if result == wait_object_0:
            return False
        if result == wait_timeout:
            return True
        # An unexpected Win32 result is not sufficient evidence that the
        # process has exited, so preserve its temporary directory.
        return True
    finally:
        kernel32.CloseHandle(handle)


def _pid_is_running(pid: int) -> bool:
    """Return whether a process ID exists without risking process termination."""
    if pid <= 0:
        return False
    if os.name == "nt":
        return _windows_pid_is_running(pid)

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        # Unknown platform/process-query errors must not risk deleting live data.
        return True
    return True


def configure_runtime_temp_directory() -> Path:
    """Create a process-specific temp directory under persistent user data.

    PyInstaller onedir does not extract into a random _MEI folder. Runtime temp
    files are instead scoped to this InvenLens process and removed on exit.
    Stale per-process folders from crashes are removed when their PID is gone.
    """
    temp_root = APP_DATA_DIR / "temp"
    temp_root.mkdir(parents=True, exist_ok=True)

    for candidate in temp_root.glob("run-*"):
        if not candidate.is_dir():
            continue
        try:
            pid_text = candidate.name.split("-", 2)[1]
            candidate_pid = int(pid_text)
        except (IndexError, ValueError):
            continue
        if not _pid_is_running(candidate_pid):
            try:
                shutil.rmtree(candidate)
            except OSError:
                logging.getLogger("invenlens.desktop").warning(
                    "Could not remove stale temporary directory: %s",
                    candidate,
                    exc_info=True,
                )

    run_temp = temp_root / f"run-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    run_temp.mkdir(parents=True, exist_ok=False)
    tempfile.tempdir = str(run_temp)
    os.environ["TEMP"] = str(run_temp)
    os.environ["TMP"] = str(run_temp)
    return run_temp


def cleanup_runtime_temp_directory(path: Path) -> None:
    """Remove only this process's InvenLens temporary directory."""
    try:
        shutil.rmtree(path)
    except FileNotFoundError:
        return
    except OSError:
        logging.getLogger("invenlens.desktop").warning(
            "Could not remove runtime temporary directory: %s", path, exc_info=True
        )


def ensure_user_data_layout() -> None:
    """Create stable writable folders used by the installed application."""
    for relative in (
        "models/llm",
        "models/embedder",
        "knowledge/imports",
        "chat_library/conversations",
        "logs",
        "settings",
        "temp",
    ):
        (APP_DATA_DIR / relative).mkdir(parents=True, exist_ok=True)


def configure_windowed_streams() -> Path:
    """Redirect missing stdout/stderr to a persistent per-user runtime log."""
    global _RUNTIME_LOG_STREAM

    log_directory = APP_DATA_DIR / "logs"
    log_path = log_directory / "invenlens-runtime.log"
    if sys.stdout is not None and sys.stderr is not None:
        return log_path

    try:
        log_directory.mkdir(parents=True, exist_ok=True)
        if log_path.is_file() and log_path.stat().st_size >= RUNTIME_LOG_MAX_BYTES:
            backup_path = log_path.with_name(f"{log_path.name}.1")
            backup_path.unlink(missing_ok=True)
            log_path.replace(backup_path)
        _RUNTIME_LOG_STREAM = log_path.open("a", encoding="utf-8", buffering=1)
    except OSError:
        _RUNTIME_LOG_STREAM = open(os.devnull, "w", encoding="utf-8")

    if sys.stdout is None:
        sys.stdout = _RUNTIME_LOG_STREAM
    if sys.stderr is None:
        sys.stderr = _RUNTIME_LOG_STREAM
    return log_path


def _format_gigabytes(value: int) -> str:
    return f"{value / (1000 ** 3):.2f} GB"


def _format_eta(seconds: float | None) -> str:
    if seconds is None or seconds < 0 or seconds > 99 * 60 * 60:
        return "calculating…"
    remaining = max(0, int(seconds))
    hours, remainder = divmod(remaining, 3600)
    minutes, seconds_part = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {seconds_part:02d}s"
    return f"{seconds_part}s"


def _format_model_initialization_result(payload: dict[str, Any]) -> str:
    """Build concise desktop feedback from the post-download model restore."""
    labels = (
        ("Chat", payload.get("chat")),
        ("Embedder", (payload.get("knowledge") or {}).get("embedder")),
        ("Reranker", (payload.get("knowledge") or {}).get("reranker")),
    )
    summaries: list[str] = []
    failures: list[str] = []
    for label, details in labels:
        if not isinstance(details, dict):
            continue
        status = str(details.get("status") or "unknown")
        readable = {
            "loaded": "loaded",
            "already_loaded": "already loaded",
            "not_found": "not downloaded",
            "failed": "failed",
        }.get(status, status.replace("_", " "))
        summaries.append(f"{label}: {readable}")
        if status == "failed":
            message = str(details.get("message") or "Unknown error")
            failures.append(f"{label}: {message}")

    if not summaries:
        return str(payload.get("message") or "Model initialization finished.")
    result = "Model initialization finished · " + " · ".join(summaries)
    if failures:
        result += " · " + " | ".join(failures)
    return result


class InvenLensDesktopApp:
    """Own the taskbar window, model downloads, and background Uvicorn server."""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        device_inventory: dict[str, Any] | None = None,
        active_device: dict[str, Any] | None = None,
        device_selection_source: str | None = None,
    ) -> None:
        # Import Tkinter here so importing run.py for diagnostics does not
        # require an active display server (the packaged Windows app has Tk).
        import tkinter as tk
        from tkinter import messagebox, ttk

        self.tk = tk
        self.messagebox = messagebox
        self.host = host
        self.port = port
        self.url = f"http://{host}:{port}"
        self.data_directory = APP_DATA_DIR
        self.device_inventory = device_inventory or {}
        self.settings_directory = APP_DATA_DIR / "settings"
        self.compute_device_preference = load_preferred_device(self.settings_directory)
        resolved_device, resolved_source = resolve_startup_device(
            self.device_inventory, self.compute_device_preference
        )
        self.selected_compute_device = dict(active_device or resolved_device)
        self.active_compute_device = dict(self.selected_compute_device)
        self.compute_device_selection_source = device_selection_source or resolved_source
        self.restart_requested = False
        self.compute_device_options: dict[str, dict[str, Any]] = {}
        self.compute_device_var = None
        self.compute_device_summary_var = None
        self.remember_device_button = None
        self.log_directory = APP_DATA_DIR / "logs"
        self.log_path = self.log_directory / "invenlens-runtime.log"
        self.exit_requested = False
        self.startup_error_shown = False
        self.server_error: BaseException | None = None
        self.server_finished = threading.Event()

        # Track every recurring Tk callback so shutdown can cancel callbacks
        # before destroying the Tcl interpreter.
        self._tk_closing = False
        self._window_drag_origin: tuple[int, int, int, int] | None = None
        self._desktop_scroll_canvas = None
        self._desktop_scrollbar = None
        self._desktop_scroll_content = None
        self._desktop_scroll_window_id = None
        self._poll_server_after_id: str | None = None
        self._download_events_after_id: str | None = None

        self._download_events: queue.Queue[tuple[Any, ...]] = queue.Queue()
        self._download_cancel_event = threading.Event()
        self._download_process_lock = threading.RLock()
        self._download_processes: dict[str, subprocess.Popen[str]] = {}
        # A single coordinator serializes selected model downloads. It owns
        # exactly one active curl process and advances after each model has
        # either completed verification or failed.
        self._download_threads: dict[str, threading.Thread] = {}
        self._download_active = False
        self._download_session_keys: list[str] = []
        self._download_current_key: str | None = None
        self._download_started_at = 0.0
        self._download_states: dict[str, dict[str, Any]] = {}
        self._post_download_model_restore_active = False
        self._post_download_model_restore_thread: threading.Thread | None = None
        self._unload_models_active = False
        self._unload_models_thread: threading.Thread | None = None
        self._available_model_locations: dict[str, Path] = {}
        self._last_model_location_refresh = 0.0

        self.server = uvicorn.Server(
            uvicorn.Config(
                "backend.server:app",
                host=host,
                port=port,
                reload=False,
                workers=1,
                log_level="info",
                access_log=False,
                timeout_graceful_shutdown=10,
            )
        )
        self.server_thread = threading.Thread(
            target=self._serve,
            name="invenlens-uvicorn",
            daemon=False,
        )

        self.root = tk.Tk()
        self.root.title("InvenLens")
        self._tk_logo_image = None
        logo_png = _bundled_resource_path("frontend/static/icons/invenlens-48.png")
        logo_ico = _bundled_resource_path("frontend/static/icons/invenlens.ico")
        try:
            self._tk_logo_image = tk.PhotoImage(file=str(logo_png))
        except tk.TclError:
            logging.getLogger("invenlens.desktop").warning(
                "Could not load InvenLens window logo: %s", logo_png, exc_info=True
            )
        try:
            if os.name == "nt" and logo_ico.is_file():
                self.root.iconbitmap(bitmap=str(logo_ico), default=str(logo_ico))
            elif self._tk_logo_image is not None:
                self.root.iconphoto(True, self._tk_logo_image)
        except tk.TclError:
            logging.getLogger("invenlens.desktop").warning(
                "Could not set InvenLens window icon.", exc_info=True
            )
        self.root.configure(bg=COLORS["window"])
        self.root.resizable(False, False)
        self._configure_window()
        self._build_interface(ttk)
        self._bind_window_drag()
        self._bind_desktop_scroll_events()
        self._fit_window_to_content()
        self._refresh_model_availability(force=True)
        self._update_open_chat_button_state()
        self.root.protocol("WM_DELETE_WINDOW", self._confirm_exit)
        self._schedule_tk_callback("_poll_server_after_id", 250, self._poll_server)
        self._schedule_tk_callback(
            "_download_events_after_id", 150, self._process_download_events
        )

    def _configure_window(self) -> None:
        """Set a compact, centered window suitable for the Windows taskbar."""
        self.root.geometry(f"{WINDOW_WIDTH}x{WINDOW_HEIGHT}")
        self.root.update_idletasks()
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        x = max(0, (screen_width - WINDOW_WIDTH) // 2)
        y = max(0, (screen_height - WINDOW_HEIGHT) // 2)
        self.root.geometry(f"{WINDOW_WIDTH}x{WINDOW_HEIGHT}+{x}+{y}")

    def _fit_window_to_content(self) -> None:
        """Use available screen space and let the content viewport scroll vertically."""
        try:
            self.root.update_idletasks()
            content = self._desktop_scroll_content
            requested_content_height = int(
                content.winfo_reqheight() if content is not None
                else self.root.winfo_reqheight()
            )
            screen_width = int(self.root.winfo_screenwidth())
            screen_height = int(self.root.winfo_screenheight())
        except (self.tk.TclError, TypeError, ValueError, AttributeError):
            return

        # Keep a small margin for the taskbar/window decorations. On compact
        # displays the canvas takes the remaining height and exposes a scrollbar.
        available_width = max(320, screen_width - 40)
        available_height = max(320, screen_height - 72)
        width = min(WINDOW_WIDTH, available_width)
        requested_height = max(WINDOW_HEIGHT, requested_content_height + 56)
        height = min(requested_height, available_height)
        x = max(0, (screen_width - width) // 2)
        y = max(0, (screen_height - height) // 2)
        self.root.geometry(f"{width}x{height}+{x}+{y}")

    def _bind_window_drag(self) -> None:
        """Allow dragging from passive window areas without intercepting controls."""
        self.root.bind_all("<ButtonPress-1>", self._on_window_drag_start, add="+")
        self.root.bind_all("<B1-Motion>", self._on_window_drag_motion, add="+")
        self.root.bind_all("<ButtonRelease-1>", self._on_window_drag_end, add="+")

    def _bind_desktop_scroll_events(self) -> None:
        """Enable mouse-wheel scrolling over the launcher content on all platforms."""
        self.root.bind_all("<MouseWheel>", self._on_desktop_mousewheel, add="+")
        # X11 emits Button-4/Button-5 instead of MouseWheel.
        self.root.bind_all("<Button-4>", self._on_desktop_mousewheel, add="+")
        self.root.bind_all("<Button-5>", self._on_desktop_mousewheel, add="+")

    def _on_desktop_content_configure(self, _event: Any = None) -> None:
        """Refresh the canvas extent and show its scrollbar only when needed."""
        canvas = self._desktop_scroll_canvas
        scrollbar = self._desktop_scrollbar
        if canvas is None or scrollbar is None:
            return
        try:
            bounds = canvas.bbox("all")
            if bounds:
                canvas.configure(scrollregion=bounds)
                content_height = max(0, int(bounds[3]) - int(bounds[1]))
            else:
                content_height = 0
            viewport_height = max(1, int(canvas.winfo_height()))
            needs_scroll = content_height > viewport_height + 2
            is_visible = bool(scrollbar.winfo_ismapped())
            if needs_scroll and not is_visible:
                scrollbar.grid()
            elif not needs_scroll and is_visible:
                scrollbar.grid_remove()
                canvas.yview_moveto(0.0)
        except (self.tk.TclError, AttributeError, TypeError, ValueError):
            return

    def _on_desktop_canvas_configure(self, event: Any) -> None:
        """Keep the embedded frame at viewport width and recalculate scroll range."""
        canvas = self._desktop_scroll_canvas
        window_id = self._desktop_scroll_window_id
        if canvas is None or window_id is None:
            return
        try:
            canvas.itemconfigure(window_id, width=max(1, int(event.width)))
            self._on_desktop_content_configure()
        except (self.tk.TclError, AttributeError, TypeError, ValueError):
            return

    @staticmethod
    def _widget_is_inside(widget: Any, ancestor: Any) -> bool:
        """Return whether a Tk widget is the supplied container or its descendant."""
        current = widget
        while current is not None:
            if current is ancestor:
                return True
            current = getattr(current, "master", None)
        return False

    def _on_desktop_mousewheel(self, event: Any) -> str | None:
        """Scroll launcher content with Windows/macOS wheel or Linux X11 events."""
        canvas = self._desktop_scroll_canvas
        content = self._desktop_scroll_content
        if canvas is None or content is None or self._tk_closing:
            return None
        try:
            widget = event.widget
            # Do not steal wheel events from popups or the scrollbar itself.
            if widget.winfo_toplevel() is not self.root:
                return None
            if not self._widget_is_inside(widget, content):
                return None
            if str(widget.winfo_class()) in {"Scrollbar", "TScrollbar"}:
                return None
            number = getattr(event, "num", None)
            if number == 4:
                units = -3
            elif number == 5:
                units = 3
            else:
                delta = int(getattr(event, "delta", 0) or 0)
                if not delta:
                    return None
                if abs(delta) >= 120:
                    units = int(-delta / 120)
                else:
                    units = -1 if delta > 0 else 1
            if units:
                canvas.yview_scroll(units, "units")
                return "break"
        except (self.tk.TclError, AttributeError, TypeError, ValueError):
            return None
        return None

    def _is_window_drag_excluded(self, widget: Any) -> bool:
        """Return True for controls, links, popups, or widgets with click actions."""
        excluded_classes = {
            "Button", "TButton", "Checkbutton", "TCheckbutton",
            "Radiobutton", "TRadiobutton", "Entry", "TEntry", "Text",
            "Listbox", "TCombobox", "Combobox", "Spinbox", "TSpinbox",
            "Scale", "TScale", "Scrollbar", "TScrollbar", "Menubutton",
            "TMenubutton", "Menu", "Toplevel",
        }
        try:
            # Combobox menus and other popup windows must never drag the main app.
            if widget.winfo_toplevel() is not self.root:
                return True
            if str(widget.winfo_class()) in excluded_classes:
                return True
            cursor = str(widget.cget("cursor") or "").lower()
            if cursor in {"hand", "hand1", "hand2", "hand3"}:
                return True
            # This also protects clickable labels/links that are not button widgets.
            if widget.bind("<Button-1>"):
                return True
        except Exception:
            # Unknown or destroyed widgets are safer to treat as non-draggable.
            return True
        return False

    def _on_window_drag_start(self, event: Any) -> None:
        """Remember the pointer and window origin for a drag from passive content."""
        self._window_drag_origin = None
        if self._tk_closing or self._is_window_drag_excluded(event.widget):
            return
        try:
            self._window_drag_origin = (
                int(event.x_root),
                int(event.y_root),
                int(self.root.winfo_x()),
                int(self.root.winfo_y()),
            )
        except (AttributeError, TypeError, ValueError, self.tk.TclError):
            self._window_drag_origin = None

    def _on_window_drag_motion(self, event: Any) -> None:
        """Move the native decorated window while the left button is held."""
        origin = self._window_drag_origin
        if origin is None or self._tk_closing:
            return
        pointer_x, pointer_y, window_x, window_y = origin
        new_x = window_x + int(event.x_root) - pointer_x
        new_y = window_y + int(event.y_root) - pointer_y
        try:
            self.root.geometry(f"+{new_x}+{new_y}")
        except (AttributeError, TypeError, ValueError, self.tk.TclError):
            self._window_drag_origin = None

    def _on_window_drag_end(self, _event: Any) -> None:
        """End a window drag after the left mouse button is released."""
        self._window_drag_origin = None

    def _build_interface(self, ttk: Any) -> None:
        """Build the dark Tkinter control window and optional model downloader."""
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            ".", background=COLORS["window"], foreground=COLORS["text"],
            font=("Segoe UI", 9),
        )
        style.configure("Window.TFrame", background=COLORS["window"])
        style.configure(
            "Window.TLabel", background=COLORS["window"], foreground=COLORS["text"]
        )
        style.configure("Card.TFrame", background=COLORS["panel"], relief="flat")
        style.configure(
            "Title.TLabel", background=COLORS["window"], foreground=COLORS["text"],
            font=("Segoe UI Semibold", 19),
        )
        style.configure(
            "Subtitle.TLabel", background=COLORS["window"], foreground=COLORS["muted"],
            font=("Segoe UI", 9),
        )
        style.configure(
            "Logo.TLabel", background="#343C69", foreground="#F2F3FF",
            font=("Segoe UI Semibold", 12), padding=(9, 7),
        )
        style.configure(
            "Section.TLabel", background=COLORS["panel"], foreground=COLORS["muted"],
            font=("Segoe UI Semibold", 8),
        )
        style.configure(
            "Status.TLabel", background=COLORS["panel"], foreground=COLORS["warning"],
            font=("Segoe UI Semibold", 11),
        )
        style.configure(
            "URL.TLabel", background=COLORS["panel"], foreground=COLORS["text"],
            font=("Consolas", 9),
        )
        style.configure(
            "Hint.TLabel", background=COLORS["window"], foreground=COLORS["muted"],
            font=("Segoe UI", 8),
        )
        style.configure(
            "ModelTitle.TLabel", background=COLORS["panel"], foreground=COLORS["text"],
            font=("Segoe UI Semibold", 9),
        )
        style.configure(
            "ModelInfo.TLabel", background=COLORS["panel"], foreground=COLORS["muted"],
            font=("Segoe UI", 8),
        )
        style.configure(
            "ModelLink.TLabel", background=COLORS["panel"], foreground=COLORS["accent"],
            font=("Segoe UI", 8, "underline"),
        )
        style.configure(
            "Accent.TButton", background=COLORS["accent"], foreground=COLORS["accent_text"],
            borderwidth=0, focusthickness=0, padding=(13, 8),
            font=("Segoe UI Semibold", 9),
        )
        style.map(
            "Accent.TButton",
            background=[("disabled", "#46506A"), ("active", COLORS["accent_hover"])],
            foreground=[("disabled", "#A5ADBD"), ("active", COLORS["accent_text"])],
        )
        style.configure(
            "Secondary.TButton", background=COLORS["panel_alt"], foreground=COLORS["text"],
            borderwidth=1, bordercolor=COLORS["border"], focusthickness=0,
            padding=(11, 8), font=("Segoe UI", 9),
        )
        style.map("Secondary.TButton", background=[("active", "#303A49")])
        # Compact copy controls keep the model cards from becoming too wide.
        style.configure(
            "Small.TButton",
            background=COLORS["panel_alt"],
            foreground=COLORS["text"],
            borderwidth=1,
            bordercolor=COLORS["border"],
            focusthickness=0,
            padding=(5, 3),
            font=("Segoe UI", 8),
        )
        style.map("Small.TButton", background=[("active", "#303A49")])
        style.configure(
            "Exit.TButton", background=COLORS["panel"], foreground=COLORS["danger"],
            borderwidth=1, bordercolor=COLORS["border"], focusthickness=0,
            padding=(13, 8), font=("Segoe UI Semibold", 9),
        )
        style.map("Exit.TButton", background=[("active", "#342A31")])
        style.configure(
            "Model.Horizontal.TProgressbar",
            troughcolor=COLORS["panel_alt"], background=COLORS["accent"],
            bordercolor=COLORS["border"], lightcolor=COLORS["accent"],
            darkcolor=COLORS["accent"], thickness=7,
        )
        style.configure(
            "Launcher.Vertical.TScrollbar",
            background=COLORS["panel_alt"],
            troughcolor=COLORS["window"],
            bordercolor=COLORS["border"],
            arrowcolor=COLORS["muted"],
            relief="flat",
        )
        style.map(
            "Launcher.Vertical.TScrollbar",
            background=[("active", COLORS["accent"])],
        )
        # The device selector uses an explicit dark style. ttk's default
        # Combobox field and its native Listbox popdown otherwise remain light
        # on some Windows themes even when the surrounding window is dark.
        style.configure(
            "Device.TCombobox",
            fieldbackground=COLORS["panel_alt"],
            background=COLORS["panel_alt"],
            foreground=COLORS["text"],
            arrowcolor=COLORS["muted"],
            bordercolor=COLORS["border"],
            lightcolor=COLORS["border"],
            darkcolor=COLORS["border"],
            selectbackground=COLORS["accent"],
            selectforeground=COLORS["accent_text"],
            insertcolor=COLORS["text"],
            padding=(8, 6),
        )
        style.map(
            "Device.TCombobox",
            fieldbackground=[
                (("readonly",), COLORS["panel_alt"]),
                (("disabled",), COLORS["panel"]),
            ],
            foreground=[
                (("readonly",), COLORS["text"]),
                (("disabled",), COLORS["muted"]),
            ],
            background=[
                (("active",), COLORS["panel"]),
                (("readonly",), COLORS["panel_alt"]),
            ],
            arrowcolor=[
                (("active",), COLORS["accent"]),
                (("disabled",), COLORS["muted"]),
            ],
            bordercolor=[(("focus",), COLORS["accent"])],
        )
        # ttk.Combobox's dropdown is a classic Tk Listbox, not a ttk element;
        # style it through the option database as well.
        self.root.option_add("*Listbox.background", COLORS["panel_alt"])
        self.root.option_add("*Listbox.foreground", COLORS["text"])
        self.root.option_add("*Listbox.selectBackground", COLORS["accent"])
        self.root.option_add("*Listbox.selectForeground", COLORS["accent_text"])
        self.root.option_add("*Listbox.highlightBackground", COLORS["border"])
        self.root.option_add("*Listbox.highlightColor", COLORS["accent"])
        self.root.option_add("*Listbox.borderWidth", 0)

        viewport = ttk.Frame(self.root, style="Window.TFrame")
        viewport.pack(fill="both", expand=True)
        viewport.rowconfigure(0, weight=1)
        viewport.columnconfigure(0, weight=1)

        scroll_canvas = self.tk.Canvas(
            viewport,
            background=COLORS["window"],
            borderwidth=0,
            highlightthickness=0,
            yscrollincrement=24,
        )
        scroll_canvas.grid(row=0, column=0, sticky="nsew")
        scroll_bar = ttk.Scrollbar(
            viewport,
            orient="vertical",
            command=scroll_canvas.yview,
            style="Launcher.Vertical.TScrollbar",
        )
        scroll_bar.grid(row=0, column=1, sticky="ns")
        scroll_bar.grid_remove()
        scroll_canvas.configure(yscrollcommand=scroll_bar.set)

        outer = ttk.Frame(
            scroll_canvas,
            style="Window.TFrame",
            padding=(20, 16, 20, 14),
        )
        outer.columnconfigure(1, weight=1)
        self._desktop_scroll_canvas = scroll_canvas
        self._desktop_scrollbar = scroll_bar
        self._desktop_scroll_content = outer
        self._desktop_scroll_window_id = scroll_canvas.create_window(
            (0, 0), window=outer, anchor="nw"
        )
        outer.bind("<Configure>", self._on_desktop_content_configure, add="+")
        scroll_canvas.bind("<Configure>", self._on_desktop_canvas_configure, add="+")

        if self._tk_logo_image is not None:
            logo = ttk.Label(outer, image=self._tk_logo_image, style="Window.TLabel")
        else:
            logo = ttk.Label(outer, text="DV", style="Logo.TLabel", anchor="center")
        logo.grid(row=0, column=0, rowspan=2, sticky="nw", padx=(0, 11))
        ttk.Label(outer, text="InvenLens", style="Title.TLabel").grid(
            row=0, column=1, sticky="sw"
        )
        ttk.Label(
            outer,
            text="Local document workspace",
            style="Subtitle.TLabel",
        ).grid(row=1, column=1, sticky="nw", pady=(1, 0))

        server_card = ttk.Frame(outer, style="Card.TFrame", padding=(14, 11, 14, 11))
        server_card.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(14, 10))
        server_card.columnconfigure(0, weight=1)
        ttk.Label(server_card, text="LOCAL SERVER", style="Section.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        self.status_label = ttk.Label(
            server_card, text="Starting local server…", style="Status.TLabel"
        )
        self.status_label.grid(row=1, column=0, sticky="w", pady=(6, 3))
        ttk.Label(server_card, text=self.url, style="URL.TLabel").grid(
            row=2, column=0, sticky="w"
        )
        ttk.Button(
            server_card,
            text="Copy",
            style="Small.TButton",
            command=lambda: self._copy_to_clipboard(self.url, "server address"),
            width=8,
        ).grid(row=2, column=1, sticky="e", padx=(10, 0))
        self.copy_feedback_var = self.tk.StringVar(value="")
        ttk.Label(
            server_card,
            textvariable=self.copy_feedback_var,
            style="ModelInfo.TLabel",
        ).grid(row=4, column=0, columnspan=2, sticky="w", pady=(5, 0))

        ttk.Separator(server_card, orient="horizontal").grid(
            row=5, column=0, columnspan=2, sticky="ew", pady=(8, 7)
        )
        ttk.Label(server_card, text="COMPUTE DEVICE", style="Section.TLabel").grid(
            row=6, column=0, columnspan=2, sticky="w", pady=(0, 4)
        )
        self.compute_device_var = self.tk.StringVar(value="")
        self.compute_device_summary_var = self.tk.StringVar(value="")
        self._populate_compute_device_options()
        self.compute_device_combo = ttk.Combobox(
            server_card,
            textvariable=self.compute_device_var,
            values=list(self.compute_device_options),
            state="readonly",
            width=49,
            style="Device.TCombobox",
        )
        self.compute_device_combo.grid(row=7, column=0, sticky="ew", padx=(0, 8))
        self.compute_device_combo.bind("<<ComboboxSelected>>", self._on_compute_device_selected)
        self.compute_device_var.set(self._initial_compute_device_label)
        self.remember_device_button = ttk.Button(
            server_card,
            text="Remember choice",
            style="Small.TButton",
            command=self.remember_compute_device,
            width=16,
        )
        self.remember_device_button.grid(row=7, column=1, sticky="e")
        ttk.Label(
            server_card,
            textvariable=self.compute_device_summary_var,
            style="ModelInfo.TLabel",
            wraplength=545,
            justify="left",
        ).grid(row=8, column=0, columnspan=2, sticky="w", pady=(4, 0))
        self._sync_compute_device_controls()

        self.detail_label = ttk.Label(
            server_card,
            text="The browser will stay closed until you select Open Chat.",
            style="Section.TLabel", wraplength=545, justify="left",
        )
        self.detail_label.grid(
            row=3, column=0, columnspan=2, sticky="w", pady=(7, 0)
        )

        action_row = ttk.Frame(outer, style="Window.TFrame")
        action_row.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(0, 12))
        action_row.columnconfigure(0, weight=1)
        action_row.columnconfigure(1, weight=1)
        self.open_chat_button = ttk.Button(
            action_row, text="Open Chat", style="Accent.TButton", command=self.open_chat
        )
        self.open_chat_button.grid(row=0, column=0, sticky="ew", padx=(0, 5))
        self.open_chat_button.state(["disabled"])
        ttk.Button(
            action_row,
            text="Open data folder",
            style="Secondary.TButton",
            command=self.open_data_folder,
        ).grid(row=0, column=1, sticky="ew", padx=(5, 0))

        download_header = ttk.Frame(outer, style="Window.TFrame")
        download_header.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(1, 7))
        download_header.columnconfigure(0, weight=1)
        ttk.Label(
            download_header,
            text="MODEL SETUP",
            style="Subtitle.TLabel",
        ).grid(row=0, column=0, sticky="w")
        header_actions = ttk.Frame(download_header, style="Window.TFrame")
        header_actions.grid(row=0, column=1, sticky="e")
        self.cancel_downloads_button = ttk.Button(
            header_actions,
            text="Cancel",
            style="Secondary.TButton",
            command=self.cancel_downloads,
        )
        self.cancel_downloads_button.pack(side="left", padx=(0, 5))
        self.cancel_downloads_button.state(["disabled"])
        self.download_all_button = ttk.Button(
            header_actions,
            text="Download all missing",
            style="Secondary.TButton",
            command=self.download_all_missing,
        )
        self.download_all_button.pack(side="left")

        chat_model_directory = suggested_model("chat").destination.parent
        knowledge_model_directory = suggested_model("embedder").destination.parent
        model_paths_frame = ttk.Frame(outer, style="Window.TFrame")
        model_paths_frame.grid(
            row=5, column=0, columnspan=2, sticky="ew", pady=(0, 7)
        )
        model_paths_frame.columnconfigure(0, weight=1)

        ttk.Label(
            model_paths_frame,
            text=(
                "For the recommended setup, download all three models below before "
                "starting. Already have compatible GGUF files? Copy them into the "
                "matching folders shown here. You can select other models in Open Chat, "
                "but custom models are not suggested or preselected."
            ),
            style="Hint.TLabel",
            wraplength=560,
            justify="left",
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 5))

        ttk.Label(
            model_paths_frame,
            text=f"Chat model folder: {chat_model_directory}",
            style="Hint.TLabel",
            wraplength=450,
            justify="left",
        ).grid(row=1, column=0, sticky="w", pady=2)
        ttk.Button(
            model_paths_frame,
            text="Copy folder",
            style="Small.TButton",
            width=10,
            command=lambda: self._copy_to_clipboard(
                str(chat_model_directory), "chat model folder"
            ),
        ).grid(row=1, column=1, sticky="e", padx=(8, 0))

        ttk.Label(
            model_paths_frame,
            text=f"Embedding model and reranker folder: {knowledge_model_directory}",
            style="Hint.TLabel",
            wraplength=450,
            justify="left",
        ).grid(row=2, column=0, sticky="w", pady=2)
        ttk.Button(
            model_paths_frame,
            text="Copy folder",
            style="Small.TButton",
            width=10,
            command=lambda: self._copy_to_clipboard(
                str(knowledge_model_directory), "embedding model folder"
            ),
        ).grid(row=2, column=1, sticky="e", padx=(8, 0))

        self.download_controls: dict[str, dict[str, Any]] = {}
        for row_index, key in enumerate(("chat", "embedder", "reranker"), start=6):
            model = suggested_model(key)
            card = ttk.Frame(outer, style="Card.TFrame", padding=(11, 8, 11, 8))
            card.grid(row=row_index, column=0, columnspan=2, sticky="ew", pady=3)
            card.columnconfigure(0, weight=1)

            ttk.Label(card, text=model.title, style="ModelTitle.TLabel").grid(
                row=0, column=0, sticky="w"
            )
            ttk.Label(card, text=model.size_label, style="ModelInfo.TLabel").grid(
                row=0, column=1, sticky="e", padx=(8, 9)
            )

            download_url = model.download_url
            link_label = ttk.Label(
                card,
                text=download_url,
                style="ModelLink.TLabel",
                wraplength=430,
                justify="left",
                cursor="hand2",
            )
            link_label.grid(row=1, column=0, columnspan=3, sticky="w", pady=(3, 5))
            link_label.bind(
                "<Button-1>",
                lambda _event, url=download_url: self._open_model_download_link(url),
            )

            copy_link_button = ttk.Button(
                card,
                text="Copy link",
                style="Small.TButton",
                command=lambda url=download_url: self._copy_to_clipboard(
                    url, "model download link"
                ),
                width=10,
            )
            copy_link_button.grid(row=1, column=3, sticky="e", padx=(5, 5))

            button = ttk.Button(
                card,
                text="Download",
                style="Secondary.TButton",
                command=lambda model_key=key: self.download_model(model_key),
                width=15,
            )
            button.grid(row=0, column=4, rowspan=2, sticky="e", padx=(4, 0))

            # Keep each model card compact: availability and file paths are
            # reflected by the button state, not by an additional text label.
            progress = ttk.Progressbar(
                card, orient="horizontal", mode="determinate", maximum=1000,
                style="Model.Horizontal.TProgressbar",
            )
            progress.grid(row=2, column=0, columnspan=5, sticky="ew", pady=(4, 0))
            detail = ttk.Label(
                card, text="", style="ModelInfo.TLabel",
                wraplength=520, justify="left",
            )
            detail.grid(row=3, column=0, columnspan=5, sticky="w", pady=(3, 0))

            self.download_controls[key] = {
                "button": button,
                "progress": progress,
                "detail": detail,
            }

        total_card = ttk.Frame(outer, style="Card.TFrame", padding=(12, 8, 12, 9))
        total_card.grid(row=9, column=0, columnspan=2, sticky="ew", pady=(8, 2))
        total_card.columnconfigure(0, weight=1)
        ttk.Label(total_card, text="TOTAL DOWNLOAD PROGRESS", style="Section.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        self.total_download_label = ttk.Label(
            total_card, text="No downloads started.", style="ModelInfo.TLabel"
        )
        self.total_download_label.grid(row=1, column=0, sticky="w", pady=(4, 5))
        self.total_download_progress = ttk.Progressbar(
            total_card, orient="horizontal", mode="determinate", maximum=1000,
            style="Model.Horizontal.TProgressbar",
        )
        self.total_download_progress.grid(row=2, column=0, sticky="ew")

        ttk.Separator(outer, orient="horizontal").grid(
            row=10, column=0, columnspan=2, sticky="ew", pady=(9, 9)
        )
        footer = ttk.Frame(outer, style="Window.TFrame")
        footer.grid(row=11, column=0, columnspan=2, sticky="ew")
        footer.columnconfigure(0, weight=1)
        ttk.Label(
            footer,
            text="Keep this window open while InvenLens is running.",
            style="Hint.TLabel",
        ).grid(row=0, column=0, sticky="w")
        self.unload_models_button = ttk.Button(
            footer,
            text="Unload models",
            style="Secondary.TButton",
            command=self.unload_all_models,
            width=14,
        )
        self.unload_models_button.grid(row=0, column=1, sticky="e", padx=(6, 5))
        self.unload_models_button.state(["disabled"])
        self.exit_button = ttk.Button(
            footer,
            text="Exit InvenLens",
            style="Exit.TButton",
            command=self._confirm_exit,
        )
        self.exit_button.grid(row=0, column=2, sticky="e")
        self.unload_models_status_var = self.tk.StringVar(value="")
        self.unload_models_status_label = ttk.Label(
            footer, textvariable=self.unload_models_status_var, style="Hint.TLabel",
            wraplength=560, justify="left",
        )
        self.unload_models_status_label.grid(
            row=1, column=0, columnspan=3, sticky="w", pady=(4, 0)
        )

    def _populate_compute_device_options(self) -> None:
        """Build readable Tkinter choices from the startup device inventory."""
        devices = [
            device for device in self.device_inventory.get("devices", [])
            if (
                isinstance(device, dict)
                and isinstance(device.get("device_id"), str)
                and device.get("backend") in {"cuda", "vulkan", "cpu"}
            )
        ]
        recommended_id = self.device_inventory.get("recommended_device_id")
        preferred_id = (
            self.compute_device_preference.get("device_id")
            if isinstance(self.compute_device_preference, dict) else None
        )
        # Order by device class, never by shared-memory size across tiers:
        # dedicated GPU, CPU-only, integrated GPU, then other Vulkan adapters.
        priority_rank = {"discrete": 0, "cpu": 1, "integrated": 2, "other": 3}
        devices.sort(key=lambda device: (
            priority_rank.get(str(device.get("device_class") or "other"), 3),
            device.get("device_id") != recommended_id,
            device.get("device_id") != preferred_id,
            -(device.get("free_memory_bytes") or 0),
            -(device.get("total_memory_bytes") or 0),
            str(device.get("backend") or ""),
            device.get("backend_index") if device.get("backend_index") is not None else -1,
            str(device.get("description") or device.get("name") or "").casefold(),
        ))

        for device in devices:
            backend = str(device.get("backend") or "other").upper()
            description = str(device.get("description") or device.get("name") or backend)
            free = device.get("free_memory_gib")
            total = device.get("total_memory_gib")
            if backend == "CPU":
                label = "CPU · no GPU offloading"
            else:
                device_class = str(device.get("device_class") or "other")
                class_label = {
                    "discrete": "discrete GPU",
                    "integrated": "integrated GPU",
                }.get(device_class)
                label = f"{backend} · {description}"
                if class_label:
                    label += f" · {class_label}"
                if isinstance(free, (int, float)) and isinstance(total, (int, float)):
                    label += f" · {free:.2f}/{total:.2f} GiB free"
                elif isinstance(free, (int, float)):
                    label += f" · {free:.2f} GiB free"
                index = device.get("backend_index")
                if index is not None:
                    label += f" · device {index}"
            if device.get("device_id") == recommended_id:
                label += " · recommended"
            if label in self.compute_device_options:
                label += f" · {device['device_id']}"
            self.compute_device_options[label] = device

        if not self.compute_device_options:
            fallback = {
                "device_id": "cpu", "backend": "cpu", "name": "CPU",
                "description": "CPU execution (always available)",
            }
            self.compute_device_options["CPU · no GPU offloading"] = fallback

        selected_label = next((
            label for label, device in self.compute_device_options.items()
            if device.get("device_id") == self.selected_compute_device.get("device_id")
        ), next(iter(self.compute_device_options)))
        self._initial_compute_device_label = selected_label

    def _selected_compute_device_from_ui(self) -> dict[str, Any]:
        """Return the inventory record selected in the readonly device list."""
        label = self.compute_device_var.get() if self.compute_device_var is not None else ""
        return self.compute_device_options.get(label, self.selected_compute_device)

    def _on_compute_device_selected(self, _event: Any = None) -> None:
        """Refresh the preference hint and save-button state after a choice."""
        self._sync_compute_device_controls()

    def _sync_compute_device_controls(self) -> None:
        """Show whether the choice is active, remembered or needs a restart."""
        if self.compute_device_var is None or self.compute_device_summary_var is None:
            return
        device = self._selected_compute_device_from_ui()
        device_id = str(device.get("device_id") or "cpu")
        backend = str(device.get("backend") or "cpu").upper()
        name = str(device.get("description") or device.get("name") or backend)
        active_id = str(
            getattr(self, "active_compute_device", self.selected_compute_device).get("device_id")
            or "cpu"
        )
        saved_id = (
            self.compute_device_preference.get("device_id")
            if isinstance(self.compute_device_preference, dict) else None
        )
        if device_id != active_id:
            status = "New device selected · restart required to activate"
        elif device_id == saved_id:
            status = "Active · remembered preference"
        elif self.compute_device_selection_source == "recommended":
            status = "Active · recommended default"
        else:
            status = "Active · current selection"

        available_ids = {
            str(option.get("device_id")) for option in self.compute_device_options.values()
        }
        if saved_id and saved_id not in available_ids:
            status += " · previously saved device is currently unavailable"
        summary = f"{status}: {backend} · {name}."
        self.compute_device_summary_var.set(summary)
        if self.remember_device_button is not None:
            if device_id != active_id:
                self.remember_device_button.configure(text="Apply & restart")
            else:
                self.remember_device_button.configure(text="Remember choice")
            can_save = device_id != saved_id and not self.exit_requested
            self.remember_device_button.state(["!disabled"] if can_save else ["disabled"])

    def _begin_shutdown(self, *, restart: bool = False) -> None:
        """Stop the server and active work before exit or a confirmed restart."""
        if self.exit_requested:
            return
        self.restart_requested = bool(restart)
        self.exit_requested = True
        self._cancel_model_downloads()
        self.open_chat_button.state(["disabled"])
        self.download_all_button.state(["disabled"])
        self.exit_button.state(["disabled"])
        for control in self.download_controls.values():
            control["button"].state(["disabled"])
        if restart:
            self._set_status(
                "Restarting InvenLens…",
                COLORS["warning"],
                "Stopping the local server and unloading models before activating the selected compute device.",
            )
        else:
            self._set_status(
                "Stopping and unloading models…",
                COLORS["warning"],
                "Please keep this window open until the server, native models and active downloads have stopped.",
            )
        # Uvicorn must finish ASGI lifespan startup before should_exit is set;
        # otherwise some versions can return before FastAPI's model cleanup.
        if self.server.started and not self._unload_models_active:
            self.server.should_exit = True
        self._schedule_tk_callback("_poll_server_after_id", 100, self._poll_server)

    def remember_compute_device(self) -> None:
        """Persist the chosen device and restart only when it differs from active."""
        device = self._selected_compute_device_from_ui()
        device_id = str(device.get("device_id") or "")
        backend = str(device.get("backend") or "cpu").upper()
        name = str(device.get("description") or device.get("name") or backend)
        active_id = str(
            getattr(self, "active_compute_device", self.selected_compute_device).get("device_id")
            or "cpu"
        )
        requires_restart = device_id != active_id
        if not device_id:
            self.messagebox.showerror(
                "Invalid compute device",
                "The selected device has no valid identifier.",
                parent=self.root,
            )
            return

        if requires_restart:
            confirmed = self.messagebox.askyesno(
                "Apply compute device and restart?",
                (
                    f"Switch InvenLens to {name} ({backend})?\n\n"
                    "The application must restart because llama.cpp cannot change its active backend device dynamically. "
                    "The local server will stop and loaded models will be unloaded before restarting."
                    + ("\n\nActive model downloads will be cancelled." if self._download_active else "")
                ),
                parent=self.root,
            )
        else:
            confirmed = self.messagebox.askyesno(
                "Remember compute device?",
                (
                    f"Remember {name} ({backend}) as your preferred compute device?\n\n"
                    "This device is already active, so no restart is required."
                ),
                parent=self.root,
            )
        if not confirmed:
            return
        try:
            path = save_preferred_device(self.settings_directory, device)
        except (OSError, ValueError) as exc:
            logging.getLogger("invenlens.desktop").exception(
                "Could not save the preferred compute device."
            )
            self.messagebox.showerror(
                "Could not save compute device",
                f"{type(exc).__name__}: {exc}",
                parent=self.root,
            )
            return

        self.compute_device_preference = {
            "device_id": device_id,
            "backend": backend.casefold(),
            "name": name,
        }
        if not requires_restart:
            self.selected_compute_device = dict(device)
            self.compute_device_selection_source = "remembered"
            self._sync_compute_device_controls()
            self._set_status(
                "Compute-device preference saved.",
                COLORS["success"],
                f"Preferred device: {name}. Saved in {path}.",
            )
            return

        logging.getLogger("invenlens.desktop").info(
            "Confirmed compute-device change to %s (%s); restarting application.",
            name,
            backend,
        )
        self._begin_shutdown(restart=True)

    def _refresh_model_availability(self, *, force: bool = False) -> None:
        """Refresh default and remembered user-selected model locations."""
        now = time.monotonic()
        if not force and now - self._last_model_location_refresh < 2.5:
            return
        self._last_model_location_refresh = now
        known_locations = known_model_locations()

        for key in ("chat", "embedder", "reranker"):
            model = suggested_model(key)
            remembered = known_locations.get(key)
            remembered_is_default_reranker_location = (
                key != "reranker"
                or (
                    remembered is not None
                    and remembered.parent.resolve() == model.destination.parent.resolve()
                )
            )
            found = (
                remembered
                if remembered is not None
                and remembered.name.casefold() == model.filename.casefold()
                and remembered_is_default_reranker_location
                else None
            )
            # Only canonical InvenLens folders and explicitly remembered user choices
            # are considered. No project-adjacent or portable model folders.
            candidates = (model.destination,)
            if found is None:
                found = next((path.resolve() for path in candidates if path.is_file()), None)
            if found is not None and found.is_file():
                self._available_model_locations[key] = found
                control = self.download_controls[key]
                control["progress"].configure(value=1000)
                control["button"].configure(text="Available")
                control["detail"].configure(
                    text="Model file is already available.", foreground=COLORS["success"]
                )
                control["button"].state(["disabled"])
            elif key not in self._download_session_keys or not self._download_active:
                self._available_model_locations.pop(key, None)
                control = self.download_controls[key]
                state = self._download_states.get(key, {})
                if state.get("status") == "error":
                    control["button"].configure(text="Retry download")
                else:
                    control["button"].configure(text="Download")
                    if state.get("status") not in {"cancelled", "queued", "downloading"}:
                        control["detail"].configure(text="")
                if (
                    not self._download_active
                    and not self._post_download_model_restore_active
                    and not self.exit_requested
                ):
                    control["button"].state(["!disabled"])

        self._update_download_buttons()

    def _update_download_buttons(self) -> None:
        """Enable only the model downloads that are currently available to fetch."""
        can_start = (
            not self._download_active
            and not self._post_download_model_restore_active
            and not self.exit_requested
        )
        missing = [
            key for key in SUGGESTED_MODELS
            if key not in self._available_model_locations
            and self.download_controls[key]["button"].cget("text") != "Downloading…"
        ]
        self.download_all_button.state(["!disabled"] if can_start and missing else ["disabled"])
        if (
            self._download_active
            or self._post_download_model_restore_active
            or self.exit_requested
        ):
            for control in self.download_controls.values():
                control["button"].state(["disabled"])
        self.cancel_downloads_button.state(
            ["!disabled"] if self._download_active and not self.exit_requested else ["disabled"]
        )

    def _start_downloads(self, model_keys: list[str]) -> None:
        """Start a sequential queue of missing suggested GGUF files."""
        keys = [
            key for key in model_keys
            if key in SUGGESTED_MODELS and key not in self._available_model_locations
        ]
        if (
            not keys
            or self._download_active
            or self._post_download_model_restore_active
            or self.exit_requested
        ):
            return

        self._download_cancel_event = threading.Event()
        self._download_active = True
        self._update_open_chat_button_state()
        self._download_session_keys = list(keys)
        self._download_current_key = None
        self._download_started_at = time.monotonic()
        self._download_threads = {}

        for index, key in enumerate(keys):
            model = suggested_model(key)
            self._download_states[key] = {
                "downloaded": 0,
                "total": model.estimated_size_bytes,
                "status": "queued",
                "last_progress_at": self._download_started_at,
                "last_progress_bytes": 0,
            }
            control = self.download_controls[key]
            control["progress"].configure(value=0)
            control["button"].configure(text="Queued…" if index else "Preparing…")
            control["detail"].configure(
                text=(
                    "Waiting for the previous model to finish…"
                    if index else "Preparing system curl connection…"
                ),
                foreground=COLORS["muted"],
            )
            control["button"].state(["disabled"])

        self.total_download_progress.configure(value=0)
        self.total_download_label.configure(text=f"Preparing sequential download queue ({len(keys)} models)…")
        self.download_all_button.state(["disabled"])
        self.cancel_downloads_button.state(["!disabled"])

        worker = threading.Thread(
            target=self._download_queue_worker,
            args=(tuple(keys),),
            name="invenlens-download-queue",
            daemon=False,
        )
        self._download_threads = {"queue": worker}
        try:
            worker.start()
        except Exception as exc:
            self._download_active = False
            self._download_threads = {}
            self._download_events.put((
                "error", keys[0],
                f"Could not start the download queue: {type(exc).__name__}: {exc}",
            ))
            self._update_download_buttons()

    def _download_queue_worker(self, model_keys: tuple[str, ...]) -> None:
        """Download selected models one at a time; continue after individual errors."""
        logger = logging.getLogger("invenlens.desktop")
        logger.info(
            "Starting sequential suggested-model download queue (%d model(s)): %s",
            len(model_keys), ", ".join(model_keys),
        )
        try:
            for index, key in enumerate(model_keys):
                if self._download_cancel_event.is_set() or self.exit_requested:
                    for pending_key in model_keys[index:]:
                        self._download_events.put((
                            "cancelled", pending_key,
                            "Cancelled before this model started.",
                        ))
                    break

                logger.info(
                    "Starting suggested model %d/%d in download queue: %s",
                    index + 1, len(model_keys), key,
                )
                self._download_events.put(("started", key, index + 1, len(model_keys)))
                self._download_model_worker(key)

                # The current transfer has returned and released curl before
                # the next item starts. Cancellation therefore cannot leave
                # several queued child processes behind.
                if self._download_cancel_event.is_set() or self.exit_requested:
                    for pending_key in model_keys[index + 1:]:
                        self._download_events.put((
                            "cancelled", pending_key,
                            "Cancelled before this model started.",
                        ))
                    break
        except BaseException as exc:
            logging.getLogger("invenlens.desktop").exception(
                "Unexpected failure in the sequential model download queue."
            )
            self._download_events.put((
                "queue_error", None, f"{type(exc).__name__}: {exc}"
            ))
        finally:
            logger.info("Suggested-model download queue worker finished.")
            self._download_events.put(("queue_finished", None))

    def _download_model_worker(self, key: str) -> None:
        """Download one suggested GGUF on the queue worker thread."""
        def on_progress(downloaded: int, total: int) -> None:
            self._download_events.put(("progress", key, downloaded, total))

        def on_phase(phase: str) -> None:
            self._download_events.put(("phase", key, phase))

        def on_process(process: subprocess.Popen[str] | None) -> None:
            with self._download_process_lock:
                if process is None:
                    self._download_processes.pop(key, None)
                else:
                    self._download_processes[key] = process
                    # Cancellation can race with process creation. Terminate
                    # immediately if the user cancelled before registration.
                    if self._download_cancel_event.is_set() or self.exit_requested:
                        try:
                            process.terminate()
                        except OSError:
                            pass

        try:
            path = download_suggested_model(
                key,
                cancel_event=self._download_cancel_event,
                progress_callback=on_progress,
                process_callback=on_process,
                phase_callback=on_phase,
            )
            try:
                remember_model_location(key, path)
            except (OSError, ValueError):
                logging.getLogger("invenlens.desktop").exception(
                    "Could not persist the downloaded model location: %s", path
                )
            self._download_events.put(("complete", key, str(path), path.stat().st_size))
        except DownloadCancelledError as exc:
            self._download_events.put(("cancelled", key, str(exc)))
        except Exception as exc:
            logging.getLogger("invenlens.desktop").exception(
                "Suggested model download failed: %s", key
            )
            self._download_events.put(("error", key, f"{type(exc).__name__}: {exc}"))

    def download_model(self, key: str) -> None:
        """Download one of the recommended GGUF files."""
        self._start_downloads([key])

    def download_all_missing(self) -> None:
        """Ask before downloading all suggested models that are missing."""
        self._refresh_model_availability(force=True)
        missing = [key for key in SUGGESTED_MODELS if key not in self._available_model_locations]
        if not missing:
            return
        total_gb = sum(SUGGESTED_MODELS[key].estimated_size_bytes for key in missing) / (1000 ** 3)
        confirmed = self.messagebox.askyesno(
            "Download suggested models?",
            (
                f"Download {len(missing)} missing model file(s), approximately "
                f"{total_gb:.2f} GB in total?\n\n"
                f"The files will be saved under {APP_DATA_DIR / 'models'} in their corresponding folders."
            ),
            parent=self.root,
        )
        if confirmed:
            self._start_downloads(missing)

    def _download_model_worker(self, key: str) -> None:
        """Download a single suggested GGUF on a non-GUI thread."""
        def on_progress(downloaded: int, total: int) -> None:
            self._download_events.put(("progress", key, downloaded, total))

        def on_process(process: subprocess.Popen[str] | None) -> None:
            with self._download_process_lock:
                if process is None:
                    self._download_processes.pop(key, None)
                else:
                    self._download_processes[key] = process
                    # Cancellation can race with process creation. Terminate
                    # immediately if the user cancelled before registration.
                    if self._download_cancel_event.is_set():
                        try:
                            process.terminate()
                        except OSError:
                            pass

        try:
            path = download_suggested_model(
                key,
                cancel_event=self._download_cancel_event,
                progress_callback=on_progress,
                process_callback=on_process,
            )
            try:
                remember_model_location(key, path)
            except (OSError, ValueError):
                logging.getLogger("invenlens.desktop").exception(
                    "Could not persist the downloaded model location: %s", path
                )
            self._download_events.put(("complete", key, str(path), path.stat().st_size))
        except DownloadCancelledError as exc:
            self._download_events.put(("cancelled", key, str(exc)))
        except Exception as exc:
            logging.getLogger("invenlens.desktop").exception(
                "Suggested model download failed: %s", key
            )
            self._download_events.put(("error", key, f"{type(exc).__name__}: {exc}"))

    def _schedule_tk_callback(self, attribute: str, delay_ms: int, callback: Any) -> None:
        """Schedule a recurring Tk callback and retain its ID for shutdown."""
        if self._tk_closing:
            return
        # Keep at most one pending instance of each recurring callback. This
        # matters when shutdown accelerates the normal server-poll interval.
        self._cancel_tk_callback(attribute)
        try:
            callback_id = self.root.after(delay_ms, callback)
        except self.tk.TclError:
            # The root can be destroyed by an external Tk failure. Do not try
            # to schedule more work against an interpreter that no longer exists.
            self._tk_closing = True
            return
        setattr(self, attribute, callback_id)

    def _cancel_tk_callback(self, attribute: str) -> None:
        """Cancel one scheduled callback; tolerate an already-fired callback."""
        callback_id = getattr(self, attribute, None)
        setattr(self, attribute, None)
        if callback_id is None:
            return
        try:
            self.root.after_cancel(callback_id)
        except self.tk.TclError:
            # after_cancel can fail when Tk has already dispatched or destroyed
            # the callback. That is expected during interpreter teardown.
            pass

    def _destroy_control_window(self) -> None:
        """Stop all Tk timers before destroying the root interpreter."""
        if self._tk_closing:
            return
        self._tk_closing = True
        self._cancel_tk_callback("_poll_server_after_id")
        self._cancel_tk_callback("_download_events_after_id")
        try:
            self.root.destroy()
        except self.tk.TclError:
            # The window may already have been destroyed by Tk itself.
            pass

    def _process_download_events(self) -> None:
        """Apply queued download progress to Tk widgets on the main thread."""
        self._download_events_after_id = None
        if self._tk_closing:
            return
        while True:
            try:
                event = self._download_events.get_nowait()
            except queue.Empty:
                break

            event_type, key, *values = event
            if event_type == "queue_finished":
                continue
            if event_type == "queue_error":
                detail = str(values[0]) if values else "Unexpected download queue failure."
                self.total_download_label.configure(
                    text=f"Download queue stopped: {detail[:1000]}"
                )
                # Do not leave unstarted cards permanently displaying Queued.
                for pending_key in self._download_session_keys:
                    pending_state = self._download_states.get(pending_key, {})
                    if pending_state.get("status") in {
                        "queued", "connecting", "downloading", "verifying", "installing"
                    }:
                        pending_state["status"] = "error"
                        pending_control = self.download_controls.get(pending_key)
                        if pending_control:
                            pending_control["button"].configure(text="Retry download")
                            pending_control["detail"].configure(
                                text=f"Download queue stopped: {detail[:1000]}",
                                foreground=COLORS["danger"],
                            )
                            pending_control["progress"].configure(value=0)
                self._download_current_key = None
                continue
            if event_type == "models_initialized" or event_type == "models_initialize_error":
                self._post_download_model_restore_active = False
                if event_type == "models_initialized":
                    payload = values[0] if values and isinstance(values[0], dict) else {}
                    self.total_download_label.configure(
                        text=_format_model_initialization_result(payload)
                    )
                else:
                    detail = str(values[0]) if values else "Unknown initialization error."
                    self.total_download_label.configure(
                        text=f"Downloads completed, but model initialization failed: {detail}"
                    )
                self._refresh_model_availability(force=True)
                self._update_download_buttons()
                self._update_open_chat_button_state()
                continue

            if event_type in {"models_unload_complete", "models_unload_error"}:
                self._unload_models_active = False
                if not self._tk_closing:
                    self.unload_models_button.configure(text="Unload models")
                    self.unload_models_button.state(
                        ["!disabled"] if self.server.started and not self.exit_requested
                        else ["disabled"]
                    )
                    message = str(values[0]) if values else "Model unload operation finished."
                    self.unload_models_status_var.set(message)
                    self.unload_models_status_label.configure(
                        foreground=(COLORS["success"] if event_type == "models_unload_complete"
                                    else COLORS["danger"])
                    )
                continue

            state = self._download_states.get(key)
            if state is None:
                continue
            control = self.download_controls[key]

            if event_type == "started":
                position = int(values[0]) if values else 1
                queue_size = int(values[1]) if len(values) > 1 else len(self._download_session_keys)
                self._download_current_key = key
                state["status"] = "connecting"
                state["last_progress_at"] = time.monotonic()
                state["last_progress_bytes"] = int(state.get("downloaded", 0))
                control["button"].configure(text="Downloading…")
                control["detail"].configure(
                    text=f"Connecting · model {position} of {queue_size}",
                    foreground=COLORS["muted"],
                )
                self.total_download_label.configure(
                    text=f"Downloading model {position} of {queue_size} · one model at a time"
                )
            elif event_type == "phase":
                phase = str(values[0]) if values else "downloading"
                state["status"] = phase
                if phase == "verifying":
                    detail = "Download received. Verifying GGUF and SHA-256…"
                elif phase == "installing":
                    detail = "Verification passed. Installing model file…"
                elif phase == "connecting":
                    detail = "Connecting to Hugging Face with system curl…"
                else:
                    detail = "Downloading model data…"
                control["detail"].configure(text=detail, foreground=COLORS["muted"])
            elif event_type == "progress":
                downloaded, total = int(values[0]), int(values[1])
                previous_downloaded = int(state.get("downloaded", 0))
                state["downloaded"] = downloaded
                state["total"] = max(1, total)
                state["status"] = "downloading"
                if downloaded > previous_downloaded:
                    state["last_progress_at"] = time.monotonic()
                    state["last_progress_bytes"] = downloaded
                fraction = min(1.0, downloaded / state["total"])
                control["progress"].configure(value=fraction * 1000)
                if downloaded > 0:
                    control["detail"].configure(
                        text=(f"Downloading: {downloaded / 1_000_000:.1f} MB "
                              f"of approximately {state['total'] / 1_000_000:.1f} MB"),
                        foreground=COLORS["muted"],
                    )
            elif event_type == "complete":
                path, size = str(values[0]), int(values[1])
                state["downloaded"] = size
                state["total"] = max(1, size)
                state["status"] = "complete"
                if getattr(self, "_download_current_key", None) == key:
                    self._download_current_key = None
                self._available_model_locations[key] = Path(path)
                control["progress"].configure(value=1000)
                control["button"].configure(text="Available")
                control["detail"].configure(
                    text="Downloaded and SHA-256 verified.", foreground=COLORS["success"]
                )
                control["button"].state(["disabled"])
            elif event_type == "cancelled":
                state["status"] = "cancelled"
                if getattr(self, "_download_current_key", None) == key:
                    self._download_current_key = None
                state["downloaded"] = 0
                control["progress"].configure(value=0)
                control["button"].configure(text="Download")
                control["detail"].configure(
                    text="Download cancelled. You can start again.",
                    foreground=COLORS["warning"],
                )
            elif event_type == "error":
                state["status"] = "error"
                if getattr(self, "_download_current_key", None) == key:
                    self._download_current_key = None
                state["downloaded"] = 0
                control["progress"].configure(value=0)
                control["button"].configure(text="Retry download")
                detail = str(values[0]) if values else "Unknown download error."
                control["detail"].configure(
                    text=f"Download failed: {detail[:1200]}",
                    foreground=COLORS["danger"],
                )

        self._update_total_download_progress()

        if self._download_active and all(
            not thread.is_alive() for thread in self._download_threads.values()
        ):
            self._download_active = False
            if any(state.get("status") == "cancelled" for key, state in self._download_states.items()
                   if key in self._download_session_keys):
                self.total_download_label.configure(text="Downloads cancelled.")
            elif any(state.get("status") == "error" for key, state in self._download_states.items()
                     if key in self._download_session_keys):
                self.total_download_label.configure(
                    text="Downloads finished with errors. See the affected model cards for details; retry is available."
                )
            else:
                self.total_download_label.configure(text="All selected downloads completed.")
            self._refresh_model_availability(force=True)
            if any(
                self._download_states.get(key, {}).get("status") == "complete"
                for key in self._download_session_keys
            ):
                self._start_post_download_model_initialization()

        if self.exit_requested and all(
            not thread.is_alive() for thread in self._download_threads.values()
        ):
            self._maybe_finish_exit()
        if not self._tk_closing:
            self._schedule_tk_callback(
                "_download_events_after_id", 200, self._process_download_events
            )

    def _update_total_download_progress(self) -> None:
        """Show live queue progress without overwriting its final status when idle."""
        # The event poll runs continuously even after downloads finish. Without
        # this guard it would keep recalculating the old ETA and overwrite
        # "completed", "cancelled" or post-download initialization messages.
        if not self._download_active:
            return
        keys = self._download_session_keys
        if not keys:
            return
        downloaded = sum(
            int(self._download_states.get(key, {}).get("downloaded", 0))
            for key in keys
        )
        total = sum(
            int(self._download_states.get(key, {}).get("total", 0))
            for key in keys
        )
        if total <= 0:
            return
        fraction = min(1.0, downloaded / total)
        self.total_download_progress.configure(value=fraction * 1000)

        current = self._download_states.get(self._download_current_key or "", {})
        status = str(current.get("status", ""))
        prefix = (
            f"{_format_gigabytes(downloaded)} / {_format_gigabytes(total)} "
            f"({fraction * 100:.1f}%)"
        )
        if status in {"verifying", "installing"}:
            phase_text = "Verifying SHA-256…" if status == "verifying" else "Installing verified model…"
            self.total_download_label.configure(text=f"{prefix} · {phase_text}")
            return
        if status == "connecting":
            self.total_download_label.configure(text=f"{prefix} · Connecting to download server…")
            return

        now = time.monotonic()
        last_progress = float(current.get("last_progress_at", self._download_started_at))
        stalled_for = max(0.0, now - last_progress)
        if status == "downloading" and stalled_for >= 12.0:
            self.total_download_label.configure(
                text=f"{prefix} · No new data for {int(stalled_for)} s; waiting for connection timeout…"
            )
            return

        elapsed = max(0.1, now - self._download_started_at)
        rate = downloaded / elapsed
        eta = (total - downloaded) / rate if rate > 0 else None
        self.total_download_label.configure(text=f"{prefix} · ETA {_format_eta(eta)}")

    def _start_post_download_model_initialization(self) -> None:
        """Ask the running backend to load/register models after downloads finish."""
        if self.exit_requested or self._post_download_model_restore_active:
            return
        thread = self._post_download_model_restore_thread
        if thread is not None and thread.is_alive():
            return

        self._post_download_model_restore_active = True
        self._update_open_chat_button_state()
        self.total_download_label.configure(
            text="Downloads finished. Initializing downloaded models…"
        )
        self._update_download_buttons()
        worker = threading.Thread(
            target=self._post_download_model_initialization_worker,
            name="invenlens-post-download-model-init",
            daemon=False,
        )
        self._post_download_model_restore_thread = worker
        try:
            worker.start()
        except Exception as exc:
            self._post_download_model_restore_active = False
            self._download_events.put((
                "models_initialize_error", None,
                f"Could not start model initialization: {type(exc).__name__}: {exc}",
            ))

    def _post_download_model_initialization_worker(self) -> None:
        """Retry the local endpoint until the server can restore new model files."""
        endpoint = f"http://127.0.0.1:{self.port}/api/models/initialize-defaults"
        request = Request(
            endpoint,
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        deadline = time.monotonic() + 180.0
        last_error = "The local server did not become ready."

        while time.monotonic() < deadline:
            if self.server_finished.is_set():
                last_error = "The local InvenLens server stopped before model initialization."
                break
            try:
                with urlopen(request, timeout=30) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("The model initialization endpoint returned invalid data.")
                self._download_events.put(("models_initialized", None, payload))
                return
            except HTTPError as exc:
                try:
                    error_payload = json.loads(exc.read().decode("utf-8"))
                    last_error = str(error_payload.get("detail") or error_payload)
                except Exception:
                    last_error = f"HTTP {exc.code}: {exc.reason}"
                # 503 can occur briefly while ASGI startup is still wiring
                # services. Other HTTP errors are actionable and not retried.
                if exc.code != 503:
                    break
            except (URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(0.5)

        self._download_events.put(("models_initialize_error", None, last_error))

    def _update_open_chat_button_state(self) -> None:
        """Prevent opening a new chat while downloaded defaults are initializing."""
        if self._tk_closing:
            return
        can_open = (
            self.server.started
            and not self._download_active
            and not self._post_download_model_restore_active
            and not self.exit_requested
        )
        try:
            self.open_chat_button.state(["!disabled"] if can_open else ["disabled"])
        except self.tk.TclError:
            self._tk_closing = True

    def cancel_downloads(self) -> None:
        """Cancel the current model downloads without stopping InvenLens."""
        if not self._download_active:
            return
        self._cancel_model_downloads()
        self.cancel_downloads_button.state(["disabled"])
        self.total_download_label.configure(text="Cancelling downloads…")
        # Per-model status text is intentionally omitted; the aggregate
        # download status below reports the cancellation state.

    def _cancel_model_downloads(self) -> None:
        """Cancel the queue and actively stop its sole curl child process."""
        self._download_cancel_event.set()
        with self._download_process_lock:
            processes = list(self._download_processes.values())
        for process in processes:
            try:
                if process.poll() is None:
                    process.terminate()
            except (OSError, ProcessLookupError):
                pass
        # The queue worker observes the event immediately, waits for curl to
        # exit and escalates terminate -> kill if necessary. Do not join the
        # worker on Tk's main thread; its finally block clears the process map.

    def start(self) -> None:
        """Start Uvicorn and show only the Tkinter control window."""
        self.server_thread.start()
        try:
            self.root.mainloop()
        finally:
            # An unload-all request needs the local API to remain alive until
            # its sequential native cleanup has completed.
            if self._unload_models_thread is not None and self._unload_models_thread.is_alive():
                self._unload_models_thread.join()
            # A post-download restore may be loading native models through
            # the local API. Keep Uvicorn alive until that request completes.
            if (
                self._post_download_model_restore_thread is not None
                and self._post_download_model_restore_thread.is_alive()
            ):
                self._post_download_model_restore_thread.join()

            # Never leave either the downloader or non-daemon web-server thread
            # running if Tk closes unexpectedly.
            self._cancel_model_downloads()
            if not self.server_finished.is_set():
                while self.server_thread.is_alive() and not self.server.started:
                    self.server_thread.join(timeout=0.1)
                if self.server.started and self.server_thread.is_alive():
                    self.server.should_exit = True
                self.server_thread.join()
            for thread in self._download_threads.values():
                thread.join(timeout=2.0)

    def _serve(self) -> None:
        """Run Uvicorn away from Tk's main thread."""
        try:
            self.server.run()
        except BaseException as exc:  # Keep the controller alive to show the failure.
            self.server_error = exc
            logging.getLogger("invenlens.desktop").exception(
                "The local InvenLens server stopped with an exception."
            )
        finally:
            self.server_finished.set()

    def _set_status(self, text: str, color: str, detail: str | None = None) -> None:
        self.status_label.configure(text=text, foreground=color)
        if detail is not None:
            self.detail_label.configure(text=detail)

    def _poll_server(self) -> None:
        """Reflect server state and close only after server and downloads stop."""
        self._poll_server_after_id = None
        if self._tk_closing:
            return
        if self.exit_requested:
            if self._unload_models_active or self._post_download_model_restore_active:
                self._set_status(
                    "Finishing model initialization/cleanup…",
                    COLORS["warning"],
                    "The active model operation will finish before the local server shuts down.",
                )
            elif self.server.started and not self.server.should_exit:
                self.server.should_exit = True
            if self.server_finished.is_set():
                self._maybe_finish_exit()
                if self._tk_closing:
                    return
                if self.exit_requested:
                    downloads_running = any(
                        thread.is_alive() for thread in self._download_threads.values()
                    )
                    if downloads_running:
                        self._set_status(
                            "Stopping downloads…",
                            COLORS["warning"],
                            "The server is stopped. Waiting for the active download to close safely.",
                        )
        elif self.server.started:
            self._update_open_chat_button_state()
            if not self._unload_models_active:
                self.unload_models_button.state(["!disabled"])
            self._set_status(
                "Server running",
                COLORS["success"],
                "The browser stays closed. Select Open Chat when you want to use InvenLens.",
            )
        elif self.server_finished.is_set() or not self.server_thread.is_alive():
            self.open_chat_button.state(["disabled"])
            self._set_status(
                "Server did not start",
                COLORS["danger"],
                "Check the runtime log in the application data folder. The control window will remain open.",
            )
            if not self.startup_error_shown:
                self.startup_error_shown = True
                message = (
                    f"{type(self.server_error).__name__}: {self.server_error}"
                    if self.server_error is not None
                    else "The server stopped before it reported that it was ready."
                )
                self.messagebox.showerror(
                    "InvenLens startup failed",
                    f"InvenLens could not start the local server.\n\n{message}\n\nOpen the application data folder for logs.",
                    parent=self.root,
                )
        else:
            self._set_status(
                "Starting local server…",
                COLORS["warning"],
                "The browser remains closed while InvenLens initializes.",
            )

        if not self.exit_requested:
            self._refresh_model_availability()
        if not self._tk_closing:
            self._schedule_tk_callback(
                "_poll_server_after_id",
                300 if self.exit_requested else 800,
                self._poll_server,
            )

    def _maybe_finish_exit(self) -> None:
        """Destroy Tk only after Uvicorn cleanup and active downloads finish."""
        downloads_running = any(
            thread.is_alive() for thread in self._download_threads.values()
        )
        unload_running = bool(
            self._unload_models_thread is not None and self._unload_models_thread.is_alive()
        )
        restore_running = bool(
            self._post_download_model_restore_thread is not None
            and self._post_download_model_restore_thread.is_alive()
        )
        if (
            self.server_finished.is_set()
            and not downloads_running
            and not unload_running
            and not restore_running
        ):
            self._destroy_control_window()

    def _copy_to_clipboard(self, value: str, item_description: str) -> None:
        """Copy a value to the system clipboard and show brief feedback."""
        if self._tk_closing:
            return
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(value)
            self.copy_feedback_var.set(f"Copied {item_description} to clipboard.")
        except self.tk.TclError as exc:
            logging.getLogger("invenlens.desktop").warning(
                "Could not copy %s to the clipboard: %s", item_description, exc
            )
            self.copy_feedback_var.set(f"Could not copy {item_description}.")

    def _open_model_download_link(self, url: str) -> None:
        """Open a suggested model's direct download URL in the default browser."""
        try:
            opened = webbrowser.open(url, new=2)
            if not opened:
                self.messagebox.showwarning(
                    "Browser not opened",
                    f"Open this model download link manually:\n{url}",
                    parent=self.root,
                )
        except Exception as exc:
            self.messagebox.showerror(
                "Could not open model download link",
                f"{type(exc).__name__}: {exc}\n\n{url}",
                parent=self.root,
            )

    def open_chat(self) -> None:
        """Open the browser only after the user explicitly clicks Open Chat."""
        if (
            not self.server.started
            or self._download_active
            or self._post_download_model_restore_active
            or self.exit_requested
        ):
            return
        try:
            opened = webbrowser.open(self.url, new=2)
            if not opened:
                self.messagebox.showwarning(
                    "Browser not opened",
                    f"Open this address manually:\n{self.url}",
                    parent=self.root,
                )
        except Exception as exc:
            self.messagebox.showerror(
                "Could not open browser",
                f"{type(exc).__name__}: {exc}\n\nOpen this address manually:\n{self.url}",
                parent=self.root,
            )

    def unload_all_models(self) -> None:
        """Unload chat, reranker and embedder without asking for confirmation."""
        if self._unload_models_active or self.exit_requested or not self.server.started:
            return
        self._unload_models_active = True
        self.unload_models_button.configure(text="Unloading…")
        self.unload_models_button.state(["disabled"])
        self.unload_models_status_var.set(
            "Unloading chat model, reranker and embedder sequentially. Existing work will finish first…"
        )
        self.unload_models_status_label.configure(foreground=COLORS["warning"])
        self._unload_models_thread = threading.Thread(
            target=self._unload_all_models_worker,
            name="invenlens-unload-all",
            daemon=True,
        )
        try:
            self._unload_models_thread.start()
        except Exception as exc:
            self._unload_models_active = False
            self.unload_models_button.configure(text="Unload models")
            self.unload_models_button.state(["!disabled"] if self.server.started else ["disabled"])
            self.unload_models_status_var.set(
                f"Could not start model cleanup: {type(exc).__name__}: {exc}"
            )
            self.unload_models_status_label.configure(foreground=COLORS["danger"])
            logging.getLogger("invenlens.desktop").exception(
                "Could not start the Unload models worker."
            )

    def _unload_all_models_worker(self) -> None:
        """Call the local unload-all endpoint away from Tk's UI thread."""
        endpoint = f"http://127.0.0.1:{self.port}/api/models/unload-all"
        request = Request(
            endpoint,
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=3600) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if not isinstance(payload, dict) or not payload.get("success"):
                errors = payload.get("errors", []) if isinstance(payload, dict) else []
                detail = "; ".join(str(item) for item in errors) or (
                    str(payload.get("message")) if isinstance(payload, dict) else "Invalid server response."
                )
                self._download_events.put((
                    "models_unload_error", None,
                    detail or "InvenLens could not unload all models.",
                ))
                return
            message = str(payload.get("message") or (
                "All models unloaded. They will load automatically when needed."
            ))
            self._download_events.put(("models_unload_complete", None, message))
        except HTTPError as exc:
            try:
                detail_payload = json.loads(exc.read().decode("utf-8"))
                detail = str(detail_payload.get("detail") or detail_payload)
            except Exception:
                detail = f"HTTP {exc.code}: {exc.reason}"
            self._download_events.put(("models_unload_error", None, detail))
        except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            self._download_events.put((
                "models_unload_error", None,
                f"Could not contact the local InvenLens server: {type(exc).__name__}: {exc}",
            ))
        except Exception as exc:
            logging.getLogger("invenlens.desktop").exception(
                "Unexpected failure in the Unload models action."
            )
            self._download_events.put((
                "models_unload_error", None,
                f"{type(exc).__name__}: {exc}",
            ))

    def open_data_folder(self) -> None:
        """Open the persistent %LOCALAPPDATA%\\InvenLens folder in Explorer."""
        try:
            self.data_directory.mkdir(parents=True, exist_ok=True)
            if os.name == "nt":
                os.startfile(str(self.data_directory))  # type: ignore[attr-defined]
            else:
                webbrowser.open(self.data_directory.as_uri())
        except OSError as exc:
            self.messagebox.showerror(
                "Could not open application data folder",
                f"{type(exc).__name__}: {exc}\n\n{self.data_directory}",
                parent=self.root,
            )

    def _confirm_exit(self) -> None:
        """Ask before stopping transfers, the server and all loaded native models."""
        if self.exit_requested:
            return
        download_note = (
            "\n\nAny active model downloads will also be cancelled."
            if self._download_active else ""
        )
        confirmed = self.messagebox.askyesno(
            "Exit InvenLens?",
            (
                "Exit InvenLens and stop the local server?\n\n"
                "Active work will be asked to stop. InvenLens will then unload "
                "the chat model, embedding model and reranker before closing."
                f"{download_note}\n\n"
                "This can take a little while if a model is currently loading "
                "or a document job is running."
            ),
            icon="warning",
            parent=self.root,
        )
        if not confirmed:
            return

        self._begin_shutdown(restart=False)


def _write_device_probe_output(output_path: Path) -> int:
    """Run the isolated hardware probe and atomically write its JSON result."""
    from backend.model.device_detection import (
        cpu_fallback_inventory,
        detect_compute_devices,
    )

    try:
        inventory = detect_compute_devices()
    except Exception as exc:
        logging.getLogger("invenlens.device_probe").exception(
            "Compute-device detection failed; retaining CPU fallback."
        )
        inventory = cpu_fallback_inventory(str(exc))

    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f"{output_path.name}.{os.getpid()}.tmp")
    try:
        temporary_path.write_text(
            json.dumps(inventory, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary_path.replace(output_path)
        return 0
    except OSError:
        logging.getLogger("invenlens.device_probe").exception(
            "Could not write compute-device probe result: %s", output_path
        )
        temporary_path.unlink(missing_ok=True)
        return 2


def _run_startup_device_probe(runtime_temp_dir: Path) -> dict[str, Any]:
    """Detect compute devices in a child process before llama.cpp is imported."""
    from backend.model.device_detection import cpu_fallback_inventory

    output_path = runtime_temp_dir / "startup-compute-devices.json"
    if getattr(sys, "frozen", False):
        command = [sys.executable]
    else:
        command = [sys.executable, str(Path(__file__).resolve())]
    command.extend(("--device-probe-output", str(output_path)))

    # The precheck must see all installed devices, not inherit a future user
    # selection mask from the parent application or shell environment.
    environment = os.environ.copy()
    for variable in (
        "CUDA_VISIBLE_DEVICES",
        "GGML_VK_VISIBLE_DEVICES",
        "INVENLENS_COMPUTE_DEVICE_BACKEND",
        "INVENLENS_COMPUTE_DEVICE_ID",
        "INVENLENS_COMPUTE_DEVICE_INDEX",
        "INVENLENS_COMPUTE_DEVICE_FREE_MEMORY_MIB",
        "INVENLENS_COMPUTE_DEVICE_TOTAL_MEMORY_MIB",
        "INVENLENS_COMPUTE_DEVICE_USE_SYSTEM_RAM_BUDGET",
        "INVENLENS_LLAMA_ACCELERATOR_BACKEND",
        "INVENLENS_AVAILABLE_COMPUTE_DEVICES",
        "INVENLENS_FORCE_KNOWLEDGE_CPU",
        "INVENLENS_FORCE_KNOWLEDGE_GPU",
    ):
        environment.pop(variable, None)
    try:
        completed = subprocess.run(
            command,
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=environment,
            timeout=DEVICE_PROBE_TIMEOUT_SECONDS,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if completed.returncode != 0:
            return cpu_fallback_inventory(
                f"Device probe process exited with code {completed.returncode}."
            )
        inventory = json.loads(output_path.read_text(encoding="utf-8"))
        if not isinstance(inventory, dict) or not isinstance(inventory.get("devices"), list):
            raise ValueError("Device probe returned an invalid inventory.")
        return inventory
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError, ValueError) as exc:
        return cpu_fallback_inventory(f"Device probe unavailable: {exc}")
    finally:
        output_path.unlink(missing_ok=True)


def _log_startup_device_inventory(inventory: dict[str, Any]) -> None:
    """Write a compact device inventory to the normal per-user runtime log."""
    installed = inventory.get("installed_backends") or {}
    backend_names = [name.upper() for name in ("cuda", "vulkan") if installed.get(name)]
    print("llama.cpp backend detection:", ", ".join(backend_names) if backend_names else "CPU only")
    for device in inventory.get("devices", []):
        if not isinstance(device, dict):
            continue
        free = device.get("free_memory_gib")
        total = device.get("total_memory_gib")
        memory = (
            f"{free:.2f}/{total:.2f} GiB free/total"
            if isinstance(free, (int, float)) and isinstance(total, (int, float))
            else "memory information unavailable"
        )
        print(
            "  Device:",
            device.get("device_id", "unknown"),
            "|",
            device.get("description") or device.get("name") or "Unknown device",
            "|",
            memory,
        )
    recommended = inventory.get("recommended_device") or {}
    print("Recommended compute device:", recommended.get("device_id", "cpu"))
    for error in inventory.get("errors", []):
        print("Device detection detail:", error)


def _wait_for_parent_exit(parent_pid: int) -> None:
    """Wait until the previous application process exits and releases native memory."""
    if parent_pid <= 0 or parent_pid == os.getpid():
        raise ValueError("A valid previous-process ID is required for restart waiting.")
    while _pid_is_running(parent_pid):
        time.sleep(0.1)


def _restart_command(
    host: str, port: int, *, parent_pid: int | None = None,
) -> list[str]:
    """Return the source/frozen launch command, optionally waiting for its parent."""
    if getattr(sys, "frozen", False):
        command = [sys.executable]
    else:
        command = [sys.executable, str(Path(__file__).resolve())]
    command.extend(("--host", host, "--port", str(port)))
    if parent_pid is not None:
        command.extend(("--wait-for-parent", str(int(parent_pid))))
    return command


def _launch_restarted_application(host: str, port: int) -> None:
    """Launch a replacement which waits for this process to release native resources."""
    command = _restart_command(host, port, parent_pid=os.getpid())
    flags = 0
    if os.name == "nt":
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
            subprocess, "DETACHED_PROCESS", 0
        )
    working_directory = (
        Path(sys.executable).resolve().parent
        if getattr(sys, "frozen", False)
        else Path(__file__).resolve().parent
    )
    restart_environment = os.environ.copy()
    # The current process removes its private TEMP/TMP directory before it
    # launches the replacement process. Do not pass those now-stale paths on.
    for variable in ("TEMP", "TMP"):
        temporary_value = restart_environment.get(variable)
        if temporary_value and not Path(temporary_value).is_dir():
            restart_environment.pop(variable, None)
    subprocess.Popen(
        command,
        cwd=str(working_directory),
        env=restart_environment,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        creationflags=flags,
    )


def main() -> None:
    """Initialize persistent paths and run the desktop controller."""
    parser = argparse.ArgumentParser(description="Run the local InvenLens application.")
    parser.add_argument("--host", default=HOST, help=f"Bind address (default: {HOST})")
    parser.add_argument("--port", type=int, default=PORT, help=f"Port (default: {PORT})")
    parser.add_argument(
        "--device-probe-output",
        metavar="PATH",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--wait-for-parent",
        type=int,
        metavar="PID",
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()

    # The replacement process must not initialize any backend or model until
    # the previous process has fully exited and Windows has reclaimed its GPU
    # allocations and CPU address space.
    if args.wait_for_parent is not None:
        _wait_for_parent_exit(args.wait_for_parent)

    # This private subcommand runs only in the short-lived probe process. It
    # must return before creating the Tkinter window or starting the API server.
    if args.device_probe_output:
        return_code = _write_device_probe_output(Path(args.device_probe_output))
        raise SystemExit(return_code)

    ensure_user_data_layout()
    runtime_temp_dir = configure_runtime_temp_directory()
    configure_windowed_streams()

    url = f"http://{args.host}:{args.port}"
    helper_url = f"http://127.0.0.1:{args.port}"
    write_import_helper_base_url(helper_state_root(), helper_url)
    print(f"Starting local InvenLens at {url}")
    print(f"Runtime logs: {APP_DATA_DIR / 'logs'}")
    print(f"Runtime temporary files: {runtime_temp_dir}")
    print("The browser will open only after Open Chat is clicked in the control window.")

    restart_requested = False
    os.environ["INVENLENS_MODEL_CLEANUP_COMPLETE"] = "pending"
    try:
        # Detect hardware in a child process, then restore the remembered or
        # recommended choice and apply masks before constructing/starting Uvicorn.
        device_inventory = _run_startup_device_probe(runtime_temp_dir)
        preference = load_preferred_device(APP_DATA_DIR / "settings")
        selected_device, selection_source = resolve_startup_device(
            device_inventory, preference
        )
        activation = apply_device_environment(
            selected_device, device_inventory=device_inventory
        )
        _log_startup_device_inventory(device_inventory)
        print(
            "Active compute device:",
            selected_device.get("device_id", "cpu"),
            "(selection source:", selection_source + ")",
        )
        print(
            "Backend visibility:",
            f"CUDA_VISIBLE_DEVICES={activation['CUDA_VISIBLE_DEVICES']!r}",
            f"GGML_VK_VISIBLE_DEVICES={activation['GGML_VK_VISIBLE_DEVICES']!r}",
        )
        desktop_app = InvenLensDesktopApp(
            host=args.host,
            port=args.port,
            device_inventory=device_inventory,
            active_device=selected_device,
            device_selection_source=selection_source,
        )
        desktop_app.start()
        restart_requested = desktop_app.restart_requested
    except Exception:
        logging.getLogger("invenlens.desktop").exception(
            "InvenLens desktop controller failed to start."
        )
        raise
    finally:
        cleanup_runtime_temp_directory(runtime_temp_dir)

    if restart_requested:
        cleanup_status = os.environ.get("INVENLENS_MODEL_CLEANUP_COMPLETE", "pending")
        if cleanup_status != "1":
            logging.getLogger("invenlens.desktop").warning(
                "Native model cleanup could not be fully verified before restart "
                "(status=%s). The replacement will wait for this process to exit "
                "before initializing any model backend.",
                cleanup_status,
            )
        try:
            _launch_restarted_application(args.host, args.port)
        except OSError:
            logging.getLogger("invenlens.desktop").exception(
                "Could not restart InvenLens after the compute-device change."
            )


if __name__ == "__main__":
    # Required by PyInstaller on Windows before ProcessPoolExecutor workers spawn.
    multiprocessing.freeze_support()
    main()
