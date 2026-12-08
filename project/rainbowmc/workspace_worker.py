"""Supervise an isolated calculation while its parent owns the workspace lock."""

import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread
from time import monotonic

from .research_workspace import CalculationCancelled, _calculate


PROGRESS_PREFIX = "RAINBOW_PROGRESS "


class CalculationProcess:
    def __init__(self):
        self.cancel_requested = Event()
        self.started = monotonic()
        self.log_path = None

    def execute(self, kind, options, target):
        root = target.parent.parent
        jobs = root / "jobs"
        jobs.mkdir(exist_ok=True)
        if not jobs.resolve().is_relative_to(root):
            raise ValueError("Calculation staging directory is outside the workspace.")
        stage = jobs / target.name
        self.log_path = jobs / f"{target.name}.log"
        request = json.dumps({"kind": kind, "options": options, "target": str(stage), "parent_pid": os.getpid()},
                             allow_nan=False)
        environment = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1")
        # Launch from the owning checkout even when the workspace is elsewhere.
        source = Path(__file__).resolve().parent.parent
        with self.log_path.open("xb") as stream, subprocess.Popen(
            [sys.executable, "-B", "-m", "rainbowmc.workspace_worker"], cwd=source,
            stdin=subprocess.PIPE, stdout=stream, stderr=subprocess.STDOUT, env=environment,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as process:
            try:
                process.stdin.write((request + "\n").encode("utf-8"))
                process.stdin.flush()
                while process.poll() is None:
                    if self.cancel_requested.wait(.15):
                        process.terminate()
                        process.wait()
                        raise CalculationCancelled("Calculation cancelled by user.")
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
                raise
        if self.cancel_requested.is_set():
            raise CalculationCancelled("Calculation cancelled by user.")
        if process.returncode or not (stage / "summary.json").is_file():
            message = next((line for line in reversed(self.log_lines()) if not line.startswith(PROGRESS_PREFIX)), "")
            raise RuntimeError(f"Calculation failed (exit {process.returncode}). {message}".strip())
        target.parent.mkdir(exist_ok=True)
        stage.replace(target)

    def log_lines(self):
        if self.log_path is None:
            return []
        try:
            with self.log_path.open("rb") as stream:
                length = stream.seek(0, os.SEEK_END)
                stream.seek(max(0, length - 65536))
                return stream.read().decode("utf-8", errors="replace").splitlines()
        except FileNotFoundError:
            return []

    def progress(self):
        for line in reversed(self.log_lines()):
            if line.startswith(PROGRESS_PREFIX):
                current, separator, total = line[len(PROGRESS_PREFIX):].partition("/")
                if separator and current.isdecimal() and total.isdecimal():
                    return int(current), int(total)
        return None


def _watch_parent(parent_pid):
    if os.name == "nt":
        # A blocking CRT read on stdin can hold the descriptor lock during a SciPy DLL load.
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        process = kernel.OpenProcess(0x00100000, False, parent_pid)  # SYNCHRONIZE
        if not process:
            if ctypes.get_last_error() == 87:  # ERROR_INVALID_PARAMETER: no such process.
                os._exit(1)
            return
        try:
            parent_exited = kernel.WaitForSingleObject(process, 0xFFFFFFFF) == 0
        finally:
            kernel.CloseHandle(process)
        if parent_exited:
            os._exit(1)
        return

    # The parent holds the write side open for the duration of the job.
    while os.read(sys.stdin.fileno(), 1024):
        pass
    os._exit(1)


def main():
    request = json.loads(sys.stdin.readline())
    Thread(target=_watch_parent, args=(request["parent_pid"],), daemon=True).start()
    _calculate(request["kind"], request["options"], Path(request["target"]),
               progress=lambda current, total: print(f"{PROGRESS_PREFIX}{current}/{total}", flush=True))


if __name__ == "__main__":
    main()
