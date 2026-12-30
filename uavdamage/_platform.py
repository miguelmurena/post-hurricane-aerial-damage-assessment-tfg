"""OS-specific primitives used by the experiment drivers."""
import errno
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

WINDOWS = sys.platform == "win32"


def lock_exclusive(handle):
    """Fail immediately on contention. Closing the handle also releases the lock."""
    if not WINDOWS:
        import fcntl

        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return
    import msvcrt

    # Lock the same byte even for append-mode handles and empty lock files.
    handle.seek(0)
    try:
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError as exc:
        if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            raise
        raise BlockingIOError(errno.EAGAIN, "Lock already held") from exc


def unlock(handle):
    if WINDOWS:
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle, fcntl.LOCK_UN)


def peak_rss_native():
    """Preserve raw ru_maxrss for historical reports. Windows reports bytes."""
    if WINDOWS:
        import psutil

        return psutil.Process().memory_info().peak_wset
    import resource

    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def peak_rss_bytes():
    return peak_rss_native() * (1 if WINDOWS or sys.platform == "darwin" else 1024)


def input_cache(name):
    return Path(tempfile.gettempdir() if WINDOWS else "/private/tmp") / name


def arial_font():
    if WINDOWS:
        return str(Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "arial.ttf")
    return "/System/Library/Fonts/Supplemental/Arial.ttf"


def venv_python(env):
    return env / ("Scripts/python.exe" if WINDOWS else "bin/python")


def protocol_packages(root):
    return root / ".venv" / ("Lib/site-packages" if WINDOWS else "lib/python3.13/site-packages")


def link_asset(destination, source):
    try:
        destination.symlink_to(source)
    except OSError as exc:
        # Windows may require Developer Mode to create symbolic links.
        if not WINDOWS or getattr(exc, "winerror", None) not in (1, 50, 1314):
            raise
        destination.hardlink_to(source)


def process_group_options():
    if WINDOWS:
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def on_termination(handler):
    signal.signal(signal.SIGTERM, handler)
    if WINDOWS:
        signal.signal(signal.SIGBREAK, handler)


def signal_group(process, force=False):
    if not WINDOWS:
        os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
        return
    if not force:
        try:
            process.send_signal(signal.CTRL_BREAK_EVENT)
            return
        except OSError:
            # There may be no shared console for a break event.
            pass
    import psutil

    if process.poll() is None:
        try:
            children = psutil.Process(process.pid).children(recursive=True)
        except psutil.NoSuchProcess:
            return
        process.kill()
        for child in reversed(children):
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
