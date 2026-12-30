"""Portable checks with synthetic files and no training or network access."""
import errno
import os
from pathlib import Path, PureWindowsPath
import signal
import subprocess
import sys
from unittest.mock import Mock, call, patch

import pytest

from uavdamage import _platform as host, launch


def test_lock_contention_and_release_across_processes(tmp_path):
    path = tmp_path / "execution.lock"
    script = """
import sys
from uavdamage._platform import lock_exclusive
with open(sys.argv[1], 'a') as handle:
    try:
        lock_exclusive(handle)
    except BlockingIOError:
        sys.exit(75)
"""
    def attempt():
        return subprocess.run([sys.executable, "-c", script, str(path)], timeout=15).returncode

    with path.open("a+") as handle:
        host.lock_exclusive(handle)
        assert attempt() == 75
        host.unlock(handle)
        assert attempt() == 0
        host.lock_exclusive(handle)
    assert attempt() == 0
    assert path.read_bytes() == b""


def test_windows_lock_uses_fixed_byte_and_only_maps_contention(tmp_path):
    api = Mock(LK_NBLCK=2, LK_UNLCK=0)
    with (tmp_path / "lock").open("a+") as handle, patch.object(host, "WINDOWS", True), \
            patch.dict(sys.modules, msvcrt=api):
        handle.write("existing")
        host.lock_exclusive(handle)
        assert handle.tell() == 0
        handle.seek(0, 2)
        host.unlock(handle)
        assert handle.tell() == 0
        assert api.locking.call_args_list == [call(handle.fileno(), n, 1) for n in (2, 0)]
        api.locking.side_effect = PermissionError(errno.EACCES, "busy")
        with pytest.raises(BlockingIOError):
            host.lock_exclusive(handle)
        api.locking.side_effect = OSError(errno.EIO, "disk error")
        with pytest.raises(OSError, match="disk error"):
            host.lock_exclusive(handle)


def test_memory_units():
    assert host.peak_rss_bytes() > 0
    with patch.object(host, "WINDOWS", True), patch("psutil.Process") as proc:
        proc.return_value.memory_info.return_value.peak_wset = 123456
        assert host.peak_rss_bytes() == 123456
    with patch.object(host, "WINDOWS", False), patch.object(host, "peak_rss_native", return_value=123):
        with patch.object(sys, "platform", "darwin"):
            assert host.peak_rss_bytes() == 123
        with patch.object(sys, "platform", "linux"):
            assert host.peak_rss_bytes() == 123 * 1024


def test_windows_paths(tmp_path):
    with patch.object(host, "WINDOWS", True), patch.dict(os.environ, WINDIR=str(tmp_path)), \
            patch("tempfile.gettempdir", return_value=str(tmp_path)):
        root = PureWindowsPath("C:/my project")
        assert host.venv_python(root / ".venv") == root / ".venv/Scripts/python.exe"
        assert host.protocol_packages(root) == root / ".venv/Lib/site-packages"
        assert Path(host.arial_font()) == tmp_path / "Fonts/arial.ttf"
        assert host.input_cache("demo") == tmp_path / "demo"


def test_windows_hardlink_fallback_does_not_overwrite(tmp_path):
    source, dest = tmp_path / "source", tmp_path / "dest"
    source.write_bytes(b"synthetic")
    error = OSError("no symlink privilege")
    error.winerror = 1314
    with patch.object(host, "WINDOWS", True), patch.object(Path, "symlink_to", side_effect=error):
        host.link_asset(dest, source)
        assert dest.samefile(source)
        with pytest.raises(FileExistsError):
            host.link_asset(dest, source)
        error.winerror = 5
        with pytest.raises(OSError, match="privilege"):
            host.link_asset(tmp_path / "other", source)


def test_windows_process_group_and_timeout():
    worker, child = Mock(), Mock()
    worker.poll.return_value = None
    with patch.object(host, "WINDOWS", True), patch.object(subprocess, "CREATE_NEW_PROCESS_GROUP", 512, create=True), \
            patch.object(signal, "CTRL_BREAK_EVENT", 1, create=True), patch("psutil.Process") as process:
        assert host.process_group_options() == {"creationflags": 512}
        process.return_value.children.return_value = [child]
        host.signal_group(worker)
        worker.send_signal.assert_called_once_with(1)
        worker.kill.assert_not_called()
        host.signal_group(worker, force=True)
        process.return_value.children.assert_called_once_with(recursive=True)
        worker.kill.assert_called_once()
        child.kill.assert_called_once()


def test_posix_process_group():
    with patch.object(host, "WINDOWS", False), patch.object(os, "killpg", create=True) as kill, \
            patch.object(signal, "SIGKILL", 9, create=True):
        assert host.process_group_options() == {"start_new_session": True}
        worker = Mock(pid=123)
        host.signal_group(worker)
        host.signal_group(worker, force=True)
        assert kill.call_args_list == [call(123, signal.SIGTERM), call(123, 9)]


def test_launcher_coverage_and_flags():
    scripts = {p.stem for p in (launch.ROOT / "scripts").glob("*.sh")}
    assert scripts - {"run_yolov8_uav_m10_r160_m2"} == launch.LAUNCHERS
    for name in launch.LAUNCHERS:
        script = (launch.ROOT / "scripts" / (name + ".sh")).read_text(encoding="utf-8")
        args = {launch.SHADOW: ["control43"], "run_uav_rtmdet_split": ["verify"]}.get(name, [])
        with patch.object(host, "WINDOWS", True), patch.object(Path, "is_file", return_value=True), \
                patch.object(subprocess, "check_output", return_value="miguel/uav-preprocessing\n") as branch:
            cmd, env, folder = launch.command(name, args)
        assert branch.called == ("git branch" in script)
        assert Path(cmd[0]).as_posix().endswith("/Scripts/python.exe")
        assert cmd[1:3] == ["-m", "scripts." + name]
        assert ("--execute" in cmd) == ("--execute" in script)
        assert env["PYTHONUTF8"] == "1"
        if "YOLO_OFFLINE=true" in script:
            assert env["YOLO_OFFLINE"] == "true" and env["YOLO_AUTOINSTALL"] == "false"
        if name in launch.LOGGED:
            assert folder.name + "/logs" in script
    assert launch.arguments(launch.SHADOW, ["shadow43"]) == ["--execute", "--block", "shadow43"]
    assert launch.arguments("run_uav_hybrid_nested_orthomosaics", []) == ["all"]
    assert launch.arguments("run_uav_hybrid_single", ["--help"]) == ["--help"]


def test_launcher_refuses_unexpected_execution():
    for name in launch.LOGGED | {"unknown", "run_uav_rtmdet_split"}:
        with pytest.raises(SystemExit):
            launch.arguments(name, ["--help"])
    with patch.object(subprocess, "check_output", return_value="other"):
        with pytest.raises(SystemExit, match="Wrong branch"):
            launch.command(launch.MOBILE, [])
