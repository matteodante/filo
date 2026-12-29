"""Install the Telegram listener as a native per-user background service or task."""

from __future__ import annotations

import codecs
import ctypes
import getpass
import os
import plistlib
import re
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SERVICE_LABEL = "io.github.matteodante.filo.telegram"
SYSTEMD_UNIT = "filo-telegram.service"
WINDOWS_TASK = "Filo Telegram"
WINDOWS_LAUNCHER = "filo-telegram-launcher.cmd"
LOG_FILE_NAME = "filo-telegram.log"
# Therapist, the product's earlier name, installed its listener under these names. An upgrade
# leaves it running, and two listeners on one bot make each other fail.
LEGACY_LAUNCHD_PLIST = "io.github.matteodante.therapist.telegram.plist"
LEGACY_SYSTEMD_UNIT = "therapist-telegram.service"
LEGACY_WINDOWS_TASK = "Therapist Telegram"
Runner = Callable[..., subprocess.CompletedProcess[str]]

_TASK_XML_NS = "http://schemas.microsoft.com/windows/2004/02/mit/task"
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SECRET_NAME_TOKENS = frozenset(
    {
        "SECRET",
        "SECRETS",
        "TOKEN",
        "TOKENS",
        "PASSWORD",
        "PASSWD",
        "CREDENTIAL",
        "CREDENTIALS",
    }
)


class TelegramServiceError(RuntimeError):
    """A background-service operation failed."""


@dataclass(frozen=True)
class ServiceStatus:
    installed: bool
    running: bool
    detail: str


def install(
    command: list[str],
    data_dir: Path,
    *,
    environment: Mapping[str, str] | None = None,
    platform: str = sys.platform,
    home: Path | None = None,
    runner: Runner = subprocess.run,
) -> Path | str:
    home = home or Path.home()
    environment = _validated_environment(environment)
    if platform == "darwin":
        path = home / "Library" / "LaunchAgents" / f"{SERVICE_LABEL}.plist"
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        log_path = data_dir / LOG_FILE_NAME
        domain = f"gui/{_posix_uid()}"
        current = runner(
            ["launchctl", "print", f"{domain}/{SERVICE_LABEL}"],
            capture_output=True,
            text=True,
        )
        if current.returncode == 0:
            _run(runner, ["launchctl", "bootout", f"{domain}/{SERVICE_LABEL}"])
            _await_launchd_unload(runner, domain)
        payload: dict[str, object] = {
            "Label": SERVICE_LABEL,
            "ProgramArguments": command,
            "RunAtLoad": True,
            "KeepAlive": True,
            "ProcessType": "Background",
            "StandardOutPath": str(log_path),
            "StandardErrorPath": str(log_path),
        }
        if environment:
            payload["EnvironmentVariables"] = dict(environment)
        _atomic_write(path, plistlib.dumps(payload))
        _run(runner, ["launchctl", "bootstrap", domain, str(path)])
        return path
    if platform.startswith("linux"):
        path = home / ".config" / "systemd" / "user" / SYSTEMD_UNIT
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        unit = (
            "[Unit]\n"
            "Description=Filo private Telegram listener\n"
            "After=network-online.target\n"
            "StartLimitIntervalSec=300\n"
            "StartLimitBurst=5\n\n"
            "[Service]\n"
            "Type=simple\n"
            "UMask=0077\n"
            f"ExecStart={_systemd_command(command)}\n"
            f"{_systemd_environment(environment)}"
            "Restart=on-failure\n"
            "RestartSec=3\n\n"
            "[Install]\n"
            "WantedBy=default.target\n"
        )
        _atomic_write(path, unit.encode())
        _run(runner, ["systemctl", "--user", "daemon-reload"])
        _run(runner, ["systemctl", "--user", "enable", "--now", SYSTEMD_UNIT])
        return path
    if platform.startswith("win"):
        _validate_command(command)
        data_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        launcher_path = data_dir / WINDOWS_LAUNCHER
        log_path = data_dir / LOG_FILE_NAME
        launcher_script = _windows_launcher_script(command, log_path, environment)
        _atomic_write(launcher_path, launcher_script.encode("utf-8"))
        xml_bytes = _windows_task_xml(launcher_path, data_dir)
        xml_path = _write_temp_file(data_dir, xml_bytes, prefix=".filo-task-", suffix=".xml")
        try:
            _run(
                runner,
                [
                    "schtasks.exe",
                    "/Create",
                    "/XML",
                    str(xml_path),
                    "/TN",
                    WINDOWS_TASK,
                    "/F",
                ],
            )
        finally:
            with suppress(OSError):
                xml_path.unlink(missing_ok=True)
        _run(runner, ["schtasks.exe", "/Run", "/TN", WINDOWS_TASK])
        return f"Task Scheduler: {WINDOWS_TASK}"
    raise TelegramServiceError(
        "Background service installation supports macOS, systemd Linux, and Windows."
    )


def uninstall(
    *,
    data_dir: Path | None = None,
    platform: str = sys.platform,
    home: Path | None = None,
    runner: Runner = subprocess.run,
) -> bool:
    resolved_home = home or Path.home()
    if platform == "darwin":
        path = resolved_home / "Library" / "LaunchAgents" / f"{SERVICE_LABEL}.plist"
        # Booted out whenever launchd holds it, including a job throttled between crashes.
        loaded = runner(
            ["launchctl", "print", f"gui/{_posix_uid()}/{SERVICE_LABEL}"],
            capture_output=True,
            text=True,
        )
        if loaded.returncode == 0:
            _run(
                runner,
                ["launchctl", "bootout", f"gui/{_posix_uid()}/{SERVICE_LABEL}"],
            )
    elif platform.startswith("linux"):
        path = resolved_home / ".config" / "systemd" / "user" / SYSTEMD_UNIT
        if path.exists():
            _run(
                runner,
                ["systemctl", "--user", "disable", "--now", SYSTEMD_UNIT],
            )
    elif platform.startswith("win"):
        launcher = _windows_launcher_path(data_dir=data_dir, home=home, runner=runner)
        current = status(platform=platform, home=resolved_home, runner=runner)
        if not current.installed:
            if data_dir is not None and launcher is not None:
                launcher.unlink(missing_ok=True)
            return False
        if current.running:
            _run(runner, ["schtasks.exe", "/End", "/TN", WINDOWS_TASK])
        _run(runner, ["schtasks.exe", "/Delete", "/TN", WINDOWS_TASK, "/F"])
        if launcher is not None:
            launcher.unlink(missing_ok=True)
        return True
    else:
        raise TelegramServiceError(
            "Background service installation supports macOS, systemd Linux, and Windows."
        )
    existed = path.exists()
    path.unlink(missing_ok=True)
    if platform.startswith("linux"):
        _run(runner, ["systemctl", "--user", "daemon-reload"])
    return existed


def restart(
    *,
    platform: str = sys.platform,
    runner: Runner = subprocess.run,
) -> None:
    if platform == "darwin":
        _run(
            runner,
            ["launchctl", "kickstart", "-k", f"gui/{_posix_uid()}/{SERVICE_LABEL}"],
        )
    elif platform.startswith("linux"):
        _run(runner, ["systemctl", "--user", "restart", SYSTEMD_UNIT])
    elif platform.startswith("win"):
        current = status(platform=platform, runner=runner)
        if not current.installed:
            raise TelegramServiceError("The Windows background task is not installed.")
        if current.running:
            _run(runner, ["schtasks.exe", "/End", "/TN", WINDOWS_TASK])
        _run(runner, ["schtasks.exe", "/Run", "/TN", WINDOWS_TASK])
    else:
        raise TelegramServiceError(
            "Background service installation supports macOS, systemd Linux, and Windows."
        )


def legacy_definition(
    *,
    platform: str = sys.platform,
    home: Path | None = None,
    runner: Runner = subprocess.run,
) -> Path | str | None:
    """The Therapist listener definition still installed on this machine, if any."""
    home = home or Path.home()
    if platform == "darwin":
        path = home / "Library" / "LaunchAgents" / LEGACY_LAUNCHD_PLIST
        return path if path.exists() else None
    if platform.startswith("linux"):
        path = home / ".config" / "systemd" / "user" / LEGACY_SYSTEMD_UNIT
        return path if path.exists() else None
    if platform.startswith("win"):
        try:
            result = runner(
                ["schtasks.exe", "/Query", "/TN", LEGACY_WINDOWS_TASK],
                capture_output=True,
                text=True,
            )
        except OSError:
            return None
        return f"Task Scheduler: {LEGACY_WINDOWS_TASK}" if result.returncode == 0 else None
    return None


def linux_linger_status(
    *,
    platform: str = sys.platform,
    runner: Runner = subprocess.run,
    user: str | None = None,
) -> bool | None:
    """Whether systemd user lingering is enabled on Linux, or None if non-Linux or unavailable."""
    if not platform.startswith("linux"):
        return None
    username = user or _current_user()
    if not username:
        return None
    try:
        result = runner(
            ["loginctl", "show-user", username, "-p", "Linger", "--value"],
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    value = (result.stdout or "").strip().lower()
    if value == "yes":
        return True
    if value == "no":
        return False
    return None


def status(
    *,
    platform: str = sys.platform,
    home: Path | None = None,
    runner: Runner = subprocess.run,
) -> ServiceStatus:
    home = home or Path.home()
    if platform == "darwin":
        path = home / "Library" / "LaunchAgents" / f"{SERVICE_LABEL}.plist"
        command = ["launchctl", "print", f"gui/{_posix_uid()}/{SERVICE_LABEL}"]
    elif platform.startswith("linux"):
        path = home / ".config" / "systemd" / "user" / SYSTEMD_UNIT
        command = ["systemctl", "--user", "is-active", SYSTEMD_UNIT]
    elif platform.startswith("win"):
        result = runner(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                (
                    f"$task=Get-ScheduledTask -TaskName '{WINDOWS_TASK}' "
                    "-ErrorAction SilentlyContinue;"
                    "if($null -eq $task){exit 2};"
                    "$task.State;"
                    "if($task.State -eq 'Running'){exit 0}else{exit 3}"
                ),
            ],
            capture_output=True,
            text=True,
        )
        detail = (result.stdout or result.stderr or "").strip()
        return ServiceStatus(result.returncode in {0, 3}, result.returncode == 0, detail)
    else:
        raise TelegramServiceError(
            "Background service installation supports macOS, systemd Linux, and Windows."
        )
    result = runner(command, capture_output=True, text=True)
    detail = (result.stdout or result.stderr or "").strip()
    running = result.returncode == 0
    if platform == "darwin":
        # `launchctl print` succeeds for any loaded job, including one launchd is throttling
        # between crashes, so only its reported state says whether it is running.
        running = running and re.search(r"^\s*state = running\s*$", result.stdout or "", re.M)
    return ServiceStatus(path.exists(), bool(running), detail)


def _posix_uid() -> int:
    getuid: Callable[[], int] | None = getattr(os, "getuid", None)
    return getuid() if getuid is not None else 0


def _current_user() -> str | None:
    try:
        user = getpass.getuser()
    except (KeyError, OSError):
        return None
    return user or None


def _windows_launcher_path(
    *, data_dir: Path | None, home: Path | None, runner: Runner
) -> Path | None:
    if data_dir is not None:
        return data_dir / WINDOWS_LAUNCHER
    if home is not None:
        return home / ".filo" / WINDOWS_LAUNCHER
    if runner is subprocess.run:
        configured = os.getenv("FILO_DATA_DIR")
        base = Path(configured) if configured else Path.home() / ".filo"
        return base / WINDOWS_LAUNCHER
    return None


def _await_launchd_unload(runner: Runner, domain: str, attempts: int = 40) -> None:
    """Wait for a booted-out job to leave the domain.

    `launchctl bootout` returns before launchd finishes unloading, and
    bootstrapping a label that is still loaded fails with an I/O error.
    """
    for _ in range(attempts):
        probe = runner(
            ["launchctl", "print", f"{domain}/{SERVICE_LABEL}"],
            capture_output=True,
            text=True,
        )
        if probe.returncode != 0:
            return
        time.sleep(0.25)


def _run(runner: Runner, command: list[str]) -> None:
    result = runner(command, capture_output=True, text=True)
    if result.returncode:
        detail = (result.stderr or result.stdout or "unknown error").strip()
        raise TelegramServiceError(f"{command[0]} failed: {detail}")


def _write_temp_file(directory: Path, payload: bytes, *, prefix: str, suffix: str) -> Path:
    """Write bytes to a restricted temporary file in `directory`, flushed and synced."""
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=directory,
            prefix=prefix,
            suffix=suffix,
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, 0o600)
        _restrict_windows_owner_only(tmp_path)
        created = tmp_path
        tmp_path = None
        return created
    finally:
        if tmp_path is not None:
            with suppress(OSError):
                tmp_path.unlink(missing_ok=True)


def _atomic_write(path: Path, payload: bytes) -> None:
    tmp_path = _write_temp_file(
        path.parent,
        payload,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    try:
        os.replace(tmp_path, path)
    except BaseException:
        with suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def _restrict_windows_owner_only(path: Path) -> None:
    """Restrict a file on NTFS to the owning user and SYSTEM, ignoring non-NTFS failures."""
    if sys.platform != "win32":
        return
    windll_factory: Callable[..., Any] | None = getattr(ctypes, "WinDLL", None)
    if windll_factory is None:
        return
    with suppress(OSError, AttributeError):
        advapi32 = windll_factory("advapi32", use_last_error=True)
        kernel32 = windll_factory("kernel32", use_last_error=True)
        sddl_revision_1 = 1
        se_file_object = 1
        dacl_security_information = 0x00000004
        protected_dacl_security_information = 0x80000000
        sd = ctypes.c_void_p()
        if not advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(
            ctypes.c_wchar_p("D:P(A;;FA;;;OW)(A;;FA;;;SY)"),
            ctypes.c_uint32(sddl_revision_1),
            ctypes.byref(sd),
            None,
        ):
            return
        try:
            dacl_present = ctypes.c_int()
            dacl = ctypes.c_void_p()
            dacl_defaulted = ctypes.c_int()
            if not advapi32.GetSecurityDescriptorDacl(
                sd,
                ctypes.byref(dacl_present),
                ctypes.byref(dacl),
                ctypes.byref(dacl_defaulted),
            ):
                return
            advapi32.SetNamedSecurityInfoW(
                ctypes.c_wchar_p(str(path)),
                ctypes.c_uint32(se_file_object),
                ctypes.c_uint32(dacl_security_information | protected_dacl_security_information),
                None,
                None,
                dacl,
                None,
            )
        finally:
            kernel32.LocalFree.argtypes = [ctypes.c_void_p]
            kernel32.LocalFree.restype = ctypes.c_void_p
            kernel32.LocalFree(sd)


def _windows_launcher_script(
    command: list[str],
    log_path: Path,
    environment: Mapping[str, str],
) -> str:
    """Render a safe Windows `.cmd` launcher that applies non-secret env vars and logs output."""
    lines = [
        "@echo off",
        "setlocal EnableExtensions DisableDelayedExpansion",
        "chcp 65001 >nul 2>&1",
    ]
    for name, value in environment.items():
        lines.append(f'set "{name}={_cmd_escape_value(value)}"')
    quoted_command = " ".join(_cmd_quote_arg(arg) for arg in command)
    quoted_log = _cmd_quote_path(str(log_path))
    lines.append(f"{quoted_command} >> {quoted_log} 2>&1")
    return "\r\n".join(lines) + "\r\n"


def _windows_task_xml(launcher_path: Path, working_directory: Path) -> bytes:
    """Build a UTF-16LE Task Scheduler 1.2 XML definition for the background listener."""
    launcher_text = str(launcher_path)
    working_text = str(working_directory)
    for value in (launcher_text, working_text):
        if any(character in value for character in '"\0\r\n'):
            raise TelegramServiceError(
                "Windows service paths cannot contain double quotes or control characters."
            )

    ET.register_namespace("", _TASK_XML_NS)

    def elem(parent: ET.Element, tag: str, text: str | None = None, **attrib: str) -> ET.Element:
        child = ET.SubElement(parent, f"{{{_TASK_XML_NS}}}{tag}", attrib)
        if text is not None:
            child.text = text
        return child

    task = ET.Element(f"{{{_TASK_XML_NS}}}Task", {"version": "1.2"})

    registration = elem(task, "RegistrationInfo")
    elem(registration, "Description", "Filo private Telegram listener")

    triggers = elem(task, "Triggers")
    logon = elem(triggers, "LogonTrigger")
    elem(logon, "Enabled", "true")

    principals = elem(task, "Principals")
    principal = elem(principals, "Principal", id="Author")
    elem(principal, "LogonType", "InteractiveToken")
    elem(principal, "RunLevel", "LeastPrivilege")

    settings = elem(task, "Settings")
    elem(settings, "MultipleInstancesPolicy", "IgnoreNew")
    elem(settings, "DisallowStartIfOnBatteries", "false")
    elem(settings, "StopIfGoingOnBatteries", "false")
    elem(settings, "AllowHardTerminate", "true")
    elem(settings, "StartWhenAvailable", "true")
    elem(settings, "RunOnlyIfNetworkAvailable", "false")
    idle = elem(settings, "IdleSettings")
    elem(idle, "StopOnIdleEnd", "false")
    elem(idle, "RestartOnIdle", "false")
    elem(settings, "AllowStartOnDemand", "true")
    elem(settings, "Enabled", "true")
    elem(settings, "Hidden", "false")
    elem(settings, "RunOnlyIfIdle", "false")
    elem(settings, "WakeToRun", "false")
    elem(settings, "ExecutionTimeLimit", "PT0S")
    elem(settings, "Priority", "7")
    restart_on_failure = elem(settings, "RestartOnFailure")
    elem(restart_on_failure, "Interval", "PT1M")
    elem(restart_on_failure, "Count", "999")

    actions = elem(task, "Actions", Context="Author")
    exec_action = elem(actions, "Exec")
    elem(exec_action, "Command", "cmd.exe")
    elem(exec_action, "Arguments", f'/d /c ""{launcher_text}""')
    elem(exec_action, "WorkingDirectory", working_text)

    ET.indent(task, space="  ")
    xml_body = ET.tostring(task, encoding="unicode").replace("\n", "\r\n")
    document = f'<?xml version="1.0" encoding="UTF-16"?>\r\n{xml_body}\r\n'
    return codecs.BOM_UTF16_LE + document.encode("utf-16-le")


def _cmd_escape_value(value: str) -> str:
    if any(character in value for character in '"\0\r\n'):
        raise TelegramServiceError(
            "Windows service environment values cannot contain double quotes or control characters."
        )
    return value.replace("%", "%%")


def _cmd_quote_path(value: str) -> str:
    if any(character in value for character in '"\0\r\n'):
        raise TelegramServiceError(
            "Windows service paths cannot contain double quotes or control characters."
        )
    escaped = value.replace("%", "%%")
    return f'"{escaped}"'


def _cmd_quote_arg(value: str) -> str:
    if any(character in value for character in '"\0\r\n'):
        raise TelegramServiceError(
            "Windows service command arguments cannot contain double quotes or control characters."
        )
    escaped = re.sub(r"(\\+)$", r"\1\1", value).replace("%", "%%")
    return f'"{escaped}"'


def _systemd_command(arguments: list[str]) -> str:
    _validate_command(arguments)
    return " ".join(f'"{value.replace("\\", "\\\\").replace('"', '\\"')}"' for value in arguments)


def _systemd_environment(environment: Mapping[str, str]) -> str:
    return "".join(
        f'Environment="{name}={_systemd_quote(value)}"\n' for name, value in environment.items()
    )


def _systemd_quote(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _is_secret_env_name(name: str) -> bool:
    upper = name.upper()
    tokens = set(upper.split("_"))
    if tokens & _SECRET_NAME_TOKENS:
        return True
    return upper == "API_KEY" or upper.endswith("_API_KEY") or upper.endswith("_PRIVATE_KEY")


def _validated_environment(environment: Mapping[str, str] | None) -> dict[str, str]:
    """Keep only non-empty, single-line, non-secret settings safe to write into a service file."""
    if not environment:
        return {}
    for name, value in environment.items():
        if not name or any(character in f"{name}{value}" for character in "\0\r\n"):
            raise TelegramServiceError(
                "Service environment names and values cannot be empty or contain "
                "control characters."
            )
        if not _ENV_NAME_RE.fullmatch(name):
            raise TelegramServiceError(f"Service environment variable name {name!r} is not valid.")
        if _is_secret_env_name(name):
            raise TelegramServiceError(
                "Secrets cannot be written into background service definitions."
            )
    return {name: value for name, value in environment.items() if value}


def _validate_command(arguments: list[str]) -> None:
    if not arguments or any(
        any(character in value for character in "\0\r\n") for value in arguments
    ):
        raise TelegramServiceError(
            "Service command arguments cannot be empty or contain control characters."
        )
