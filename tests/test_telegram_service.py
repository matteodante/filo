import json
import os
import plistlib
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from filo.telegram_service import (
    BACKGROUND_LOG_FLAG,
    LEGACY_LAUNCHD_PLIST,
    LEGACY_SYSTEMD_UNIT,
    LEGACY_WINDOWS_TASK,
    LOG_FILE_NAME,
    SERVICE_LABEL,
    SYSTEMD_UNIT,
    WINDOWS_ENV_FILE,
    WINDOWS_LAUNCHER,
    WINDOWS_TASK,
    TelegramServiceError,
    _atomic_write,
    install,
    legacy_definition,
    linux_linger_status,
    restart,
    status,
    uninstall,
)

TASK_NS = {"t": "http://schemas.microsoft.com/windows/2004/02/mit/task"}


class FakeRunner:
    """Stand-in for `subprocess.run` that tracks launchd state and captures Windows task XML."""

    def __init__(
        self,
        responses: dict[tuple[str, ...], int] | None = None,
        *,
        loaded: bool = True,
        stdout_by_command: dict[tuple[str, ...], str] | None = None,
    ) -> None:
        self.commands: list[list[str]] = []
        self.responses = responses or {}
        self.loaded = loaded
        self.stdout_by_command = stdout_by_command or {}
        self.captured_xml: list[tuple[Path, bytes]] = []

    def __call__(self, command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        self.commands.append(command)
        if command[:3] == ["schtasks.exe", "/Create", "/XML"]:
            xml_path = Path(command[3])
            self.captured_xml.append((xml_path, xml_path.read_bytes()))
        default = 0
        if command[:2] == ["launchctl", "bootout"]:
            self.loaded = False
        elif command[:2] == ["launchctl", "bootstrap"]:
            self.loaded = True
        elif command[:2] == ["launchctl", "print"]:
            default = 0 if self.loaded else 1
        code = self.responses.get(tuple(command), default)
        if tuple(command) in self.stdout_by_command:
            stdout = self.stdout_by_command[tuple(command)]
        elif command[:2] == ["launchctl", "print"]:
            stdout = "\tstate = running\n"
        else:
            stdout = "active\n"
        return subprocess.CompletedProcess(command, code, stdout=stdout, stderr="")


def test_macos_service_install_status_and_uninstall(tmp_path: Path) -> None:
    runner = FakeRunner()
    home = tmp_path / "home"
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    command = ["/opt/filo", "--data-dir", str(data_dir), "telegram"]

    path = install(command, data_dir, platform="darwin", home=home, runner=runner)
    assert isinstance(path, Path)

    payload = plistlib.loads(path.read_bytes())
    assert payload == {
        "Label": SERVICE_LABEL,
        "ProgramArguments": command,
        "RunAtLoad": True,
        "KeepAlive": True,
        "ProcessType": "Background",
        "StandardOutPath": str(data_dir / LOG_FILE_NAME),
        "StandardErrorPath": str(data_dir / LOG_FILE_NAME),
    }
    if sys.platform != "win32":
        assert path.stat().st_mode & 0o777 == 0o600
    assert status(platform="darwin", home=home, runner=runner).running is True
    assert uninstall(platform="darwin", home=home, runner=runner) is True
    assert not path.exists()


def test_linux_service_uses_user_systemd_hardening_and_quotes_arguments(tmp_path: Path) -> None:
    runner = FakeRunner()
    home = tmp_path / "home"
    data_dir = tmp_path / "data with spaces"
    data_dir.mkdir()
    command = ["/opt/filo app/filo", "--data-dir", str(data_dir), "telegram"]

    path = install(command, data_dir, platform="linux", home=home, runner=runner)
    assert isinstance(path, Path)

    unit = path.read_text()
    assert path.name == SYSTEMD_UNIT
    assert 'ExecStart="/opt/filo app/filo" "--data-dir"' in unit
    assert "StartLimitIntervalSec=300\n" in unit
    assert "StartLimitBurst=5\n" in unit
    assert "UMask=0077\n" in unit
    assert unit.index("StartLimitIntervalSec=300") < unit.index("[Service]")
    assert unit.index("StartLimitBurst=5") < unit.index("[Service]")
    assert unit.index("[Service]") < unit.index("UMask=0077") < unit.index("ExecStart=")
    if sys.platform != "win32":
        assert path.stat().st_mode & 0o777 == 0o600
    assert ["systemctl", "--user", "enable", "--now", SYSTEMD_UNIT] in runner.commands
    assert uninstall(platform="linux", home=home, runner=runner) is True
    assert runner.commands[-1] == ["systemctl", "--user", "daemon-reload"]


def test_macos_service_carries_the_local_endpoint_into_the_background_agent(
    tmp_path: Path,
) -> None:
    runner = FakeRunner()
    home = tmp_path / "home"
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    path = install(
        ["/opt/filo", "telegram"],
        data_dir,
        environment={"FILO_LOCAL_BASE_URL": "http://rig.invalid:8080/v1", "EMPTY": ""},
        platform="darwin",
        home=home,
        runner=runner,
    )
    assert isinstance(path, Path)

    payload = plistlib.loads(path.read_bytes())
    assert payload["EnvironmentVariables"] == {"FILO_LOCAL_BASE_URL": "http://rig.invalid:8080/v1"}


def test_linux_service_carries_the_local_endpoint_into_the_background_unit(
    tmp_path: Path,
) -> None:
    runner = FakeRunner()
    home = tmp_path / "home"

    path = install(
        ["/opt/filo", "telegram"],
        tmp_path,
        environment={"FILO_LOCAL_BASE_URL": 'http://rig.invalid:8080/v1"'},
        platform="linux",
        home=home,
        runner=runner,
    )
    assert isinstance(path, Path)

    unit = path.read_text()
    assert 'Environment="FILO_LOCAL_BASE_URL=http://rig.invalid:8080/v1\\""\n' in unit
    assert unit.index("Environment=") < unit.index("Restart=on-failure")


def test_service_without_environment_writes_no_settings(tmp_path: Path) -> None:
    runner = FakeRunner()

    path = install(
        ["/opt/filo", "telegram"],
        tmp_path,
        platform="linux",
        home=tmp_path / "home",
        runner=runner,
    )
    assert isinstance(path, Path)

    assert "Environment=" not in path.read_text()


def test_service_rejects_control_characters_in_the_environment(tmp_path: Path) -> None:
    with pytest.raises(TelegramServiceError, match="control characters"):
        install(
            ["/opt/filo", "telegram"],
            tmp_path,
            environment={"FILO_LOCAL_BASE_URL": "http://rig.invalid/v1\nRestart=always"},
            platform="linux",
            home=tmp_path / "home",
            runner=FakeRunner(),
        )


@pytest.mark.parametrize(
    "secret_name",
    [
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "FILO_LOCAL_API_KEY",
        "TELEGRAM_BOT_TOKEN",
        "CUSTOM_SECRET",
        "DB_PASSWORD",
    ],
)
@pytest.mark.parametrize("platform", ["darwin", "linux", "win32"])
def test_service_rejects_secret_environment_variables(
    tmp_path: Path, secret_name: str, platform: str
) -> None:
    with pytest.raises(TelegramServiceError, match="Secrets cannot be written"):
        install(
            ["/opt/filo", "telegram"],
            tmp_path,
            environment={secret_name: "super-secret-value"},
            platform=platform,
            home=tmp_path / "home",
            runner=FakeRunner(),
        )


def test_service_rejects_invalid_environment_variable_names(tmp_path: Path) -> None:
    with pytest.raises(TelegramServiceError, match="not valid"):
        install(
            ["/opt/filo", "telegram"],
            tmp_path,
            environment={"BAD=NAME": "value"},
            platform="win32",
            home=tmp_path / "home",
            runner=FakeRunner(),
        )


def test_macos_reinstall_waits_for_launchd_to_release_the_label(tmp_path: Path) -> None:
    runner = FakeRunner()
    home = tmp_path / "home"
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    install(["/opt/filo", "telegram"], data_dir, platform="darwin", home=home, runner=runner)

    verbs = [command[1] for command in runner.commands if command[0] == "launchctl"]
    assert verbs == ["print", "bootout", "print", "bootstrap"]


def test_service_reports_native_manager_failure(tmp_path: Path) -> None:
    command = ["systemctl", "--user", "daemon-reload"]
    runner = FakeRunner({tuple(command): 1})

    with pytest.raises(TelegramServiceError, match="systemctl failed"):
        install(
            ["/opt/filo", "telegram"],
            tmp_path,
            platform="linux",
            home=tmp_path,
            runner=runner,
        )


def test_linux_service_rejects_control_characters_in_command(tmp_path: Path) -> None:
    with pytest.raises(TelegramServiceError, match="control characters"):
        install(
            ["/opt/filo", "--data-dir", "/tmp/data\n[Install]"],
            tmp_path,
            platform="linux",
            home=tmp_path,
            runner=FakeRunner(),
        )


def test_windows_task_xml_direct_exec_env_json_status_restart_and_uninstall(
    tmp_path: Path,
) -> None:
    runner = FakeRunner()
    data_dir = tmp_path / "data %TEMP% dir"
    data_dir.mkdir()
    legacy_launcher = data_dir / WINDOWS_LAUNCHER
    legacy_launcher.write_text("@echo off\r\n", encoding="utf-8")
    command = [
        r"C:\Program Files\Filo\filo.exe",
        "--data-dir",
        str(data_dir),
        "telegram",
    ]
    environment = {
        "FILO_LOCAL_BASE_URL": "http://rig.invalid:8080/v1",
        "OLLAMA_BASE_URL": "http://localhost:11434/v1",
        "PYTHONUNBUFFERED": "1",
        "EMPTY": "",
    }

    location = install(
        command,
        data_dir,
        environment=environment,
        platform="win32",
        runner=runner,
    )

    assert location == f"Task Scheduler: {WINDOWS_TASK}"
    # FakeRunner reports the task as running -> install stops it cleanly before /Create and /Run.
    end_idx = runner.commands.index(["schtasks.exe", "/End", "/TN", WINDOWS_TASK])
    create_idx = next(
        i for i, cmd in enumerate(runner.commands) if cmd[:3] == ["schtasks.exe", "/Create", "/XML"]
    )
    run_idx = runner.commands.index(["schtasks.exe", "/Run", "/TN", WINDOWS_TASK])
    assert end_idx < create_idx < run_idx
    assert runner.commands[create_idx][4:] == ["/TN", WINDOWS_TASK, "/F"]

    assert len(runner.captured_xml) == 1
    xml_path, xml_bytes = runner.captured_xml[0]
    assert not xml_path.exists()  # temporary XML removed in finally block
    assert xml_bytes.startswith(b"\xff\xfe")
    xml_text = xml_bytes.decode("utf-16")
    assert 'encoding="UTF-16"' in xml_text
    root = ET.fromstring(xml_text)

    assert root.findtext("t:Triggers/t:LogonTrigger/t:Enabled", namespaces=TASK_NS) == "true"
    assert (
        root.findtext("t:Principals/t:Principal/t:LogonType", namespaces=TASK_NS)
        == "InteractiveToken"
    )
    assert (
        root.findtext("t:Principals/t:Principal/t:RunLevel", namespaces=TASK_NS) == "LeastPrivilege"
    )
    assert root.findtext("t:Settings/t:ExecutionTimeLimit", namespaces=TASK_NS) == "PT0S"
    assert root.findtext("t:Settings/t:DisallowStartIfOnBatteries", namespaces=TASK_NS) == "false"
    assert root.findtext("t:Settings/t:StopIfGoingOnBatteries", namespaces=TASK_NS) == "false"
    assert root.findtext("t:Settings/t:MultipleInstancesPolicy", namespaces=TASK_NS) == "IgnoreNew"
    assert root.findtext("t:Settings/t:StartWhenAvailable", namespaces=TASK_NS) == "true"
    assert root.findtext("t:Settings/t:RestartOnFailure/t:Interval", namespaces=TASK_NS) == "PT1M"
    assert root.findtext("t:Settings/t:RestartOnFailure/t:Count", namespaces=TASK_NS) == "999"

    # Direct Exec of filo.exe without cmd.exe wrapper (no orphan python on /End or %VAR% expansion).
    assert not legacy_launcher.exists()
    assert root.findtext("t:Actions/t:Exec/t:Command", namespaces=TASK_NS) == command[0]
    expected_args = subprocess.list2cmdline([*command[1:], BACKGROUND_LOG_FLAG])
    assert root.findtext("t:Actions/t:Exec/t:Arguments", namespaces=TASK_NS) == expected_args
    assert root.findtext("t:Actions/t:Exec/t:WorkingDirectory", namespaces=TASK_NS) == str(data_dir)

    env_file = data_dir / WINDOWS_ENV_FILE
    assert env_file.exists()
    loaded_env = json.loads(env_file.read_text(encoding="utf-8"))
    assert loaded_env == {
        "FILO_LOCAL_BASE_URL": "http://rig.invalid:8080/v1",
        "OLLAMA_BASE_URL": "http://localhost:11434/v1",
        "PYTHONUNBUFFERED": "1",
    }
    assert "EMPTY" not in loaded_env
    if sys.platform != "win32":
        assert env_file.stat().st_mode & 0o777 == 0o600

    assert status(platform="win32", runner=runner).running is True

    restart(platform="win32", runner=runner)
    assert ["schtasks.exe", "/End", "/TN", WINDOWS_TASK] in runner.commands
    assert runner.commands[-1] == ["schtasks.exe", "/Run", "/TN", WINDOWS_TASK]

    # Drop a legacy launcher too to ensure uninstall cleans up both env JSON and legacy .cmd.
    legacy_launcher.write_text("@echo off\r\n", encoding="utf-8")
    assert uninstall(platform="win32", data_dir=data_dir, runner=runner) is True
    assert runner.commands[-1] == [
        "schtasks.exe",
        "/Delete",
        "/TN",
        WINDOWS_TASK,
        "/F",
    ]
    assert not env_file.exists()
    assert not legacy_launcher.exists()


def test_windows_install_skips_end_when_task_is_not_running(tmp_path: Path) -> None:
    status_command_prefix = ("powershell.exe", "-NoProfile", "-NonInteractive")

    class NotInstalledRunner(FakeRunner):
        def __call__(
            self, command: list[str], **kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            if tuple(command[:3]) == status_command_prefix:
                self.commands.append(command)
                return subprocess.CompletedProcess(command, 2, stdout="", stderr="")
            return super().__call__(command, **kwargs)

    runner = NotInstalledRunner()
    install([r"C:\filo.exe", "telegram"], tmp_path, platform="win32", runner=runner)

    assert ["schtasks.exe", "/End", "/TN", WINDOWS_TASK] not in runner.commands
    assert any(cmd[:3] == ["schtasks.exe", "/Create", "/XML"] for cmd in runner.commands)
    assert runner.commands[-1] == ["schtasks.exe", "/Run", "/TN", WINDOWS_TASK]
    assert not (tmp_path / WINDOWS_ENV_FILE).exists()


def test_windows_install_removes_temp_xml_when_schtasks_fails(tmp_path: Path) -> None:
    captured_paths: list[Path] = []

    def failing_runner(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        if command[:3] == ["schtasks.exe", "/Create", "/XML"]:
            captured_paths.append(Path(command[3]))
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="access denied")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    with pytest.raises(TelegramServiceError, match=r"schtasks\.exe failed"):
        install(["C:\\filo.exe", "telegram"], tmp_path, platform="win32", runner=failing_runner)

    assert len(captured_paths) == 1
    assert not captured_paths[0].exists()


def test_windows_service_rejects_double_quotes_in_executable_path(tmp_path: Path) -> None:
    with pytest.raises(TelegramServiceError, match="double quotes"):
        install(
            ['C:\\filo.exe"&calc', "telegram"],
            tmp_path,
            platform="win32",
            runner=FakeRunner(),
        )


@pytest.mark.parametrize(
    "bad_value",
    [
        "http://user:pass@rig.invalid:8080/v1",
        "https://token@rig.invalid/v1",
        "http://rig.invalid:8080/v1?key=secret",
        "http://rig.invalid:8080/v1?token=abc",
        "http://rig.invalid:8080/v1?api_key=xyz",
        "http://rig.invalid:8080/v1?foo=bar",
    ],
)
@pytest.mark.parametrize("platform", ["darwin", "linux", "win32"])
def test_service_rejects_url_credentials_and_query_strings_in_environment(
    tmp_path: Path, bad_value: str, platform: str
) -> None:
    with pytest.raises(TelegramServiceError, match="URL credentials and query parameters"):
        install(
            ["/opt/filo", "telegram"],
            tmp_path,
            environment={"FILO_LOCAL_BASE_URL": bad_value},
            platform=platform,
            home=tmp_path / "home",
            runner=FakeRunner(),
        )


@pytest.mark.skipif(sys.platform != "win32", reason="validates Windows direct exec args")
def test_windows_direct_exec_preserves_percent_vars_and_passes_background_log(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "dir %FILO_PROBE_VAR% spaces"
    runner = FakeRunner()
    install(
        [
            sys.executable,
            "-c",
            "import json, sys; print(json.dumps(sys.argv[1:]))",
            "--data-dir",
            str(data_dir),
        ],
        data_dir,
        environment={"FILO_LOCAL_BASE_URL": "http://rig.invalid:8080/v1"},
        platform="win32",
        runner=runner,
    )

    xml_text = runner.captured_xml[0][1].decode("utf-16")
    root = ET.fromstring(xml_text)
    exec_cmd = root.findtext("t:Actions/t:Exec/t:Command", namespaces=TASK_NS)
    exec_args = root.findtext("t:Actions/t:Exec/t:Arguments", namespaces=TASK_NS)
    assert exec_cmd == sys.executable
    assert exec_args is not None

    env = {**os.environ, "FILO_PROBE_VAR": "SHOULD_NOT_EXPAND"}
    result = subprocess.run(
        f'"{exec_cmd}" {exec_args}',
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0
    argv = json.loads(result.stdout)
    assert argv == ["--data-dir", str(data_dir), BACKGROUND_LOG_FLAG]
    assert "SHOULD_NOT_EXPAND" not in argv[1]


def test_windows_uninstall_reports_missing_task(tmp_path: Path) -> None:
    status_command_prefix = ("powershell.exe", "-NoProfile", "-NonInteractive")

    class MissingTaskRunner(FakeRunner):
        def __call__(
            self, command: list[str], **kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            if tuple(command[:3]) == status_command_prefix:
                self.commands.append(command)
                return subprocess.CompletedProcess(command, 2, stdout="", stderr="")
            return super().__call__(command, **kwargs)

    runner = MissingTaskRunner()
    orphaned_launcher = tmp_path / WINDOWS_LAUNCHER
    orphaned_launcher.write_text("@echo off\r\n", encoding="utf-8")
    orphaned_env = tmp_path / WINDOWS_ENV_FILE
    orphaned_env.write_text("{}\n", encoding="utf-8")

    assert uninstall(platform="win32", data_dir=tmp_path, runner=runner) is False
    assert all("/Delete" not in command for command in runner.commands)
    assert not orphaned_launcher.exists()
    assert not orphaned_env.exists()


def test_macos_status_reports_a_loaded_but_crashing_job_as_not_running(tmp_path: Path) -> None:
    def runner(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        output = "gui/501/x = {\n\tstate = not running\n\truns = 14\n}\n"
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    assert status(platform="darwin", home=tmp_path, runner=runner).running is False


def test_a_leftover_therapist_listener_is_found(tmp_path: Path) -> None:
    assert legacy_definition(platform="darwin", home=tmp_path) is None
    plist = tmp_path / "Library" / "LaunchAgents" / LEGACY_LAUNCHD_PLIST
    plist.parent.mkdir(parents=True)
    plist.write_text("<plist/>")
    assert legacy_definition(platform="darwin", home=tmp_path) == plist

    unit = tmp_path / ".config" / "systemd" / "user" / LEGACY_SYSTEMD_UNIT
    unit.parent.mkdir(parents=True)
    unit.write_text("[Unit]")
    assert legacy_definition(platform="linux", home=tmp_path) == unit

    query_cmd = ("schtasks.exe", "/Query", "/TN", LEGACY_WINDOWS_TASK)
    present_runner = FakeRunner({query_cmd: 0})
    absent_runner = FakeRunner({query_cmd: 1})

    assert (
        legacy_definition(platform="win32", home=tmp_path, runner=present_runner)
        == f"Task Scheduler: {LEGACY_WINDOWS_TASK}"
    )
    assert present_runner.commands == [list(query_cmd)]
    assert legacy_definition(platform="win32", home=tmp_path, runner=absent_runner) is None

    def missing_schtasks(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("schtasks.exe not found")

    assert legacy_definition(platform="win32", home=tmp_path, runner=missing_schtasks) is None


def test_linux_linger_status() -> None:
    yes_runner = FakeRunner(
        stdout_by_command={("loginctl", "show-user", "alice", "-p", "Linger", "--value"): "yes\n"}
    )
    no_runner = FakeRunner(
        stdout_by_command={("loginctl", "show-user", "alice", "-p", "Linger", "--value"): "no\n"}
    )
    fail_runner = FakeRunner(
        responses={("loginctl", "show-user", "alice", "-p", "Linger", "--value"): 1}
    )
    weird_runner = FakeRunner(
        stdout_by_command={("loginctl", "show-user", "alice", "-p", "Linger", "--value"): "maybe\n"}
    )

    def missing_loginctl(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("loginctl not found")

    assert linux_linger_status(platform="linux", runner=yes_runner, user="alice") is True
    assert yes_runner.commands == [["loginctl", "show-user", "alice", "-p", "Linger", "--value"]]
    assert linux_linger_status(platform="linux", runner=no_runner, user="alice") is False
    assert linux_linger_status(platform="linux", runner=fail_runner, user="alice") is None
    assert linux_linger_status(platform="linux", runner=weird_runner, user="alice") is None
    assert linux_linger_status(platform="linux", runner=missing_loginctl, user="alice") is None

    unused_runner = FakeRunner()
    assert linux_linger_status(platform="darwin", runner=unused_runner, user="alice") is None
    assert linux_linger_status(platform="win32", runner=unused_runner, user="alice") is None
    assert unused_runner.commands == []


def test_atomic_write_syncs_restricts_before_replace_and_cleans_up_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from filo._fs import restrict_owner_only as real_restrict

    events: list[str] = []
    real_fsync = os.fsync
    real_replace = os.replace

    def tracked_fsync(fd: int) -> None:
        events.append("fsync")
        real_fsync(fd)

    def tracked_restrict(path: Path, *, is_dir: bool = False) -> None:
        events.append("restrict_owner_only")
        real_restrict(path, is_dir=is_dir)

    def tracked_replace(src: os.PathLike[str] | str, dst: os.PathLike[str] | str) -> None:
        events.append("replace")
        real_replace(src, dst)

    monkeypatch.setattr("filo.telegram_service.os.fsync", tracked_fsync)
    monkeypatch.setattr("filo.telegram_service.restrict_owner_only", tracked_restrict)
    monkeypatch.setattr("filo.telegram_service.os.replace", tracked_replace)

    target = tmp_path / "unit.service"
    _atomic_write(target, b"hello")

    assert target.read_bytes() == b"hello"
    assert events == ["fsync", "restrict_owner_only", "replace"]

    def failing_replace(src: os.PathLike[str] | str, dst: os.PathLike[str] | str) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr("filo.telegram_service.os.replace", failing_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        _atomic_write(target, b"updated")

    assert target.read_bytes() == b"hello"
    assert list(tmp_path.iterdir()) == [target]
