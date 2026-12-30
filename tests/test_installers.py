import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_macos_setup_runs_inside_a_fresh_pseudoterminal() -> None:
    installer = (ROOT / "install.sh").read_text()

    assert 'Darwin) script -q -e /dev/null "$FILO" setup </dev/tty ;;' in installer


def test_release_version_is_synchronized_across_installers() -> None:
    with (ROOT / "pyproject.toml").open("rb") as project_file:
        version = tomllib.load(project_file)["project"]["version"]

    assert f'FILO_VERSION="v{version}"' in (ROOT / "install.sh").read_text()
    assert f'$FiloVersion = "v{version}"' in (ROOT / "install.ps1").read_text()
    assert f'__version__ = "{version}"' in (ROOT / "src/filo/__init__.py").read_text()


def test_staged_installers_keep_the_published_channel_available() -> None:
    sh = (ROOT / "install.sh").read_text()
    ps1 = (ROOT / "install.ps1").read_text()
    assert 'if [ "${FILO_INSTALL_CANDIDATE:-}" = "1" ]; then' in sh
    assert 'if ($env:FILO_INSTALL_CANDIDATE -eq "1") {' in ps1
    assert re.findall(r'^\s*FILO_VERSION="([^"]+)"', sh, re.M) == ["v0.5.0", "v0.4.0"]
    assert re.findall(r'^\s*\$FiloVersion = "([^"]+)"', ps1, re.M) == ["v0.5.0", "v0.4.0"]


def test_uv_version_and_digests_are_synchronized_across_installers_ci_and_notices() -> None:
    sh = (ROOT / "install.sh").read_text()
    ps1 = (ROOT / "install.ps1").read_text()
    ci = (ROOT / ".github/workflows/ci.yml").read_text()
    rc = (ROOT / ".github/workflows/release-candidate.yml").read_text()
    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text()

    version_match = re.search(r'^UV_VERSION="([^"]+)"', sh, re.M)
    checksums_match = re.search(r'^UV_CHECKSUMS_SHA256="([0-9a-f]{64})"', sh, re.M)
    license_url_match = re.search(r'^UV_LICENSE_URL="([^"]+)"', sh, re.M)
    license_sha_match = re.search(r'^UV_LICENSE_SHA256="([0-9a-f]{64})"', sh, re.M)
    assert version_match and checksums_match and license_url_match and license_sha_match

    uv_version = version_match.group(1)
    assert f'$UvVersion = "{uv_version}"' in ps1
    assert f'$UvChecksumsSha256 = "{checksums_match.group(1)}"' in ps1
    assert f'$UvLicenseUrl = "{license_url_match.group(1)}"' in ps1
    assert f'$UvLicenseSha256 = "{license_sha_match.group(1)}"' in ps1
    assert f'version: "{uv_version}"' in ci
    assert f'version: "{uv_version}"' in rc
    assert f"uv {uv_version}" in notices
    assert f"https://github.com/astral-sh/uv/tree/{uv_version}" in notices


def test_installers_replace_an_existing_tool_during_update() -> None:
    assert "tool install --force --python 3.12" in (ROOT / "install.sh").read_text()
    assert "tool install --force --python 3.12" in (ROOT / "install.ps1").read_text()


def test_torch_constraints_filter_unpins_only_darwin() -> None:
    sh = (ROOT / "install.sh").read_text()
    ps1 = (ROOT / "install.ps1").read_text()
    ci = (ROOT / ".github/workflows/ci.yml").read_text()

    for content in (sh, ps1, ci):
        assert "^torch==.*sys_platform == 'darwin'" in content
        assert "sys_platform != 'linux'" not in content
    assert "--torch-backend cpu" in ps1
