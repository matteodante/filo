"""Owner-only filesystem permissions and crash-safe atomic file writes."""

from __future__ import annotations

import os
import sys
import tempfile
from contextlib import suppress
from pathlib import Path

# Protected owner-only NTFS DACL: disables inheritance (P) and grants Full Access (FA) only to
# Owner Rights (OW, S-1-3-4) and LocalSystem (SY, S-1-5-18), with object/container inheritance
# flags for directories. SIDs are locale-independent across all Windows editions.
_WIN_OWNER_ONLY_SDDL = "D:P(A;OICI;FA;;;OW)(A;OICI;FA;;;SY)"
_SDDL_REVISION_1 = 1
_SE_FILE_OBJECT = 1
_DACL_SECURITY_INFORMATION = 0x00000004
_PROTECTED_DACL_SECURITY_INFORMATION = 0x80000000
_WIN_ERROR_FILE_NOT_FOUND = 2
_WIN_ERROR_PATH_NOT_FOUND = 3


def _win_long_path(path: Path) -> str:
    resolved = str(path.resolve())
    if len(resolved) < 248 or resolved.startswith("\\\\?\\"):
        return resolved
    if resolved.startswith("\\\\"):
        return "\\\\?\\UNC\\" + resolved[2:]
    return "\\\\?\\" + resolved


def _restrict_windows_ntfs(path: Path) -> None:
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    if not path.exists():
        raise FileNotFoundError(str(path))
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    convert_sddl = advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW
    convert_sddl.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(wintypes.ULONG),
    ]
    convert_sddl.restype = wintypes.BOOL

    get_dacl = advapi32.GetSecurityDescriptorDacl
    get_dacl.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.BOOL),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(wintypes.BOOL),
    ]
    get_dacl.restype = wintypes.BOOL

    set_security = advapi32.SetNamedSecurityInfoW
    set_security.argtypes = [
        wintypes.LPWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    set_security.restype = wintypes.DWORD

    local_free = kernel32.LocalFree
    local_free.argtypes = [ctypes.c_void_p]
    local_free.restype = ctypes.c_void_p

    security_descriptor = ctypes.c_void_p()
    if not convert_sddl(
        _WIN_OWNER_ONLY_SDDL, _SDDL_REVISION_1, ctypes.byref(security_descriptor), None
    ):
        return
    try:
        dacl_present = wintypes.BOOL()
        dacl = ctypes.c_void_p()
        dacl_defaulted = wintypes.BOOL()
        if (
            not get_dacl(
                security_descriptor,
                ctypes.byref(dacl_present),
                ctypes.byref(dacl),
                ctypes.byref(dacl_defaulted),
            )
            or not dacl_present.value
        ):
            return
        result = int(
            set_security(
                _win_long_path(path),
                _SE_FILE_OBJECT,
                _DACL_SECURITY_INFORMATION | _PROTECTED_DACL_SECURITY_INFORMATION,
                None,
                None,
                dacl,
                None,
            )
        )
        if result in {_WIN_ERROR_FILE_NOT_FOUND, _WIN_ERROR_PATH_NOT_FOUND}:
            raise FileNotFoundError(str(path))
        # Any other non-zero return (e.g. FAT32/ExFAT/network share without NTFS ACL support)
        # falls back gracefully without crashing.
    finally:
        local_free(security_descriptor)


def restrict_owner_only(path: Path, *, is_dir: bool = False) -> None:
    """Restrict ``path`` to the local owner (0o700/0o600 POSIX, protected NTFS DACL Windows)."""
    if sys.platform == "win32":
        try:
            _restrict_windows_ntfs(path)
        except FileNotFoundError:
            raise
        except OSError:
            return
    else:
        os.chmod(path, 0o700 if is_dir else 0o600)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` atomically with owner-only permissions and fsync."""
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            restrict_owner_only(tmp_path)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        restrict_owner_only(tmp_path)
        os.replace(tmp_path, path)
        tmp_path = None
        restrict_owner_only(path)
    finally:
        if tmp_path is not None:
            with suppress(OSError):
                tmp_path.unlink(missing_ok=True)


def atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    """Write ``text`` to ``path`` atomically with owner-only permissions and fsync."""
    atomic_write_bytes(path, text.encode(encoding))
