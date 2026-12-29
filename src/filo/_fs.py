"""Owner-only filesystem permissions and crash-safe atomic file writes."""

from __future__ import annotations

import os
import re
import stat
import sys
import tempfile
from contextlib import suppress
from pathlib import Path

# Fallback protected owner-only NTFS DACL when token user SID lookup fails: disables inheritance
# (P) and grants Full Access (FA) only to Owner Rights (OW, S-1-3-4) and LocalSystem (SY,
# S-1-5-18), with object/container inheritance flags for directories.
_WIN_FALLBACK_OWNER_SDDL = "D:P(A;OICI;FA;;;OW)(A;OICI;FA;;;SY)"
_SDDL_REVISION_1 = 1
_SE_FILE_OBJECT = 1
_DACL_SECURITY_INFORMATION = 0x00000004
_PROTECTED_DACL_SECURITY_INFORMATION = 0x80000000
_TOKEN_QUERY = 0x0008
_TOKEN_USER = 1
_WIN_ERROR_FILE_NOT_FOUND = 2
_WIN_ERROR_PATH_NOT_FOUND = 3
_SID_PATTERN = re.compile(r"^S-1-[0-9-]+$")
_SDDL_DACL_HEADER = re.compile(r"^D:((?:P|AI|AR)*)(.*)$")
_SDDL_ACE_BLOCK = re.compile(r"\(([^()]*)\)")
_WIN_SYSTEM_SIDS = frozenset({"SY", "S-1-5-18"})
_WIN_OWNER_RIGHTS_SIDS = frozenset({"OW", "S-1-3-4"})


def _win_long_path(path: Path) -> str:
    resolved = str(path.resolve())
    if len(resolved) < 248 or resolved.startswith("\\\\?\\"):
        return resolved
    if resolved.startswith("\\\\"):
        return "\\\\?\\UNC\\" + resolved[2:]
    return "\\\\?\\" + resolved


def _owner_sids_for_user(user_sid: str | None) -> frozenset[str]:
    sids = set(_WIN_OWNER_RIGHTS_SIDS)
    if user_sid:
        upper = user_sid.upper()
        sids.add(upper)
        if upper == "S-1-5-18":
            sids.add("SY")
        elif upper.endswith("-500"):
            # Built-in local Administrator RID is abbreviated as LA in SDDL output.
            sids.add("LA")
        elif upper.endswith("-501"):
            sids.add("LG")
    return frozenset(sids)


def _sddl_is_owner_only(sddl: str, *, user_sid: str | None = None) -> bool:
    """Verify an SDDL DACL string blocks inheritance (P) and grants access only to owner/SYSTEM."""
    match = _SDDL_DACL_HEADER.fullmatch(sddl.strip())
    if match is None:
        return False
    flags, body = match.groups()
    if "P" not in flags or not body:
        return False
    owner_sids = _owner_sids_for_user(user_sid)
    allowed_sids = owner_sids | _WIN_SYSTEM_SIDS
    pos = 0
    saw_owner_allow = False
    for ace_match in _SDDL_ACE_BLOCK.finditer(body):
        if ace_match.start() != pos:
            return False
        pos = ace_match.end()
        parts = ace_match.group(1).split(";")
        if len(parts) != 6:
            return False
        ace_type, ace_flags, _rights, _obj_guid, _inherit_guid, trustee = parts
        if "ID" in ace_flags:
            return False
        if ace_type.upper() != "A":
            return False
        sid = trustee.upper()
        if sid not in allowed_sids:
            return False
        if sid in owner_sids:
            saw_owner_allow = True
    return pos == len(body) and saw_owner_allow


def _current_user_sid() -> str | None:
    """Return the current process token user's SID string (e.g. ``S-1-5-21-...``) on Windows."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class _SidAndAttributes(ctypes.Structure):
        _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", wintypes.DWORD)]

    class _TokenUser(ctypes.Structure):
        _fields_ = [("User", _SidAndAttributes)]

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    get_current_process = kernel32.GetCurrentProcess
    get_current_process.argtypes = []
    get_current_process.restype = wintypes.HANDLE

    open_process_token = advapi32.OpenProcessToken
    open_process_token.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    open_process_token.restype = wintypes.BOOL

    get_token_info = advapi32.GetTokenInformation
    get_token_info.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    get_token_info.restype = wintypes.BOOL

    convert_sid = advapi32.ConvertSidToStringSidW
    convert_sid.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    convert_sid.restype = wintypes.BOOL

    close_handle = kernel32.CloseHandle
    close_handle.argtypes = [wintypes.HANDLE]
    close_handle.restype = wintypes.BOOL

    local_free = kernel32.LocalFree
    local_free.argtypes = [ctypes.c_void_p]
    local_free.restype = ctypes.c_void_p

    token = wintypes.HANDLE()
    if not open_process_token(get_current_process(), _TOKEN_QUERY, ctypes.byref(token)):
        return None
    try:
        needed = wintypes.DWORD(0)
        get_token_info(token, _TOKEN_USER, None, 0, ctypes.byref(needed))
        if needed.value == 0:
            return None
        buffer = ctypes.create_string_buffer(needed.value)
        if not get_token_info(token, _TOKEN_USER, buffer, needed.value, ctypes.byref(needed)):
            return None
        token_user = ctypes.cast(buffer, ctypes.POINTER(_TokenUser)).contents
        if not token_user.User.Sid:
            return None
        sid_ptr = ctypes.c_void_p()
        if not convert_sid(token_user.User.Sid, ctypes.byref(sid_ptr)) or not sid_ptr.value:
            return None
        try:
            sid = ctypes.wstring_at(sid_ptr.value)
        finally:
            local_free(sid_ptr)
        return sid if _SID_PATTERN.fullmatch(sid) else None
    finally:
        close_handle(token)


def _win_owner_only_sddl() -> str:
    user_sid = _current_user_sid()
    if user_sid:
        return f"D:P(A;OICI;FA;;;{user_sid})(A;OICI;FA;;;SY)"
    return _WIN_FALLBACK_OWNER_SDDL


def _restrict_windows_ntfs(path: Path) -> bool:
    if sys.platform != "win32":
        return False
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

    sddl = _win_owner_only_sddl()
    security_descriptor = ctypes.c_void_p()
    if not convert_sddl(sddl, _SDDL_REVISION_1, ctypes.byref(security_descriptor), None):
        return False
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
            return False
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
        # Any other non-zero return (e.g. FAT32/exFAT/network share/access denied) reports
        # False without crashing on unsupported filesystems.
        return result == 0
    finally:
        local_free(security_descriptor)


def _is_windows_owner_only(path: Path) -> bool | None:
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    get_security = advapi32.GetNamedSecurityInfoW
    get_security.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    get_security.restype = wintypes.DWORD

    sd_to_sddl = advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW
    sd_to_sddl.argtypes = [
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(wintypes.ULONG),
    ]
    sd_to_sddl.restype = wintypes.BOOL

    local_free = kernel32.LocalFree
    local_free.argtypes = [ctypes.c_void_p]
    local_free.restype = ctypes.c_void_p

    security_descriptor = ctypes.c_void_p()
    result = int(
        get_security(
            _win_long_path(path),
            _SE_FILE_OBJECT,
            _DACL_SECURITY_INFORMATION,
            None,
            None,
            None,
            None,
            ctypes.byref(security_descriptor),
        )
    )
    if result != 0 or not security_descriptor.value:
        return None
    try:
        sddl_ptr = ctypes.c_void_p()
        if (
            not sd_to_sddl(
                security_descriptor,
                _SDDL_REVISION_1,
                _DACL_SECURITY_INFORMATION,
                ctypes.byref(sddl_ptr),
                None,
            )
            or not sddl_ptr.value
        ):
            return None
        try:
            sddl = ctypes.wstring_at(sddl_ptr.value)
        finally:
            local_free(sddl_ptr)
    finally:
        local_free(security_descriptor)
    return _sddl_is_owner_only(sddl, user_sid=_current_user_sid())


def restrict_owner_only(path: Path, *, is_dir: bool = False) -> bool:
    """Restrict ``path`` to the local owner (0o700/0o600 POSIX, protected NTFS DACL Windows).

    Returns ``True`` when owner-only permissions were applied, or ``False`` when the filesystem
    does not support ACLs/modes or access was denied (never crashing on unsupported filesystems).
    """
    if sys.platform == "win32":
        try:
            return _restrict_windows_ntfs(path)
        except FileNotFoundError:
            raise
        except OSError:
            return False
    try:
        os.chmod(path, 0o700 if is_dir else 0o600)
    except FileNotFoundError:
        raise
    except OSError:
        return False
    return True


def is_owner_only(path: Path) -> bool | None:
    """Return whether ``path`` currently has owner-only permissions, or ``None`` if unverifiable."""
    if sys.platform == "win32":
        try:
            return _is_windows_owner_only(path)
        except OSError:
            return None
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
    except OSError:
        return None
    return (mode & 0o077) == 0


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
