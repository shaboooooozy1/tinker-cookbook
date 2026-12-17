"""Tests for the download function, with the Tinker SDK and HTTP mocked."""

from __future__ import annotations

import ctypes
import errno
import http.client
import http.server
import inspect
import io
import json
import logging
import os
import re
import stat
import struct
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import zlib
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import FrameType
from typing import Any
from unittest.mock import MagicMock, call, patch

import pytest
import tinker

from tinker_cookbook.exceptions import WeightsDownloadError
from tinker_cookbook.weights import _download
from tinker_cookbook.weights._download import (
    _content_length,
    _Dir,
    _download_file,
    _HttpOnlyRedirectHandler,
    _identity,
    _is_link,
    _is_staging_name,
    _NotTheNewDirectory,
    _open_url,
    _others_can_change,
    _Staged,
    _write_manifest,
    download,
)

EXTERNAL_PATH = "tinker://run-1/external_weights/my-export"
SAMPLER_PATH = "tinker://run-1/sampler_weights/final"
EXPORT_PATH = "tinker://run-2/external_weights/download"


@pytest.fixture(autouse=True, params=[True, False], ids=["dir-fd", "paths"])
def file_ops_mode(request: pytest.FixtureRequest) -> Iterator[bool]:
    """Run every test with descriptor-relative file operations and with the path fallback."""
    if request.param and not _download._FD_OPS:
        pytest.skip("descriptor-relative file operations are not supported here")
    with patch.object(_download, "_FD_OPS", request.param):
        yield request.param


class _FakeHTTPResponse:
    def __init__(
        self,
        body: bytes,
        content_length: int | None,
        on_read: Callable[[], None] | None = None,
    ):
        self._body = body
        self._on_read = on_read
        self.headers = http.client.HTTPMessage()
        if content_length is not None:
            self.headers["Content-Length"] = str(content_length)

    def read1(self, size: int) -> bytes:
        if self._on_read is not None:
            self._on_read()
        chunk, self._body = self._body[:size], self._body[size:]
        return chunk

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class _TricklingHTTPResponse(_FakeHTTPResponse):
    """A body that arrives a byte at a time, *on_read* running as each byte arrives.

    As in http.client, read(size) waits until *size* bytes have arrived (or the body has
    ended), while read1(size) returns as soon as any have.
    """

    def read(self, size: int) -> bytes:
        received = b""
        while len(received) < size and (byte := self.read1(1)):
            received += byte
        return received

    def read1(self, size: int) -> bytes:
        return super().read1(min(size, 1))


def _urls_response(
    urls: dict[str, str], expires_in: timedelta = timedelta(hours=1)
) -> tinker.types.ExternalWeightsUrlsResponse:
    return tinker.types.ExternalWeightsUrlsResponse(
        urls=urls, expires=datetime.now(UTC) + expires_in
    )


def _future(value: object) -> MagicMock:
    future = MagicMock()
    future.result.return_value = value
    return future


def _clients(
    *urls_responses: tinker.types.ExternalWeightsUrlsResponse,
) -> tuple[MagicMock, MagicMock, MagicMock]:
    """ServiceClient, RestClient and TrainingClient mocks; URL responses are returned in order."""
    rest_client = MagicMock()
    rest_client.get_external_weights_urls.side_effect = [_future(r) for r in urls_responses]
    rest_client.set_checkpoint_ttl_from_tinker_path.return_value = _future(None)
    rest_client.delete_checkpoint_from_tinker_path.return_value = _future(None)

    training_client = MagicMock()
    export = MagicMock()
    export.path = EXPORT_PATH
    training_client.save_weights_external.return_value = _future(export)

    service_client = MagicMock()
    service_client.create_rest_client.return_value = rest_client
    service_client.create_training_client_from_state.return_value = _future(training_client)
    service_client.close.return_value = _future(None)
    return service_client, rest_client, training_client


@contextmanager
def _patched(
    service_client: MagicMock,
    bodies: dict[str, bytes],
    *,
    truncate_to: int | None = None,
    on_read: Callable[[], None] | None = None,
    response: type[_FakeHTTPResponse] = _FakeHTTPResponse,
) -> Iterator[MagicMock]:
    """Patch the ServiceClient constructor and URL opening; yields the opener mock."""

    def fake_open_url(url: str) -> _FakeHTTPResponse:
        body = bodies[url]
        sent = body if truncate_to is None else body[:truncate_to]
        return response(sent, content_length=len(body), on_read=on_read)

    with (
        patch(
            "tinker_cookbook.weights._download.tinker.ServiceClient",
            return_value=service_client,
        ),
        patch(
            "tinker_cookbook.weights._download._open_url",
            side_effect=fake_open_url,
        ) as urlopen,
    ):
        yield urlopen


@contextmanager
def _shared_staging(
    output_dir: Path,
    mode: int = 0o770,
    *,
    staging_mode: int = 0o770,
    staging_group: int | None = None,
) -> Iterator[None]:
    """Staging that keeps *staging_mode*, writable by others (a filesystem with fixed modes).

    *output_dir* is given the current user's group and *mode*: by default, it is
    writable by that group, as the staging directory is, and as every directory is on
    such a filesystem. That also clears a setgid bit it inherited, which would decide
    the group of the files, and which a chmod by a user not in that group clears from
    the staging directory. The staging directory gets the current user's group (in a
    directory that is not setgid), or *staging_group*.
    """
    if hasattr(os, "chown"):
        os.chown(output_dir, -1, os.getegid())
    output_dir.chmod(mode)
    real_mkdir = _Dir._mkdir

    def mkdir(self: _Dir, name: str, mode: int) -> None:
        real_mkdir(self, name, mode)
        if name.endswith(".download"):
            os.chmod(self.path / name, staging_mode)
            if staging_group is not None:
                _give_group(self.path / name, staging_group)

    with (
        patch.object(_Dir, "_mkdir", mkdir),
        # os.fchmod exists on Windows only from Python 3.13.
        patch.object(os, "fchmod", lambda fd, mode: None, create=True),
    ):
        yield


def _restat(values: list[int | float], found: os.stat_result) -> os.stat_result:
    """*values* (the 10 integer fields) as a stat result keeping *found*'s other fields:
    os.stat_result(values) alone sets st_mtime_ns and the rest to None."""
    extra = {
        name: getattr(found, name)
        for name in dir(found)
        if name.startswith("st_")
        and name not in ("st_mode", "st_ino", "st_dev", "st_nlink", "st_uid", "st_gid", "st_size")
    }
    return os.stat_result(values, extra)


def _resembling(
    found: os.stat_result, original: os.stat_result, *, dev: int = 0, uid: int = 0
) -> os.stat_result:
    """*found* with the inode number, device and owner of *original*, plus *dev* and *uid*."""
    values = list(found)
    values[1] = original.st_ino
    values[2] = original.st_dev + dev
    values[4] = original.st_uid + uid
    return _restat(values, found)


# A POSIX default ACL (system.posix_acl_default, version 2) that lets uid 4242 in.
_UNDEFINED_ID = 0xFFFFFFFF
_TEAM_ACL = struct.pack("<I", 2) + b"".join(
    struct.pack("<HHI", tag, perm, uid)
    for tag, perm, uid in [
        (0x01, 7, _UNDEFINED_ID),  # user::rwx
        (0x02, 7, 4242),  # user:4242:rwx
        (0x04, 0, _UNDEFINED_ID),  # group::---
        (0x10, 7, _UNDEFINED_ID),  # mask::rwx
        (0x20, 0, _UNDEFINED_ID),  # other::---
    ]
)


def _set_default_acl(path: Path, acl: bytes) -> None:
    setxattr = getattr(os, "setxattr", None)
    if setxattr is None:
        pytest.skip("no extended attributes here")
    try:
        setxattr(path, "system.posix_acl_default", acl)
    except OSError as e:
        pytest.skip(f"no POSIX ACLs here: {e}")


def _other_group(path: Path) -> int:
    """A group other than *path*'s that the current user can give its own directories."""
    current = path.stat().st_gid
    if not hasattr(os, "chown"):
        pytest.skip("no POSIX groups here")
    if os.geteuid() == 0:
        return current + 1
    groups = [group for group in os.getgroups() if group != current]
    if not groups:
        pytest.skip("needs a second group")
    return groups[0]


# Descriptors above this are not looked at: a test opens far fewer.
_MAX_DESCRIPTOR = 4096


def _descriptors() -> list[tuple[int, os.stat_result]]:
    """Each descriptor this process has, with what it is open on.

    Found by trying each number rather than by listing /dev/fd, which needs /proc on
    Linux (and fdescfs on FreeBSD) to list them all.
    """
    found: list[tuple[int, os.stat_result]] = []
    for fd in range(_MAX_DESCRIPTOR):
        with suppress(OSError):
            found.append((fd, os.fstat(fd)))
    return found


def _open_directories() -> set[tuple[int, int] | None]:
    """(st_dev, st_ino) of each directory this process has a descriptor for."""
    return {_identity(st) for _, st in _descriptors() if stat.S_ISDIR(st.st_mode)}


def _directory_descriptors() -> dict[tuple[int, int] | None, int]:
    """How many descriptors this process has for each directory, by (st_dev, st_ino)."""
    counts: dict[tuple[int, int] | None, int] = {}
    for _, st in _descriptors():
        if stat.S_ISDIR(st.st_mode):
            counts[_identity(st)] = counts.get(_identity(st), 0) + 1
    return counts


def _not_our_group() -> int:
    """A group other than the current user's own that it can give its own directories."""
    if not hasattr(os, "chown"):
        pytest.skip("no POSIX groups here")
    if os.geteuid() == 0:
        return os.getegid() + 1
    groups = [group for group in os.getgroups() if group != os.getegid()]
    if not groups:
        pytest.skip("needs a second group")
    return groups[0]


def _give_group(path: Path, group: int) -> None:
    try:
        os.chown(path, -1, group)
    except OSError as e:
        # EINVAL: the group is not mapped in this user namespace.
        if e.errno not in (errno.EINVAL, errno.EPERM):
            raise
        pytest.skip("cannot give a directory another group here")


# The flags of an entry of a macOS ACL (sys/acl.h, sys/kauth.h).
_INHERITED, _FILE_INHERIT, _DIRECTORY_INHERIT, _LIMIT_INHERIT, _ONLY_INHERIT = (
    1 << 4,
    1 << 5,
    1 << 6,
    1 << 7,
    1 << 8,
)
# A user other than the current one, in neither its group nor the output dir's.
_OTHER_UID = 4242


class _MacAcls:
    """Extended ACLs as macOS keeps them, by (st_dev, st_ino), and the functions of its C
    library (Libc's posix1e/acl_*.c) that read and change them, as ctypes returns them.

    Entries are (uid, "allow" or "deny", rights, flags). As the kernel does
    (bsd/kern/kern_authorization.c), a directory or file made in a directory with an ACL
    inherits the entries that inherit to it, with only_inherit cleared and inherited set
    (and the inheritance flags cleared from those limit_inherit and any a file gets), and
    has no ACL if none do; and an inherit-only entry is skipped when access is decided,
    before the mode is. acl_get_fd_np returns a copy, or NULL with ENOENT where there is
    none; a flagset is the entry's own flags (acl_get_flagset_np points into it); and
    acl_set_fd_np fails with *refuse*, if given (a filesystem that does not store it).
    """

    def __init__(self, refuse: int | None = None):
        self.acls: dict[tuple[int, int] | None, list[tuple[int, str, frozenset[str], int]]] = {}
        self.refuse = refuse
        # acl_t handles not yet freed, and every handle to an acl_t, entry or flagset.
        self.live: set[int] = set()
        self._objects: dict[int, Any] = {}
        # Run as the download first reads an ACL.
        self.on_read: Callable[[], None] | None = None

    def _new(self, obj: Any) -> int:
        handle = 0x1000 + 8 * len(self._objects)
        self._objects[handle] = obj
        return handle

    def _get(self, pointer: Any) -> Any:
        return self._objects[getattr(pointer, "value", pointer)]

    def acl_get_fd_np(self, fd: int, acl_type: int) -> int | None:
        if self.on_read is not None:
            on_read, self.on_read = self.on_read, None
            on_read()
        if acl_type != 0x100:  # ACL_TYPE_EXTENDED
            ctypes.set_errno(errno.EINVAL)
            return None
        try:
            entries = self.acls.get(_identity(os.fstat(fd)))
        except OSError as e:
            ctypes.set_errno(e.errno or 0)
            return None
        if entries is None:
            ctypes.set_errno(errno.ENOENT)
            return None
        handle = self._new({"entries": [list(entry) for entry in entries], "last": -1})
        self.live.add(handle)
        return handle

    def acl_get_entry(self, acl: Any, entry_id: int, entry_p: Any) -> int:
        found = self._get(acl)
        index = {0: 0, -1: found["last"] + 1, -2: len(found["entries"]) - 1}.get(entry_id, entry_id)
        if not 0 <= index < len(found["entries"]):
            ctypes.set_errno(errno.EINVAL)
            return -1
        found["last"] = index
        entry_p.contents.value = self._new(found["entries"][index])
        return 0

    def acl_get_flagset_np(self, obj: Any, flagset_p: Any) -> int:
        flagset_p.contents.value = self._new(self._get(obj))
        return 0

    def acl_get_flag_np(self, flagset: Any, flag: int) -> int:
        return 1 if self._get(flagset)[3] & flag else 0

    def acl_add_flag_np(self, flagset: Any, flag: int) -> int:
        self._get(flagset)[3] |= flag
        return 0

    def acl_set_flagset_np(self, obj: Any, flagset: Any) -> int:
        self._get(obj)[3] = self._get(flagset)[3]
        return 0

    def acl_set_fd_np(self, fd: int, acl: Any, acl_type: int) -> int:
        if self.refuse is not None:
            ctypes.set_errno(self.refuse)
            return -1
        entries = self._get(acl)["entries"]
        self.acls[_identity(os.fstat(fd))] = [tuple(entry) for entry in entries]
        return 0

    def acl_free(self, obj: Any) -> int:
        self.live.discard(getattr(obj, "value", obj))
        return 0

    def inherit(self, parent: os.stat_result, made: os.stat_result) -> None:
        isdir = stat.S_ISDIR(made.st_mode)
        entries = []
        for uid, kind, rights, flags in self.acls.get(_identity(parent), []):
            if flags & (_DIRECTORY_INHERIT if isdir else _FILE_INHERIT):
                flags = (flags | _INHERITED) & ~_ONLY_INHERIT
                if flags & _LIMIT_INHERIT or not isdir:
                    flags &= ~(_FILE_INHERIT | _DIRECTORY_INHERIT | _LIMIT_INHERIT)
                entries.append((uid, kind, rights, flags))
        if entries:
            self.acls[_identity(made)] = entries
        else:
            # The filesystem can give it the inode number of one removed, whose ACL it
            # does not get.
            self.acls.pop(_identity(made), None)

    def lets(self, path: Path, uid: int, *rights: str) -> bool:
        """Whether *uid*, neither the owner of *path* nor in its group, may do all of
        *rights* (list, search, add_file, delete_child) to it."""
        found = os.stat(path)
        wanted = set(rights)
        for entry_uid, kind, granted, flags in self.acls.get(_identity(found), []):
            if flags & _ONLY_INHERIT or entry_uid != uid or not wanted & granted:
                continue
            if kind == "deny":
                return False
            wanted -= granted
        bits = {"list": 0o004, "search": 0o001, "add_file": 0o002, "delete_child": 0o002}
        return all(found.st_mode & bits[right] for right in wanted)


@contextmanager
def _on_macos(acls: _MacAcls) -> Iterator[None]:
    """Give directories and files the download makes the ACL entries they inherit, and
    read and change ACLs through *acls*, as on macOS."""
    real_mkdir, real_create_file = _Dir._mkdir, _Dir.create_file

    def mkdir(self: _Dir, name: str, mode: int) -> None:
        real_mkdir(self, name, mode)
        acls.inherit(os.stat(self.path), os.stat(self.path / name, follow_symlinks=False))

    def create_file(self: _Dir, name: str) -> Any:
        f = real_create_file(self, name)
        acls.inherit(os.stat(self.path), os.fstat(f.fileno()))
        return f

    with (
        patch.object(_Dir, "_mkdir", mkdir),
        patch.object(_Dir, "create_file", create_file),
        patch.object(_download, "_macos_libc", lambda: acls, create=True),
    ):
        yield


# The current user as an SMB server knows them (smbfs maps their SID to the local user)
# and Everyone (S-1-1-0) in the ACL entries a share shows, and the rights Windows calls
# "Modify" (all but FILE_DELETE_CHILD) and "Full control".
_SMB_US, _SMB_EVERYONE = -1, -2
_MODIFY = frozenset({"list", "search", "add_file", "add_subdirectory", "delete", "read"})
_FULL_CONTROL = _MODIFY | {"delete_child"}


@contextmanager
def _on_smb_share(acls: _MacAcls) -> Iterator[None]:
    """Decide access to the directories that have an ACL in *acls* from it alone, as the
    server behind a macOS smbfs mount does: only the entries that apply to a directory
    grant rights on it (an inherit-only one grants none), and its mode grants none. Its
    owner keeps the right to change its ACL. Directories without an ACL are not on it."""

    def grants(found: os.stat_result, *rights: str) -> bool:
        entries = acls.acls.get(_identity(found))
        if entries is None:
            return True
        wanted = set(rights)
        for uid, kind, granted, flags in entries:
            if flags & _ONLY_INHERIT or uid not in (_SMB_US, _SMB_EVERYONE):
                continue
            if kind == "deny" and wanted & granted:
                return False
            wanted -= granted
        return not wanted

    def denied(path: object) -> PermissionError:
        return PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))

    real_listdir, real_create_file, real_rmdir = os.listdir, _Dir.create_file, _Dir._rmdir

    def listdir(path: Any = None) -> list[str]:
        if isinstance(path, int) and not grants(os.fstat(path), "list"):
            raise denied(f"/dev/fd/{path}")
        return real_listdir(path) if path is not None else real_listdir()

    def create_file(self: _Dir, name: str) -> Any:
        if not grants(os.stat(self.path), "add_file"):
            raise denied(self.path / name)
        return real_create_file(self, name)

    def rmdir(self: _Dir, name: str) -> None:
        found = self.lstat(name)
        if found is not None and not (
            grants(found, "delete") or grants(os.stat(self.path), "delete_child")
        ):
            raise denied(self.path / name)
        real_rmdir(self, name)

    with (
        patch.object(os, "listdir", listdir),
        patch.object(_Dir, "create_file", create_file),
        patch.object(_Dir, "_rmdir", rmdir),
    ):
        yield


class _Listed:
    """An entry as os.scandir lists it, for a name the directory need not hold; its
    inode number cannot be had if *number* is None (as when Windows looks it up and it
    is gone)."""

    def __init__(self, name: str, number: int | None = 0):
        self.name, self._number = name, number

    def inode(self) -> int:
        if self._number is None:
            raise FileNotFoundError(errno.ENOENT, "No such file or directory", self.name)
        return self._number


# The inode number a FUSE filesystem that does not number the entries it lists lists each of
# them with (FUSE_UNKNOWN_INO), and what an entry found under another spelling must agree on
# where it does: written out here so a test fails if the module stops comparing one.
_FUSE_UNKNOWN_INO = 0xFFFFFFFF
_COMPARED = ("st_mode", "st_size", "st_nlink", "st_mtime_ns", "st_ctime_ns")


class _Changed:
    """A stat result with some of its fields changed."""

    def __init__(self, real: os.stat_result, **changes: int):
        self._real, self._changes = real, changes

    def __getattr__(self, name: str) -> Any:
        return self._changes[name] if name in self._changes else getattr(self._real, name)


@contextmanager
def _listing(change: Callable[[Path, list[str]], list[Any]]) -> Iterator[None]:
    """Patch os.scandir: a directory listed by its path lists what *change* returns,
    given the path and the names it holds (*change* can raise instead). A name it holds
    is listed as it is, another name with inode number 0, and a _Listed as it is."""
    real_scandir = os.scandir

    def scandir(path: Any = ".") -> Any:
        if not isinstance(path, (str, os.PathLike)):
            return real_scandir(path)
        with real_scandir(path) as listed:
            entries = {entry.name: entry for entry in listed}
        changed = change(Path(path), list(entries))
        return nullcontext(
            [entries.get(e, _Listed(e)) if isinstance(e, str) else e for e in changed]
        )

    with patch.object(os, "scandir", scandir):
        yield


@contextmanager
def _mkdir_ignoring_case(directory: Path) -> Iterator[list[str]]:
    """Make directories in *directory* as a filesystem that ignores case does: a name an
    entry there has in any case is taken. Yields the names refused, as they are."""
    real_mkdir = _Dir._mkdir
    refused: list[str] = []

    def mkdir(self: _Dir, name: str, mode: int) -> None:
        if self.path == directory and any(
            entry.lower() == name.lower() for entry in os.listdir(directory)
        ):
            refused.append(name)
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(directory / name))
        real_mkdir(self, name, mode)

    with patch.object(_Dir, "_mkdir", mkdir):
        yield refused


def _folds_case(directory: Path) -> bool:
    """Whether the filesystem *directory* is on reads a name in another case as the same
    name (as APFS and NTFS do by default)."""
    probe = directory / "Case-Probe"
    probe.mkdir()
    try:
        return (directory / "case-probe").exists()
    finally:
        probe.rmdir()


def _wait_for_the_clock(directory: Path) -> None:
    """Wait until a file made in *directory* has a later change time than every entry in
    it: one made from now on (the staging manifest) then has one too, also where the
    filesystem keeps times in coarse ticks."""
    latest = max(p.lstat().st_ctime_ns for p in directory.rglob("*"))
    deadline = time.monotonic() + 10
    for i in range(1_000_000):
        # A new name each time: a file made again under a name just removed can be given
        # the creation time the removed one had (NTFS), which st_ctime is on Windows.
        probe = directory / f"clock-probe-{i}"
        probe.write_bytes(b"")
        try:
            if probe.lstat().st_ctime_ns > latest:
                return
        finally:
            probe.unlink()
        assert time.monotonic() < deadline, f"no later change time in {directory}"
        time.sleep(0.001)


# How the error ends when originals are kept in the staging directory.
_TO_FINISH = (
    "; to finish, download again (then delete the staging directory, which also holds "
    "the files downloaded), or move the originals back by hand."
)


@contextmanager
def _fuse_ignoring_case(
    directories: set[Path], *, details_kept: bool, renumbered: bool = False
) -> Iterator[None]:
    """Make *directories* look as a FUSE filesystem that ignores case and lists no
    inode numbers does (exfat-fuse, fusefat, sshfs to such a server): a name finds the
    entry listed under any spelling of it. If *details_kept*, the details found for a
    spelling are kept until a file is moved to or from that spelling (as FUSE keeps
    them for a while), whatever happens to the entry under another spelling. If
    *renumbered*, an entry found under a spelling other than its own is given a number
    for that spelling (as smbnetfs numbers each name it is given afresh)."""
    real_lstat, real_move, real_stat = _Dir.lstat, _Dir.move, Path.stat
    real_scan_numbered = _download._scan_numbered
    kept: dict[tuple[Path, str], Any] = {}

    def read(directory: Path, name: str) -> str:
        if directory not in directories:
            return name
        same = [entry for entry in os.listdir(directory) if entry.lower() == name.lower()]
        return same[0] if same else name

    def lstat(self: _Dir, name: str) -> Any:
        if self.path not in directories:
            return real_lstat(self, name)
        if (self.path, name) in kept:
            return kept[self.path, name]
        spelling = read(self.path, name)
        found: Any = real_lstat(self, spelling)
        if found is not None and renumbered and spelling != name:
            found = _Changed(found, st_ino=zlib.crc32(name.encode()))
        if found is not None and details_kept:
            kept[self.path, name] = found
        return found

    def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
        kept.pop((self.path, name), None)
        kept.pop((dst.path, dst_name), None)
        real_move(self, read(self.path, name), dst, read(dst.path, dst_name))

    def stat(self: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        return real_stat(self.parent / read(self.parent, self.name), follow_symlinks=False)

    def scan_numbered(directory: Path | int) -> dict[str, int | None]:
        return dict.fromkeys(real_scan_numbered(directory), _FUSE_UNKNOWN_INO)

    with (
        patch.object(_Dir, "lstat", lstat),
        patch.object(_Dir, "move", move),
        patch.object(Path, "stat", stat),
        patch.object(_download, "_scan_numbered", scan_numbered),
    ):
        yield


@contextmanager
def _ignoring_case(root: Path, *, numbered: bool = True) -> Iterator[None]:
    """Make everything under *root* look as a filesystem that ignores case, and keeps the
    case a name is made in, does (APFS, NTFS): a path finds the entry each of its parts
    names in any case, and a directory cannot be made beside an entry whose name differs
    only in case. Unless *numbered*, listings give no inode numbers (as a FUSE
    filesystem that ignores case does)."""
    real_lstat, real_move, real_subdir = _Dir.lstat, _Dir.move, _Dir.subdir
    real_mkdir, real_rmdir, real_unlink = _Dir._mkdir, _Dir._rmdir, _Dir.unlink
    real_stat, real_scan_numbered = Path.stat, _download._scan_numbered

    def spelled(path: Path) -> Path:
        if not path.is_relative_to(root):
            return path
        found = root
        for part in path.relative_to(root).parts:
            try:
                same = [entry for entry in os.listdir(found) if entry.lower() == part.lower()]
            except OSError:
                same = []
            found /= same[0] if same else part
        return found

    def name_in(directory: _Dir, name: str) -> str:
        return spelled(directory.path / name).name

    def lstat(self: _Dir, name: str) -> os.stat_result | None:
        return real_lstat(self, name_in(self, name))

    def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
        real_move(self, name_in(self, name), dst, name_in(dst, dst_name))

    def subdir(self: _Dir, name: str, *, listable: bool = False) -> _Dir:
        return real_subdir(self, name_in(self, name), listable=listable)

    def mkdir(self: _Dir, name: str, mode: int) -> None:
        if any(entry.lower() == name.lower() for entry in os.listdir(spelled(self.path))):
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(self.path / name))
        real_mkdir(self, name, mode)

    def rmdir(self: _Dir, name: str) -> None:
        real_rmdir(self, name_in(self, name))

    def unlink(self: _Dir, name: str) -> None:
        real_unlink(self, name_in(self, name))

    def stat(self: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        return real_stat(spelled(self), follow_symlinks=follow_symlinks)

    def scan_numbered(directory: Path | int) -> dict[str, int | None]:
        listed = real_scan_numbered(
            spelled(directory) if isinstance(directory, Path) else directory
        )
        return listed if numbered else dict.fromkeys(listed, _FUSE_UNKNOWN_INO)

    with (
        patch.object(_Dir, "lstat", lstat),
        patch.object(_Dir, "move", move),
        patch.object(_Dir, "subdir", subdir),
        patch.object(_Dir, "_mkdir", mkdir),
        patch.object(_Dir, "_rmdir", rmdir),
        patch.object(_Dir, "unlink", unlink),
        patch.object(Path, "stat", stat),
        patch.object(_download, "_scan_numbered", scan_numbered),
    ):
        yield


@contextmanager
def _lagging_listings() -> Iterator[None]:
    """List directories through descriptors as btrfs does.

    That is, as they were when the descriptor was opened or last listed (os.listdir
    rewinds it afterwards): entries made since are missing.
    """
    real_open, real_listdir = os.open, os.listdir
    seen: dict[int, set[str]] = {}

    def open_(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        fd = real_open(path, flags, *args, **kwargs)
        seen.pop(fd, None)
        if flags & os.O_DIRECTORY:
            seen[fd] = set(real_listdir(f"/proc/self/fd/{fd}"))
        return fd

    def listdir(path: Any = ".") -> list[str]:
        if not isinstance(path, int):
            return real_listdir(path)
        now = real_listdir(path)
        then, seen[path] = seen.get(path), set(now)
        return now if then is None else [name for name in now if name in then]

    with patch.object(os, "open", open_), patch.object(os, "listdir", listdir):
        yield


@contextmanager
def _slow_clock(seconds_per_read: float) -> Iterator[Callable[[], None]]:
    """Patch the download's clock; yields an ``on_read`` hook that advances it."""
    now = [0.0]

    def advance() -> None:
        now[0] += seconds_per_read

    with (
        patch("tinker_cookbook.weights._download.time") as fake_time,
        # One byte per read, so a short body streams as many chunks.
        patch("tinker_cookbook.weights._download._CHUNK_SIZE", 1),
    ):
        fake_time.monotonic.side_effect = lambda: now[0]
        yield advance


class TestExternalWeights:
    def test_downloads_every_file_into_nested_dirs(self, tmp_path: Path):
        urls = {
            "adapter_config.json": "https://storage/a",
            "weights/adapter_model.safetensors": "https://storage/b",
        }
        service_client, rest_client, _ = _clients(_urls_response(urls))
        out = tmp_path / "out"

        with _patched(service_client, {"https://storage/a": b"{}", "https://storage/b": b"w" * 5}):
            result = download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        assert result == str(out)
        assert (out / "adapter_config.json").read_bytes() == b"{}"
        assert (out / "weights" / "adapter_model.safetensors").read_bytes() == b"wwwww"
        # Nothing is left behind from staging.
        assert sorted(p.name for p in out.iterdir()) == ["adapter_config.json", "weights"]
        rest_client.get_external_weights_urls.assert_called_once_with(EXTERNAL_PATH)
        # An external checkpoint is downloaded as is: no export, no TTL change.
        service_client.create_training_client_from_state.assert_not_called()
        rest_client.set_checkpoint_ttl_from_tinker_path.assert_not_called()
        service_client.close.assert_called_once_with("success")

    @pytest.mark.parametrize(
        "unsafe",
        [
            "../../escape.txt",
            "x/../../escape.txt",
            "/abs.txt",
            "",
            ".",
            "a\0b",
            # SMB reads a backslash as a separator, on any system.
            "..\\escape.txt",
            "x\\..\\..\\escape.txt",
            "sub\\a.json",
            "sub/..\\..\\escape.txt",
        ],
    )
    def test_rejects_path_traversal_before_writing(self, tmp_path: Path, unsafe: str):
        urls = {"ok.json": "https://storage/a", unsafe: "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        out = tmp_path / "out"

        with _patched(service_client, {}) as urlopen:
            with pytest.raises(WeightsDownloadError, match="path traversal"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        urlopen.assert_not_called()
        assert not (tmp_path / "escape.txt").exists()
        assert not out.exists()
        service_client.close.assert_called_once_with("errored")

    def test_rejects_an_empty_file_list(self, tmp_path: Path):
        service_client, _, _ = _clients(_urls_response({}))

        with _patched(service_client, {}):
            with pytest.raises(WeightsDownloadError, match="no files"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

    def test_resigns_urls_that_are_about_to_expire(self, tmp_path: Path):
        names = {"a.json": "https://old/a", "b.json": "https://old/b"}
        fresh = {"a.json": "https://new/a", "b.json": "https://new/b"}
        service_client, rest_client, _ = _clients(
            _urls_response(names, expires_in=timedelta(minutes=1)),
            _urls_response(fresh, expires_in=timedelta(hours=1)),
        )

        with _patched(service_client, {"https://new/a": b"1", "https://new/b": b"2"}) as urlopen:
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert rest_client.get_external_weights_urls.call_count == 2
        assert [c.args[0] for c in urlopen.call_args_list] == ["https://new/a", "https://new/b"]

    def test_urls_are_resigned_between_files_once_they_near_expiry(self, tmp_path: Path):
        start = datetime.now(UTC)
        now = [start]
        old = {"a.bin": "https://old/a", "b.bin": "https://old/b"}
        new = {"a.bin": "https://new/a", "b.bin": "https://new/b"}
        service_client, rest_client, _ = _clients(
            tinker.types.ExternalWeightsUrlsResponse(
                urls=old, expires=start + timedelta(minutes=10)
            ),
            tinker.types.ExternalWeightsUrlsResponse(urls=new, expires=start + timedelta(hours=1)),
        )

        def three_minutes_per_read() -> None:
            now[0] += timedelta(minutes=3)

        bodies = {"https://old/a": b"a", "https://new/b": b"b"}
        with (
            patch("tinker_cookbook.weights._download.datetime") as fake_datetime,
            _patched(service_client, bodies, on_read=three_minutes_per_read) as urlopen,
        ):
            fake_datetime.now.side_effect = lambda tz=None: now[0]
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        # a.bin takes 6 minutes, after which the URLs expire within 5: b.bin gets a fresh one.
        assert [c.args[0] for c in urlopen.call_args_list] == ["https://old/a", "https://new/b"]
        assert rest_client.get_external_weights_urls.call_count == 2

    def test_truncated_body_raises(self, tmp_path: Path):
        service_client, _, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))

        with _patched(service_client, {"https://storage/a": b"0123456789"}, truncate_to=3):
            with pytest.raises(WeightsDownloadError, match=r"incomplete \(3 of 10 bytes\)"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

    def test_failed_download_leaves_existing_files_untouched(self, tmp_path: Path):
        urls = {"a.json": "https://storage/a", "b.bin": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        (tmp_path / "a.json").write_bytes(b"old")
        (tmp_path / "b.bin").write_bytes(b"old weights")

        # Only 3 bytes of each body arrive: a.json completes, then b.bin is cut short.
        bodies = {"https://storage/a": b"new", "https://storage/b": b"new weights"}
        with _patched(service_client, bodies, truncate_to=3):
            with pytest.raises(WeightsDownloadError, match="incomplete"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.json").read_bytes() == b"old"
        assert (tmp_path / "b.bin").read_bytes() == b"old weights"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json", "b.bin"]

    def test_refuses_non_http_urls(self, tmp_path: Path):
        service_client, _, _ = _clients(_urls_response({"a.bin": "file:///etc/passwd"}))

        with _patched(service_client, {}) as urlopen:
            with pytest.raises(WeightsDownloadError, match="non-HTTP"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        urlopen.assert_not_called()

    def test_url_errors_become_weights_download_errors(self, tmp_path: Path):
        service_client, _, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))

        with _patched(service_client, {}) as urlopen:
            urlopen.side_effect = urllib.error.URLError("expired")
            with pytest.raises(WeightsDownloadError, match="signed URL"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

    @pytest.mark.parametrize(
        "error",
        [
            TimeoutError("timed out"),
            ConnectionResetError("reset by peer"),
            http.client.IncompleteRead(b"abc", 7),
        ],
        ids=["timeout", "connection-reset", "incomplete-read"],
    )
    def test_errors_while_streaming_become_weights_download_errors(
        self, tmp_path: Path, error: Exception
    ):
        service_client, _, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))

        def fail() -> None:
            raise error

        with _patched(service_client, {"https://storage/a": b"x"}, on_read=fail):
            with pytest.raises(WeightsDownloadError, match=r"Failed to download 'a\.bin'"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert list(tmp_path.iterdir()) == []

    def test_refuses_to_replace_a_directory(self, tmp_path: Path):
        urls = {"a.json": "https://storage/a", "b.bin": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        (tmp_path / "a.json").mkdir()
        (tmp_path / "a.json" / "keep.txt").write_bytes(b"mine")

        with _patched(service_client, {}) as urlopen:
            with pytest.raises(WeightsDownloadError, match="is a directory"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        urlopen.assert_not_called()
        assert (tmp_path / "a.json" / "keep.txt").read_bytes() == b"mine"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json"]

    def test_a_directory_created_during_the_download_is_not_replaced(self, tmp_path: Path):
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))

        def user_creates_a_directory() -> None:
            (tmp_path / "a.json").mkdir(exist_ok=True)
            (tmp_path / "a.json" / "keep.txt").write_bytes(b"mine")

        real_move = _Dir.move
        moved_to: list[str] = []

        def recording_move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            moved_to.append(dst_name)
            real_move(self, name, dst, dst_name)

        with (
            _patched(
                service_client, {"https://storage/a": b"{}"}, on_read=user_creates_a_directory
            ),
            patch.object(_Dir, "move", recording_move),
        ):
            with pytest.raises(WeightsDownloadError, match="is a directory"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.json" / "keep.txt").read_bytes() == b"mine"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json"]
        # The directory is refused where it is, never moved aside.
        assert moved_to == []

    def test_failed_move_restores_the_files_already_moved(self, tmp_path: Path):
        # 0-new.json has no original, so rolling back must delete it again.
        urls = {
            "0-new.json": "https://storage/0",
            "a.json": "https://storage/a",
            "b.bin": "https://storage/b",
        }
        service_client, _, _ = _clients(_urls_response(urls))
        (tmp_path / "a.json").write_bytes(b"old")
        (tmp_path / "b.bin").write_bytes(b"old weights")
        real_move = _Dir.move
        failed = False

        def move_failing_once_onto_b(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            # a.json is already in place when the new b.bin fails to move in.
            nonlocal failed
            if dst_name == "b.bin" and not failed:
                failed = True
                raise OSError("disk full")
            real_move(self, name, dst, dst_name)

        bodies = {
            "https://storage/0": b"{}",
            "https://storage/a": b"new",
            "https://storage/b": b"new weights",
        }
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move_failing_once_onto_b),
        ):
            with pytest.raises(WeightsDownloadError, match="were restored"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert failed
        assert (tmp_path / "a.json").read_bytes() == b"old"
        assert (tmp_path / "b.bin").read_bytes() == b"old weights"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json", "b.bin"]

    def test_an_original_that_cannot_be_moved_aside_stays_in_place(self, tmp_path: Path):
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        (tmp_path / "a.json").write_bytes(b"old")
        real_move = _Dir.move

        def move_failing_on_backup(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if dst_name.startswith("backup-"):
                raise OSError("disk full")
            real_move(self, name, dst, dst_name)

        with (
            _patched(service_client, {"https://storage/a": b"new"}),
            patch.object(_Dir, "move", move_failing_on_backup),
        ):
            with pytest.raises(WeightsDownloadError, match="were restored"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.json").read_bytes() == b"old"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json"]

    def test_downloads_into_one_directory_move_their_files_in_one_at_a_time(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # A second download of the checkpoint into the directory, while the first has
        # moved a file there aside: moving its own in then, it would make the first
        # find a file where it moved one aside, and fail. It waits for the first.
        if not file_ops_mode:
            pytest.skip("with paths, downloads do not take turns")
        fcntl = pytest.importorskip("fcntl")
        (tmp_path / "a.json").write_bytes(b"old-a")
        (tmp_path / "b.json").write_bytes(b"old-b")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls), _urls_response(urls))
        real_move, real_flock = _Dir.move, fcntl.flock
        aside, go, held_off = threading.Event(), threading.Event(), threading.Event()
        moved_early = threading.Event()
        errors: dict[str, BaseException] = {}

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if threading.current_thread().name == "second" and not go.is_set():
                moved_early.set()
            real_move(self, name, dst, dst_name)
            if threading.current_thread().name == "first" and dst_name == "backup-0":
                aside.set()
                go.wait(60)

        def flock(fd: int, operation: int) -> None:
            # Shows that the second waited for the lock, not only for something else.
            try:
                real_flock(fd, operation)
            except BlockingIOError:
                if threading.current_thread().name == "second":
                    held_off.set()
                raise

        def run() -> None:
            try:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))
            except BaseException as e:
                errors[threading.current_thread().name] = e

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            patch.object(fcntl, "flock", flock),
        ):
            first = threading.Thread(target=run, name="first")
            second = threading.Thread(target=run, name="second")
            first.start()
            assert aside.wait(60)
            second.start()
            # Released once the second has found the lock held, however long it takes
            # the second to get there.
            held_off.wait(60)
            # A second that went ahead regardless would move a file within this time.
            moved_early.wait(0.5)
            waited = second.is_alive()
            go.set()
            first.join(60)
            second.join(60)

        assert errors == {}
        assert waited
        assert held_off.is_set()
        assert not moved_early.is_set()
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {
            "a.json": b"new-a",
            "b.json": b"new-b",
        }

    def test_downloads_that_cannot_take_turns_leave_no_file_missing(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # Two downloads of the checkpoint into an empty directory, that cannot take turns
        # (with paths, or without such locks). The second moves a.json in and the first
        # moves its own over it; the first then finds b.json, moved in by the second
        # where it moved nothing aside, and fails. Its a.json, where there was none, is
        # left there: removing it would leave the second, which succeeded, without one.
        fcntl = pytest.importorskip("fcntl") if file_ops_mode else None
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls), _urls_response(urls))
        real_move = _Dir.move
        steps = {
            step: threading.Event()
            for step in (
                "first at a",
                "second moved a",
                "first moved a",
                "first at b",
                "second moved b",
            )
        }
        errors: dict[str, BaseException] = {}

        def after(step: str) -> None:
            # Generous, so that a busy machine does not fail the test, only a step that
            # never comes.
            assert steps[step].wait(60), step

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            who = threading.current_thread().name
            moving_in = name.startswith("file-")
            if moving_in and dst_name == "a.json" and who == "second":
                after("first at a")
                real_move(self, name, dst, dst_name)
                steps["second moved a"].set()
            elif moving_in and dst_name == "a.json" and who == "first":
                steps["first at a"].set()
                after("second moved a")
                real_move(self, name, dst, dst_name)
                steps["first moved a"].set()
            elif name == "b.json" and dst_name.startswith("backup-") and who == "first":
                try:
                    real_move(self, name, dst, dst_name)
                finally:
                    # Looks at b.json again once the second has moved its own there.
                    steps["first at b"].set()
                    after("second moved b")
            else:
                if name == "b.json" and dst_name.startswith("backup-"):
                    after("first moved a")
                    after("first at b")
                real_move(self, name, dst, dst_name)
                if moving_in and dst_name == "b.json":
                    steps["second moved b"].set()

        def no_locks(fd: int, operation: int) -> None:
            raise OSError(errno.ENOLCK, os.strerror(errno.ENOLCK))

        def run() -> None:
            try:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))
            except BaseException as e:
                errors[threading.current_thread().name] = e

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            patch.object(fcntl, "flock", no_locks) if fcntl is not None else nullcontext(),
        ):
            threads = [threading.Thread(target=run, name=name) for name in ("first", "second")]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(120)

        assert list(errors) == ["first"]
        assert isinstance(errors["first"], WeightsDownloadError)
        assert "finds another file or directory" in str(errors["first"])
        assert str(errors["first"]).endswith(
            "left where there were none when the download started, as another process may "
            "be moving files there too (another download of the checkpoint may have moved "
            "its own there, which this one replaced): a.json."
        )
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {
            "a.json": b"new-a",
            "b.json": b"new-b",
        }

    def test_downloads_that_cannot_take_turns_restore_no_original_over_the_other(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # As above, into a directory holding the checkpoint already: the first moves the
        # original a.json aside, the second (finding nothing there to move aside) moves
        # its a.json in and the first its own over it. The second moves the original
        # b.json aside and its own in, while the first finds nothing at b.json to move
        # aside, then the second's file, and fails. Moving the original a.json back would
        # replace the file the second, which succeeded, relies on: it is kept in staging.
        fcntl = pytest.importorskip("fcntl") if file_ops_mode else None
        (tmp_path / "a.json").write_bytes(b"old-a")
        (tmp_path / "b.json").write_bytes(b"old-b")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls), _urls_response(urls))
        real_move = _Dir.move
        steps = {
            step: threading.Event()
            for step in (
                "second checked a",
                "first moved a aside",
                "first at a",
                "second moved a",
                "first moved a",
                "first checked b",
                "second moved b aside",
                "first at b",
                "second moved b",
            )
        }
        errors: dict[str, BaseException] = {}
        real_lists = _Dir.lists

        def lists(self: _Dir, name: str, found: os.stat_result, **kwargs: Any) -> bool:
            # Each one's move-time check of the original, before the other moves it aside.
            listed = real_lists(self, name, found, **kwargs)
            who = threading.current_thread().name
            if (name, who) == ("a.json", "second"):
                steps["second checked a"].set()
            if (name, who) == ("b.json", "first"):
                steps["first checked b"].set()
            return listed

        def after(step: str) -> None:
            # Generous, so that a busy machine does not fail the test, only a step that
            # never comes.
            assert steps[step].wait(60), step

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            who = threading.current_thread().name
            moving_in = name.startswith("file-")
            if name == "a.json" and who == "first":
                after("second checked a")
                real_move(self, name, dst, dst_name)
                steps["first moved a aside"].set()
            elif name == "a.json" and who == "second":
                after("first moved a aside")
                real_move(self, name, dst, dst_name)
            elif moving_in and dst_name == "a.json" and who == "second":
                after("first at a")
                real_move(self, name, dst, dst_name)
                steps["second moved a"].set()
            elif moving_in and dst_name == "a.json" and who == "first":
                steps["first at a"].set()
                after("second moved a")
                real_move(self, name, dst, dst_name)
                steps["first moved a"].set()
            elif name == "b.json" and who == "second":
                after("first checked b")
                real_move(self, name, dst, dst_name)
                steps["second moved b aside"].set()
            elif name == "b.json" and who == "first":
                after("second moved b aside")
                try:
                    real_move(self, name, dst, dst_name)
                finally:
                    steps["first at b"].set()
                    after("second moved b")
            elif moving_in and dst_name == "b.json" and who == "second":
                after("first at b")
                real_move(self, name, dst, dst_name)
                steps["second moved b"].set()
            else:
                real_move(self, name, dst, dst_name)

        def no_locks(fd: int, operation: int) -> None:
            raise OSError(errno.ENOLCK, os.strerror(errno.ENOLCK))

        def run() -> None:
            try:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))
            except BaseException as e:
                errors[threading.current_thread().name] = e

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "lists", lists),
            patch.object(fcntl, "flock", no_locks) if fcntl is not None else nullcontext(),
        ):
            threads = [threading.Thread(target=run, name=name) for name in ("first", "second")]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(120)

        assert list(errors) == ["first"], errors
        assert isinstance(errors["first"], WeightsDownloadError)
        assert "b.json finds another file or directory" in str(errors["first"])
        (staging,) = tmp_path.glob(".*.download")
        assert str(errors["first"]).endswith(
            f"kept in {staging} (manifest.json there lists them): a.json as backup-0" + _TO_FINISH
        )
        assert (staging / "backup-0").read_bytes() == b"old-a"
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir() if p != staging} == {
            "a.json": b"new-a",
            "b.json": b"new-b",
        }

    def test_downloads_that_cannot_take_turns_restore_no_original_where_another_moves_in(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # Three, into a directory holding the checkpoint already. The first moves the
        # original a.json aside and its own in, the second moves that aside and its own
        # in, and the third moves that aside, about to move its own in. The second moves
        # the original b.json aside and its own in, while the first finds nothing at
        # b.json to move aside, then the second's file, and fails. a.json is empty then,
        # but moving the original back would leave it there, for the third to fail on
        # (or, had it already looked, to replace): it is kept in staging.
        fcntl = pytest.importorskip("fcntl") if file_ops_mode else None
        (tmp_path / "a.json").write_bytes(b"old-a")
        (tmp_path / "b.json").write_bytes(b"old-b")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(*(_urls_response(urls) for _ in range(3)))
        real_move, real_lists = _Dir.move, _Dir.lists
        steps = {
            step: threading.Event()
            for step in (
                "first moved a",
                "second moved a",
                "third moved a aside",
                "first checked b",
                "second moved b aside",
                "first at b",
                "second moved b",
                "first done",
            )
        }
        errors: dict[str, BaseException] = {}

        def after(*names: str) -> None:
            # Generous, so that a busy machine does not fail the test, only a step that
            # never comes.
            for step in names:
                assert steps[step].wait(60), step

        def lists(self: _Dir, name: str, found: os.stat_result, **kwargs: Any) -> bool:
            # Each one's move-time check of a.json, not while another has moved the file
            # there aside and not yet its own in (it would rightly fail).
            who = threading.current_thread().name
            if (name, who) == ("a.json", "second"):
                after("first moved a")
            if (name, who) == ("a.json", "third"):
                after("second moved a")
            listed = real_lists(self, name, found, **kwargs)
            if (name, who) == ("b.json", "first"):
                steps["first checked b"].set()
            return listed

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            who = threading.current_thread().name
            moving_in = name.startswith("file-")
            if moving_in and dst_name == "a.json" and who == "first":
                real_move(self, name, dst, dst_name)
                steps["first moved a"].set()
            elif name == "a.json" and who == "second":
                after("first moved a")
                real_move(self, name, dst, dst_name)
            elif moving_in and dst_name == "a.json" and who == "second":
                real_move(self, name, dst, dst_name)
                steps["second moved a"].set()
            elif name == "a.json" and who == "third":
                after("second moved a")
                real_move(self, name, dst, dst_name)
                steps["third moved a aside"].set()
                after("first done")
            elif name == "b.json" and who == "second":
                after("first checked b")
                real_move(self, name, dst, dst_name)
                steps["second moved b aside"].set()
            elif name == "b.json" and who == "first":
                after("second moved b aside")
                try:
                    real_move(self, name, dst, dst_name)
                finally:
                    steps["first at b"].set()
                    after("second moved b", "third moved a aside")
            elif moving_in and dst_name == "b.json" and who == "second":
                after("first at b")
                real_move(self, name, dst, dst_name)
                steps["second moved b"].set()
            else:
                real_move(self, name, dst, dst_name)

        def no_locks(fd: int, operation: int) -> None:
            raise OSError(errno.ENOLCK, os.strerror(errno.ENOLCK))

        def run() -> None:
            try:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))
            except BaseException as e:
                errors[threading.current_thread().name] = e
            finally:
                if threading.current_thread().name == "first":
                    steps["first done"].set()

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "lists", lists),
            patch.object(fcntl, "flock", no_locks) if fcntl is not None else nullcontext(),
        ):
            threads = [
                threading.Thread(target=run, name=name) for name in ("first", "second", "third")
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(120)

        assert list(errors) == ["first"], errors
        assert isinstance(errors["first"], WeightsDownloadError)
        assert "b.json finds another file or directory" in str(errors["first"])
        (staging,) = tmp_path.glob(".*.download")
        assert str(errors["first"]).endswith(
            f"The move was not entirely undone: the originals are kept in {staging} "
            "(manifest.json there lists them): a.json as backup-0" + _TO_FINISH
        )
        assert (staging / "backup-0").read_bytes() == b"old-a"
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir() if p != staging} == {
            "a.json": b"new-a",
            "b.json": b"new-b",
        }

    def test_a_file_whose_original_was_gone_before_the_move_is_left_in_its_place(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # a.json was there when the destinations were checked, but another download
        # moved it aside before this one reached it: when this download then fails, its
        # a.json is left in place of the original, as it is not one it made.
        out, other = tmp_path / "out", tmp_path / "other"
        out.mkdir()
        other.mkdir()
        (out / "a.json").write_bytes(b"old-a")
        (out / "b.json").write_bytes(b"old-b")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_write_manifest, real_move = _download._write_manifest, _Dir.move

        def write_manifest(staging: _Dir, staged: list[_download._Staged]) -> None:
            os.rename(out / "a.json", other / "backup-0")
            real_write_manifest(staging, staged)

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if name.startswith("file-") and dst_name == "b.json":
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            real_move(self, name, dst, dst_name)

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_download, "_write_manifest", write_manifest),
            patch.object(_Dir, "move", move),
            pytest.raises(WeightsDownloadError, match="Input/output error") as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        assert str(raised.value).endswith(
            "left in place of originals that were gone when they were to be moved aside "
            "(another download may have moved them): a.json."
        )
        assert sorted(p.name for p in out.iterdir()) == ["a.json", "b.json"]
        assert (out / "a.json").read_bytes() == b"new-a"
        assert (out / "b.json").read_bytes() == b"old-b"
        assert (other / "backup-0").read_bytes() == b"old-a"

    @pytest.mark.parametrize("lock", ["held", "unavailable"])
    def test_a_download_moves_its_files_in_when_it_cannot_take_turns(
        self, tmp_path: Path, file_ops_mode: bool, lock: str, caplog: pytest.LogCaptureFixture
    ):
        # Another process holds the lock for longer than a download waits (it may hang,
        # or be another user's), or the filesystem has no such locks.
        if not file_ops_mode:
            pytest.skip("with paths, downloads do not take turns")
        fcntl = pytest.importorskip("fcntl")
        (tmp_path / "a.json").write_bytes(b"old-a")
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
        real_flock = fcntl.flock

        def flock(fd: int, operation: int) -> None:
            if operation & fcntl.LOCK_EX:
                raise OSError(errno.ENOLCK, os.strerror(errno.ENOLCK))
            real_flock(fd, operation)

        try:
            if lock == "held":
                fcntl.flock(fd, fcntl.LOCK_EX)
            with (
                _patched(service_client, {"https://storage/a": b"new-a"}),
                patch.object(_download, "_MOVE_WAIT_SECONDS", 0.3),
                patch.object(fcntl, "flock", flock) if lock == "unavailable" else nullcontext(),
                caplog.at_level(logging.WARNING, logger="tinker_cookbook.weights._download"),
            ):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))
        finally:
            os.close(fd)

        assert (tmp_path / "a.json").read_bytes() == b"new-a"
        # Waited for the lock only while it was held.
        assert ("moving these in regardless" in caplog.text) is (lock == "held")

    def test_originals_that_cannot_be_restored_are_kept(self, tmp_path: Path):
        service_client, _, _ = _clients(_urls_response({"b.bin": "https://storage/b"}))
        (tmp_path / "b.bin").write_bytes(b"old weights")
        real_move, real_remove_staging = _Dir.move, _Dir.remove_staging
        cleaned_up: list[list[str]] = []

        def remove_staging(
            self: _Dir, staging: _Dir, *, keep_backups: bool, backups: Sequence[str] = ()
        ) -> None:
            cleaned_up.append(list(backups))
            real_remove_staging(self, staging, keep_backups=keep_backups, backups=backups)

        def move_never_reaching_b(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            # Both the new file and the restored original fail to move in.
            if dst_name == "b.bin":
                raise OSError("disk full")
            real_move(self, name, dst, dst_name)

        bodies = {"https://storage/b": b"new weights"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move_never_reaching_b),
            patch.object(_Dir, "remove_staging", remove_staging),
        ):
            with pytest.raises(
                WeightsDownloadError, match=r"originals are kept in .*b\.bin as backup-0"
            ):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        # Looked up by name as well as listed: a server can leave it out of listings.
        assert cleaned_up == [["backup-0"]]
        (staging,) = tmp_path.glob(".*.download")
        assert (staging / "backup-0").read_bytes() == b"old weights"
        manifest = json.loads((staging / "manifest.json").read_text())
        assert manifest == {"file-0": "b.bin", "backup-0": "b.bin"}

    def test_a_directory_swapped_for_a_symlink_is_not_followed(self, tmp_path: Path):
        out, outside = tmp_path / "out", tmp_path / "outside"
        (out / "weights").mkdir(parents=True)
        (out / "weights" / "model.bin").write_bytes(b"old")
        outside.mkdir()
        (outside / "model.bin").write_bytes(b"not yours")
        service_client, _, _ = _clients(_urls_response({"weights/model.bin": "https://storage/w"}))

        def swap_weights_for_a_symlink() -> None:
            if not (out / "weights").is_symlink():
                (out / "weights").rename(out / "weights-moved")
                (out / "weights").symlink_to(outside, target_is_directory=True)

        with _patched(
            service_client, {"https://storage/w": b"new"}, on_read=swap_weights_for_a_symlink
        ):
            with pytest.raises(WeightsDownloadError, match="Failed to move"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        assert (outside / "model.bin").read_bytes() == b"not yours"
        assert sorted(p.name for p in outside.iterdir()) == ["model.bin"]
        assert (out / "weights-moved" / "model.bin").read_bytes() == b"old"

    def test_a_file_swapped_for_a_symlink_is_replaced_not_followed(self, tmp_path: Path):
        outside = tmp_path / "outside.txt"
        outside.write_bytes(b"not yours")
        out = tmp_path / "out"
        out.mkdir()
        (out / "a.json").write_bytes(b"old")
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))

        def swap_a_for_a_symlink() -> None:
            if not (out / "a.json").is_symlink():
                (out / "a.json").unlink()
                (out / "a.json").symlink_to(outside)

        with _patched(service_client, {"https://storage/a": b"new"}, on_read=swap_a_for_a_symlink):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        assert not (out / "a.json").is_symlink()
        assert (out / "a.json").read_bytes() == b"new"
        assert outside.read_bytes() == b"not yours"
        assert sorted(p.name for p in out.iterdir()) == ["a.json"]

    def test_a_symlink_at_a_destination_is_replaced_not_followed(self, tmp_path: Path):
        out = tmp_path / "out"
        (out / "private").mkdir(parents=True)
        (out / "private" / "keep.json").write_bytes(b"mine")
        (out / "a.json").symlink_to(out / "private" / "keep.json")
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))

        with _patched(service_client, {"https://storage/a": b"new"}):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        assert not (out / "a.json").is_symlink()
        assert (out / "a.json").read_bytes() == b"new"
        assert (out / "private" / "keep.json").read_bytes() == b"mine"

    def test_a_symlinked_directory_inside_the_output_dir_is_refused_before_downloading(
        self, tmp_path: Path
    ):
        out = tmp_path / "out"
        (out / "private").mkdir(parents=True)
        (out / "private" / "model.bin").write_bytes(b"mine")
        (out / "weights").symlink_to(out / "private", target_is_directory=True)
        service_client, _, _ = _clients(_urls_response({"weights/model.bin": "https://storage/w"}))

        with _patched(service_client, {}) as urlopen:
            with pytest.raises(WeightsDownloadError, match="is a symlink"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        urlopen.assert_not_called()
        assert (out / "private" / "model.bin").read_bytes() == b"mine"

    def test_two_names_for_the_same_file_are_refused_before_downloading(self, tmp_path: Path):
        urls = {"a.json": "https://storage/a", "./a.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))

        with _patched(service_client, {}) as urlopen:
            with pytest.raises(WeightsDownloadError, match="same file"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        urlopen.assert_not_called()

    @pytest.mark.parametrize(
        "listed",
        [
            ".0123456789abcdef.download/manifest.json",
            ".0123456789ABCDEF.DOWNLOAD/backup-0",
            ".0123456789abcdef.download./x",
            ".0123456789abcdef.download /x",
            ".0123456789abcdef.download. ./x",
            "sub/.0123456789abcdef.download/backup-0",
            "sub/.0123456789abcdef.download",
            ".0123456789abcdef.download::$INDEX_ALLOCATION/x",
        ],
    )
    def test_staging_names_are_refused_before_downloading(self, tmp_path: Path, listed: str):
        # Files listed under one could pass for the leftovers of an interrupted download,
        # or replace the originals one kept (as a filesystem that ignores case, or
        # Windows, reads the name). A download into a subdirectory stages there.
        urls = {"ok.json": "https://storage/a", listed: "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        out = tmp_path / "out"

        with _patched(service_client, {}) as urlopen:
            with pytest.raises(WeightsDownloadError, match="used for staging"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        urlopen.assert_not_called()
        assert not out.exists()

    @pytest.mark.parametrize(
        "listed",
        [
            ".0123456789abcdef0.download/x",
            ".0123456789abcde.download/x",
            ".0123456789abcdeg.download/x",
            "0123456789abcdef.download/x",
            ".0123456789abcdef.downloads/x",
            "sub/x.0123456789abcdef.download",
        ],
    )
    def test_names_like_staging_names_are_downloaded(self, tmp_path: Path, listed: str):
        urls = {listed: "https://storage/a"}
        service_client, _, _ = _clients(_urls_response(urls))

        with _patched(service_client, {"https://storage/a": b"new"}):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / listed).read_bytes() == b"new"

    @pytest.mark.parametrize(
        "listed",
        [
            "DOWNLO~1/backup-0",
            "sub/DOWNLO~1/backup-0",
            "downlo~1/x",
            "DOWNLO~2. /x",
            "DOWNL~10/x",
            "DO1A2B~1/x",
            "~1/x",
            "~1/backup-0",
            "sub/~2/x",
            "~1::$INDEX_ALLOCATION/x",
            "DOWNLO~1::$INDEX_ALLOCATION/x",
            "sub/WEIGHT~1.SAF",
            "weights~2.safetensors",
        ],
    )
    def test_short_names_are_refused_before_downloading(self, tmp_path: Path, listed: str):
        # On FAT, NTFS and SMB, a name like DOWNLO~1 can name another file or directory.
        # Refused by its characters, so whatever inode number the filesystem gives it
        # (sshfs numbers each name it is given), and whether or not the directory it is
        # in can be listed.
        (tmp_path / ".0123456789abcdef.download").mkdir()
        (tmp_path / ".0123456789abcdef.download" / "backup-0").write_bytes(b"original")
        urls = {"ok.json": "https://storage/a", listed: "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))

        with _patched(service_client, {}) as urlopen:
            with pytest.raises(WeightsDownloadError, match="may only use ASCII letters"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        urlopen.assert_not_called()
        assert sorted(p.name for p in tmp_path.iterdir()) == [".0123456789abcdef.download"]
        assert (tmp_path / ".0123456789abcdef.download" / "backup-0").read_bytes() == b"original"

    @pytest.mark.parametrize(
        "listed",
        [
            # Samba's mangled names (hash2, and hash with its mangling char): a letter
            # or digit after ~, whatever it is.
            "TCWF25~X.TXT",
            "TFS9FR~Z",
            "sub/_U01GC~J.TXT",
            "01234~7C.DOW",
            "01234^7C.DOW",
            # An SMB server using Shift JIS or EUC-JP reads the yen sign as \.
            "..\u00a5escape.txt",
            "a/..\u00a5..\u00a5escape.txt",
            # Any other character outside ASCII letters, digits, '.', '_' and '-'.
            "a~1b",
            "a.b~1.c",
            "~1x/y",
            "a~/x",
            "model~v2/x",
            "file~",
            "\u00e9.json",
            "a b.json",
            "a+b.json",
            "a:b.json",
            "a*b.json",
        ],
    )
    def test_names_with_other_characters_are_refused_before_downloading(
        self, tmp_path: Path, listed: str
    ):
        (tmp_path / "training_notes.txt").write_bytes(b"notes")
        urls = {"ok.json": "https://storage/a", listed: "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))

        with _patched(service_client, {}) as urlopen:
            with pytest.raises(WeightsDownloadError, match="may only use ASCII letters"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        urlopen.assert_not_called()
        assert [p.name for p in tmp_path.iterdir()] == ["training_notes.txt"]
        assert (tmp_path / "training_notes.txt").read_bytes() == b"notes"

    @pytest.mark.parametrize(
        "listed",
        [
            "adapter_model.safetensors",
            "model-00001-of-00002.safetensors",
            ".gitattributes",
            "Sub_Dir/A-b.c_d.JSON",
            "..a/b",
            "auxiliary.json",
            "console/com10.json",
            "lpt.json",
            "a.con",
            "nul_model.bin",
        ],
    )
    @pytest.mark.parametrize("again", [False, True])
    def test_names_with_portable_characters_are_downloaded(
        self, tmp_path: Path, listed: str, again: bool
    ):
        # Again: over the file a download put there before, which its directory lists as
        # it is spelled.
        if again:
            (tmp_path / listed).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / listed).write_bytes(b"old")
        urls = {listed: "https://storage/a"}
        service_client, _, _ = _clients(_urls_response(urls))

        with _patched(service_client, {"https://storage/a": b"new"}):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / listed).read_bytes() == b"new"

    @pytest.mark.parametrize(
        "listed",
        [
            # Windows drops a trailing dot.
            "a.json.",
            "...",
            "sub./x.json",
            "x/y.",
            # Windows reads these as devices, with or without an extension.
            "aux.json",
            "AUX",
            "con",
            "Con.txt",
            "nul.txt",
            "prn.tar.gz",
            "com1.json",
            "COM9",
            "com0.bin",
            "lpt0",
            "LPT1.bin",
            "aux/x.json",
            "sub/nul/x.json",
        ],
    )
    def test_names_windows_reads_as_other_names_are_refused_before_downloading(
        self, tmp_path: Path, listed: str
    ):
        # An SMB server lists such an entry only under a mangled name, so the next
        # download into the same directory could not tell the entry from another one.
        urls = {"ok.json": "https://storage/a", listed: "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))

        with _patched(service_client, {}) as urlopen:
            with pytest.raises(WeightsDownloadError, match=r"cannot end in '\.' or be a Windows"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        urlopen.assert_not_called()
        assert list(tmp_path.iterdir()) == []

    @staticmethod
    def _stat_reading(tmp_path: Path, listed: str, existing: str) -> Callable[..., Any]:
        """Path.stat, finding each part of *existing* by the part of *listed* at its place,
        as a filesystem finds an entry by another name it gives it."""
        reads = {
            tmp_path.joinpath(*Path(listed).parts[:depth]): tmp_path.joinpath(
                *Path(existing).parts[:depth]
            )
            for depth in range(1, len(Path(listed).parts) + 1)
        }
        real_stat = Path.stat

        def stat_reading(self: Path, *, follow_symlinks: bool = True) -> Any:
            return real_stat(reads.get(self, self), follow_symlinks=follow_symlinks)

        return stat_reading

    @pytest.mark.parametrize(
        ("alias", "victim"),
        [
            ("TCWF25_X.TXT", "training_notes.txt"),
            ("sub/TCWF25_X.TXT", "sub/training_notes.txt"),
            ("NOTES_X/a.json", "notes/a.json"),
            ("sub/NOTES_X/a.json", "sub/notes/a.json"),
        ],
    )
    def test_a_name_its_directory_does_not_list_is_refused_before_downloading(
        self, tmp_path: Path, alias: str, victim: str
    ):
        # Another name the filesystem finds one of the entries there by (an SMB mangled
        # name made with a portable mangling char, say): the entry is not reached by it,
        # whether a file or a directory on the way to one.
        (tmp_path / victim).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / victim).write_bytes(b"theirs")
        urls = {"a.json": "https://storage/a", alias: "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))

        with (
            _patched(service_client, {}) as urlopen,
            patch.object(Path, "stat", self._stat_reading(tmp_path, alias, victim)),
        ):
            with pytest.raises(
                WeightsDownloadError, match="does not list it under that name"
            ) as raised:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        # Or made since it was listed, or seen late through a network filesystem's cache.
        assert "then try again" in str(raised.value)
        urlopen.assert_not_called()
        assert (tmp_path / victim).read_bytes() == b"theirs"
        assert not (tmp_path / "a.json").exists()

    @pytest.mark.parametrize(
        ("alias", "victim"),
        [("TCWF25_X.TXT", "training_notes.txt"), ("sub/TCWF25_X.TXT", "sub/training_notes.txt")],
    )
    def test_a_name_its_directory_does_not_list_is_refused_when_it_cannot_be_listed_again(
        self, tmp_path: Path, alias: str, victim: str
    ):
        # Listed afresh before refusing (twice, each after the name is looked up again),
        # the directory cannot be listed, nor when tried once more (an SMB session
        # dropped, say): what it listed before holds.
        (tmp_path / victim).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / victim).write_bytes(b"theirs")
        where = (tmp_path / alias).parent
        listed: list[Path] = []

        def listing(path: Path, names: list[str]) -> list[Any]:
            listed.append(path)
            if path == where and listed.count(path) > 1:
                raise OSError(errno.EIO, "Input/output error", str(path))
            return names

        urls = {"a.json": "https://storage/a", alias: "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))

        with (
            _patched(service_client, {}) as urlopen,
            patch.object(Path, "stat", self._stat_reading(tmp_path, alias, victim)),
            _listing(listing),
        ):
            with pytest.raises(WeightsDownloadError, match="does not list it under that name"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert listed.count(where) == 5
        urlopen.assert_not_called()
        assert (tmp_path / victim).read_bytes() == b"theirs"
        assert not (tmp_path / "a.json").exists()

    @pytest.mark.parametrize("fails", ["once", "always"])
    def test_a_directory_that_fails_to_list_is_listed_again_before_its_names_are_checked(
        self, tmp_path: Path, fails: str
    ):
        # An error listing it (from a network filesystem, say) is tried once more, then
        # refuses: it is not taken for a directory that cannot be listed, where a name it
        # does not list could not be told from one it does.
        (tmp_path / "training_notes.txt").write_bytes(b"theirs")
        listed: list[Path] = []

        def listing(path: Path, names: list[str]) -> list[Any]:
            listed.append(path)
            if path == tmp_path and (fails == "always" or listed.count(path) == 1):
                raise OSError(errno.EIO, "Input/output error", str(path))
            return names

        urls = {"a.json": "https://storage/a", "TCWF25_X.TXT": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        refused = (
            "does not list it under that name" if fails == "once" else r"Cannot list .*try again"
        )

        with (
            _patched(service_client, {}) as urlopen,
            patch.object(
                Path, "stat", self._stat_reading(tmp_path, "TCWF25_X.TXT", "training_notes.txt")
            ),
            _listing(listing),
        ):
            with pytest.raises(WeightsDownloadError, match=refused):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        # Once more when it fails, and, listed, twice more before refusing.
        assert listed.count(tmp_path) == (4 if fails == "once" else 2)
        urlopen.assert_not_called()
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {
            "training_notes.txt": b"theirs"
        }

    @pytest.mark.parametrize(
        "moves",
        [["aside"], ["aside", "in"], ["aside", "in", "aside"]],
        ids=["aside", "aside-then-in", "aside-in-aside"],
    )
    def test_a_destination_another_download_moves_aside_as_it_is_checked_is_not_refused(
        self, tmp_path: Path, moves: list[str]
    ):
        # Another download of the checkpoint, moving its files in (before this one takes
        # its turn), moves a.json aside after this one has found it and before it lists
        # its directory, then its own a.json in, and so on: the name is looked up again
        # before each listing, and the download goes ahead with what it finds then.
        out = tmp_path / "out"
        out.mkdir()
        (out / "a.json").write_bytes(b"old")
        aside = tmp_path / "aside"
        aside.mkdir()
        real_list_numbered = _download._list_numbered
        left = list(moves)

        def move() -> None:
            step = left.pop(0)
            if step == "aside":
                (out / "a.json").rename(aside / f"a-{len(left)}.json")
            else:
                (aside / f"theirs-{len(left)}.json").write_bytes(b"theirs")
                (aside / f"theirs-{len(left)}.json").rename(out / "a.json")

        def list_numbered(directory: Any) -> Any:
            if isinstance(directory, Path) and directory == out and left:
                move()  # After this download's lookup of a.json, before the listing.
                listed = real_list_numbered(directory)
                if left and left[0] == "in":
                    move()  # Before its next lookup.
                return listed
            return real_list_numbered(directory)

        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        with (
            _patched(service_client, {"https://storage/a": b"new"}),
            patch.object(_download, "_list_numbered", list_numbered),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        assert not left
        assert [p.name for p in out.iterdir()] == ["a.json"]
        assert (out / "a.json").read_bytes() == b"new"

    @pytest.mark.parametrize(
        ("alias", "victim", "other"),
        [
            ("TRAIN_YE.TXT", "training_notes.txt", "train_ye.txt"),
            ("TRAIN_YE.TXT", "training_notes.txt", "Train_ye.txt"),
            ("sub/TRAIN_YE.TXT", "sub/training_notes.txt", "sub/train_ye.txt"),
            ("NOTES_UH/x.json", "notes_directory/x.json", "notes_uh/y.json"),
        ],
    )
    @pytest.mark.parametrize("numbers", ["listed", "one gone", "none"])
    def test_a_name_listed_only_in_another_case_for_another_file_is_refused_before_downloading(
        self, tmp_path: Path, alias: str, victim: str, other: str, numbers: str
    ):
        # A filesystem that ignores case lists *other* for the alias's spelling, but the
        # alias finds *victim* (an SMB mangled name made with a portable mangling char):
        # the entry listed in another case is another file. Neither an entry whose inode
        # number cannot be had (gone by the time Windows looks it up) nor one listed
        # without its number hides that.
        for rel, body in ((victim, b"theirs"), (other, b"other")):
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / rel).write_bytes(body)
        urls = {"a.json": "https://storage/a", alias: "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))

        def listing(path: Path, names: list[str]) -> list[Any]:
            if numbers == "one gone":
                return [*names, _Listed(".gone", None)]
            if numbers == "none":
                return [_Listed(name, None) for name in names]
            return names

        with (
            _patched(service_client, {}) as urlopen,
            patch.object(Path, "stat", self._stat_reading(tmp_path, alias, victim)),
            _listing(listing),
        ):
            with pytest.raises(
                WeightsDownloadError, match="does not list it under that name"
            ) as raised:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        # Named, with what to do if it is the same file after all.
        parts = zip(Path(alias).parts, Path(victim).parts, Path(other).parts, strict=False)
        spelling = next(o for a, v, o in parts if a != v)
        assert f"only as {spelling!r}" in str(raised.value)
        assert "trying again helps only if it changed just before" in str(raised.value)
        urlopen.assert_not_called()
        assert (tmp_path / victim).read_bytes() == b"theirs"
        assert (tmp_path / other).read_bytes() == b"other"
        assert not (tmp_path / "a.json").exists()

    @pytest.mark.parametrize(
        ("listed", "existing", "unlistable"),
        [
            # A name a filesystem that ignores case finds an entry by, in another case
            # than the one the entry is listed in (the same file: listed with its inode
            # number), whichever of the two is the checkpoint's.
            ("Config.JSON", "config.json", False),
            ("sub/CONFIG.json", "sub/config.json", False),
            ("SUB/config.json", "sub/config.json", False),
            ("config.json", "Config.JSON", False),
            ("sub/config.json", "SUB/config.json", False),
            # Listed with a trailing dot, which Windows drops.
            ("config.json", "config.json.", False),
            # In a directory that cannot be listed, it cannot be told apart.
            ("TCWF25_X.TXT", "training_notes.txt", True),
        ],
    )
    def test_a_name_listed_as_the_filesystem_reads_it_is_not_refused(
        self, tmp_path: Path, listed: str, existing: str, unlistable: bool
    ):
        (tmp_path / existing).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / existing).write_bytes(b"old")

        def listing(path: Path, names: list[str]) -> list[Any]:
            if unlistable and path == tmp_path:
                raise PermissionError(errno.EACCES, "Permission denied", str(path))
            return names

        with (
            patch.object(Path, "stat", self._stat_reading(tmp_path, listed, existing)),
            _listing(listing),
        ):
            destinations, _, found_files = _download._check_destinations(tmp_path, [listed])

        assert destinations == {listed: Path(listed).parts}
        assert found_files.keys() == {Path(listed).parts}

    def test_a_name_listed_without_an_inode_number_is_not_refused(self, tmp_path: Path):
        # Listed under the checkpoint's own spelling, which is enough: the number is
        # only compared for a name listed in another case (Windows looks it up, and the
        # lookup can fail).
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "config.json").write_bytes(b"old")

        def listing(path: Path, names: list[str]) -> list[Any]:
            return [_Listed(name, None) for name in names]

        with _listing(listing):
            _, found_dirs, found_files = _download._check_destinations(
                tmp_path, ["sub/config.json"]
            )

        assert set(found_dirs) == {("sub",)}
        assert found_files.keys() == {("sub", "config.json")}

    @pytest.mark.parametrize("first", ["README.md", "readme.md"])
    def test_a_name_listed_with_another_spelling_of_it_is_not_refused(
        self, tmp_path: Path, first: str
    ):
        # Both spellings are files of their own (on a filesystem that keeps case), in
        # whichever order they are listed.
        if _folds_case(tmp_path):
            pytest.skip("this filesystem reads both spellings as one file")
        for spelling in ("README.md", "readme.md"):
            (tmp_path / spelling).write_bytes(spelling.encode())

        def listing(path: Path, names: list[str]) -> list[Any]:
            return sorted(names, key=lambda name: name != first)

        with _listing(listing):
            _, _, found_files = _download._check_destinations(tmp_path, ["README.md"])

        assert found_files.keys() == {("README.md",)}

    @pytest.mark.parametrize(
        ("listed", "existing"),
        [
            ("Tokenizer.json", "tokenizer.json"),
            ("adapter_config.json", "ADAPTER_CONFIG.JSON"),
            ("sub_directory/Tokenizer.json", "sub_directory/tokenizer.json"),
            ("SUB_DIRECTORY/config.json", "sub_directory/config.json"),
        ],
    )
    def test_a_name_listed_in_another_case_without_inode_numbers_is_not_refused(
        self, tmp_path: Path, listed: str, existing: str
    ):
        # A FUSE filesystem that does not number the entries it lists, and numbers each
        # name it is asked for afresh (smbnetfs), in front of an SMB server that does not
        # keep the case of names (preserve case = no): the only name listed for the
        # checkpoint's, in another case, finds an entry that looks the same.
        (tmp_path / existing).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / existing).write_bytes(b"old")

        def listing(path: Path, names: list[str]) -> list[Any]:
            return [_Listed(name, _FUSE_UNKNOWN_INO) for name in names]

        with (
            patch.object(Path, "stat", self._stat_reading(tmp_path, listed, existing)),
            _listing(listing),
        ):
            destinations, _, found_files = _download._check_destinations(tmp_path, [listed])

        assert destinations == {listed: Path(listed).parts}
        assert found_files.keys() == {Path(listed).parts}

    @pytest.mark.parametrize(
        "differs",
        [
            *_COMPARED,
            "listed twice",
            "in Unicode only",
            "with a trailing dot",
            "listed with a number",
            "found as unnumbered",
            "cannot be looked up",
        ],
    )
    def test_a_name_listed_in_another_case_without_inode_numbers_for_another_entry_is_refused(
        self, tmp_path: Path, differs: str
    ):
        # Without inode numbers, the only name listed for KEY.json in another case counts
        # only if the entry it finds looks the same in every way compared (another file
        # rarely does), it is the only such name, it differs only in the case of ASCII
        # letters (not as the Kelvin sign K differs from K, nor by a trailing dot that
        # Windows and SMB servers read past), and nothing in the listing
        # is numbered. A found entry whose own number is the one such listings use does
        # not match them by it, and a listed name that cannot be looked up (gone since it
        # was listed) matches nothing.
        existing = {"in Unicode only": "\u212aey.json", "with a trailing dot": "key.json."}.get(
            differs, "key.json"
        )
        (tmp_path / existing).write_bytes(b"old")
        real_stat = Path.stat

        def stat(self: Path, *, follow_symlinks: bool = True) -> Any:
            if self == tmp_path / existing and differs == "cannot be looked up":
                raise FileNotFoundError(errno.ENOENT, "No such file or directory", str(self))
            if self != tmp_path / "KEY.json":
                return real_stat(self, follow_symlinks=follow_symlinks)
            found = real_stat(tmp_path / existing, follow_symlinks=follow_symlinks)
            if differs in _COMPARED:
                return _Changed(found, **{differs: getattr(found, differs) + 1})
            if differs == "found as unnumbered":
                return _Changed(found, st_ino=_FUSE_UNKNOWN_INO, st_size=found.st_size + 1)
            return found

        def listing(path: Path, names: list[str]) -> list[Any]:
            number = 7 if differs == "listed with a number" else _FUSE_UNKNOWN_INO
            listed = [_Listed(name, number) for name in names]
            if differs == "listed twice":
                listed.append(_Listed("Key.json", _FUSE_UNKNOWN_INO))
            return listed

        with patch.object(Path, "stat", stat), _listing(listing):
            with pytest.raises(WeightsDownloadError, match="does not list it under that name"):
                _download._check_destinations(tmp_path, ["KEY.json"])

    @pytest.mark.parametrize(
        ("alias", "victim", "planted"),
        [
            ("TRAINXYE.TXT", "training_notes.txt", "trainxye.txt"),
            ("NOTESXUH/x.json", "notes_directory/x.json", "notesxuh/x.json"),
        ],
    )
    def test_a_name_listed_in_another_case_without_inode_numbers_is_refused_if_others_look_the_same(
        self, tmp_path: Path, alias: str, victim: str, planted: str
    ):
        # An SMB mangled name made with a letter (mangling char = X) finds *victim*, listed
        # under its own name. The case variant of it planted next to it looks the same as
        # the victim (which a filesystem that reports times in whole seconds, and the
        # change time as the modification time, lets whoever owns a file arrange), but
        # is not taken for it: so does the victim.
        for rel in (victim, planted):
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / rel).write_bytes(b"theirs")
        victim_top, planted_top = (
            tmp_path / Path(victim).parts[0],
            tmp_path / Path(planted).parts[0],
        )
        stat_reading = self._stat_reading(tmp_path, alias, victim)

        def stat(self: Path, *, follow_symlinks: bool = True) -> Any:
            return stat_reading(
                victim_top if self == planted_top else self, follow_symlinks=follow_symlinks
            )

        def listing(path: Path, names: list[str]) -> list[Any]:
            return [_Listed(name, _FUSE_UNKNOWN_INO) for name in names]

        urls = {"a.json": "https://storage/a", alias: "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))

        with (
            _patched(service_client, {}) as urlopen,
            patch.object(Path, "stat", stat),
            _listing(listing),
        ):
            with pytest.raises(
                WeightsDownloadError, match="does not list it under that name"
            ) as raised:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert f"only as {Path(planted).parts[0]!r}" in str(raised.value)
        assert "another entry there looks the same" in str(raised.value)
        urlopen.assert_not_called()
        assert (tmp_path / victim).read_bytes() == b"theirs"
        assert (tmp_path / planted).read_bytes() == b"theirs"
        assert not (tmp_path / "a.json").exists()

    @pytest.mark.parametrize(
        ("alias", "victim", "planted"),
        [
            ("TRAINXYE.TXT", "training_notes.txt", "trainxye.txt"),
            ("TRAINXYE.txt", "training_notes.txt", "TrainXye.txt"),
            ("NOTESXUH/x.json", "notes_directory/x.json", "notesxuh/x.json"),
        ],
    )
    def test_a_name_whose_entry_is_left_out_of_the_listing_is_not_taken_for_a_lookalike(
        self, tmp_path: Path, alias: str, victim: str, planted: str
    ):
        # An SMB server set to hide what the user cannot write (hide unwriteable files)
        # leaves the victim, made read-only, out of its listing, but finds it by its
        # mangled name (mangling char = X). The only entry listed for that name, in
        # another case, looks the same as the victim, and is not taken for it.
        for rel in (victim, planted):
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / rel).write_bytes(b"theirs")
        victim_top, planted_top = (
            tmp_path / Path(victim).parts[0],
            tmp_path / Path(planted).parts[0],
        )
        stat_reading = self._stat_reading(tmp_path, alias, victim)

        def stat(self: Path, *, follow_symlinks: bool = True) -> Any:
            return stat_reading(
                victim_top if self == planted_top else self, follow_symlinks=follow_symlinks
            )

        def listing(path: Path, names: list[str]) -> list[Any]:
            return [_Listed(n, _FUSE_UNKNOWN_INO) for n in names if path / n != victim_top]

        urls = {"a.json": "https://storage/a", alias: "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))

        with (
            _patched(service_client, {}) as urlopen,
            patch.object(Path, "stat", stat),
            _listing(listing),
        ):
            with pytest.raises(
                WeightsDownloadError, match="does not list it under that name"
            ) as raised:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert f"only as {Path(planted).parts[0]!r}" in str(raised.value)
        urlopen.assert_not_called()
        assert (tmp_path / victim).read_bytes() == b"theirs"
        assert (tmp_path / planted).read_bytes() == b"theirs"
        assert not (tmp_path / "a.json").exists()

    @pytest.mark.parametrize(
        ("listed", "existing"),
        [
            ("TRAIN_YE.TXT", "train_ye.txt"),
            ("NOTES-UH/x.json", "notes-uh/x.json"),
            ("sub/A_B", "sub/a_b"),
            ("TRAINXYE.TXT", "trainxye.txt"),
            ("README.md", "readme.md"),
            ("SUB/config.json", "sub/config.json"),
        ],
    )
    def test_a_name_shaped_like_an_8_3_name_is_refused_in_another_case_without_numbers(
        self, tmp_path: Path, listed: str, existing: str
    ):
        # The entry it finds may well be the one listed in another case. But an SMB
        # server reads a name of that shape as the longer name it stands for (mangling
        # method = hash, where the mangling char can be a letter), and the entry listed
        # under that name could be made to look the same as the case variant, or left
        # out of the listing (hide unwriteable files).
        (tmp_path / existing).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / existing).write_bytes(b"old")

        def listing(path: Path, names: list[str]) -> list[Any]:
            return [_Listed(name, _FUSE_UNKNOWN_INO) for name in names]

        with (
            patch.object(Path, "stat", self._stat_reading(tmp_path, listed, existing)),
            _listing(listing),
        ):
            with pytest.raises(
                WeightsDownloadError, match="does not list it under that name"
            ) as raised:
                _download._check_destinations(tmp_path, [listed])

        assert "the shape of an 8.3 name" in str(raised.value)

    def test_a_name_listed_in_another_case_without_inode_numbers_is_compared_as_it_is(
        self, tmp_path: Path
    ):
        # A symlink there is compared as the symlink, not as the entry it points to.
        (tmp_path / "target.json").write_bytes(b"target")
        try:
            (tmp_path / "key.json").symlink_to("target.json")
        except OSError:
            pytest.skip("cannot make symlinks here")

        def listing(path: Path, names: list[str]) -> list[Any]:
            return [_Listed(name, _FUSE_UNKNOWN_INO) for name in names]

        with (
            patch.object(Path, "stat", self._stat_reading(tmp_path, "KEY.json", "key.json")),
            _listing(listing),
        ):
            _, _, found_files = _download._check_destinations(tmp_path, ["KEY.json"])

        assert found_files.keys() == {("KEY.json",)}

    @pytest.mark.parametrize(
        ("name", "mangled"),
        [
            ("TRAIN_YE.TXT", True),
            ("NOTES-UH", True),
            ("A_B", True),
            ("_", True),
            ("ABCDE_GH.TXT", True),
            ("AB.C_D.E", True),
            ("A_B.T-T", True),
            ("TRAINXYE.TXT", True),
            ("README.md", True),
            ("LICENSE", True),
            ("ABCDEFGH", True),
            ("ABCDE_GHI.TXT", False),
            ("ABCDEFGHI", False),
            ("A_B.TXTS", False),
            ("config.json", False),
            ("adapter_config.json", False),
            (".a_b", False),
        ],
    )
    def test_a_name_has_the_shape_of_an_8_3_name(self, name: str, mangled: bool):
        # Eight characters at most before the last dot (one at least), and three at most
        # after it.
        assert _download._may_be_mangled(name) is mangled

    @pytest.mark.parametrize(
        ("entry", "looks", "listed"),
        [
            ("tokenizer.json", "the same", True),
            ("tokenizer.json", "different", False),
            ("tokenizer.json", "gone", False),
            ("tokenizer.json", "not found", False),
            ("tokenizer.json", "unreadable", False),
            ("other.json", "the same", False),
            ("other.json", "gone", True),
            ("other.json", "not found", True),
            ("other.json", "unreadable", False),
        ],
    )
    def test_the_only_name_listed_in_another_case_must_find_the_only_entry_that_looks_the_same(
        self, tmp_path: Path, entry: str, looks: str, listed: bool
    ):
        # Without inode numbers, Tokenizer.json counts as listed under tokenizer.json only
        # if that finds an entry that looks the same as the one Tokenizer.json finds, and
        # no other name listed does. One gone since it was listed (None, or not found) looks like
        # nothing; one that cannot be looked up could look like anything.
        (tmp_path / "a").write_bytes(b"a")
        (tmp_path / "b").write_bytes(b"bb")
        found, different = os.stat(tmp_path / "a"), os.stat(tmp_path / "b")
        results: dict[str, os.stat_result | OSError | None] = {
            "the same": found,
            "different": different,
            "gone": None,
            "not found": FileNotFoundError(errno.ENOENT, "No such file or directory"),
            "unreadable": OSError(errno.EIO, "Input/output error"),
        }
        looked_up = {"tokenizer.json": found, "other.json": different, entry: results[looks]}

        def lstat(name: str) -> os.stat_result | None:
            result = looked_up[name]
            if isinstance(result, OSError):
                raise result
            return result

        numbered: dict[str, int | None] = dict.fromkeys(looked_up, _FUSE_UNKNOWN_INO)
        assert _download._lists_as(numbered, "Tokenizer.json", found, lstat) is listed

    @pytest.mark.parametrize(
        ("name", "listed", "own", "counts"),
        [
            ("tokenizer.json", {"Tokenizer.json": _FUSE_UNKNOWN_INO}, {"tokenizer.json"}, True),
            ("tokenizer.json", {"Tokenizer.json": _FUSE_UNKNOWN_INO}, {"other.json"}, False),
            ("tokenizer.json", {"Tokenizer.json": _FUSE_UNKNOWN_INO}, set(), False),
            (
                "tokenizer.json",
                {"Tokenizer.json": _FUSE_UNKNOWN_INO, "TOKENIZER.json": _FUSE_UNKNOWN_INO},
                {"tokenizer.json"},
                False,
            ),
            ("tokenizer.json", {"Tokenizer.json": 7}, {"tokenizer.json"}, False),
            ("readme.md", {"README.md": _FUSE_UNKNOWN_INO}, {"readme.md"}, False),
            ("tokenizer.json", {"other.json": _FUSE_UNKNOWN_INO}, {"tokenizer.json"}, False),
        ],
    )
    def test_a_name_this_download_moved_a_file_to_counts_as_listed_in_another_case(
        self, tmp_path: Path, name: str, listed: dict[str, int], own: set[str], counts: bool
    ):
        # Under another spelling of a name this download has moved one of its files to
        # (a checkpoint can list Tokenizer.json and tokenizer.json), a FUSE filesystem
        # can still show the details of the entry it replaced: the only spelling listed,
        # without numbers, counts whatever it finds, if the name has no 8.3 shape.
        (tmp_path / "a").write_bytes(b"a")
        (tmp_path / "b").write_bytes(b"bb")
        found, different = os.stat(tmp_path / "a"), os.stat(tmp_path / "b")
        numbered: dict[str, int | None] = dict(listed)
        assert _download._lists_as(numbered, name, found, lambda _: different, own) is counts

    @pytest.mark.parametrize("fuse", ["details-kept", "fresh", "renumbered"])
    def test_a_name_this_download_moved_a_file_to_in_another_case_is_refused(
        self, tmp_path: Path, file_ops_mode: bool, fuse: str
    ):
        # A checkpoint listing Tokenizer.json and tokenizer.json, downloaded again where
        # case is ignored and no inode numbers are listed: Tokenizer.json replaces the file
        # there first, after which tokenizer.json finds that file. Replacing it would lose
        # it, and moving it aside, take it for an original: the download fails. Also where
        # it is found under another number, but looks like it. Where the name still shows
        # the details of the file it replaced, that is told only once the file is moved
        # aside, and it is moved back.
        details_kept = fuse == "details-kept"
        (tmp_path / "tokenizer.json").write_bytes(b"old tokenizer")
        (tmp_path / "config.json").write_bytes(b"old config")
        urls = {
            "Tokenizer.json": "https://storage/a",
            "config.json": "https://storage/b",
            "tokenizer.json": "https://storage/c",
        }
        service_client, _, _ = _clients(_urls_response(urls))
        bodies = {
            "https://storage/a": b"upper",
            "https://storage/b": b"new config",
            "https://storage/c": b"lower",
        }
        aside: list[str] = []
        real_move = _Dir.move

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if dst.path != tmp_path and dst_name.startswith("backup-"):
                aside.append(dst_name)
            real_move(self, name, dst, dst_name)

        with (
            patch.object(_Dir, "move", move),
            _patched(service_client, bodies),
            _fuse_ignoring_case(
                {tmp_path}, details_kept=details_kept, renumbered=fuse == "renumbered"
            ),
            pytest.raises(WeightsDownloadError) as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        message = str(raised.value)
        assert (
            f"{tmp_path / 'tokenizer.json'} finds the file this download has just moved to "
            "'Tokenizer.json': the checkpoint has names that differ only in case, which this "
            "filesystem does not keep apart"
        ) in message
        assert message.endswith("Files already there were restored."), message
        assert aside == ["backup-0", "backup-1", "backup-2"][: 3 if details_kept else 2]
        # (Restored under the spelling the checkpoint gives it, which this filesystem reads
        # the same.)
        assert {p.name.lower(): p.read_bytes() for p in tmp_path.iterdir()} == {
            "tokenizer.json": b"old tokenizer",
            "config.json": b"old config",
        }

    @pytest.mark.parametrize(
        "outcome", ["fails", "stuck", "unknown", "taken", "gone", "interrupted"]
    )
    def test_a_file_moved_in_for_a_name_in_another_case_is_not_called_an_original(
        self,
        tmp_path: Path,
        file_ops_mode: bool,
        outcome: str,
        caplog: pytest.LogCaptureFixture,
    ):
        # As above, where tokenizer.json still shows the details of the file Tokenizer.json
        # replaced: the file moved in for Tokenizer.json is moved aside for tokenizer.json
        # before the download can tell, and the move back fails, or is interrupted. It is
        # not an original: it is given its staged name again, which the manifest says it
        # is, and goes with staging; where that fails too (stuck), staging cannot be looked
        # in (unknown), or another process has taken that name in staging since (taken,
        # where staging could not be made private), it is said to be the file moved in for
        # Tokenizer.json. Where it is gone from staging, nothing is said of it.
        (tmp_path / "tokenizer.json").write_bytes(b"old tokenizer")
        urls = {"Tokenizer.json": "https://storage/a", "tokenizer.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        bodies = {"https://storage/a": b"upper", "https://storage/b": b"lower"}
        real_move, real_lstat = _Dir.move, _Dir.lstat
        failed: list[str] = []
        staged: list[str] = []

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if dst.path == tmp_path and dst_name == "Tokenizer.json":
                staged.append(name)
            if name == "backup-1" and (dst.path == tmp_path or outcome == "stuck"):
                if outcome == "interrupted":
                    raise KeyboardInterrupt
                if outcome == "gone":
                    self.unlink(name)
                if outcome == "taken":
                    (self.path / staged[0]).write_bytes(b"theirs")
                failed.append(name)
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            real_move(self, name, dst, dst_name)

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            if outcome == "unknown" and failed and name == "backup-1":
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            return real_lstat(self, name)

        with (
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "lstat", lstat),
            _patched(service_client, bodies),
            _fuse_ignoring_case({tmp_path}, details_kept=True),
            caplog.at_level(logging.WARNING, logger=_download.__name__),
            pytest.raises(
                KeyboardInterrupt if outcome == "interrupted" else WeightsDownloadError
            ) as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        stagings = [p for p in tmp_path.iterdir() if _is_staging_name(p.name)]
        if outcome == "interrupted":
            assert (
                "lists them): Tokenizer.json as backup-0, backup-1 (not an original: the file "
                "moved in for Tokenizer.json)."
            ) in caplog.text
            (staging,) = stagings
            assert (staging / "backup-1").read_bytes() == b"upper"
            assert (staging / "backup-0").read_bytes() == b"old tokenizer"
            return
        assert {p.name.lower(): p.read_bytes() for p in tmp_path.iterdir() if p.is_file()} == {
            "tokenizer.json": b"old tokenizer"
        }
        message = str(raised.value)
        assert "originals are kept" not in message
        if outcome in ("fails", "gone"):
            assert message.endswith("Files already there were restored."), message
            assert "backup-1" not in message
            assert stagings == []
            return
        (staging,) = stagings
        assert (staging / "backup-1").read_bytes() == b"upper"
        assert (
            "The move was not entirely undone: these files moved in were moved aside into "
            f"{staging} again, for names of the checkpoint that this filesystem reads as "
            "theirs, and could not be moved back; they are not originals: Tokenizer.json as "
            "backup-1."
        ) in message
        if outcome == "taken":
            assert (staging / staged[0]).read_bytes() == b"theirs"

    def test_a_file_moved_in_for_a_name_in_another_case_and_changed_since_is_still_told(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # As above, but another process writes to the file moved in for Tokenizer.json
        # before tokenizer.json finds it: it no longer looks like the file moved in, but
        # has its number, and is still told for it. As it is not the file moved in, the
        # rollback leaves it, and the original it replaced, in staging, is named.
        (tmp_path / "tokenizer.json").write_bytes(b"old tokenizer")
        urls = {"Tokenizer.json": "https://storage/a", "tokenizer.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        bodies = {"https://storage/a": b"upper", "https://storage/b": b"lower"}
        real_move = _Dir.move

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            real_move(self, name, dst, dst_name)
            if dst.path == tmp_path and dst_name == "Tokenizer.json":
                with open(tmp_path / "Tokenizer.json", "ab") as f:
                    f.write(b" changed")

        with (
            patch.object(_Dir, "move", move),
            _patched(service_client, bodies),
            _fuse_ignoring_case({tmp_path}, details_kept=False),
            pytest.raises(WeightsDownloadError) as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        (staging,) = (p for p in tmp_path.iterdir() if _is_staging_name(p.name))
        assert (
            f"{tmp_path / 'tokenizer.json'} finds the file this download has just moved to "
            "'Tokenizer.json'"
        ) in str(raised.value)
        assert (tmp_path / "Tokenizer.json").read_bytes() == b"upper changed"
        assert (staging / "backup-0").read_bytes() == b"old tokenizer"

    @pytest.mark.parametrize(
        ("link", "twin"),
        [("b.json", None), ("sub/a.JSON", None), ("b.json", "B.json")],
        ids=["other name", "other directory", "beside its twin"],
    )
    def test_another_name_for_a_file_moved_in_is_not_taken_for_another_case_of_its_name(
        self, tmp_path: Path, file_ops_mode: bool, link: str, twin: str | None
    ):
        # Once a.json has been moved in, another process gives it another name the
        # checkpoint lists (one that is not a.json in another case, or a.JSON in another
        # directory). That entry is replaced, as one another download of the checkpoint
        # puts there is: a.json and that name do not differ only in case, even where the
        # checkpoint also lists that name in another case (B.json, on a filesystem that
        # keeps case apart, moved in before a.json).
        if twin is not None and _folds_case(tmp_path):
            pytest.skip("the filesystem does not keep case apart")
        (tmp_path / "sub").mkdir()
        urls = {"a.json": "https://storage/a", link: "https://storage/b"}
        if twin is not None:
            urls[twin] = "https://storage/c"
        service_client, _, _ = _clients(_urls_response(urls))
        bodies = {"https://storage/a": b"a", "https://storage/b": b"b", "https://storage/c": b"cc"}
        real_move = _Dir.move

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            real_move(self, name, dst, dst_name)
            if dst.path == tmp_path and dst_name == "a.json":
                os.link(tmp_path / "a.json", tmp_path / link)

        with patch.object(_Dir, "move", move), _patched(service_client, bodies):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.json").read_bytes() == b"a"
        assert (tmp_path / link).read_bytes() == b"b"
        assert (tmp_path / "a.json").stat().st_nlink == 1
        if twin is not None:
            assert (tmp_path / twin).read_bytes() == b"cc"

    def test_a_name_moved_to_in_one_directory_is_not_taken_for_one_in_another(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # Another process makes sub/TOKENIZER.JSON while the download runs, and another
        # name for the same file there: the only spelling listed of sub/tokenizer.json
        # does not find the only entry that looks the same, and that the download moved
        # a file to tokenizer.json's spelling elsewhere does not make it its own. As
        # another process is moving files in, the new file moved where there was none
        # is left there, and named.
        (tmp_path / "sub").mkdir()
        urls = {"Tokenizer.json": "https://storage/a", "sub/tokenizer.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        bodies = {"https://storage/a": b"upper", "https://storage/b": b"lower"}

        def someone_makes_it() -> None:
            theirs = tmp_path / "sub" / "TOKENIZER.JSON"
            if not theirs.exists():
                theirs.write_bytes(b"theirs")
                os.link(theirs, tmp_path / "sub" / "other.json")

        with (
            _patched(service_client, bodies, on_read=someone_makes_it),
            _fuse_ignoring_case({tmp_path, tmp_path / "sub"}, details_kept=False),
            pytest.raises(
                WeightsDownloadError, match="was not there when the download started"
            ) as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert "try again" in str(raised.value)
        assert "left where there were none when the download started" in str(raised.value)
        assert str(raised.value).endswith(": Tokenizer.json.")
        assert sorted(p.name for p in tmp_path.iterdir()) == ["Tokenizer.json", "sub"]
        assert (tmp_path / "Tokenizer.json").read_bytes() == b"upper"
        assert sorted(p.name for p in (tmp_path / "sub").iterdir()) == [
            "TOKENIZER.JSON",
            "other.json",
        ]
        assert (tmp_path / "sub" / "TOKENIZER.JSON").read_bytes() == b"theirs"
        assert (tmp_path / "sub" / "other.json").read_bytes() == b"theirs"

    @pytest.mark.parametrize("existed", [True, False], ids=["replacing", "new"])
    @pytest.mark.parametrize("numbered", [True, False], ids=["numbered", "unnumbered"])
    @pytest.mark.parametrize("names", [("x.json", "x.json"), ("A.md", "a.md")])
    def test_names_differing_only_in_the_case_of_a_directory_that_exists_are_refused(
        self,
        tmp_path: Path,
        file_ops_mode: bool,
        existed: bool,
        numbered: bool,
        names: tuple[str, str],
    ):
        # The checkpoint has Subdirectory/<name> and subdirectory/<name> (in another
        # case), and subdirectory exists, which a filesystem that ignores case finds for
        # Subdirectory too: the second finds the file the download has just moved in for
        # the first (or, where listings give no inode numbers, its directory lists that
        # one only, by another name). Refused, not taken for an original and replaced,
        # and the move undone. (Where listings give no inode numbers, a name with the
        # shape of an 8.3 name that its directory lists only in another case is refused
        # before anything is moved: see
        # test_a_name_shaped_like_an_8_3_name_is_refused_in_another_case_without_numbers.)
        (tmp_path / "subdirectory").mkdir()
        (tmp_path / "config.json").write_bytes(b"old config")
        if existed:
            (tmp_path / "subdirectory" / names[1]).write_bytes(b"old")
        rels = (f"Subdirectory/{names[0]}", f"subdirectory/{names[1]}", "config.json")
        urls = {rel: f"https://storage/{rel}" for rel in rels}
        service_client, _, _ = _clients(_urls_response(urls))
        bodies = {url: rel.encode() for rel, url in urls.items()}

        with (
            _patched(service_client, bodies),
            _ignoring_case(tmp_path, numbered=numbered),
            pytest.raises(WeightsDownloadError) as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        message = str(raised.value)
        if existed and not numbered and names[0] != names[1]:
            assert message.startswith("Cannot download 'Subdirectory/A.md'"), message
        else:
            assert "differ only in case" in message, message
            assert "try again" not in message
            assert message.endswith("Files already there were restored."), message
        assert sorted(p.name for p in tmp_path.iterdir()) == ["config.json", "subdirectory"]
        assert (tmp_path / "config.json").read_bytes() == b"old config"
        # (Restored under either spelling, which this filesystem reads the same.)
        assert {p.name.lower(): p.read_bytes() for p in (tmp_path / "subdirectory").iterdir()} == (
            {names[1]: b"old"} if existed else {}
        )

    @pytest.mark.parametrize(
        ("first", "second", "listing"),
        [
            ("X/a.json", "x/b.json", "lists it only as 'X', which this download has just made"),
            ("foo", "FOO/bar.json", "lists only 'foo' for it and another file of the checkpoint"),
        ],
        ids=["directory", "file"],
    )
    def test_a_directory_beside_one_made_or_a_file_moved_in_under_another_spelling_is_refused(
        self, tmp_path: Path, file_ops_mode: bool, first: str, second: str, listing: str
    ):
        # As above, where the second is a directory the download is to make in
        # subdirectory, beside the directory it has just made, or the file it has just
        # moved in, for the first, in Subdirectory, which is subdirectory under another
        # spelling: it cannot be made. Refused as such, not as one another process made.
        (tmp_path / "subdirectory").mkdir()
        (tmp_path / "config.json").write_bytes(b"old config")
        rels = (f"Subdirectory/{first}", f"subdirectory/{second}", "config.json")
        urls = {rel: f"https://storage/{rel}" for rel in rels}
        service_client, _, _ = _clients(_urls_response(urls))

        with (
            _patched(service_client, dict.fromkeys(urls.values(), b"new")),
            _ignoring_case(tmp_path),
            pytest.raises(WeightsDownloadError, match="differ only in case") as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert listing in str(raised.value)
        assert "try again" not in str(raised.value)
        assert str(raised.value).endswith("Files already there were restored."), raised.value
        assert sorted(p.name for p in tmp_path.iterdir()) == ["config.json", "subdirectory"]
        assert (tmp_path / "config.json").read_bytes() == b"old config"
        assert list((tmp_path / "subdirectory").iterdir()) == []

    @pytest.mark.parametrize("where", ["same directory", "directories"])
    def test_files_alike_under_names_differing_only_in_case_are_both_downloaded(
        self, tmp_path: Path, file_ops_mode: bool, where: str
    ):
        # A filesystem that keeps case apart, where another download of the checkpoint
        # (another rank) has moved its files in already, its tokenizer.json written
        # within the same tick of the clock as this download's Tokenizer.json, so that
        # it looks like the file just moved in (emulated by giving it that file's
        # modification time). It is not that file: the directory lists both names.
        if _folds_case(tmp_path):
            pytest.skip("the filesystem does not keep case apart")
        upper, lower = (
            ("Tokenizer.json", "tokenizer.json")
            if where == "same directory"
            else ("Sub/tokenizer.json", "sub/tokenizer.json")
        )
        for rel in (upper, lower):
            (tmp_path / rel).parent.mkdir(exist_ok=True)
            (tmp_path / rel).write_bytes(b"same")
        urls = {upper: "https://storage/a", lower: "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        bodies = {"https://storage/a": b"SAME", "https://storage/b": b"same"}
        real_move = _Dir.move

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            real_move(self, name, dst, dst_name)
            if dst.path / dst_name == tmp_path / upper:
                new = (tmp_path / upper).stat()
                os.utime(tmp_path / lower, ns=(new.st_atime_ns, new.st_mtime_ns))

        with patch.object(_Dir, "move", move), _patched(service_client, bodies):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / upper).read_bytes() == b"SAME"
        assert (tmp_path / lower).read_bytes() == b"same"
        assert not [p for p in tmp_path.iterdir() if _is_staging_name(p.name)]

    @pytest.mark.parametrize("renumbered", [False, True], ids=["numbered", "renumbered"])
    def test_a_name_differing_only_in_case_is_refused_where_its_directory_cannot_be_listed(
        self, tmp_path: Path, file_ops_mode: bool, renumbered: bool
    ):
        # The output directory can be searched and written but not read (a drop box): it
        # cannot be listed, so the second name, which finds the file just moved in for
        # the first, is told by that file's number, or, where a FUSE filesystem numbers
        # each name it is given afresh (smbnetfs), by how it looks, the directory being
        # taken to read both names as one (see _Tree.read_as_one). Refused as such, not as
        # an entry another process made, and the file moved in for the first removed again.
        urls = {"Tokenizer.json": "https://storage/a", "tokenizer.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        bodies = {"https://storage/a": b"upper", "https://storage/b": b"lower"}
        real_scan_numbered, real_listdir = _download._scan_numbered, _Dir.listdir

        def scan_numbered(directory: Path | int) -> dict[str, int | None]:
            # (os.stat takes a descriptor as well as a path: no /proc needed.)
            if os.path.samestat(os.stat(directory), os.stat(tmp_path)):
                raise PermissionError(errno.EACCES, os.strerror(errno.EACCES))
            return real_scan_numbered(directory)

        def listdir(self: _Dir) -> list[str]:
            if self.path == tmp_path:
                raise PermissionError(errno.EACCES, os.strerror(errno.EACCES))
            return real_listdir(self)

        with (
            _patched(service_client, bodies),
            _ignoring_case(tmp_path),
            patch.object(_download, "_scan_numbered", scan_numbered),
            patch.object(_Dir, "listdir", listdir),
        ):
            ignoring_lstat = _Dir.lstat

            def lstat(self: _Dir, name: str) -> Any:
                found = ignoring_lstat(self, name)
                if (
                    renumbered
                    and found is not None
                    and self.path / name == tmp_path / "tokenizer.json"
                ):
                    return _Changed(found, st_ino=zlib.crc32(name.encode()))
                return found

            with (
                patch.object(_Dir, "lstat", lstat),
                pytest.raises(WeightsDownloadError, match="differ only in case") as raised,
            ):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (
            f"{tmp_path / 'tokenizer.json'} finds the file this download has just moved to "
            "'Tokenizer.json'"
        ) in str(raised.value)
        assert str(raised.value).endswith("Files already there were restored."), raised.value
        assert not [p for p in tmp_path.iterdir() if not _is_staging_name(p.name)]

    @pytest.mark.parametrize(
        ("a", "b", "listed", "gone", "one"),
        [
            (("Sub", "x.json"), ("Sub", "x.json"), None, False, True),
            (("Sub", "x.json"), ("sub", "x.json"), ["Sub", "other"], False, True),
            (("Sub", "x.json"), ("sub", "x.json"), ["Sub", "sub"], False, False),
            (("Sub", "x.json"), ("sub", "x.json"), OSError, False, True),
            (("Sub", "x.json"), ("Other", "x.json"), ["Sub", "Other"], False, False),
            (("Sub", "x.json"), ("sub",), ["Sub"], False, False),
            (("X.json",), ("x.json",), [], True, True),
            (("X.json",), ("x.json",), [], False, False),
            (("X.json",), ("x.json",), ["X.json"], True, False),
            (("Sub", "x.json"), ("sub", "x.json"), ["Sub"], True, True),
        ],
        ids=[
            "same",
            "one listed",
            "both listed",
            "unlistable",
            "other name",
            "other length",
            "gone",
            "none listed",
            "gone but listed",
            "gone from a directory listed",
        ],
    )
    def test_two_paths_are_one_where_their_directory_lists_one_entry_for_both(
        self,
        tmp_path: Path,
        file_ops_mode: bool,
        a: tuple[str, ...],
        b: tuple[str, ...],
        listed: list[str] | type[OSError] | None,
        gone: bool,
        one: bool,
    ):
        # Two paths that differ only in case are one where, wherever they differ, their
        # directory lists a single entry by either name (none in the directory the entry
        # *b* found was in, where it has been moved away since), or cannot be listed: a
        # filesystem that keeps case apart lists both. Paths that differ otherwise, or in
        # length, are never one.
        def listdir(self: _Dir) -> list[str]:
            assert self.path == tmp_path
            assert listed is not None, "the same path needs no listing"
            if not isinstance(listed, list):
                raise listed(errno.EIO, os.strerror(errno.EIO))
            return listed

        with (
            _Dir.open(tmp_path) as root,
            root.new_staging_subdir() as staging,
            patch.object(_Dir, "listdir", listdir),
        ):
            tree = _download._Tree(root, staging, {})
            try:
                assert tree.read_as_one(a, b, gone=gone) is one
            finally:
                tree.close()

    @pytest.mark.parametrize("details_kept", [True, False])
    def test_a_checkpoint_with_names_differing_only_in_case_is_refused_as_such(
        self, tmp_path: Path, file_ops_mode: bool, details_kept: bool
    ):
        # Where case is ignored, the second name finds the file this download has just
        # moved to the first. Trying again cannot help, and nothing is left behind.
        urls = {"README.md": "https://storage/a", "readme.md": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        bodies = {"https://storage/a": b"upper", "https://storage/b": b"lower"}

        with (
            _patched(service_client, bodies),
            _fuse_ignoring_case({tmp_path}, details_kept=details_kept),
            pytest.raises(WeightsDownloadError, match="differ only in case") as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert "try again" not in str(raised.value)
        assert "where this download has just moved another file of the checkpoint" in str(
            raised.value
        )
        assert "Files already there were restored." in str(raised.value)
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize("listed", ["as made", "lower", "upper"])
    @pytest.mark.parametrize("under", ["", "d/"])
    def test_a_checkpoint_with_directories_differing_only_in_case_is_refused_as_such(
        self, tmp_path: Path, file_ops_mode: bool, under: str, listed: str
    ):
        # Where case is ignored, sub cannot be made beside Sub, which this download has
        # just made (in the output directory, or in a directory it has made there), and
        # which the filesystem lists as it was made (exFAT) or in a case of its own, even
        # as sub (an SMB share with "preserve case = no", lowntfs-3g with ignore_case):
        # trying again cannot help, and no other process need be moving files in, so the
        # move is undone, and the directories it made are removed.
        (tmp_path / "A.json").write_bytes(b"old")
        names = ("A.json", f"{under}Sub/a.json", f"{under}sub/b.json")
        urls = {name: f"https://storage/{name}" for name in names}
        service_client, _, _ = _clients(_urls_response(urls))
        as_listed: Callable[[str], str] = {
            "as made": str,
            "lower": str.lower,
            "upper": str.upper,
        }[listed]
        real_listdir = _Dir.listdir

        def listdir(self: _Dir) -> list[str]:
            names = real_listdir(self)
            if self.path != tmp_path / under:
                return names
            return [as_listed(name) if name.lower() == "sub" else name for name in names]

        with (
            _patched(service_client, dict.fromkeys(urls.values(), b"new")),
            _mkdir_ignoring_case(tmp_path / under) as refused,
            patch.object(_Dir, "listdir", listdir),
            pytest.raises(WeightsDownloadError, match="differ only in case") as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert refused == ["sub"]
        listing = (
            "lists it only as 'Sub'"
            if listed == "as made"
            else f"lists only {as_listed('Sub')!r} for it and 'Sub'"
        )
        assert (
            f"{listing}, which this download has just made for another directory of the "
            "checkpoint: the checkpoint has names that differ only in case" in str(raised.value)
        )
        assert "try again" not in str(raised.value)
        assert str(raised.value).endswith("Files already there were restored.")
        assert (tmp_path / "A.json").read_bytes() == b"old"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["A.json"]

    def test_a_checkpoint_with_a_file_and_a_directory_differing_only_in_case_is_refused(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # As above, where original cannot be made because of the file Original, which this
        # download has just moved in.
        (tmp_path / "config.json").write_bytes(b"old")
        names = ("Original", "config.json", "original/params.json")
        urls = {name: f"https://storage/{name}" for name in names}
        service_client, _, _ = _clients(_urls_response(urls))

        with (
            _patched(service_client, dict.fromkeys(urls.values(), b"new")),
            _mkdir_ignoring_case(tmp_path) as refused,
            pytest.raises(WeightsDownloadError, match="differ only in case") as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert refused == ["original"]
        assert (
            "lists only 'Original' for it and another file of the checkpoint, which this "
            "download has just moved there: the checkpoint has names that differ only in case"
            in str(raised.value)
        )
        assert "try again" not in str(raised.value)
        assert str(raised.value).endswith("Files already there were restored.")
        assert sorted(p.name for p in tmp_path.iterdir()) == ["config.json"]
        assert (tmp_path / "config.json").read_bytes() == b"old"

    def test_a_file_whose_name_finds_a_directory_made_for_its_case_twin_is_refused(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # As above, the other way round: Original, moved in first, is a directory this
        # download has made, which the filesystem then finds for the file original.
        (tmp_path / "config.json").write_bytes(b"old")
        names = ("Original/params.json", "config.json", "original")
        urls = {name: f"https://storage/{name}" for name in names}
        service_client, _, _ = _clients(_urls_response(urls))

        with (
            _patched(service_client, dict.fromkeys(urls.values(), b"new")),
            _fuse_ignoring_case({tmp_path}, details_kept=False),
            pytest.raises(WeightsDownloadError, match="differ only in case") as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (
            "lists it only as 'Original', which this download has just made for another "
            "directory of the checkpoint" in str(raised.value)
        )
        assert "is a directory" not in str(raised.value)
        assert str(raised.value).endswith("Files already there were restored.")
        assert sorted(p.name for p in tmp_path.iterdir()) == ["config.json"]
        assert (tmp_path / "config.json").read_bytes() == b"old"

    @pytest.mark.parametrize("error", ["out of descriptors", "interrupt"])
    def test_a_directory_made_but_not_yet_opened_is_removed_too(
        self, tmp_path: Path, file_ops_mode: bool, error: str
    ):
        # The move fails as it opens d, which it has just made, before d is checked.
        (tmp_path / "a.json").write_bytes(b"old")
        urls = {"a.json": "https://storage/a", "d/b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_subdir = _Dir.subdir

        def subdir(self: _Dir, name: str, *, listable: bool = False) -> _Dir:
            if name == "d" and self.path == tmp_path:
                if error == "interrupt":
                    raise KeyboardInterrupt
                raise OSError(errno.EMFILE, os.strerror(errno.EMFILE), str(self.path / name))
            return real_subdir(self, name, listable=listable)

        with (
            _patched(service_client, {"https://storage/a": b"new", "https://storage/b": b"new"}),
            patch.object(_Dir, "subdir", subdir),
            pytest.raises(KeyboardInterrupt if error == "interrupt" else WeightsDownloadError),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json"]
        assert (tmp_path / "a.json").read_bytes() == b"old"

    def test_an_interrupt_as_a_directory_is_made_leaves_nothing(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # A signal that comes in as d is made is raised at the next point where Python
        # runs signal handlers: as a function is entered or a call into C returns, which
        # can be before the move has taken note of d. At each, from the first once d
        # exists until the move has opened and checked it, d is removed with the rest of
        # the move.
        mkdir, open_checked = _Dir._mkdir.__code__, _download._Tree._open_checked.__code__
        point = 0
        while True:
            output_dir = tmp_path / str(point)
            output_dir.mkdir()
            (output_dir / "a.json").write_bytes(b"old")
            urls = {"a.json": "https://storage/a", "d/b.json": "https://storage/b"}
            service_client, _, _ = _clients(_urls_response(urls))
            making: list[bool] = []
            seen: list[str] = []
            checked: list[bool] = []

            def profile(
                frame: FrameType,
                event: str,
                arg: object,
                point: int = point,
                d: Path = output_dir / "d",
                making: list[bool] = making,
                seen: list[str] = seen,
                checked: list[bool] = checked,
            ) -> None:
                if event == "call" and frame.f_code is mkdir and frame.f_locals["name"] == "d":
                    making.append(True)
                elif event == "return" and frame.f_code is open_checked:
                    if frame.f_locals["rel"] == ("d",):
                        checked.append(True)
                        sys.setprofile(None)
                elif event in ("call", "c_return") and making and d.is_dir():
                    seen.append(event)
                    if len(seen) == point + 1:
                        sys.setprofile(None)
                        raise KeyboardInterrupt

            bodies = {"https://storage/a": b"new", "https://storage/b": b"new"}
            with _patched(service_client, bodies):
                sys.setprofile(profile)
                try:
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(output_dir))
                except KeyboardInterrupt:
                    pass
                finally:
                    sys.setprofile(None)

            if len(seen) <= point:
                # Past the last point: the move has gone on with d, and finished.
                assert checked
                assert (output_dir / "d" / "b.json").read_bytes() == b"new"
                break
            assert sorted(p.name for p in output_dir.iterdir()) == ["a.json"], (point, seen)
            assert (output_dir / "a.json").read_bytes() == b"old"
            point += 1
        assert point > 2

    def test_a_directory_removed_since_the_check_fails_the_move_with_try_again(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # d was there when the destinations were checked (made by another download of
        # the checkpoint, say, which has failed and removed it since): trying again helps.
        (tmp_path / "a.json").write_bytes(b"old")
        (tmp_path / "d").mkdir()
        urls = {"a.json": "https://storage/a", "d/b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))

        def another_download_removes_d() -> None:
            with suppress(FileNotFoundError):
                (tmp_path / "d").rmdir()

        with (
            _patched(
                service_client,
                {"https://storage/a": b"new", "https://storage/b": b"new"},
                on_read=another_download_removes_d,
            ),
            pytest.raises(
                WeightsDownloadError,
                match="Removed by another process while the download ran; try again",
            ) as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert str(raised.value).endswith("Files already there were restored.")
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json"]
        assert (tmp_path / "a.json").read_bytes() == b"old"

    @pytest.mark.parametrize("meanwhile", ["nothing", "file added", "replaced"])
    def test_an_undone_move_removes_the_directories_it_made_if_still_its_own_and_empty(
        self, tmp_path: Path, file_ops_mode: bool, meanwhile: str
    ):
        # The move fails as b.json is moved into d/e, which it made with d: once a.json
        # is restored, both are removed, but not one another process has put a file in
        # (d), or put another directory in place of (e, which it renamed to f).
        (tmp_path / "a.json").write_bytes(b"old")
        urls = {"a.json": "https://storage/a", "d/e/b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move = _Dir.move

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if name.startswith("file-") and dst_name == "b.json":
                if meanwhile == "file added":
                    (tmp_path / "d" / "theirs.json").write_bytes(b"theirs")
                elif meanwhile == "replaced":
                    (tmp_path / "d" / "e").rename(tmp_path / "d" / "f")
                    (tmp_path / "d" / "e").mkdir()
                raise PermissionError(errno.EACCES, os.strerror(errno.EACCES))
            real_move(self, name, dst, dst_name)

        with (
            _patched(service_client, {"https://storage/a": b"new", "https://storage/b": b"new"}),
            patch.object(_Dir, "move", move),
            pytest.raises(WeightsDownloadError, match="Permission denied") as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert str(raised.value).endswith("Files already there were restored.")
        assert (tmp_path / "a.json").read_bytes() == b"old"
        left = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
        assert (
            left
            == {
                "nothing": ["a.json"],
                "file added": ["a.json", "d", "d/theirs.json"],
                "replaced": ["a.json", "d", "d/e", "d/f"],
            }[meanwhile]
        )

    @pytest.mark.parametrize("failure", ["error", "interrupt"])
    def test_an_interrupt_as_made_directories_are_removed_keeps_the_originals_left(
        self, tmp_path: Path, file_ops_mode: bool, failure: str, caplog: pytest.LogCaptureFixture
    ):
        # As above, where another process has replaced the new a.json, so its original
        # stays in staging, which does not list it (an SMB server set to hide unwriteable
        # files leaves it out of its listings), and an interrupt comes as d is removed
        # (after an error, or after an interrupt too): the cleanup still keeps the
        # original and the manifest that says what it is, and the log says where.
        (tmp_path / "a.json").write_bytes(b"old")
        urls = {"a.json": "https://storage/a", "d/b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_listdir, real_rmdir = _Dir.move, _Dir.listdir, _Dir._rmdir

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if name.startswith("file-") and dst_name == "b.json":
                (tmp_path / "theirs").write_bytes(b"theirs")
                os.replace(tmp_path / "theirs", tmp_path / "a.json")
                if failure == "interrupt":
                    raise KeyboardInterrupt
                raise PermissionError(errno.EACCES, os.strerror(errno.EACCES))
            real_move(self, name, dst, dst_name)

        def listdir(self: _Dir) -> list[str]:
            names = real_listdir(self)
            if self.path.parent != tmp_path:
                return names
            return [name for name in names if not name.startswith("backup-")]

        def rmdir(self: _Dir, name: str) -> None:
            if name == "d":
                raise KeyboardInterrupt
            real_rmdir(self, name)

        with (
            _patched(service_client, {"https://storage/a": b"new", "https://storage/b": b"new"}),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "listdir", listdir),
            patch.object(_Dir, "_rmdir", rmdir),
            caplog.at_level(logging.WARNING, logger="tinker_cookbook.weights._download"),
            pytest.raises(KeyboardInterrupt),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        (staging,) = tmp_path.glob(".*.download")
        assert (staging / "backup-0").read_bytes() == b"old"
        assert json.loads((staging / "manifest.json").read_text())["backup-0"] == "a.json"
        assert (tmp_path / "a.json").read_bytes() == b"theirs"
        warned = [r.getMessage() for r in caplog.records if "Interrupted while" in r.getMessage()]
        assert len(warned) == 1
        assert (
            f"kept in {staging} (manifest.json there lists them): a.json as backup-0" in warned[0]
        )

    @pytest.mark.parametrize("interrupted_at", ["backup-1", "backup-0"])
    def test_an_interrupt_while_the_move_is_undone_keeps_the_originals_left(
        self, tmp_path: Path, file_ops_mode: bool, interrupted_at: str
    ):
        # After an error moving b.json in, an interrupt comes as the originals are moved
        # back (b.json's first), where staging does not list them (an SMB server set to
        # hide unwriteable files leaves out those the user cannot write, such as a
        # teammate's): the cleanup still keeps those left there and the manifest that
        # says what they are.
        (tmp_path / "a.json").write_bytes(b"old-a")
        (tmp_path / "b.json").write_bytes(b"old-b")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_listdir = _Dir.move, _Dir.listdir

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if name == "file-1":
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            if name == interrupted_at:
                raise KeyboardInterrupt
            real_move(self, name, dst, dst_name)

        def listdir(self: _Dir) -> list[str]:
            names = real_listdir(self)
            if not _is_staging_name(self.path.name):
                return names
            return [name for name in names if not name.startswith("backup-")]

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "listdir", listdir),
            pytest.raises(KeyboardInterrupt),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        (staging,) = tmp_path.glob(".*.download")
        manifest = json.loads((staging / "manifest.json").read_text())
        assert (staging / "backup-0").read_bytes() == b"old-a"
        assert manifest["backup-0"] == "a.json"
        assert (tmp_path / "a.json").read_bytes() == b"new-a"
        if interrupted_at == "backup-1":
            assert (staging / "backup-1").read_bytes() == b"old-b"
            assert manifest["backup-1"] == "b.json"
            assert not (tmp_path / "b.json").exists()
        else:
            assert (tmp_path / "b.json").read_bytes() == b"old-b"

    def test_a_directory_refused_where_its_directory_cannot_be_listed_is_taken_as_made(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # As above, but listing the output directory to see why sub cannot be made fails
        # (an EIO from a network filesystem, say): another process may have made it.
        (tmp_path / "A.json").write_bytes(b"old")
        urls = {name: f"https://storage/{name}" for name in ("A.json", "Sub/a.json", "sub/b.json")}
        service_client, _, _ = _clients(_urls_response(urls))
        real_listdir = _Dir.listdir

        with (
            _patched(service_client, dict.fromkeys(urls.values(), b"new")),
            _mkdir_ignoring_case(tmp_path) as refused,
        ):

            def listdir(self: _Dir) -> list[str]:
                if self.path == tmp_path and refused:
                    raise OSError(errno.EIO, os.strerror(errno.EIO), str(self.path))
                return real_listdir(self)

            with (
                patch.object(_Dir, "listdir", listdir),
                pytest.raises(
                    WeightsDownloadError,
                    match="Created by another process while the download ran; try again",
                ) as raised,
            ):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert refused == ["sub"]
        assert "differ only in case" not in str(raised.value)
        assert "left where there were none when the download started" in str(raised.value)
        assert (tmp_path / "A.json").read_bytes() == b"new"
        assert (tmp_path / "Sub" / "a.json").read_bytes() == b"new"

    @pytest.mark.parametrize(
        ("made", "path", "kind"),
        [
            ("sub", "sub/b.json", "directory"),
            ("sub/inner", "sub/inner/b.json", "directory"),
            ("sub", "sub/inner/b.json", "directory"),
            ("sub", "sub/b.json", "file"),
        ],
    )
    def test_a_directory_made_since_the_check_fails_the_move_before_anything_is_moved(
        self, tmp_path: Path, file_ops_mode: bool, made: str, path: str, kind: str
    ):
        # Another download of the checkpoint, its turn taken first, has made a directory
        # (sub, or inner in a sub that was there, or sub and inner in it) and moved its
        # files in since this one checked the destinations, or another process
        # has made a file by that name: this one fails before moving anything, and leaves
        # no copy of the checkpoint behind.
        (tmp_path / "a.json").write_bytes(b"old")
        if made == "sub/inner":
            (tmp_path / "sub").mkdir()
        urls = {"a.json": "https://storage/a", path: "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))

        def another_download_moves_in() -> None:
            if not (tmp_path / made).exists():
                if kind == "file":
                    (tmp_path / made).write_bytes(b"theirs")
                else:
                    (tmp_path / path).parent.mkdir(parents=True)
                    (tmp_path / path).write_bytes(b"theirs")
                (tmp_path / "a.json").write_bytes(b"theirs")

        with (
            _patched(
                service_client,
                {"https://storage/a": b"new", "https://storage/b": b"new"},
                on_read=another_download_moves_in,
            ),
            pytest.raises(
                WeightsDownloadError,
                match="Created by another process while the download ran; try again",
            ) as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert str(raised.value).endswith("Files already there were restored.")
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json", "sub"]
        assert (tmp_path / "a.json").read_bytes() == b"theirs"
        if kind == "file":
            assert (tmp_path / made).read_bytes() == b"theirs"
        else:
            files = [p for p in (tmp_path / "sub").rglob("*") if p.is_file()]
            assert files == [tmp_path / path]
            assert (tmp_path / path).read_bytes() == b"theirs"

    @pytest.mark.parametrize("made", ["sub", "Sub"])
    def test_a_directory_another_process_makes_as_files_are_moved_in_leaves_the_move(
        self, tmp_path: Path, file_ops_mode: bool, made: str
    ):
        # Made once a file has been moved in, as another download of the checkpoint that
        # does not take turns makes it, in either case where case is ignored: that one
        # may rely on the files this one has moved in.
        (tmp_path / "a.json").write_bytes(b"old")
        urls = {"a.json": "https://storage/a", "sub/b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move = _Dir.move

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            real_move(self, name, dst, dst_name)
            if name.startswith("file-") and dst_name == "a.json":
                (tmp_path / made).mkdir()

        with (
            _patched(service_client, {"https://storage/a": b"new", "https://storage/b": b"new"}),
            patch.object(_Dir, "move", move),
            _mkdir_ignoring_case(tmp_path),
            pytest.raises(
                WeightsDownloadError,
                match="Created by another process while the download ran; try again",
            ) as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        (staging,) = tmp_path.glob(".*.download")
        assert str(raised.value).endswith(
            "these new files were left in place, as another process may be moving files "
            "there too (another download of the checkpoint may have moved its own there, "
            f"which this one replaced), and the originals they replaced are kept in {staging} "
            "(manifest.json there lists them): a.json as backup-0" + _TO_FINISH
        )
        assert (tmp_path / "a.json").read_bytes() == b"new"
        assert (staging / "backup-0").read_bytes() == b"old"
        assert list((tmp_path / made).iterdir()) == []

    @pytest.mark.parametrize("theirs", ["before", "after"])
    def test_a_move_left_as_it_is_names_only_the_new_files_it_left_in_place(
        self, tmp_path: Path, file_ops_mode: bool, theirs: str, caplog: pytest.LogCaptureFixture
    ):
        # As above, where another download moved its a.json in where there was none,
        # before this one moved it aside and its own in (left in place, the other's kept
        # in staging), or replaced this one's a.json, which had replaced an original,
        # with its own (the original is kept in staging, and no new file of this one's is
        # left there).
        if theirs == "after":
            (tmp_path / "a.json").write_bytes(b"old")
        urls = {"a.json": "https://storage/a", "sub/b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_mkdir = _Dir._mkdir

        def another_download_moves_in_first() -> None:
            if theirs == "before" and not (tmp_path / "a.json").exists():
                (tmp_path / "a.json").write_bytes(b"theirs")

        def mkdir(self: _Dir, name: str, mode: int) -> None:
            # Once this download has moved its a.json in, as it is to make sub.
            if name == "sub":
                if theirs == "after":
                    (tmp_path / "theirs").write_bytes(b"theirs")
                    os.replace(tmp_path / "theirs", tmp_path / "a.json")
                (tmp_path / "sub").mkdir()
            real_mkdir(self, name, mode)

        with (
            _patched(
                service_client,
                {"https://storage/a": b"new", "https://storage/b": b"new"},
                on_read=another_download_moves_in_first,
            ),
            patch.object(_Dir, "_mkdir", mkdir),
            caplog.at_level(logging.WARNING, logger="tinker_cookbook.weights._download"),
            pytest.raises(
                WeightsDownloadError,
                match="Created by another process while the download ran; try again",
            ) as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert "Interrupted" not in caplog.text  # The error names the originals.
        (staging,) = tmp_path.glob(".*.download")
        kept = f"kept in {staging} (manifest.json there lists them): a.json as backup-0"
        if theirs == "before":
            assert str(raised.value).endswith(
                "these new files were left in place, as another process may be moving "
                "files there too (another download of the checkpoint may have moved its own "
                f"there, which this one replaced), and the originals they replaced are {kept}"
                + _TO_FINISH
            )
            assert (tmp_path / "a.json").read_bytes() == b"new"
            assert (staging / "backup-0").read_bytes() == b"theirs"
        else:
            assert str(raised.value).endswith(
                f"The move was not entirely undone: the originals are {kept}" + _TO_FINISH
            )
            assert (tmp_path / "a.json").read_bytes() == b"theirs"
            assert (staging / "backup-0").read_bytes() == b"old"
        assert list((tmp_path / "sub").iterdir()) == []

    @pytest.mark.parametrize("under", ["", "d/"])
    def test_a_directory_another_process_makes_beside_one_in_another_case_is_not_taken_for_it(
        self, tmp_path: Path, file_ops_mode: bool, under: str
    ):
        # Where case is kept apart: this download makes Sub (beside it, or in another
        # directory), and another process sub, which is not a name this filesystem reads
        # as Sub, though it differs only in case.
        if not under and _folds_case(tmp_path):
            pytest.skip("this filesystem reads sub as Sub, so no other process can make it")
        urls = {f"{under}Sub/a.json": "https://storage/a", "sub/b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move = _Dir.move

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            real_move(self, name, dst, dst_name)
            if name.startswith("file-") and dst_name == "a.json":
                (tmp_path / "sub").mkdir()

        with (
            _patched(service_client, {"https://storage/a": b"new", "https://storage/b": b"new"}),
            patch.object(_Dir, "move", move),
            pytest.raises(
                WeightsDownloadError,
                match="Created by another process while the download ran; try again",
            ) as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert "differ only in case" not in str(raised.value)
        assert str(raised.value).endswith(f": {under}Sub/a.json.")
        assert (tmp_path / under / "Sub" / "a.json").read_bytes() == b"new"
        assert list((tmp_path / "sub").iterdir()) == []

    def test_a_move_left_as_it_is_keeps_the_directories_it_made(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # As above, where another download of the checkpoint has moved the b.json this
        # one moved into d, which it made, aside (to move its own in) when this one fails:
        # d is left, empty, for that one to move its file into.
        urls = {"d/b.json": "https://storage/b", "e/c.json": "https://storage/c"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_mkdir = _Dir._mkdir

        def mkdir(self: _Dir, name: str, mode: int) -> None:
            if name == "e":
                (tmp_path / "d" / "b.json").rename(tmp_path / "held-aside")
                (tmp_path / "e").mkdir()
            real_mkdir(self, name, mode)

        with (
            _patched(service_client, {"https://storage/b": b"new", "https://storage/c": b"new"}),
            patch.object(_Dir, "_mkdir", mkdir),
            pytest.raises(
                WeightsDownloadError,
                match="Created by another process while the download ran; try again",
            ),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        left = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
        assert left == ["d", "e", "held-aside"]

    def test_a_name_another_process_made_in_another_case_is_refused_with_advice(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # Another download of the checkpoint, through a filesystem that does not keep
        # the case of names, has moved its README.md in, listed as readme.md: a name of
        # 8.3 shape is never matched by case alone, so this one is refused at the move.
        service_client, _, _ = _clients(_urls_response({"README.md": "https://storage/a"}))

        def someone_makes_it() -> None:
            if not (tmp_path / "readme.md").exists():
                (tmp_path / "readme.md").write_bytes(b"theirs")

        with (
            _patched(service_client, {"https://storage/a": b"mine"}, on_read=someone_makes_it),
            _fuse_ignoring_case({tmp_path}, details_kept=False),
            pytest.raises(
                WeightsDownloadError, match="was not there when the download started"
            ) as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert "only as 'readme.md', which does not show that it is the same file" in str(
            raised.value
        )
        assert (
            "download into an empty directory, one download at a time; otherwise, try again"
            in str(raised.value)
        )
        assert sorted(p.name for p in tmp_path.iterdir()) == ["readme.md"]
        assert (tmp_path / "readme.md").read_bytes() == b"theirs"

    def test_a_refusal_whose_directory_cannot_be_listed_again_says_to_try_again(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # As above, but listing the directory for the other spellings fails (an EIO
        # from a network filesystem, say): the refusal stands, without them.
        service_client, _, _ = _clients(_urls_response({"README.md": "https://storage/a"}))
        real_listdir = _Dir.listdir
        made = threading.Event()

        def someone_makes_it() -> None:
            if not (tmp_path / "readme.md").exists():
                (tmp_path / "readme.md").write_bytes(b"theirs")
            made.set()

        def listdir(self: _Dir) -> list[str]:
            if self.path == tmp_path and made.is_set():
                raise OSError(errno.EIO, os.strerror(errno.EIO), str(self.path))
            return real_listdir(self)

        with (
            _patched(service_client, {"https://storage/a": b"mine"}, on_read=someone_makes_it),
            _fuse_ignoring_case({tmp_path}, details_kept=False),
            patch.object(_Dir, "listdir", listdir),
            pytest.raises(
                WeightsDownloadError,
                match="was not there when the download started, and its directory does "
                "not list it under that name; try again",
            ) as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert "only as" not in str(raised.value)
        assert sorted(p.name for p in tmp_path.iterdir()) == ["readme.md"]
        assert (tmp_path / "readme.md").read_bytes() == b"theirs"

    def test_names_differing_only_in_case_are_not_called_so_unless_listed(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # Where case is ignored, the second name finds the file this download has just
        # moved to the first, but the directory, listed again for the refusal, does not
        # list it (a stale listing, say): nothing shows the checkpoint's names collide,
        # so the refusal says to try again, as for one another download made, and the
        # new file is left in place.
        urls = {"README.md": "https://storage/a", "readme.md": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        bodies = {"https://storage/a": b"upper", "https://storage/b": b"lower"}
        real_listdir = _Dir.listdir

        def listdir(self: _Dir) -> list[str]:
            names = real_listdir(self)
            if self.path == tmp_path:
                return [name for name in names if name.lower() != "readme.md"]
            return names

        with (
            _patched(service_client, bodies),
            _fuse_ignoring_case({tmp_path}, details_kept=False),
            patch.object(_Dir, "listdir", listdir),
            pytest.raises(
                WeightsDownloadError, match="does not list it under that name; try again"
            ) as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert "differ only in case" not in str(raised.value)
        assert "left where there were none when the download started" in str(raised.value)
        assert str(raised.value).endswith(": README.md.")
        assert sorted(p.name for p in tmp_path.iterdir()) == ["README.md"]
        assert (tmp_path / "README.md").read_bytes() == b"upper"

    @pytest.mark.parametrize("missing", ["sub", "sub/a.json"])
    def test_a_name_listed_only_when_listed_again_is_downloaded(
        self, tmp_path: Path, file_ops_mode: bool, missing: str
    ):
        # Made after its directory was first listed (by another process, or seen late
        # through a network filesystem's cached listing): listed afresh before refusing.
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "a.json").write_bytes(b"old")
        where = (tmp_path / missing).parent
        listed: list[Path] = []

        def listing(path: Path, names: list[str]) -> list[Any]:
            listed.append(path)
            if path == where and listed.count(path) == 1:
                return [name for name in names if name != Path(missing).name]
            return names

        service_client, _, _ = _clients(_urls_response({"sub/a.json": "https://storage/a"}))
        checked: list[Path] = []

        def destinations_checked() -> None:
            if not checked:
                checked.extend(listed)

        with (
            _patched(service_client, {"https://storage/a": b"new"}, on_read=destinations_checked),
            _listing(listing),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert checked.count(where) == 2
        assert (tmp_path / "sub" / "a.json").read_bytes() == b"new"

    def test_a_staging_directory_is_named_as_leftovers_are_recognized(
        self, tmp_path: Path, file_ops_mode: bool, caplog: pytest.LogCaptureFixture
    ):
        # The name refused in checkpoints and pointed out after an interrupted download.
        with _Dir.open(tmp_path) as root:
            root.new_staging_subdir().close()
        (made,) = tmp_path.iterdir()
        assert _download._STAGING_NAME.fullmatch(made.name)
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))

        with (
            _patched(service_client, {"https://storage/a": b"new"}),
            caplog.at_level(logging.WARNING, logger="tinker_cookbook.weights._download"),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert f"holds {made.name}, which look like the staging directories" in caplog.text

    @pytest.mark.parametrize("where", ["", "sub/"])
    @pytest.mark.parametrize("named", [".0123456789abcdef.download", ".0123456789ABCDEF.DOWNLOAD"])
    @pytest.mark.parametrize("one_gone_first", [False, True])
    def test_a_staging_directory_under_another_name_is_refused_before_downloading(
        self, tmp_path: Path, where: str, named: str, one_gone_first: bool
    ):
        # Any other name that the filesystem resolves to a leftover staging directory
        # (one like DOWNLO~1 is refused by its characters: see above), where it gives that
        # name the same inode number and the directory it is in can be listed. Its own
        # name is read regardless of case, as a checkpoint's names are, and one listed
        # before it that is gone by the time it is looked at does not hide it.
        leftover = tmp_path / where / named
        leftover.mkdir(parents=True)
        (leftover / "backup-0").write_bytes(b"original")
        (tmp_path / where / "alias").mkdir()
        real_stat = Path.stat

        def stat_resolving_the_alias(self: Path, *, follow_symlinks: bool = True) -> Any:
            if self.name == "alias":
                self = self.with_name(leftover.name)
            return real_stat(self, follow_symlinks=follow_symlinks)

        def listing(path: Path, names: list[str]) -> list[Any]:
            if one_gone_first and path == leftover.parent:
                return [".0000000000000000.download", *names]
            return names

        urls = {"a.json": "https://storage/a", f"{where}alias/backup-0": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))

        with (
            _patched(service_client, {}) as urlopen,
            patch.object(Path, "stat", stat_resolving_the_alias),
            _listing(listing),
        ):
            with pytest.raises(WeightsDownloadError, match=r"staging directory .* another name"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        urlopen.assert_not_called()
        assert (leftover / "backup-0").read_bytes() == b"original"
        assert not (tmp_path / "a.json").exists()

    def test_a_symlink_named_like_a_staging_directory_does_not_stand_for_its_target(
        self, tmp_path: Path
    ):
        (tmp_path / "sub").mkdir()
        (tmp_path / ".0123456789abcdef.download").symlink_to("sub")
        service_client, _, _ = _clients(_urls_response({"sub/a.json": "https://storage/a"}))

        with _patched(service_client, {"https://storage/a": b"new"}):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "sub" / "a.json").read_bytes() == b"new"

    @pytest.mark.parametrize("failure", ["listing", "entry"])
    def test_a_directory_that_cannot_be_searched_for_staging_directories_is_downloaded_into(
        self, tmp_path: Path, failure: str
    ):
        # Looking for staging directories under other names is a precaution: a directory
        # that cannot be listed, or an entry that is gone by the time it is looked at,
        # does not stop the download.
        (tmp_path / "sub" / "inner").mkdir(parents=True)
        (tmp_path / "sub" / "inner" / "a.json").write_bytes(b"old")

        def listing(path: Path, names: list[str]) -> list[Any]:
            if path == tmp_path / "sub":
                if failure == "listing":
                    raise PermissionError(errno.EACCES, "Permission denied", str(path))
                return [*names, ".0123456789abcdef.download"]
            return names

        service_client, _, _ = _clients(_urls_response({"sub/inner/a.json": "https://storage/a"}))

        with _patched(service_client, {"https://storage/a": b"new"}), _listing(listing):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "sub" / "inner" / "a.json").read_bytes() == b"new"

    def test_a_name_that_finds_another_file_once_its_own_is_aside_is_not_moved_onto(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # TRAIN_YE.TXT is a file an earlier download put there; training_notes.txt, made
        # since, is given TRAIN_YE.TXT as its mangled name by an SMB server with "mangling
        # method = hash" and "mangling char = _". Once the real TRAIN_YE.TXT is moved
        # aside, the server reads the name as training_notes.txt, and a move onto it
        # would replace that file.
        (tmp_path / "TRAIN_YE.TXT").write_bytes(b"planted")
        (tmp_path / "training_notes.txt").write_bytes(b"theirs")
        real_lstat, real_move = _Dir.lstat, _Dir.move

        def read(directory: _Dir, name: str) -> str:
            gone = not (tmp_path / "TRAIN_YE.TXT").exists()
            if directory.path == tmp_path and name == "TRAIN_YE.TXT" and gone:
                return "training_notes.txt"
            return name

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            return real_lstat(self, read(self, name))

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            real_move(self, name, dst, read(dst, dst_name))

        urls = {"a.json": "https://storage/a", "TRAIN_YE.TXT": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        bodies = {"https://storage/a": b"new", "https://storage/b": b"new"}

        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "lstat", lstat),
            patch.object(_Dir, "move", move),
        ):
            with pytest.raises(WeightsDownloadError, match="finds another file") as raised:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "training_notes.txt").read_bytes() == b"theirs"
        assert not (tmp_path / "a.json").exists()
        # It cannot be put back where the name finds another file: kept in staging.
        (staging,) = tmp_path.glob(".*.download")
        assert f"kept in {staging}" in str(raised.value)
        assert "TRAIN_YE.TXT as backup-0" in str(raised.value)
        assert (staging / "backup-0").read_bytes() == b"planted"

    @pytest.mark.parametrize("backups_listed", [True, False])
    def test_a_file_made_as_it_is_moved_in_is_not_replaced(
        self, tmp_path: Path, file_ops_mode: bool, backups_listed: bool
    ):
        # By another process, or another entry the filesystem reads the name as (an SMB
        # server with "mangling method = hash" reads a mangled name as the long name it
        # stands for, once a file has that name), after the move's own lookup, when
        # nothing at b.json is moved aside: the download fails, and both are kept. As
        # another download of the checkpoint may rely on it, the new a.json is left in
        # place, and the original kept in staging, also when staging does not list it
        # (an SMB server set to hide unwriteable files leaves it out of its listings).
        (tmp_path / "a.json").write_bytes(b"old")
        real_move, real_listdir = _Dir.move, _Dir.listdir

        def listdir(self: _Dir) -> list[str]:
            names = real_listdir(self)
            if backups_listed or self.path.parent != tmp_path:
                return names
            return [name for name in names if not name.startswith("backup-")]

        def made_as_b_is_moved_in(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            try:
                real_move(self, name, dst, dst_name)
            finally:
                if name == "b.json" and not (tmp_path / "b.json").exists():
                    (tmp_path / "b.json").write_bytes(b"theirs")

        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        bodies = {"https://storage/a": b"new", "https://storage/b": b"new"}

        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", made_as_b_is_moved_in),
            patch.object(_Dir, "listdir", listdir),
        ):
            with pytest.raises(
                WeightsDownloadError, match=r"b\.json finds another file or directory"
            ) as raised:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        (staging,) = tmp_path.glob(".*.download")
        assert str(raised.value).endswith(
            "these new files were left in place, as another process may be moving files "
            "there too (another download of the checkpoint may have moved its own there, "
            f"which this one replaced), and the originals they replaced are kept in {staging} "
            "(manifest.json there lists them): a.json as backup-0" + _TO_FINISH
        )
        assert (tmp_path / "a.json").read_bytes() == b"new"
        assert (staging / "backup-0").read_bytes() == b"old"
        assert (tmp_path / "b.json").read_bytes() == b"theirs"
        assert sorted(p.name for p in tmp_path.iterdir()) == [staging.name, "a.json", "b.json"]
        assert json.loads((staging / "manifest.json").read_text())["backup-0"] == "a.json"

    @pytest.mark.parametrize("later_fails", [False, True])
    def test_a_file_made_under_its_name_while_downloading_is_replaced_as_one_there(
        self, tmp_path: Path, file_ops_mode: bool, later_fails: bool
    ):
        # Listed under its name, as one another download of the checkpoint makes is: it is
        # moved aside and replaced, and put back if the download fails after all.
        (tmp_path / "a.json").write_bytes(b"old")
        real_move = _Dir.move

        def someone_makes_b() -> None:
            if not (tmp_path / "b.json").exists():
                (tmp_path / "b.json").write_bytes(b"theirs")

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if later_fails and dst_name == "c.json":
                raise OSError(errno.EIO, "Input/output error")
            real_move(self, name, dst, dst_name)

        urls = {f"{n}.json": f"https://storage/{n}" for n in "abc"}
        service_client, _, _ = _clients(_urls_response(urls))
        bodies = {f"https://storage/{n}": b"new" for n in "abc"}

        with (
            _patched(service_client, bodies, on_read=someone_makes_b),
            patch.object(_Dir, "move", move),
        ):
            if later_fails:
                with pytest.raises(WeightsDownloadError, match="Files already there were restored"):
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))
            else:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        expected = (
            {"a.json": b"old", "b.json": b"theirs"}
            if later_fails
            else {"a.json": b"new", "b.json": b"new", "c.json": b"new"}
        )
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == expected

    def test_a_file_made_under_another_spelling_of_its_name_is_replaced_as_one_there(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # On a filesystem that ignores case, b.json finds B.JSON, made while the download
        # ran (by another download of a checkpoint that spells it so, or by this one, of
        # one that lists both): listed with the inode number found, it is replaced.
        (tmp_path / "a.json").write_bytes(b"old")
        real_lstat, real_move = _Dir.lstat, _Dir.move
        made: list[bool] = []

        def read(directory: _Dir, name: str) -> str:
            there = (tmp_path / "B.JSON").exists()
            return "B.JSON" if directory.path == tmp_path and name == "b.json" and there else name

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            return real_lstat(self, read(self, name))

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            real_move(self, read(self, name), dst, read(dst, dst_name))

        def someone_makes_b() -> None:
            if not made:
                made.append(True)
                (tmp_path / "B.JSON").write_bytes(b"theirs")

        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        bodies = {"https://storage/a": b"new", "https://storage/b": b"new"}

        with (
            _patched(service_client, bodies, on_read=someone_makes_b),
            patch.object(_Dir, "lstat", lstat),
            patch.object(_Dir, "move", move),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert made
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {
            "a.json": b"new",
            "b.json": b"new",
        }

    def test_two_overlapping_downloads_of_the_same_checkpoint_both_succeed(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # The second starts after the first has checked its destinations and finishes
        # first: the first then finds the files the second put where there were none.
        urls = {
            "README.md": "https://storage/r",
            "adapter_config.json": "https://storage/c",
            "adapter_model.safetensors": "https://storage/m",
        }
        service_client, _, _ = _clients(_urls_response(urls), _urls_response(urls))
        bodies = {
            "https://storage/r": b"readme",
            "https://storage/c": b"cfg",
            "https://storage/m": b"w" * 100,
        }
        started: list[bool] = []

        def other_download() -> None:
            if not started:
                started.append(True)
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        with _patched(service_client, bodies, on_read=other_download):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert started
        assert sorted(p.name for p in tmp_path.iterdir()) == sorted(urls)
        assert (tmp_path / "README.md").read_bytes() == b"readme"

    @pytest.mark.parametrize("cause", ["another name", "cannot be listed"])
    def test_a_file_made_while_downloading_that_is_not_listed_under_its_name_is_not_replaced(
        self, tmp_path: Path, file_ops_mode: bool, cause: str
    ):
        # training_notes.txt, made while the download runs, is given TRAIN_YE.TXT as its
        # mangled name by an SMB server with "mangling method = hash" and "mangling char
        # = _": the name now finds it, though its directory does not list it under that
        # name. Moving it aside and the new file in would replace it. Nor is a file taken
        # for one listed under its name where the directory cannot be listed.
        real_lstat, real_move = _Dir.lstat, _Dir.move
        victim = "training_notes.txt" if cause == "another name" else "TRAIN_YE.TXT"

        def read(directory: _Dir, name: str) -> str:
            gone = not (tmp_path / "TRAIN_YE.TXT").exists()
            if directory.path == tmp_path and name == "TRAIN_YE.TXT" and gone:
                return "training_notes.txt"
            return name

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            return real_lstat(self, read(self, name))

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            real_move(self, read(self, name), dst, read(dst, dst_name))

        def victim_writes() -> None:
            if not (tmp_path / victim).exists():
                (tmp_path / victim).write_bytes(b"theirs")

        def list_numbered(directory: Path | int) -> dict[str, int | None] | None:
            return None

        urls = {"a.json": "https://storage/a", "TRAIN_YE.TXT": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        bodies = {"https://storage/a": b"new", "https://storage/b": b"new"}

        with (
            _patched(service_client, bodies, on_read=victim_writes),
            patch.object(_Dir, "lstat", lstat),
            patch.object(_Dir, "move", move),
            patch.object(
                _download,
                "_list_numbered",
                list_numbered if cause == "cannot be listed" else _download._list_numbered,
            ),
        ):
            with pytest.raises(
                WeightsDownloadError, match="was not there when the download"
            ) as raised:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert "; try again" in str(raised.value)
        assert (tmp_path / victim).read_bytes() == b"theirs"
        assert sorted(p.name for p in tmp_path.iterdir()) == [victim]

    def test_a_file_there_before_whose_name_finds_another_entry_later_is_not_replaced(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # TRAIN_YE.TXT is a file of its own when the download starts, and is deleted
        # while it runs: an SMB server with "mangling method = hash" and "mangling char =
        # _" then reads the name as training_notes.txt, which it stands for. Its directory
        # does not list that under the name, so it is not moved aside and replaced.
        (tmp_path / "TRAIN_YE.TXT").write_bytes(b"planted")
        (tmp_path / "training_notes.txt").write_bytes(b"theirs")
        real_lstat, real_move = _Dir.lstat, _Dir.move

        def read(directory: _Dir, name: str) -> str:
            gone = not (tmp_path / "TRAIN_YE.TXT").exists()
            if directory.path == tmp_path and name == "TRAIN_YE.TXT" and gone:
                return "training_notes.txt"
            return name

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            return real_lstat(self, read(self, name))

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            real_move(self, read(self, name), dst, read(dst, dst_name))

        def planted_is_deleted() -> None:
            (tmp_path / "TRAIN_YE.TXT").unlink(missing_ok=True)

        urls = {"a.json": "https://storage/a", "TRAIN_YE.TXT": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        bodies = {"https://storage/a": b"new", "https://storage/b": b"new"}

        with (
            _patched(service_client, bodies, on_read=planted_is_deleted),
            patch.object(_Dir, "lstat", lstat),
            patch.object(_Dir, "move", move),
        ):
            with pytest.raises(
                WeightsDownloadError, match="no longer lists it under that name"
            ) as raised:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert "; try again" in str(raised.value)
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {
            "training_notes.txt": b"theirs"
        }

    @pytest.mark.parametrize("numbered", [True, False], ids=["numbered", "unnumbered"])
    def test_a_name_that_finds_another_entry_since_its_directory_was_listed_is_refused(
        self, tmp_path: Path, file_ops_mode: bool, numbered: bool
    ):
        # As above, but TRAIN_YE.TXT is deleted once A.json has been moved in, after its
        # directory was listed for that: the entry its name then finds is not the one
        # listed under it, so the directory is listed again, and does not list it. As the
        # move fails on an entry it did not expect, A.json is left in place. Also where
        # neither the listing nor a lookup gives those entries a number (FUSE), so that
        # the numbers agree without showing that the entry is the one listed, even where
        # their change times are the same.
        (tmp_path / "A.json").write_bytes(b"old")
        (tmp_path / "TRAIN_YE.TXT").write_bytes(b"planted")
        (tmp_path / "training_notes.txt").write_bytes(b"theirs")
        real_lstat, real_move, real_stat = _Dir.lstat, _Dir.move, Path.stat
        real_scan_numbered = _download._scan_numbered
        unnumbered = set() if numbered else {"TRAIN_YE.TXT", "training_notes.txt"}
        # Before the staging manifest's change time.
        then = 1_000_000_000

        def read(directory: _Dir, name: str) -> str:
            gone = not (tmp_path / "TRAIN_YE.TXT").exists()
            if directory.path == tmp_path and name == "TRAIN_YE.TXT" and gone:
                return "training_notes.txt"
            return name

        def lstat(self: _Dir, name: str) -> Any:
            found = real_lstat(self, read(self, name))
            if found is not None and self.path == tmp_path and name in unnumbered:
                return _Changed(found, st_ino=_FUSE_UNKNOWN_INO, st_ctime_ns=then)
            return found

        def stat_(self: Path, *, follow_symlinks: bool = True) -> Any:
            found = real_stat(self, follow_symlinks=follow_symlinks)
            if self.parent == tmp_path and self.name in unnumbered:
                return _Changed(found, st_ino=_FUSE_UNKNOWN_INO, st_ctime_ns=then)
            return found

        def scan_numbered(directory: Path | int) -> dict[str, int | None]:
            listed = real_scan_numbered(directory)
            if os.path.samestat(os.stat(directory), os.stat(tmp_path)):
                listed.update(dict.fromkeys(unnumbered & set(listed), _FUSE_UNKNOWN_INO))
            return listed

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            real_move(self, read(self, name), dst, read(dst, dst_name))
            if dst.path == tmp_path and dst_name == "A.json":
                (tmp_path / "TRAIN_YE.TXT").unlink()

        urls = {"A.json": "https://storage/a", "TRAIN_YE.TXT": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        bodies = {"https://storage/a": b"new", "https://storage/b": b"new"}

        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "lstat", lstat),
            patch.object(_Dir, "move", move),
            patch.object(Path, "stat", stat_),
            patch.object(_download, "_scan_numbered", scan_numbered),
            pytest.raises(
                WeightsDownloadError, match="no longer lists it under that name"
            ) as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        (staging,) = tmp_path.glob(".*.download")
        assert str(raised.value).endswith(
            "The move was not entirely undone: these new files were left in place, as "
            "another process may be moving files there too (another download of the "
            "checkpoint may have moved its own there, which this one replaced), and the "
            f"originals they replaced are kept in {staging} (manifest.json there lists "
            "them): A.json as backup-0" + _TO_FINISH
        )
        assert (tmp_path / "training_notes.txt").read_bytes() == b"theirs"
        assert (tmp_path / "A.json").read_bytes() == b"new"
        assert (staging / "backup-0").read_bytes() == b"old"

    @pytest.mark.parametrize("filesystem", ["local", "network", "windows"])
    def test_each_directory_is_listed_once_as_the_files_replacing_others_go_in(
        self, tmp_path: Path, file_ops_mode: bool, filesystem: str
    ):
        # Not once for each file: that would read n² entries for n files. Nor again for
        # tokenizer.json, moved in after the files in Sub. Whatever the case of the names.
        # But where no change time tells that an entry is unchanged since the destinations
        # were checked (Windows, whose st_ctime is the creation time), or a lookup can
        # give what a client kept of a server's answer (a network filesystem, see
        # test_an_entry_a_client_kept_the_details_of_is_not_taken_for_it), once for each
        # file.
        names = [f"Model-{i:05d}.safetensors" for i in range(12)]
        rels = [*names, *(f"Sub/{name}" for name in names[:6]), "tokenizer.json"]
        (tmp_path / "Sub").mkdir()
        for rel in rels:
            (tmp_path / rel).write_bytes(b"old")
        # The staging manifest, made later, then has a later change time than these.
        _wait_for_the_clock(tmp_path)
        urls = {rel: f"https://storage/{rel}" for rel in rels}
        service_client, _, _ = _clients(_urls_response(urls))
        real_list_numbered = _download._list_numbered
        listed: list[Path | int] = []

        def list_numbered(directory: Path | int) -> dict[str, int | None] | None:
            listed.append(directory)
            return real_list_numbered(directory)

        with (
            _patched(service_client, dict.fromkeys(urls.values(), b"new")),
            patch.object(_download, "_list_numbered", list_numbered),
            patch.object(_download, "_CTIME_CHANGES", filesystem != "windows"),
            patch.object(_download, "_lookups_fresh", lambda directory: filesystem != "network"),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        # Each of the two directories once as the destinations are checked, and once as
        # the files are moved in (or for each file moved in).
        assert len(listed) == (4 if filesystem == "local" else 2 + len(rels)), listed
        assert all((tmp_path / rel).read_bytes() == b"new" for rel in rels)

    def test_each_directory_is_asked_about_on_its_own_filesystem(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # output_dir is on a disk of this machine, and Sub is a mount point of a network
        # filesystem in it (as _lookups_fresh tells by the directory asked about). Each
        # directory files go into is asked about once, itself: the files in output_dir
        # need one listing as they go in, each file in Sub its own.
        names = [f"Model-{i:05d}.safetensors" for i in range(4)]
        rels = [*names, *(f"Sub/{name}" for name in names)]
        (tmp_path / "Sub").mkdir()
        for rel in rels:
            (tmp_path / rel).write_bytes(b"old")
        # The staging manifest, made later, then has a later change time than these.
        _wait_for_the_clock(tmp_path)
        root, sub = os.stat(tmp_path), os.stat(tmp_path / "Sub")
        urls = {rel: f"https://storage/{rel}" for rel in rels}
        service_client, _, _ = _clients(_urls_response(urls))
        real_list_numbered = _download._list_numbered

        def which(directory: Path | int) -> str:
            found = os.stat(directory)
            if os.path.samestat(found, sub):
                return "Sub"
            return "root" if os.path.samestat(found, root) else "other"

        listed: list[str] = []
        asked: list[str] = []

        def list_numbered(directory: Path | int) -> dict[str, int | None] | None:
            listed.append(which(directory))
            return real_list_numbered(directory)

        def lookups_fresh(directory: Path | int) -> bool:
            asked.append(which(directory))
            return asked[-1] != "Sub"

        with (
            _patched(service_client, dict.fromkeys(urls.values(), b"new")),
            patch.object(_download, "_list_numbered", list_numbered),
            patch.object(_download, "_lookups_fresh", lookups_fresh),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert sorted(asked) == ["Sub", "root"], asked
        # Each once as the destinations are checked, then output_dir once as its files go
        # in, and Sub once for each of its files.
        assert listed.count("root") == 2, listed
        assert listed.count("Sub") == 1 + len(names), listed
        assert all((tmp_path / rel).read_bytes() == b"new" for rel in rels)

    def test_the_latest_listing_of_a_directory_tells_what_it_lists(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # Once A.json has been moved in, another download moves its B.json in, and
        # TRAIN_YE.TXT is renamed to training_notes.txt, which the name then finds (see
        # above), on a filesystem where renaming a file keeps its change time. B.json is
        # not the entry listed, so the directory is listed again for it, and that listing,
        # not the first, tells that TRAIN_YE.TXT is no longer listed: the renamed file,
        # the one first listed under it, unchanged since, is not replaced.
        for name in ("A.json", "B.json", "TRAIN_YE.TXT"):
            (tmp_path / name).write_bytes(b"old" if name != "TRAIN_YE.TXT" else b"planted")
        real_lstat, real_move, real_stat = _Dir.lstat, _Dir.move, Path.stat
        # TRAIN_YE.TXT's change time, before the staging manifest's.
        then = 1_000_000_000

        def read(directory: _Dir, name: str) -> str:
            gone = not (tmp_path / "TRAIN_YE.TXT").exists()
            if directory.path == tmp_path and name == "TRAIN_YE.TXT" and gone:
                return "training_notes.txt"
            return name

        def lstat(self: _Dir, name: str) -> Any:
            found = real_lstat(self, read(self, name))
            if found is not None and self.path == tmp_path and name == "TRAIN_YE.TXT":
                return _Changed(found, st_ctime_ns=then)
            return found

        def stat_(self: Path, *, follow_symlinks: bool = True) -> Any:
            found = real_stat(self, follow_symlinks=follow_symlinks)
            return _Changed(found, st_ctime_ns=then) if self.name == "TRAIN_YE.TXT" else found

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            real_move(self, read(self, name), dst, read(dst, dst_name))
            if dst.path == tmp_path and dst_name == "A.json":
                (tmp_path / "theirs").write_bytes(b"theirs")
                os.replace(tmp_path / "theirs", tmp_path / "B.json")
                os.rename(tmp_path / "TRAIN_YE.TXT", tmp_path / "training_notes.txt")

        urls = {name: f"https://storage/{name}" for name in ("A.json", "B.json", "TRAIN_YE.TXT")}
        service_client, _, _ = _clients(_urls_response(urls))

        with (
            _patched(service_client, dict.fromkeys(urls.values(), b"new")),
            patch.object(_Dir, "lstat", lstat),
            patch.object(_Dir, "move", move),
            patch.object(Path, "stat", stat_),
            pytest.raises(WeightsDownloadError, match="no longer lists it under that name"),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "training_notes.txt").read_bytes() == b"planted"
        assert (tmp_path / "B.json").read_bytes() == b"new"

    @pytest.mark.parametrize("change", ["reuse", "rename", "link", "same tick"])
    def test_an_entry_changed_since_its_directory_was_listed_is_not_taken_for_it(
        self, tmp_path: Path, file_ops_mode: bool, change: str
    ):
        # TRAIN_YE.TXT is listed, with its number, as A.json goes in. Then another user
        # deletes it and makes training_notes.txt, which the filesystem gives the number
        # it had ("reuse", as ext4 can); renames it to training_notes.txt; or deletes it,
        # where training_notes.txt is another name of the file ("link"). An SMB server
        # with "mangling method = hash" and "mangling char = _" then reads TRAIN_YE.TXT as
        # training_notes.txt: an entry with the number listed under the name, but whose
        # change time is not the one TRAIN_YE.TXT had when the destinations were checked.
        # The directory is listed again, and does not list it: training_notes.txt is not
        # replaced. Also where the change time is the same, but that of the staging
        # manifest too ("same tick": renamed as the manifest was written, where times are
        # kept in coarse ticks), which then does not tell.
        (tmp_path / "A.json").write_bytes(b"old")
        if change == "link":
            (tmp_path / "training_notes.txt").write_bytes(b"theirs")
            os.link(tmp_path / "training_notes.txt", tmp_path / "TRAIN_YE.TXT")
        else:
            (tmp_path / "TRAIN_YE.TXT").write_bytes(b"planted")
        number = (tmp_path / "TRAIN_YE.TXT").lstat().st_ino
        # TRAIN_YE.TXT's change time when the destinations are checked, before the staging
        # manifest's; and the manifest's own, for "same tick".
        then, tick = 1_000_000_000, 2_000_000_000
        checked = tick if change == "same tick" else then
        real_lstat, real_move, real_stat = _Dir.lstat, _Dir.move, Path.stat

        def read(directory: _Dir, name: str) -> str:
            gone = not (tmp_path / "TRAIN_YE.TXT").exists()
            if directory.path == tmp_path and name == "TRAIN_YE.TXT" and gone:
                return "training_notes.txt"
            return name

        def lstat(self: _Dir, name: str) -> Any:
            found = real_lstat(self, read(self, name))
            if found is not None and self.path == tmp_path and name == "TRAIN_YE.TXT":
                if change == "same tick" or read(self, name) == name:
                    return _Changed(found, st_ctime_ns=checked)
                # Changed since, at the time it was changed; under the number it had.
                return _Changed(found, st_ino=number)
            if found is not None and change == "same tick" and name == "manifest.json":
                return _Changed(found, st_ctime_ns=tick)
            return found

        def stat_(self: Path, *, follow_symlinks: bool = True) -> Any:
            found = real_stat(self, follow_symlinks=follow_symlinks)
            if self == tmp_path / "TRAIN_YE.TXT":
                return _Changed(found, st_ctime_ns=checked)
            return found

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            real_move(self, read(self, name), dst, read(dst, dst_name))
            if dst.path == tmp_path and dst_name == "A.json":
                if change == "reuse":
                    (tmp_path / "TRAIN_YE.TXT").unlink()
                    (tmp_path / "training_notes.txt").write_bytes(b"theirs")
                elif change == "link":
                    (tmp_path / "TRAIN_YE.TXT").unlink()
                else:
                    os.rename(tmp_path / "TRAIN_YE.TXT", tmp_path / "training_notes.txt")

        urls = {"A.json": "https://storage/a", "TRAIN_YE.TXT": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        bodies = {"https://storage/a": b"new", "https://storage/b": b"new"}

        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "lstat", lstat),
            patch.object(_Dir, "move", move),
            patch.object(Path, "stat", stat_),
            pytest.raises(WeightsDownloadError, match="no longer lists it under that name"),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        theirs = b"theirs" if change in ("reuse", "link") else b"planted"
        assert (tmp_path / "training_notes.txt").read_bytes() == theirs
        assert not (tmp_path / "TRAIN_YE.TXT").exists()

    @pytest.mark.skipif(sys.platform == "win32", reason="st_ctime is the creation time")
    @pytest.mark.parametrize("change", ["rename", "unlink a link", "link"])
    def test_a_change_to_an_entry_gives_it_a_later_change_time(self, tmp_path: Path, change: str):
        # What the listing of a directory is taken for, as files are moved in (see
        # above), relies on it where Python gives a change time: a file renamed (Linux
        # gives it one, but not every system: see the docs), or given another name or
        # one removed (as POSIX says), has a later change time.
        if change == "rename" and sys.platform != "linux":
            pytest.skip("not every system gives a file renamed a change time")
        (tmp_path / "a").write_bytes(b"a")
        if change == "unlink a link":
            os.link(tmp_path / "a", tmp_path / "b")
        before = (tmp_path / "a").lstat()
        _wait_for_the_clock(tmp_path)
        if change == "rename":
            os.rename(tmp_path / "a", tmp_path / "c")
        elif change == "link":
            os.link(tmp_path / "a", tmp_path / "c")
        else:
            (tmp_path / "b").unlink()
        after = (tmp_path / ("c" if change == "rename" else "a")).lstat()
        assert after.st_ino == before.st_ino
        assert after.st_ctime_ns > before.st_ctime_ns

    def test_lookups_are_taken_to_show_what_is_there_only_on_filesystems_stored_here(
        self, tmp_path: Path
    ):
        # By the filesystem's type, as stat -f tells it, through a path or a descriptor;
        # not on /proc, or a path that cannot be looked up.
        if not sys.platform.startswith("linux"):
            pytest.skip("Linux filesystem types")
        for directory, expected in ((tmp_path, None), (Path("/proc"), False)):
            shown = subprocess.run(
                ["stat", "-f", "-c", "%t", str(directory)],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            local = int(shown, 16) in _download._LOCAL_FS_TYPES
            assert expected is None or local == expected
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                assert _download._lookups_fresh(fd) == local
            finally:
                os.close(fd)
            assert _download._lookups_fresh(directory) == local
        assert not _download._lookups_fresh(tmp_path / "gone")

    def test_an_entry_a_client_kept_the_details_of_is_not_taken_for_it(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # A cifs mount (default actimeo=1) of an SMB server with "mangling method = hash"
        # (see test_an_entry_changed_since_its_directory_was_listed_is_not_taken_for_it).
        # Listing a directory makes the client keep the details of every entry listed
        # (cifs_prime_dcache), and a lookup within actimeo gives them without asking the
        # server. Another client removes TRAIN_YE.TXT on the server right after A.json
        # goes in (after the directory was listed for it); a lookup of TRAIN_YE.TXT then
        # still gives its details as listed, unchanged since the destinations were
        # checked, while the server reads the name as training_notes.txt. Not stored on
        # this machine, the directory is listed again for TRAIN_YE.TXT, which it no longer
        # lists: training_notes.txt is not moved aside.
        (tmp_path / "A.json").write_bytes(b"old")
        (tmp_path / "TRAIN_YE.TXT").write_bytes(b"planted")
        (tmp_path / "training_notes.txt").write_bytes(b"theirs")
        _wait_for_the_clock(tmp_path)
        real_lstat, real_move = _Dir.lstat, _Dir.move
        real_scan_numbered = _download._scan_numbered
        kept: dict[str, os.stat_result] = {}

        def read(directory: _Dir, name: str) -> str:
            gone = not (tmp_path / "TRAIN_YE.TXT").exists()
            if directory.path == tmp_path and name == "TRAIN_YE.TXT" and gone:
                return "training_notes.txt"
            return name

        def scan_numbered(directory: Path | int) -> dict[str, int | None]:
            listed = real_scan_numbered(directory)
            if os.path.samestat(os.stat(directory), os.stat(tmp_path)):
                for entry in listed:
                    kept[entry] = os.lstat(tmp_path / entry)
            return listed

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            if self.path == tmp_path and name in kept:
                return kept[name]
            return real_lstat(self, read(self, name))

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            # The client's own renames drop what it kept of the names they move.
            for directory, entry in ((self, name), (dst, dst_name)):
                if directory.path == tmp_path:
                    kept.pop(entry, None)
            real_move(self, read(self, name), dst, read(dst, dst_name))
            if dst.path == tmp_path and dst_name == "A.json":
                (tmp_path / "TRAIN_YE.TXT").unlink()  # By another client, on the server.

        urls = {"A.json": "https://storage/a", "TRAIN_YE.TXT": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        bodies = {"https://storage/a": b"new", "https://storage/b": b"new"}
        asked: list[os.stat_result] = []

        def lookups_fresh(directory: Path | int) -> bool:
            asked.append(os.stat(directory))
            return False

        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "lstat", lstat),
            patch.object(_Dir, "move", move),
            patch.object(_download, "_scan_numbered", scan_numbered),
            patch.object(_download, "_lookups_fresh", lookups_fresh),
            pytest.raises(
                WeightsDownloadError, match="no longer lists it under that name"
            ) as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        (directory,) = asked
        assert os.path.samestat(directory, os.stat(tmp_path))
        assert f"{tmp_path / 'TRAIN_YE.TXT'} was there when the download started" in str(
            raised.value
        )
        assert (tmp_path / "training_notes.txt").read_bytes() == b"theirs"

    @pytest.mark.parametrize("fails", ["once", "twice", "not permitted"])
    def test_a_file_there_before_is_replaced_only_if_its_directory_lists_it_again(
        self, tmp_path: Path, file_ops_mode: bool, fails: str
    ):
        # Listed again just before it is moved aside: an error (from a network
        # filesystem, say) is tried once more, then refuses. A directory that cannot be
        # read is not checked, as when the download started.
        (tmp_path / "a.json").write_bytes(b"old")
        real_scan_numbered = _download._scan_numbered
        downloading: list[bool] = []
        failed: list[bool] = []

        def scan_numbered(directory: Path | int) -> dict[str, int | None]:
            if downloading and len(failed) < (2 if fails == "twice" else 1):
                failed.append(True)
                if fails == "not permitted":
                    raise PermissionError(errno.EACCES, "Permission denied")
                raise OSError(errno.EIO, "Input/output error")
            return real_scan_numbered(directory)

        urls = {"a.json": "https://storage/a"}
        service_client, _, _ = _clients(_urls_response(urls))

        with (
            _patched(
                service_client,
                {"https://storage/a": b"new"},
                on_read=lambda: downloading.append(True),
            ),
            patch.object(_download, "_scan_numbered", scan_numbered),
        ):
            if fails == "twice":
                with pytest.raises(
                    WeightsDownloadError, match="no longer lists it under that name"
                ):
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))
            else:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert failed
        expected = b"old" if fails == "twice" else b"new"
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {"a.json": expected}

    def test_a_file_there_before_is_replaced_though_its_directory_cannot_be_listed(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # Only a file that was not there when the download started must be listed under
        # its name to be replaced where its directory cannot be read.
        (tmp_path / "a.json").write_bytes(b"old")

        def list_numbered(directory: Path | int) -> dict[str, int | None] | None:
            return None

        urls = {"a.json": "https://storage/a"}
        service_client, _, _ = _clients(_urls_response(urls))

        with (
            _patched(service_client, {"https://storage/a": b"new"}),
            patch.object(_download, "_list_numbered", list_numbered),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {"a.json": b"new"}

    def test_a_directory_lists_an_entry_under_another_spelling_by_its_inode_number(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        (tmp_path / "README.md").write_bytes(b"readme")
        (tmp_path / "other.md").write_bytes(b"other")
        with _Dir.open(tmp_path) as directory:
            found, other = directory.lstat("README.md"), directory.lstat("other.md")
            assert found is not None and other is not None
            assert directory.lists("README.md", found, existed=False)
            assert directory.lists("readme.md", found, existed=False)
            assert not directory.lists("readme.md", other, existed=False)
            assert not directory.lists("missing.md", found, existed=False)

    def test_a_directory_that_lists_no_inode_numbers_lists_an_entry_that_looks_the_same(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # Under the only name listed for it in another case, if no other entry there
        # looks the same.
        (tmp_path / "tokenizer.json").write_bytes(b"tokenizer")
        (tmp_path / "other.json").write_bytes(b"other")
        real_scan_numbered = _download._scan_numbered

        def scan_numbered(directory: Path | int) -> dict[str, int | None]:
            numbered: dict[str, int | None] = dict.fromkeys(
                real_scan_numbered(directory), _FUSE_UNKNOWN_INO
            )
            return numbered

        with (
            _Dir.open(tmp_path) as directory,
            patch.object(_download, "_scan_numbered", scan_numbered),
        ):
            found, other = directory.lstat("tokenizer.json"), directory.lstat("other.json")
            assert found is not None and other is not None
            assert directory.lists("Tokenizer.json", found, existed=False)
            assert not directory.lists("Tokenizer.json", other, existed=False)
            assert directory.lists("Tokenizer.json", other, existed=False, own={"tokenizer.json"})
            assert not directory.lists("README.json", found, existed=False)

    def test_a_path_that_is_not_a_directory_or_is_gone_cannot_be_listed(self, tmp_path: Path):
        (tmp_path / "file").write_bytes(b"x")
        assert _download._list_numbered(tmp_path / "file") is None
        assert _download._list_numbered(tmp_path / "gone") is None

    def test_a_directory_is_listed_as_it_is_held(self, tmp_path: Path, file_ops_mode: bool):
        # Through its descriptor, even once another directory has taken its name; with
        # paths, as whatever has its name.
        (tmp_path / "d").mkdir()
        (tmp_path / "d" / "a.json").write_bytes(b"a")
        with _Dir.open(tmp_path / "d") as directory:
            found = directory.lstat("a.json")
            assert found is not None
            (tmp_path / "d").rename(tmp_path / "e")
            (tmp_path / "d").mkdir()
            assert directory.lists("a.json", found, existed=False) is file_ops_mode

    def test_a_directory_swapped_in_as_a_file_is_moved_aside_is_put_back(self, tmp_path: Path):
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        (tmp_path / "a.json").write_bytes(b"old")
        real_move = _Dir.move

        def directory_appears_just_before_the_move(
            self: _Dir, name: str, dst: _Dir, dst_name: str
        ) -> None:
            # After the move's own check, the user replaces the file with a directory.
            if dst_name.startswith("backup-"):
                (tmp_path / "a.json").unlink()
                (tmp_path / "a.json").mkdir()
                (tmp_path / "a.json" / "keep.txt").write_bytes(b"mine")
            real_move(self, name, dst, dst_name)

        with (
            _patched(service_client, {"https://storage/a": b"new"}),
            patch.object(_Dir, "move", directory_appears_just_before_the_move),
        ):
            with pytest.raises(WeightsDownloadError, match="is a directory"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.json" / "keep.txt").read_bytes() == b"mine"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json"]

    def test_new_files_that_cannot_be_removed_are_reported(self, tmp_path: Path):
        urls = {"a.json": "https://storage/a", "b.bin": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        (tmp_path / "b.bin").write_bytes(b"old weights")
        real_move = _Dir.move

        def move_failing_onto_new_b(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if dst_name == "b.bin" and name.startswith("file-"):
                raise OSError("disk full")
            real_move(self, name, dst, dst_name)

        real_unlink = _Dir.unlink

        def unlink_refused(self: _Dir, name: str) -> None:
            if name == "a.json":
                raise PermissionError("in use")
            real_unlink(self, name)

        bodies = {"https://storage/a": b"{}", "https://storage/b": b"new weights"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move_failing_onto_new_b),
            patch.object(_Dir, "unlink", unlink_refused),
            patch.object(_Dir, "remove_staging"),
        ):
            with pytest.raises(WeightsDownloadError) as raised:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        message = str(raised.value)
        assert "these new files could not be removed: a.json" in message
        assert "originals" not in message
        assert (tmp_path / "b.bin").read_bytes() == b"old weights"

    @pytest.mark.parametrize(
        "contents",
        [
            {},
            {"run1/results.json": b"mine"},
            # Named like what the download puts in staging.
            {"file-0": b"mine"},
            {"backup-0": b"mine"},
        ],
        ids=["empty", "with-files", "staged-name", "backup-name"],
    )
    def test_a_directory_renamed_to_the_staging_name_is_not_deleted(
        self, tmp_path: Path, file_ops_mode: bool, contents: dict[str, bytes]
    ):
        if not file_ops_mode and sys.platform == "win32":
            pytest.skip("Windows cannot rename a directory while a file in it is open")
        (tmp_path / "private").mkdir()
        for rel, data in contents.items():
            (tmp_path / "private" / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / "private" / rel).write_bytes(data)
        service_client, _, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))
        swapped: list[str] = []

        def swap_staging_for_private() -> None:
            # Someone else who can write the output directory parks the live staging
            # directory and renames the user's directory to its name.
            if not swapped:
                (staging,) = tmp_path.glob(".*.download")
                staging.rename(tmp_path / ".parked")
                (tmp_path / "private").rename(staging)
                swapped.append(staging.name)

        with _patched(
            service_client, {"https://storage/a": b"x"}, on_read=swap_staging_for_private
        ):
            if file_ops_mode:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))
            else:
                # Staged files are found by path there, so they are lost with the swap.
                with pytest.raises(WeightsDownloadError, match="Failed to move"):
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / swapped[0]).is_dir()
        for rel, data in contents.items():
            assert (tmp_path / swapped[0] / rel).read_bytes() == data
        if file_ops_mode:
            assert (tmp_path / "a.bin").read_bytes() == b"x"
            assert list((tmp_path / ".parked").iterdir()) == []
        else:
            # Nothing from the user's directory was taken for the download.
            assert not (tmp_path / "a.bin").exists()

    @pytest.mark.parametrize("keep_backups", [False, True])
    def test_staging_is_removed_whatever_case_the_filesystem_gives_its_names(
        self, tmp_path: Path, file_ops_mode: bool, keep_backups: bool
    ):
        # An SMB server set not to keep the case of names (default case = upper) stores
        # them in its own.
        names = ["BACKUP-0", "FILE-1", "MANIFEST.JSON"]
        with _Dir.open(tmp_path) as root, root.new_staging_subdir() as staging:
            for name in names:
                (staging.path / name).write_bytes(b"x")
            root.remove_staging(staging, keep_backups=keep_backups)

        if keep_backups:
            (left,) = tmp_path.iterdir()
            assert sorted(p.name for p in left.iterdir()) == names
        else:
            assert list(tmp_path.iterdir()) == []

    def test_the_manifest_is_removed_last_whatever_case_the_filesystem_gives_it(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        removed: list[str] = []
        real_unlink = _Dir.unlink

        def listdir(self: _Dir) -> list[str]:
            return ["MANIFEST.JSON", "FILE-0", "BACKUP-0"]

        def unlink(self: _Dir, name: str) -> None:
            removed.append(name)
            real_unlink(self, name)

        with _Dir.open(tmp_path) as root, root.new_staging_subdir() as staging:
            for name in listdir(staging):
                (staging.path / name).write_bytes(b"x")
            with patch.object(_Dir, "listdir", listdir), patch.object(_Dir, "unlink", unlink):
                root.remove_staging(staging, keep_backups=False)

        assert removed[-1] == "MANIFEST.JSON"
        assert sorted(removed) == ["BACKUP-0", "FILE-0", "MANIFEST.JSON"]

    @pytest.mark.parametrize("named", [False, True])
    def test_staging_holding_an_original_left_out_of_its_listing_is_kept(
        self, tmp_path: Path, file_ops_mode: bool, named: bool
    ):
        # An SMB server set to hide what the user cannot write leaves a read-only
        # original moved aside out of the listing: named as one a failed move could not
        # put back, it is looked up, and the manifest that says what it is is kept.
        real_listdir = _Dir.listdir

        def listdir(self: _Dir) -> list[str]:
            return [name for name in real_listdir(self) if name != "backup-0"]

        with _Dir.open(tmp_path) as root, root.new_staging_subdir() as staging:
            for name in ("backup-0", "file-1", "manifest.json"):
                (staging.path / name).write_bytes(b"x")
            with (
                patch.object(_Dir, "listdir", listdir),
                nullcontext() if named else pytest.raises(OSError),
            ):
                # Not named, it is left (as is the directory, which is not empty).
                root.remove_staging(
                    staging, keep_backups=True, backups=["backup-0"] if named else []
                )
            left = sorted(p.name for p in staging.path.iterdir())

        assert left == (["backup-0", "file-1", "manifest.json"] if named else ["backup-0"])

    @pytest.mark.parametrize("unlink", ["succeeds", "fails"])
    def test_an_original_replaced_that_staging_does_not_list_is_deleted_by_name(
        self, tmp_path: Path, file_ops_mode: bool, unlink: str, caplog: pytest.LogCaptureFixture
    ):
        # An SMB server set to hide what the user cannot write leaves the original of
        # b.json (a teammate's, say), once moved aside, out of the listing of staging.
        # Once the download has succeeded, it is deleted by the name it was moved aside
        # to, and staging with it; if it cannot be, the manifest that says what it is
        # stays with it, and the log names staging.
        (tmp_path / "a.json").write_bytes(b"old-a")
        (tmp_path / "b.json").write_bytes(b"old-b")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_listdir, real_unlink = _Dir.listdir, _Dir.unlink

        def listdir(self: _Dir) -> list[str]:
            names = real_listdir(self)
            if not _is_staging_name(self.path.name):
                return names
            return [name for name in names if name != "backup-1"]

        def refuse_unlink(self: _Dir, name: str) -> None:
            if unlink == "fails" and name == "backup-1":
                raise PermissionError(errno.EACCES, os.strerror(errno.EACCES))
            real_unlink(self, name)

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "listdir", listdir),
            patch.object(_Dir, "unlink", refuse_unlink),
            caplog.at_level(logging.WARNING, logger="tinker_cookbook.weights._download"),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.json").read_bytes() == b"new-a"
        assert (tmp_path / "b.json").read_bytes() == b"new-b"
        left = list(tmp_path.glob(".*.download"))
        if unlink == "succeeds":
            assert left == []
            assert "Failed to remove the staging directory" not in caplog.text
        else:
            (staging,) = left
            assert sorted(p.name for p in staging.iterdir()) == ["backup-1", "manifest.json"]
            assert (staging / "backup-1").read_bytes() == b"old-b"
            assert json.loads((staging / "manifest.json").read_text())["backup-1"] == "b.json"
            assert f"Failed to remove the staging directory {staging}" in caplog.text

    def test_of_what_staging_does_not_list_only_the_originals_named_are_deleted(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # Not another entry left out of the listing, nor a directory under one of the
        # names the originals were moved aside to.
        real_listdir = _Dir.listdir

        def listdir(self: _Dir) -> list[str]:
            return [name for name in real_listdir(self) if not name.startswith("backup-")]

        with _Dir.open(tmp_path) as root, root.new_staging_subdir() as staging:
            for name in ("backup-0", "backup-2", "manifest.json"):
                (staging.path / name).write_bytes(b"x")
            (staging.path / "backup-1").mkdir()
            with patch.object(_Dir, "listdir", listdir), pytest.raises(OSError):
                root.remove_staging(staging, keep_backups=False, backups=["backup-0", "backup-1"])
            left = sorted(p.name for p in staging.path.iterdir())

        assert left == ["backup-1", "backup-2"]

    def test_a_directory_swapped_in_before_staging_is_opened_is_not_used(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        if not file_ops_mode:
            pytest.skip("the path fallback does not reopen staging through a descriptor")
        (tmp_path / "private").mkdir()
        (tmp_path / "private" / "notes.txt").write_bytes(b"mine")
        service_client, _, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))
        real_mkdir = _Dir._mkdir

        def mkdir_then_swap(self: _Dir, name: str, mode: int) -> None:
            real_mkdir(self, name, mode)
            if name.endswith(".download"):
                # Another user exchanges the new directory with one of the user's.
                (tmp_path / name).rename(tmp_path / "swap")
                (tmp_path / "private").rename(tmp_path / name)
                (tmp_path / "swap").rename(tmp_path / "private")

        with (
            _patched(service_client, {"https://storage/a": b"x"}) as urlopen,
            patch.object(_Dir, "_mkdir", mkdir_then_swap),
        ):
            with pytest.raises(WeightsDownloadError, match="was replaced"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        urlopen.assert_not_called()
        (swapped,) = tmp_path.glob(".*.download")
        assert sorted(p.name for p in swapped.iterdir()) == ["notes.txt"]
        assert (swapped / "notes.txt").read_bytes() == b"mine"

    def test_an_empty_directory_with_another_owner_is_not_used_for_staging(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        if not file_ops_mode:
            pytest.skip("the path fallback does not reopen staging through a descriptor")
        service_client, _, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))
        real_fstat = os.fstat

        def files_owned_by_someone_else(fd: int) -> os.stat_result:
            # Same as staging in an empty directory someone else swapped in and owns:
            # the probe file gets another owner than the directory.
            found = real_fstat(fd)
            if not stat.S_ISREG(found.st_mode):
                return found
            fields = list(found)
            fields[4] = found.st_uid + 1  # st_uid
            return _restat(fields, found)

        with _patched(service_client, {"https://storage/a": b"x"}) as urlopen:
            with patch.object(_download.os, "fstat", files_owned_by_someone_else):
                with pytest.raises(WeightsDownloadError, match="was replaced"):
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        urlopen.assert_not_called()
        # The directory was its own, so it is removed again.
        assert list(tmp_path.iterdir()) == []

    def test_an_open_directory_swapped_in_for_staging_is_made_private(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        if not file_ops_mode:
            pytest.skip("the path fallback does not reopen staging through a descriptor")
        tmp_path = tmp_path / "out"
        tmp_path.mkdir()
        tmp_path.chmod(0o755)  # Not setgid, even where the base temporary directory is.
        (tmp_path / "incoming").mkdir()
        (tmp_path / "incoming").chmod(0o777)
        service_client, _, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))
        real_mkdir = _Dir._mkdir
        modes: list[int] = []

        def mkdir_then_swap(self: _Dir, name: str, mode: int) -> None:
            real_mkdir(self, name, mode)
            if name.endswith(".download"):
                # The user's own empty, world-writable directory takes the name.
                (tmp_path / name).rename(tmp_path / "swap")
                (tmp_path / "incoming").rename(tmp_path / name)
                (tmp_path / "swap").rename(tmp_path / "incoming")

        def record_staging_mode() -> None:
            (staging,) = tmp_path.glob(".*.download")
            modes.append(staging.stat().st_mode & 0o777)

        with (
            _patched(service_client, {"https://storage/a": b"x"}, on_read=record_staging_mode),
            patch.object(_Dir, "_mkdir", mkdir_then_swap),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert modes and set(modes) == {0o700}
        assert (tmp_path / "a.bin").read_bytes() == b"x"

    def test_staging_moved_out_of_the_output_dir_before_the_check_is_not_used(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        if not file_ops_mode:
            pytest.skip("the path fallback does not reopen staging through a descriptor")
        out, elsewhere = tmp_path / "out", tmp_path / "elsewhere"
        out.mkdir()
        elsewhere.mkdir()
        service_client, _, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))
        real_subdir = _Dir.subdir

        def subdir_then_move_away(self: _Dir, name: str, **kwargs: bool) -> _Dir:
            opened = real_subdir(self, name, **kwargs)
            if name.endswith(".download"):
                (out / name).rename(elsewhere / name)
            return opened

        with (
            _patched(service_client, {"https://storage/a": b"x"}) as urlopen,
            patch.object(_Dir, "subdir", subdir_then_move_away),
        ):
            with pytest.raises(WeightsDownloadError, match="was replaced"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        urlopen.assert_not_called()
        assert list(out.iterdir()) == []

    def test_a_junction_inside_the_output_dir_is_refused_before_downloading(self, tmp_path: Path):
        service_client, _, _ = _clients(_urls_response({"weights/w.bin": "https://storage/w"}))
        (tmp_path / "weights").mkdir()
        real_stat = Path.stat

        def weights_is_a_junction(self: Path, *, follow_symlinks: bool = True) -> object:
            result = real_stat(self, follow_symlinks=follow_symlinks)
            if self.name != "weights" or follow_symlinks:
                return result
            # How Windows reports a directory junction: a directory, with a reparse tag.
            return MagicMock(
                st_mode=result.st_mode, st_dev=result.st_dev, st_reparse_tag=0xA0000003
            )

        with (
            _patched(service_client, {}) as urlopen,
            patch.object(Path, "stat", weights_is_a_junction),
        ):
            with pytest.raises(WeightsDownloadError, match="symlink or junction"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        urlopen.assert_not_called()

    def test_a_directory_swapped_for_a_junction_is_not_followed(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        if file_ops_mode:
            pytest.skip("junctions exist only where the path fallback is used (Windows)")
        (tmp_path / "weights").mkdir()
        service_client, _, _ = _clients(_urls_response({"weights/w.bin": "https://storage/w"}))
        real_stat = Path.stat
        swapped = False

        def swap_weights_for_a_junction() -> None:
            nonlocal swapped
            swapped = True

        def weights_is_a_junction_once_swapped(
            self: Path, *, follow_symlinks: bool = True
        ) -> object:
            result = real_stat(self, follow_symlinks=follow_symlinks)
            if not swapped or self.name != "weights" or follow_symlinks:
                return result
            return MagicMock(
                st_mode=result.st_mode, st_dev=result.st_dev, st_reparse_tag=0xA0000003
            )

        with (
            _patched(
                service_client, {"https://storage/w": b"new"}, on_read=swap_weights_for_a_junction
            ),
            patch.object(Path, "stat", weights_is_a_junction_once_swapped),
        ):
            with pytest.raises(WeightsDownloadError, match="Failed to move"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert list((tmp_path / "weights").iterdir()) == []

    def test_an_interrupt_just_after_a_new_file_moves_in_is_rolled_back(self, tmp_path: Path):
        urls = {"a.json": "https://storage/a", "b.bin": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        (tmp_path / "a.json").write_bytes(b"old")
        real_move = _Dir.move

        def interrupted_after_moving_in_b(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            real_move(self, name, dst, dst_name)
            if dst_name == "b.bin":
                raise KeyboardInterrupt

        bodies = {"https://storage/a": b"new", "https://storage/b": b"new weights"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", interrupted_after_moving_in_b),
        ):
            with pytest.raises(KeyboardInterrupt):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.json").read_bytes() == b"old"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json"]

    def test_staging_cleanup_deletes_only_what_the_download_put_there(self, tmp_path: Path):
        service_client, _, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))

        def something_else_appears_in_staging() -> None:
            (staging,) = tmp_path.glob(".*.download")
            (staging / "notes.txt").write_bytes(b"not the download's")

        with _patched(
            service_client, {"https://storage/a": b"x"}, on_read=something_else_appears_in_staging
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.bin").read_bytes() == b"x"
        (staging,) = tmp_path.glob(".*.download")
        assert sorted(p.name for p in staging.iterdir()) == ["notes.txt"]

    def test_a_file_that_appears_at_a_destination_during_a_failed_move_is_left_alone(
        self, tmp_path: Path
    ):
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        real_move = _Dir.move

        def other_file_appears_then_move_fails(
            self: _Dir, name: str, dst: _Dir, dst_name: str
        ) -> None:
            if dst_name == "a.json" and name.startswith("file-"):
                (tmp_path / "a.json").write_bytes(b"someone else's")
                raise OSError("disk full")
            real_move(self, name, dst, dst_name)

        with (
            _patched(service_client, {"https://storage/a": b"new"}),
            patch.object(_Dir, "move", other_file_appears_then_move_fails),
        ):
            with pytest.raises(WeightsDownloadError, match="Failed to move"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.json").read_bytes() == b"someone else's"

    def test_originals_survive_when_staging_disappears_before_the_move(self, tmp_path: Path):
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "a.bin").write_bytes(b"original")
        service_client, _, _ = _clients(_urls_response({"sub/a.bin": "https://storage/a"}))

        def user_clears_staging() -> None:
            for staging in tmp_path.glob(".*.download"):
                for entry in staging.iterdir():
                    entry.unlink()
                staging.rmdir()

        with _patched(service_client, {"https://storage/a": b"new"}, on_read=user_clears_staging):
            with pytest.raises(WeightsDownloadError, match="Failed to"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "sub" / "a.bin").read_bytes() == b"original"

    @pytest.mark.parametrize("when", ["later", "at-once"])
    def test_an_original_removed_from_staging_is_reported_not_called_restored(
        self, tmp_path: Path, when: str
    ):
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        (tmp_path / "a.json").write_bytes(b"old")
        real_move = _Dir.move

        def remove_backup() -> None:
            (backup,) = tmp_path.glob(".*.download/backup-0")
            backup.unlink()

        def backup_removed_then_move_fails(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if dst_name == "a.json" and name.startswith("file-"):
                if when == "later":
                    remove_backup()
                raise OSError("disk full")
            real_move(self, name, dst, dst_name)
            if when == "at-once" and dst_name.startswith("backup-"):
                remove_backup()  # Before the download looks at it.

        with (
            _patched(service_client, {"https://storage/a": b"new"}),
            patch.object(_Dir, "move", backup_removed_then_move_fails),
        ):
            with pytest.raises(WeightsDownloadError, match="removed from it") as raised:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert "were restored" not in str(raised.value)

    @pytest.mark.parametrize("failures", [1, 100], ids=["once", "every-time"])
    def test_an_original_that_cannot_be_looked_up_once_moved_aside_is_not_lost(
        self, tmp_path: Path, failures: int
    ):
        (tmp_path / "a.bin").write_bytes(b"old")
        service_client, _, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))
        real_lstat = _Dir.lstat
        left = [failures]

        def lstat_fails(self: _Dir, name: str) -> os.stat_result | None:
            if name == "backup-0" and left[0]:
                left[0] -= 1
                raise OSError(errno.EIO, "Input/output error")
            return real_lstat(self, name)

        with (
            _patched(service_client, {"https://storage/a": b"new"}),
            patch.object(_Dir, "lstat", lstat_fails),
        ):
            with pytest.raises(WeightsDownloadError) as raised:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        if failures == 1:
            assert "were restored" in str(raised.value)
            assert (tmp_path / "a.bin").read_bytes() == b"old"
            assert not list(tmp_path.glob(".*.download"))
        else:
            assert "were restored" not in str(raised.value)
            assert "a.bin as backup-0" in str(raised.value)
            (backup,) = tmp_path.glob(".*.download/backup-0")
            assert backup.read_bytes() == b"old"

    @pytest.mark.parametrize(
        "error", [errno.EIO, errno.ENOENT], ids=["eio", "enoent-then-later-failure"]
    )
    @pytest.mark.parametrize(
        "staging",
        ["private", "private-renumbered", "shared", "shared-renumbered", "shared-theirs"],
    )
    def test_a_move_aside_reported_failed_that_took_effect_is_undone(
        self, tmp_path: Path, file_ops_mode: bool, error: int, staging: str
    ):
        if not file_ops_mode:
            pytest.skip("with paths, a name in staging may not be this download's")
        # A network filesystem that lost the reply to a rename it did (EIO), or that
        # retried it (ENOENT the second time). One that did not see the rename (sshfs)
        # gives the name a new inode number. The original can belong to another user
        # (a file a teammate wrote into a shared output dir).
        (tmp_path / "a.json").write_bytes(b"old-a")
        (tmp_path / "b.json").write_bytes(b"old-b")
        original = os.lstat(tmp_path / "a.json").st_ino
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_lstat = _Dir.move, _Dir.lstat

        def lost_reply(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if name == "file-1":
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            real_move(self, name, dst, dst_name)
            if dst_name == "backup-0":
                raise OSError(error, os.strerror(error))

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            found = real_lstat(self, name)
            if name == "backup-0" and found is not None and staging.endswith("-renumbered"):
                values = list(found)
                values[1] += 1000  # st_ino
                return _restat(values, found)
            if found is not None and found.st_ino == original and staging.endswith("-theirs"):
                values = list(found)
                values[4] += 1  # st_uid
                return _restat(values, found)
            return found

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            _shared_staging(tmp_path) if staging.startswith("shared") else nullcontext(),
            patch.object(_Dir, "move", lost_reply),
            patch.object(_Dir, "lstat", lstat),
        ):
            with pytest.raises(WeightsDownloadError, match="were restored"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.json").read_bytes() == b"old-a"
        assert (tmp_path / "b.json").read_bytes() == b"old-b"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json", "b.json"]

    @pytest.mark.parametrize(
        "error", [errno.EIO, errno.ENOENT], ids=["eio", "enoent-then-later-failure"]
    )
    @pytest.mark.parametrize("made", ["file", "dir"])
    def test_a_move_aside_reported_failed_of_an_entry_made_since_the_lookup_is_undone(
        self, tmp_path: Path, file_ops_mode: bool, error: int, made: str
    ):
        if not file_ops_mode:
            pytest.skip("with paths, a name in staging may not be this download's")
        # Nothing is at the destination when it is looked up, but another process makes
        # an entry there just before the rename that moves it aside (another download of
        # the checkpoint, on another machine of a shared filesystem). A network
        # filesystem does the rename but loses its reply (EIO), or retries it (ENOENT
        # the second time). In private staging, the entry under the backup name is the
        # one this download moved there.
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move = _Dir.move

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if name == "file-1":
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            if dst_name == "backup-0":
                if made == "dir":
                    (self.path / name).mkdir()
                    (self.path / name / "theirs").write_bytes(b"theirs")
                else:
                    (self.path / name).write_bytes(b"theirs")
                real_move(self, name, dst, dst_name)
                raise OSError(error, os.strerror(error))
            real_move(self, name, dst, dst_name)

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with _patched(service_client, bodies), patch.object(_Dir, "move", move):
            with pytest.raises(WeightsDownloadError, match="were restored"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        theirs = tmp_path / "a.json" / "theirs" if made == "dir" else tmp_path / "a.json"
        assert theirs.read_bytes() == b"theirs"
        assert [p.name for p in tmp_path.iterdir()] == ["a.json"]

    @pytest.mark.parametrize(
        "planted", ["dir", "dir-private", "file", "file-after-check", "file-new"]
    )
    def test_an_entry_put_under_the_backup_name_is_not_taken_for_the_original(
        self, tmp_path: Path, planted: str
    ):
        # Where staging could not be made private (fixed modes), someone else in its
        # group puts an entry under the name the original is to be moved aside to.
        # Where it is private, an entry of another type is not taken for it either.
        if planted != "file-new":
            (tmp_path / "a.json").write_bytes(b"old-a")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_lstat = _Dir.move, _Dir.lstat

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if dst_name == "backup-0":
                if planted.startswith("dir"):
                    (dst.path / dst_name).mkdir()  # The original cannot replace it.
                else:
                    (dst.path / dst_name).write_bytes(b"theirs")
                    if planted == "file":
                        # A failure that moved nothing (a rename over a file succeeds).
                        raise OSError(errno.EIO, os.strerror(errno.EIO))
                    if planted == "file-after-check":
                        # The original taken away after it was looked up: ENOENT.
                        (self.path / name).unlink()
            if name == "file-1":
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            real_move(self, name, dst, dst_name)

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            found = real_lstat(self, name)
            if name == "backup-0" and found is not None and planted.startswith("file"):
                return _resembling(found, found, uid=1)  # Theirs.
            return found

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        # The original taken away: the new file is left in its place.
        gone = planted == "file-after-check"
        with (
            _patched(service_client, bodies),
            nullcontext() if planted == "dir-private" else _shared_staging(tmp_path),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "lstat", lstat),
        ):
            with pytest.raises(
                WeightsDownloadError,
                match="left in place of originals" if gone else "were restored",
            ) as raised:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert "kept" not in str(raised.value)
        if planted in ("dir", "dir-private", "file"):
            assert (tmp_path / "a.json").read_bytes() == b"old-a"
        elif gone:
            assert (tmp_path / "a.json").read_bytes() == b"new-a"
        else:
            assert not (tmp_path / "a.json").exists()

    @pytest.mark.parametrize("differs", ["owner", "nothing-cross-device"])
    def test_an_entry_that_only_resembles_the_original_is_not_taken_for_it(
        self, tmp_path: Path, differs: str
    ):
        # In a staging directory others can write to, an entry under the backup name
        # with the original's inode number and type: made by someone else, or, behind a
        # layer that shows one device for several (bindfs), the same, where the rename
        # failed because the original is on another filesystem, which no lost reply
        # can cause.
        (tmp_path / "a.json").write_bytes(b"old-a")
        original = os.lstat(tmp_path / "a.json")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_lstat = _Dir.move, _Dir.lstat

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if dst_name == "backup-0":
                (dst.path / dst_name).write_bytes(b"theirs")
                if differs == "nothing-cross-device":
                    raise OSError(errno.EXDEV, os.strerror(errno.EXDEV))
                (self.path / name).unlink()  # The rename then fails with ENOENT.
            if name == "file-1":
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            real_move(self, name, dst, dst_name)

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            found = real_lstat(self, name)
            if name == "backup-0" and found is not None:
                return _resembling(found, original, uid=1 if differs == "owner" else 0)
            return found

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            _shared_staging(tmp_path),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "lstat", lstat),
        ):
            with pytest.raises(WeightsDownloadError) as raised:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert "kept" not in str(raised.value)
        if differs == "nothing-cross-device":
            assert "were restored" in str(raised.value)
            assert (tmp_path / "a.json").read_bytes() == b"old-a"
        else:
            # The original taken away: the new file is left in its place.
            assert "left in place of originals" in str(raised.value)
            assert (tmp_path / "a.json").read_bytes() == b"new-a"

    def test_staging_is_taken_to_be_shared_only_if_its_mode_lets_others_write_to_it(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        if not file_ops_mode:
            pytest.skip("with paths, the mode is not checked")
        staging = tmp_path / "staging"
        staging.mkdir()
        for mode, shared in [(0o700, False), (0o750, False), (0o770, True), (0o703, True)]:
            staging.chmod(mode)
            with _Dir.open(staging) as directory:
                assert _others_can_change(directory) is shared, oct(mode)
        # Where its mode cannot be read, others are taken to be able to.
        assert _others_can_change(_Dir(staging, -1, None))

    @pytest.mark.parametrize(
        ("mode", "staging_mode", "another_group", "refused"),
        [
            (0o755, 0o770, False, True),
            (0o750, 0o777, False, True),
            (0o701, 0o777, False, True),
            (0o1777, 0o770, False, True),
            (0o705, 0o770, True, True),
            (0o757, 0o770, False, True),
            (0o757, 0o777, False, True),
            (0o757, 0o770, True, True),
            (0o771, 0o777, False, True),
            (0o700, 0o770, False, False),
            (0o700, 0o777, True, False),
            (0o1700, 0o777, False, False),
            (0o770, 0o770, True, False),
            (0o770, 0o777, False, False),
            (0o770, 0o770, False, False),
            (0o757, 0o757, False, False),
            (0o777, 0o770, False, False),
            (0o777, 0o770, True, False),
            (0o777, 0o777, False, False),
        ],
        ids=[
            "readable",
            "searchable-by-its-group",
            "searchable-by-others",
            "sticky",
            "searchable-by-others-staging-another-group",
            "writable-by-others-not-its-group",
            "writable-by-others-not-staging-group",
            "writable-by-others-not-its-group-staging-another-group",
            "writable-by-its-group-searchable-by-others",
            "private",
            "private-staging-another-group",
            "private-and-sticky",
            "writable-by-its-group-staging-another-group",
            "writable-by-its-group-others-cannot-enter",
            "writable-by-its-group",
            "writable-by-others",
            "writable-by-everyone",
            "writable-by-everyone-and-staging-group",
            "both-writable-by-everyone",
        ],
    )
    def test_staging_others_can_change_is_used_only_where_they_can_replace_files_anyway(
        self,
        tmp_path: Path,
        file_ops_mode: bool,
        mode: int,
        staging_mode: int,
        another_group: bool,
        refused: bool,
    ):
        # Whoever can change the staging directory could change the originals moved
        # aside into it, which matters only where they cannot replace the files in the
        # output dir themselves, and can reach the staging directory: search the output
        # dir. A member of the output dir's group is judged by its group bits, whatever
        # its bits for others allow.
        if not file_ops_mode:
            pytest.skip("with paths, the mode is not checked")
        out = tmp_path / "out"
        out.mkdir()
        (out / "a.json").write_bytes(b"old-a")
        group = _not_our_group() if another_group else None
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        with (
            _patched(service_client, {"https://storage/a": b"new-a"}) as urlopen,
            _shared_staging(out, mode, staging_mode=staging_mode, staging_group=group),
        ):
            if refused:
                with pytest.raises(WeightsDownloadError, match="keeps the modes it is given"):
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(out))
                urlopen.assert_not_called()
            else:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        assert (out / "a.json").read_bytes() == (b"old-a" if refused else b"new-a")
        assert [p.name for p in out.iterdir()] == ["a.json"]

    @pytest.mark.parametrize(
        ("mode", "staging_mode", "another_owner", "refused"),
        [
            (0o577, 0o777, True, True),
            (0o177, 0o707, True, True),
            (0o577, 0o770, True, True),
            (0o477, 0o777, True, False),
            (0o1700, 0o777, True, False),
            (0o777, 0o777, True, False),
            (0o577, 0o750, True, False),
            (0o577, 0o777, False, False),
        ],
        ids=[
            "writable-by-everyone-but-its-owner",
            "searchable-by-its-owner-staging-writable-by-others",
            "writable-by-everyone-but-its-owner-staging-by-its-group",
            "its-owner-cannot-enter",
            "private-and-sticky",
            "writable-by-everyone",
            "staging-private",
            "staging-has-its-owner",
        ],
    )
    def test_staging_others_can_change_is_used_only_where_the_output_dir_owner_can_replace_files(
        self,
        tmp_path: Path,
        file_ops_mode: bool,
        mode: int,
        staging_mode: int,
        another_owner: bool,
        refused: bool,
    ):
        # The output dir has another owner than the staging directory, on a filesystem
        # that keeps modes fixed: bindfs with --chmod-ignore shows each directory's own
        # owner (the staging directory's is the user who made it), and its --perms can
        # let the output dir's group and others write to it where its owner may not.
        # That owner is judged by the output dir's owner bits, but by the staging
        # directory's group or other bits, and is not held back by the sticky bit; the
        # staging directory's own owner, the current user, does not count. The output
        # dir's owner and mode are faked, so that the current user can write to it
        # without being root.
        if not file_ops_mode:
            pytest.skip("with paths, the mode is not checked")
        out = tmp_path / "out"
        out.mkdir()
        (out / "a.json").write_bytes(b"old-a")
        out_identity = _identity(out.stat())
        real_fstat = os.fstat

        def fstat(fd: int) -> os.stat_result:
            found = real_fstat(fd)
            if _identity(found) != out_identity:
                return found
            values = list(found)
            values[0] = stat.S_IFMT(found.st_mode) | mode
            values[4] = found.st_uid + int(another_owner)  # st_uid
            return _restat(values, found)

        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        with (
            _patched(service_client, {"https://storage/a": b"new-a"}) as urlopen,
            _shared_staging(out, 0o777, staging_mode=staging_mode),
            patch.object(os, "fstat", fstat),
        ):
            if refused:
                with pytest.raises(WeightsDownloadError, match="keeps the modes it is given"):
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(out))
                urlopen.assert_not_called()
            else:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        assert (out / "a.json").read_bytes() == (b"old-a" if refused else b"new-a")
        assert [p.name for p in out.iterdir()] == ["a.json"]

    def test_staging_is_taken_to_be_shared_where_its_acl_on_macos_lets_others_in(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        if not file_ops_mode:
            pytest.skip("with paths, the mode is not checked")
        if sys.platform != "darwin":
            assert _download._macos_libc() is None
        staging = tmp_path / "staging"
        staging.mkdir()
        staging.chmod(0o700)
        acls = _MacAcls()
        key = _identity(os.stat(staging))
        add = frozenset({"add_file", "delete_child"})
        with (
            patch.object(_download, "_macos_libc", lambda: acls, create=True),
            _Dir.open(staging) as directory,
        ):
            assert not _others_can_change(directory)  # No ACL.
            acls.acls[key] = []
            assert not _others_can_change(directory)
            acls.acls[key] = [(_OTHER_UID, "allow", add, _FILE_INHERIT | _ONLY_INHERIT)]
            assert not _others_can_change(directory)
            acls.acls[key].append((_OTHER_UID, "allow", add, _INHERITED))
            assert _others_can_change(directory)
            assert acls.acls[key][-1] == (_OTHER_UID, "allow", add, _INHERITED)  # Only read.
            # Where the ACL cannot be read, its entries are taken to apply.
            del acls.acls[key]

            def unreadable(fd: int, acl_type: int) -> None:
                ctypes.set_errno(errno.EIO)

            with patch.object(acls, "acl_get_fd_np", unreadable):
                assert _others_can_change(directory)
            # But not where the filesystem keeps none. The two are one number on Linux:
            # macOS's tell them apart.
            with patch.object(errno, "ENOTSUP", 45), patch.object(errno, "EOPNOTSUPP", 102):
                for error in (errno.ENOTSUP, errno.EOPNOTSUPP):

                    def keeps_none(fd: int, acl_type: int, error: int = error) -> None:
                        ctypes.set_errno(error)

                    with patch.object(acls, "acl_get_fd_np", keeps_none):
                        assert not _others_can_change(directory)
            # Or an entry's flags.
            acls.acls[key] = [(_OTHER_UID, "allow", add, _FILE_INHERIT | _ONLY_INHERIT)]

            def no_flagset(obj: Any, flagset_p: Any) -> int:
                ctypes.set_errno(errno.EINVAL)
                return -1

            with patch.object(acls, "acl_get_flagset_np", no_flagset):
                assert _others_can_change(directory)
            # As they are where the C library lacks the functions.
            with patch.object(_download, "_macos_libc", object, create=True):
                assert _others_can_change(directory)
        assert not acls.live

    def test_an_acl_entry_staging_inherits_on_macos_does_not_let_others_change_it(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # On macOS, an ACL entry of the output dir that applies only to what is made in
        # it (chmod +a "user:... allow list,search,add_file,delete_child,
        # directory_inherit,only_inherit") applies to the staging directory whatever its
        # mode, and lets that user replace a staged file, though they cannot change the
        # output dir. Made inherit-only there too, the entries still give the files made
        # in it those a file made in the output dir gets.
        if not file_ops_mode:
            pytest.skip("with paths (Windows), ACLs are not looked at")
        out = tmp_path / "out"
        out.mkdir()
        out.chmod(0o755)
        (out / "a.json").write_bytes(b"old-a")
        acls = _MacAcls()
        acls.acls[_identity(os.stat(out))] = [
            (
                _OTHER_UID,
                "allow",
                frozenset({"list", "search", "add_file", "delete_child"}),
                _DIRECTORY_INHERIT | _ONLY_INHERIT,
            ),
            (_OTHER_UID + 1, "allow", frozenset({"read"}), _FILE_INHERIT | _DIRECTORY_INHERIT),
        ]
        assert acls.lets(out, _OTHER_UID, "list", "search")
        assert not acls.lets(out, _OTHER_UID, "add_file")
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        real_write_manifest = _download._write_manifest
        could: list[bool] = []

        def write_manifest(staging: _Dir, staged: list[_Staged]) -> None:
            # Once the files are staged, the other user replaces one if they can.
            (path,) = out.glob(".*.download")
            could.append(acls.lets(path, _OTHER_UID, "search", "add_file", "delete_child"))
            if could[-1]:
                (path / "file-0").unlink()
                (path / "file-0").write_bytes(b"theirs")
            real_write_manifest(staging, staged)

        with (
            _patched(service_client, {"https://storage/a": b"new-a"}),
            _on_macos(acls),
            patch.object(_download, "_write_manifest", write_manifest),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        assert (out / "a.json").read_bytes() == b"new-a"
        assert could == [False]
        assert acls.acls[_identity(os.stat(out / "a.json"))] == [
            (_OTHER_UID + 1, "allow", frozenset({"read"}), _INHERITED)
        ]
        assert [p.name for p in out.iterdir()] == ["a.json"]
        assert not acls.live

    @pytest.mark.parametrize(
        ("kind", "flags", "refused"),
        [
            ("deny", _FILE_INHERIT | _DIRECTORY_INHERIT | _LIMIT_INHERIT, True),
            ("deny", _FILE_INHERIT, True),
            ("deny", _FILE_INHERIT | _ONLY_INHERIT, True),
            ("allow", _FILE_INHERIT | _DIRECTORY_INHERIT | _LIMIT_INHERIT, True),
            ("deny", _FILE_INHERIT | _DIRECTORY_INHERIT, False),
            ("deny", _DIRECTORY_INHERIT | _LIMIT_INHERIT, False),
        ],
        ids=[
            "deny-limit-inherit",
            "deny-files-only",
            "deny-files-only-inherit-only",
            "allow-limit-inherit",
            "deny-files-and-directories",
            "deny-directories-only",
        ],
    )
    def test_an_output_dir_whose_acl_entries_for_files_staging_would_not_pass_on_is_refused(
        self, tmp_path: Path, file_ops_mode: bool, kind: str, flags: int, refused: bool
    ):
        # On macOS, a file made in the output dir gets the entries of its ACL that inherit
        # to files, but a directory made in it only those that inherit to directories, and
        # without their inheritance flags where they are limit_inherit (kauth_acl_inherit
        # in xnu). Such an entry for files would not reach the files staged, which keep
        # their ACL when moved into the output dir: a deny entry would then no longer keep
        # that user from reading them. Where every such entry reaches them, they get the
        # ACL a file made in the output dir gets.
        if not file_ops_mode:
            pytest.skip("with paths (Windows), ACLs are not looked at")
        out = tmp_path / "out"
        out.mkdir()
        out.chmod(0o755)
        (out / "a.json").write_bytes(b"old-a")
        acls = _MacAcls()
        acls.acls[_identity(os.stat(out))] = [(_OTHER_UID, kind, frozenset({"read"}), flags)]
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        with (
            _patched(service_client, {"https://storage/a": b"new-a"}) as urlopen,
            _on_macos(acls),
        ):
            if refused:
                with pytest.raises(
                    WeightsDownloadError,
                    match=r"or it could not be read to rule them out\. Files staged in a "
                    "directory made there would not get such entries",
                ):
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(out))
                urlopen.assert_not_called()
            else:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        assert (out / "a.json").read_bytes() == (b"old-a" if refused else b"new-a")
        assert [p.name for p in out.iterdir()] == ["a.json"]
        if not refused:
            (out / "direct.json").write_bytes(b"")
            acls.inherit(os.stat(out), os.stat(out / "direct.json"))
            assert acls.acls.get(_identity(os.stat(out / "a.json"))) == acls.acls.get(
                _identity(os.stat(out / "direct.json"))
            )
        assert not acls.live

    def test_an_output_dir_acl_on_macos_that_cannot_be_read_is_taken_not_to_pass_on(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        if not file_ops_mode:
            pytest.skip("with paths (Windows), ACLs are not looked at")
        out = tmp_path / "out"
        out.mkdir()
        acls = _MacAcls()
        key = _identity(os.stat(out))
        not_passed_on = _download._macos_acl_not_passed_on
        with (
            patch.object(_download, "_macos_libc", lambda: acls, create=True),
            _Dir.open(out) as directory,
        ):
            assert directory._fd is not None
            fd = directory._fd
            assert not not_passed_on(fd)  # No ACL.
            read = frozenset({"read"})
            acls.acls[key] = [(_OTHER_UID, "deny", read, _FILE_INHERIT | _DIRECTORY_INHERIT)]
            assert not not_passed_on(fd)

            def unreadable(fd: int, acl_type: int) -> None:
                ctypes.set_errno(errno.EIO)

            with patch.object(acls, "acl_get_fd_np", unreadable):
                assert not_passed_on(fd)

            def no_flagset(obj: Any, flagset_p: Any) -> int:
                ctypes.set_errno(errno.EINVAL)
                return -1

            with patch.object(acls, "acl_get_flagset_np", no_flagset):
                assert not_passed_on(fd)
            # A flag that cannot be read is taken to be set where that could leave the
            # entry out, and not where it could not.
            real_get_flag = acls.acl_get_flag_np
            for flags, failing in (
                (0, _FILE_INHERIT),
                (_FILE_INHERIT | _DIRECTORY_INHERIT, _DIRECTORY_INHERIT),
                (_FILE_INHERIT | _DIRECTORY_INHERIT, _LIMIT_INHERIT),
            ):
                acls.acls[key] = [(_OTHER_UID, "deny", read, flags)]

                def get_flag(flagset: Any, flag: int, failing: int = failing) -> int:
                    return -1 if flag == failing else real_get_flag(flagset, flag)

                with patch.object(acls, "acl_get_flag_np", get_flag):
                    assert not_passed_on(fd)
            # As where the C library lacks the functions.
            with patch.object(_download, "_macos_libc", object, create=True):
                assert not_passed_on(fd)
        assert not acls.live

    @pytest.mark.parametrize("kept", [False, True], ids=["refused", "not-kept"])
    @pytest.mark.parametrize(
        ("mode", "refused"),
        [(0o755, True), (0o777, False), (0o700, False)],
        ids=["searchable", "writable-by-everyone", "private"],
    )
    def test_staging_whose_acl_entries_cannot_be_made_inherit_only_is_taken_to_be_shared(
        self, tmp_path: Path, file_ops_mode: bool, mode: int, refused: bool, kept: bool
    ):
        # Where the filesystem refuses the ACL it is given (EPERM), or reports it set but
        # keeps its own, a user of any class may still be let in.
        if not file_ops_mode:
            pytest.skip("with paths (Windows), ACLs are not looked at")
        out = tmp_path / "out"
        out.mkdir()
        out.chmod(mode)
        (out / "a.json").write_bytes(b"old-a")
        acls = _MacAcls(refuse=None if kept else errno.EPERM)
        add = frozenset({"search", "add_file", "delete_child"})
        acls.acls[_identity(os.stat(out))] = [
            (_OTHER_UID, "allow", add, _DIRECTORY_INHERIT | _ONLY_INHERIT)
        ]
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        not_kept = patch.object(acls, "acl_set_fd_np", lambda fd, acl, acl_type: 0)
        with (
            _patched(service_client, {"https://storage/a": b"new-a"}) as urlopen,
            _on_macos(acls),
            not_kept if kept else nullcontext(),
        ):
            if refused:
                with pytest.raises(
                    WeightsDownloadError,
                    match=r"entries of its ACL still apply to it \(or the ACL cannot be read\)",
                ):
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(out))
                urlopen.assert_not_called()
            else:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        assert (out / "a.json").read_bytes() == (b"old-a" if refused else b"new-a")
        assert [p.name for p in out.iterdir()] == ["a.json"]
        assert not acls.live

    def test_staging_whose_acl_entries_apply_is_refused_where_files_go_into_a_private_dir(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # Where the ACL entries the staging directory inherits cannot be made inherit-only,
        # a user they let in can search it whatever its mode, and so read what is moved
        # through it from a subdirectory they cannot enter, though they may change the
        # output dir itself.
        if not file_ops_mode:
            pytest.skip("with paths (Windows), ACLs are not looked at")
        out = tmp_path / "out"
        out.mkdir()
        out.chmod(0o777)
        (out / "sub").mkdir()
        (out / "sub" / "a.json").write_bytes(b"old-a")
        (out / "sub").chmod(0o700)
        acls = _MacAcls(refuse=errno.EPERM)
        acls.acls[_identity(os.stat(out))] = [
            (_OTHER_UID, "allow", frozenset({"list", "search"}), _DIRECTORY_INHERIT)
        ]
        service_client, _, _ = _clients(_urls_response({"sub/a.json": "https://storage/a"}))
        with (
            _patched(service_client, {"https://storage/a": b"new-a"}) as urlopen,
            _on_macos(acls),
        ):
            with pytest.raises(WeightsDownloadError, match="could read the files"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(out))
            urlopen.assert_not_called()

        assert (out / "sub" / "a.json").read_bytes() == b"old-a"
        assert [p.name for p in out.iterdir()] == ["sub"]
        assert not acls.live

    def test_staging_changed_before_its_acl_entries_are_made_inherit_only_is_refused(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # Until then, a user an inherited entry lets in can add entries to the staging
        # directory, which would be taken for the download's own.
        if not file_ops_mode:
            pytest.skip("with paths (Windows), ACLs are not looked at")
        out = tmp_path / "out"
        out.mkdir()
        out.chmod(0o755)
        (out / "a.json").write_bytes(b"old-a")
        acls = _MacAcls()
        add = frozenset({"search", "add_file", "delete_child"})
        acls.acls[_identity(os.stat(out))] = [
            (_OTHER_UID, "allow", add, _DIRECTORY_INHERIT | _ONLY_INHERIT)
        ]

        def add_entry() -> None:
            (path,) = out.glob(".*.download")
            assert acls.lets(path, _OTHER_UID, "search", "add_file")
            (path / "backup-0").write_bytes(b"theirs")

        acls.on_read = add_entry
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        with (
            _patched(service_client, {"https://storage/a": b"new-a"}) as urlopen,
            _on_macos(acls),
        ):
            with pytest.raises(WeightsDownloadError, match="Others added entries"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(out))
            urlopen.assert_not_called()

        assert (out / "a.json").read_bytes() == b"old-a"
        # Left as it is, and private.
        (path,) = out.glob(".*.download")
        assert [p.name for p in path.iterdir()] == ["backup-0"]
        assert not acls.lets(path, _OTHER_UID, "search")
        assert not acls.live

    @pytest.mark.parametrize(
        ("mode", "refused"),
        [(0o700, False), (0o755, True), (0o1700, False), (0o1770, True)],
        ids=["private", "searchable", "sticky-private", "sticky-open-to-its-group"],
    )
    @pytest.mark.parametrize(
        ("uid", "rights"),
        [(_SMB_US, _MODIFY), (_SMB_EVERYONE, _FULL_CONTROL)],
        ids=["user-modify", "everyone-full-control"],
    )
    def test_staging_on_an_smb_share_keeps_the_acl_entries_that_let_the_user_in(
        self,
        tmp_path: Path,
        file_ops_mode: bool,
        uid: int,
        rights: frozenset[str],
        mode: int,
        refused: bool,
    ):
        # The server behind an SMB share decides access by the ACL that smbfs shows and
        # sends back whole when it is changed: the entries the staging directory inherits
        # can be all that lets the current user in. They are left as they are, and the
        # staging directory is judged as shared (by the output dir's mode, here).
        # A sticky one is accepted only where no one but its owner may enter it.
        if not file_ops_mode:
            pytest.skip("with paths (Windows), ACLs are not looked at")
        out = tmp_path / "out"
        out.mkdir()
        out.chmod(mode)
        (out / "a.json").write_bytes(b"old-a")
        acls = _MacAcls()
        entry = (uid, "allow", rights, _FILE_INHERIT | _DIRECTORY_INHERIT | _INHERITED)
        acls.acls[_identity(os.stat(out))] = [entry]
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        with (
            _patched(service_client, {"https://storage/a": b"new-a"}) as urlopen,
            _on_macos(acls),
            _on_smb_share(acls),
            patch.object(_download, "_server_decides_access", lambda fd: True),
        ):
            if refused:
                with pytest.raises(WeightsDownloadError, match="keeps the modes and ACLs"):
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(out))
                urlopen.assert_not_called()
            else:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        assert (out / "a.json").read_bytes() == (b"old-a" if refused else b"new-a")
        assert [p.name for p in out.iterdir()] == ["a.json"]
        assert not acls.live

    @pytest.mark.parametrize(
        ("filesystem", "refused"),
        [("smbfs", False), ("nfs", True), ("local", False)],
        ids=["smb", "nfs", "local"],
    )
    def test_the_output_dir_owner_is_not_judged_by_the_owners_an_smb_share_shows(
        self, tmp_path: Path, file_ops_mode: bool, filesystem: str, refused: bool
    ):
        # A Mac bound to the domain shows every directory of a share with the mount's
        # dir_mode (0700), each owner from its owner SID, and the share's DACL as the
        # ACL. A teammate made the output dir, the current user "sub"; the ACL lets
        # everyone in, and the staging directory inherits it. Who may enter "sub" is
        # decided by that ACL, not by the 0700 shown: the output dir's owner does not
        # count as one more user who can reach staging. Where the modes shown are the
        # server's (NFSv4 mounted with -o acl) and "sub" was made private (the entry it
        # inherited removed), the output dir's owner may enter the output dir by its
        # owner bits, and staging by the entry staging inherits, but not "sub", and is
        # counted. Where this machine decides (the entries are made inherit-only),
        # staging is private.
        if not file_ops_mode:
            pytest.skip("with paths (Windows), ACLs are not looked at")
        out = tmp_path / "out"
        out.mkdir()
        (out / "sub").mkdir()
        (out / "sub" / "a.json").write_bytes(b"old")
        out.chmod(0o700)
        (out / "sub").chmod(0o700)
        acls = _MacAcls()
        flags = _FILE_INHERIT | _DIRECTORY_INHERIT
        acls.acls[_identity(os.stat(out))] = [(_SMB_EVERYONE, "allow", _MODIFY, flags)]
        if filesystem != "nfs":
            acls.acls[_identity(os.stat(out / "sub"))] = [
                (_SMB_EVERYONE, "allow", _MODIFY, flags | _INHERITED)
            ]
        out_identity = _identity(out.stat())
        real_fstat, real_lstat = os.fstat, _Dir.lstat

        def faked(found: os.stat_result | None) -> os.stat_result | None:
            if found is None or _identity(found) != out_identity:
                return found
            values = list(found)
            values[4] = found.st_uid + 1  # st_uid
            return _restat(values, found)

        def fstat(fd: int) -> os.stat_result | None:
            return faked(real_fstat(fd))

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            return faked(real_lstat(self, name))

        server_decides = filesystem != "local"
        service_client, _, _ = _clients(_urls_response({"sub/a.json": "https://storage/a"}))
        with (
            _patched(service_client, {"https://storage/a": b"new"}) as urlopen,
            _on_macos(acls),
            _on_smb_share(acls) if filesystem == "smbfs" else nullcontext(),
            patch.object(_download, "_server_decides_access", lambda fd: server_decides),
            patch.object(_download, "_owners_made_up", lambda fd: filesystem == "smbfs"),
            patch.object(os, "fstat", fstat),
            patch.object(_Dir, "lstat", lstat),
        ):
            if refused:
                with pytest.raises(WeightsDownloadError, match="could read the files"):
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(out))
                urlopen.assert_not_called()
            else:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        assert (out / "sub" / "a.json").read_bytes() == (b"old" if refused else b"new")
        assert [p.name for p in out.iterdir()] == ["sub"]
        assert not acls.live

    @pytest.mark.parametrize("server_decides", [False, True], ids=["local", "network"])
    def test_the_output_dir_owner_is_judged_where_acl_entries_staging_inherits_stay(
        self, tmp_path: Path, file_ops_mode: bool, server_decides: bool
    ):
        # Where this machine decides access but cannot make the entries the staging
        # directory inherits inherit-only (the filesystem refuses the ACL it is given),
        # the owners and modes are as real as on any local disk: the output dir's owner,
        # who may enter it (0700) but not "sub" (0700), is counted among those an entry
        # lets into staging. On an SMB share they are not (see above).
        if not file_ops_mode:
            pytest.skip("with paths (Windows), ACLs are not looked at")
        out = tmp_path / "out"
        out.mkdir()
        (out / "sub").mkdir()
        (out / "sub" / "a.json").write_bytes(b"old")
        out.chmod(0o700)
        (out / "sub").chmod(0o700)
        acls = _MacAcls(refuse=errno.EPERM)
        acls.acls[_identity(os.stat(out))] = [
            (_OTHER_UID, "allow", frozenset({"list", "search"}), _DIRECTORY_INHERIT)
        ]
        out_identity = _identity(out.stat())
        real_fstat, real_lstat = os.fstat, _Dir.lstat

        def faked(found: os.stat_result | None) -> os.stat_result | None:
            if found is None or _identity(found) != out_identity:
                return found
            values = list(found)
            values[4] = found.st_uid + 1  # st_uid
            return _restat(values, found)

        def fstat(fd: int) -> os.stat_result | None:
            return faked(real_fstat(fd))

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            return faked(real_lstat(self, name))

        service_client, _, _ = _clients(_urls_response({"sub/a.json": "https://storage/a"}))
        with (
            _patched(service_client, {"https://storage/a": b"new"}) as urlopen,
            _on_macos(acls),
            patch.object(_download, "_server_decides_access", lambda fd: server_decides),
            patch.object(_download, "_owners_made_up", lambda fd: server_decides),
            patch.object(os, "fstat", fstat),
            patch.object(_Dir, "lstat", lstat),
        ):
            if not server_decides:
                with pytest.raises(WeightsDownloadError, match="could read the files"):
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(out))
                urlopen.assert_not_called()
            else:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        assert (out / "sub" / "a.json").read_bytes() == (b"new" if server_decides else b"old")
        assert [p.name for p in out.iterdir()] == ["sub"]
        assert not acls.live

    def test_the_output_dirs_own_acl_is_not_counted(self, tmp_path: Path, file_ops_mode: bool):
        # An NFSv4 mount with ACLs shows the entries the server derives from each mode
        # (OWNER@, EVERYONE@) as an ACL of every directory, which apply to it: the
        # staging directory is judged as shared, but the output dir, 0700 like "sub",
        # lets no one else in, and a private download into it is accepted.
        if not file_ops_mode:
            pytest.skip("with paths (Windows), ACLs are not looked at")
        out = tmp_path / "out"
        out.mkdir()
        (out / "sub").mkdir()
        (out / "sub" / "a.json").write_bytes(b"old")
        out.chmod(0o700)
        (out / "sub").chmod(0o700)

        def derived(found: os.stat_result) -> list[tuple[int, str, frozenset[str], int]]:
            return [
                (found.st_uid, "allow", frozenset({"list", "search", "add_file"}), 0),
                (_SMB_EVERYONE, "allow", frozenset(), 0),
            ]

        class Acls(_MacAcls):
            def inherit(self, parent: os.stat_result, made: os.stat_result) -> None:
                super().inherit(parent, made)
                self.acls.setdefault(_identity(made), derived(made))

        acls = Acls()
        for path in (out, out / "sub"):
            acls.acls[_identity(path.stat())] = derived(path.stat())
        service_client, _, _ = _clients(_urls_response({"sub/a.json": "https://storage/a"}))
        with (
            _patched(service_client, {"https://storage/a": b"new"}),
            _on_macos(acls),
            patch.object(_download, "_server_decides_access", lambda fd: True),
            patch.object(_download, "_owners_made_up", lambda fd: False),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        assert (out / "sub" / "a.json").read_bytes() == b"new"
        assert not acls.live

    def test_a_user_the_output_dirs_acl_lets_search_can_change_what_staging_lets_them(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # As documented: whom the output dir's own ACL entries let in is not looked at. On an SMB
        # share (shown 0700), one gives another user "list and search, this folder only",
        # and one "Modify, subfolders only", which the staging directory inherits: they
        # can search the output dir but not replace its files, and change the staged
        # files, whose content the download then moves into the output dir.
        if not file_ops_mode:
            pytest.skip("with paths (Windows), ACLs are not looked at")
        out = tmp_path / "out"
        out.mkdir()
        out.chmod(0o700)
        (out / "a.json").write_bytes(b"old-a")
        acls = _MacAcls()
        acls.acls[_identity(out.stat())] = [
            (_OTHER_UID, "allow", frozenset({"list", "search"}), 0),
            (_OTHER_UID, "allow", _FULL_CONTROL, _DIRECTORY_INHERIT | _ONLY_INHERIT),
        ]
        assert acls.lets(out, _OTHER_UID, "search")
        assert not acls.lets(out, _OTHER_UID, "add_file")
        assert not acls.lets(out, _OTHER_UID, "delete_child")
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        real_write_manifest = _download._write_manifest
        could: list[bool] = []

        def write_manifest(staging: _Dir, staged: list[_Staged]) -> None:
            (path,) = out.glob(".*.download")
            could.append(acls.lets(path, _OTHER_UID, "search", "add_file", "delete_child"))
            (path / "file-0").unlink()
            (path / "file-0").write_bytes(b"theirs")
            real_write_manifest(staging, staged)

        with (
            _patched(service_client, {"https://storage/a": b"new-a"}),
            _on_macos(acls),
            patch.object(_download, "_server_decides_access", lambda fd: True),
            patch.object(_download, "_write_manifest", write_manifest),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        assert could == [True]
        assert (out / "a.json").read_bytes() == b"theirs"
        assert not acls.live

    @pytest.mark.parametrize(("filesystem", "refused"), [("smbfs", False), ("nfs", True)])
    def test_the_owner_an_smb_share_shows_for_the_output_dir_is_not_counted(
        self, tmp_path: Path, file_ops_mode: bool, filesystem: str, refused: bool
    ):
        # As documented: a teammate owns the output dir (0700, shown as the server keeps
        # it) and is let list and search the staging directory by an entry it inherits;
        # the current user keeps "sub" private. Through staging, the teammate could read
        # the original moved aside from "sub". On nfs that is refused; on an SMB share,
        # whose owners the Mac can make up, the output dir's owner is not counted.
        if not file_ops_mode:
            pytest.skip("with paths (Windows), ACLs are not looked at")
        out = tmp_path / "out"
        out.mkdir()
        (out / "sub").mkdir()
        (out / "sub" / "a.json").write_bytes(b"old")
        out.chmod(0o700)
        (out / "sub").chmod(0o700)
        acls = _MacAcls()
        acls.acls[_identity(out.stat())] = [
            (_OTHER_UID, "allow", frozenset({"list", "search", "read"}), _DIRECTORY_INHERIT)
        ]
        out_identity = _identity(out.stat())
        real_fstat, real_lstat = os.fstat, _Dir.lstat

        def owned(found: os.stat_result | None) -> os.stat_result | None:
            if found is None or _identity(found) != out_identity:
                return found
            values = list(found)
            values[4] = _OTHER_UID  # st_uid
            return _restat(values, found)

        def fstat(fd: int) -> os.stat_result | None:
            return owned(real_fstat(fd))

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            return owned(real_lstat(self, name))

        service_client, _, _ = _clients(_urls_response({"sub/a.json": "https://storage/a"}))
        with (
            _patched(service_client, {"https://storage/a": b"new"}) as urlopen,
            _on_macos(acls),
            patch.object(_download, "_server_decides_access", lambda fd: True),
            patch.object(_download, "_owners_made_up", lambda fd: filesystem == "smbfs"),
            patch.object(os, "fstat", fstat),
            patch.object(_Dir, "lstat", lstat),
        ):
            if refused:
                with pytest.raises(WeightsDownloadError, match="could read the files"):
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(out))
                urlopen.assert_not_called()
            else:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        assert (out / "sub" / "a.json").read_bytes() == (b"old" if refused else b"new")
        assert not acls.lets(out / "sub", _OTHER_UID, "search")
        assert not acls.live

    def test_the_output_dir_owner_counts_where_this_machine_decides_by_kept_acl_entries(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # On a local filesystem that does not store a changed ACL, the entry the staging
        # directory inherits from the output dir (0700) stays in effect. The output dir
        # is a teammate's, whom the entry names: they can search it and, through the
        # entry, staging, and so could read the original moved aside from "sub" (0700),
        # which they cannot enter. The owners and modes shown are this machine's, which
        # decides access: the download is refused before anything is fetched.
        if not file_ops_mode:
            pytest.skip("with paths (Windows), ACLs are not looked at")
        out = tmp_path / "out"
        out.mkdir()
        (out / "sub").mkdir()
        (out / "sub" / "a.json").write_bytes(b"old")
        out.chmod(0o700)
        (out / "sub").chmod(0o700)
        acls = _MacAcls(refuse=errno.EPERM)
        flags = _FILE_INHERIT | _DIRECTORY_INHERIT
        acls.acls[_identity(os.stat(out))] = [(_OTHER_UID, "allow", _MODIFY, flags)]
        out_identity = _identity(out.stat())
        real_fstat, real_lstat = os.fstat, _Dir.lstat

        def faked(found: os.stat_result | None) -> os.stat_result | None:
            if found is None or _identity(found) != out_identity:
                return found
            values = list(found)
            values[4] = _OTHER_UID  # st_uid
            return _restat(values, found)

        def fstat(fd: int) -> os.stat_result | None:
            return faked(real_fstat(fd))

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            return faked(real_lstat(self, name))

        service_client, _, _ = _clients(_urls_response({"sub/a.json": "https://storage/a"}))
        with (
            _patched(service_client, {"https://storage/a": b"new"}) as urlopen,
            _on_macos(acls),
            patch.object(_download, "_server_decides_access", lambda fd: False),
            patch.object(os, "fstat", fstat),
            patch.object(_Dir, "lstat", lstat),
            pytest.raises(WeightsDownloadError, match="could read the files"),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        urlopen.assert_not_called()
        assert (out / "sub" / "a.json").read_bytes() == b"old"
        assert [p.name for p in out.iterdir()] == ["sub"]
        assert not acls.live

    def test_the_output_dir_owner_counts_where_a_server_decides_but_shows_no_acl(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # As test_staging_others_can_change_is_used_only_where_the_output_dir_owner_can_
        # enter[another-owner], on a filesystem where a server decides access (an NFS
        # mount on macOS) and the staging directory has no ACL: the owners and modes
        # shown are the ones the server decides by, and the output dir's owner, who can
        # search it and staging, could read the original moved aside from "sub", which
        # they are not known to be able to enter. The download is refused.
        if not file_ops_mode:
            pytest.skip("with paths, the mode is not checked")
        out = tmp_path / "out"
        out.mkdir()
        (out / "sub").mkdir()
        (out / "sub" / "a.json").write_bytes(b"old")
        _give_group(out / "sub", os.getegid())
        (out / "sub").chmod(0o770)
        out_identity = _identity(out.stat())
        real_fstat, real_lstat = os.fstat, _Dir.lstat

        def faked(found: os.stat_result | None) -> os.stat_result | None:
            if found is None or _identity(found) != out_identity:
                return found
            values = list(found)
            values[4] = found.st_uid + 1  # st_uid
            return _restat(values, found)

        def fstat(fd: int) -> os.stat_result | None:
            return faked(real_fstat(fd))

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            return faked(real_lstat(self, name))

        service_client, _, _ = _clients(_urls_response({"sub/a.json": "https://storage/a"}))
        with (
            _patched(service_client, {"https://storage/a": b"new"}) as urlopen,
            _shared_staging(out, 0o770, staging_mode=0o777),
            patch.object(_download, "_server_decides_access", lambda fd: True),
            patch.object(os, "fstat", fstat),
            patch.object(_Dir, "lstat", lstat),
            pytest.raises(WeightsDownloadError, match="could read the files"),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        urlopen.assert_not_called()
        assert (out / "sub" / "a.json").read_bytes() == b"old"
        assert [p.name for p in out.iterdir()] == ["sub"]

    @pytest.mark.parametrize("server_decides", [True, False], ids=["network", "local"])
    def test_acl_entries_staging_inherits_are_made_inherit_only_where_this_machine_decides(
        self, tmp_path: Path, file_ops_mode: bool, server_decides: bool
    ):
        if not file_ops_mode:
            pytest.skip("with paths (Windows), ACLs are not looked at")
        out = tmp_path / "out"
        out.mkdir()
        out.chmod(0o700)
        acls = _MacAcls()
        entry = (_OTHER_UID, "allow", _FULL_CONTROL, _FILE_INHERIT | _DIRECTORY_INHERIT)
        acls.acls[_identity(os.stat(out))] = [entry]
        with (
            _on_macos(acls),
            patch.object(_download, "_server_decides_access", lambda fd: server_decides),
            _Dir.open(out) as root,
            root.new_staging_subdir() as staging,
        ):
            (inherited,) = acls.acls[_identity(os.stat(staging.path))]
            assert bool(inherited[3] & _ONLY_INHERIT) is not server_decides
            assert _download._others_can_change(staging) is server_decides
        assert not acls.live

    @pytest.mark.parametrize(
        ("platform", "symbol", "result", "flags", "decides"),
        [
            ("darwin", "fstatfs$INODE64", 0, 0x1000, False),
            ("darwin", "fstatfs", 0, 0x1000, False),
            ("darwin", "both", 0, 0x1000, False),
            ("darwin", "fstatfs$INODE64", 0, 0x1000 ^ 0xFFFFFFFF, True),
            ("darwin", "fstatfs$INODE64", -1, 0x1000, True),
            ("darwin", None, 0, 0x1000, True),
            ("linux", "fstatfs", 0, 0, False),
        ],
        ids=[
            "local",
            "local-arm64",
            "local-x86_64",
            "network",
            "failed",
            "no-fstatfs",
            "not-macos",
        ],
    )
    def test_whether_a_server_decides_access_is_told_by_statfs_on_macos(
        self,
        file_ops_mode: bool,
        platform: str,
        symbol: str | None,
        result: int,
        flags: int,
        decides: bool,
    ):
        # A filesystem not stored on this machine (MNT_LOCAL clear), and any that cannot
        # be told. On x86_64 (both symbols), fstatfs fills a struct statfs with 32-bit
        # inode numbers, where f_fsid, not f_flags, is at offset 64.
        def fstatfs(fd: int, found: Any) -> int:
            assert fd == 7
            found._obj.f_flags = flags
            return result

        def fstatfs_32_bit_inodes(fd: int, found: Any) -> int:
            assert fd == 7
            found._obj.f_flags = 0
            return result

        class Libc:
            def __getitem__(self, name: str) -> Any:
                if symbol == "both" and name == "fstatfs":
                    return fstatfs_32_bit_inodes
                if name != symbol and not (symbol == "both" and name == "fstatfs$INODE64"):
                    raise AttributeError(name)
                return fstatfs

            def __getattr__(self, name: str) -> Any:
                return self[name]

        with (
            patch.object(_download.sys, "platform", platform),
            patch.object(_download.ctypes, "CDLL", lambda name, use_errno: Libc()),
        ):
            assert _download._server_decides_access(7) is decides
        # As sys/mount.h lays it out.
        assert ctypes.sizeof(_download._MacStatFs) == 2168
        assert _download._MacStatFs.f_flags.offset == 64

    @pytest.mark.parametrize(
        ("platform", "result", "name", "made_up"),
        [
            ("darwin", 0, b"smbfs", True),
            ("darwin", 0, b"nfs", False),
            ("darwin", 0, b"afpfs", False),
            ("darwin", 0, b"apfs", False),
            ("darwin", -1, b"nfs", True),
            ("linux", 0, b"smbfs", False),
        ],
        ids=["smbfs", "nfs", "afpfs", "apfs", "failed", "not-macos"],
    )
    def test_whether_owners_shown_are_made_up_is_told_by_the_filesystem_type_on_macos(
        self, file_ops_mode: bool, platform: str, result: int, name: bytes, made_up: bool
    ):
        # smbfs gives every directory the mount's dir_mode unless the server sends modes;
        # nfs and afpfs show the modes the server keeps (f_fstypename, the first 16 bytes
        # of f_names).
        def fstatfs(fd: int, found: Any) -> int:
            assert fd == 7
            found._obj.f_names = name
            return result

        class Libc:
            def __getitem__(self, symbol: str) -> Any:
                return fstatfs

        with (
            patch.object(_download.sys, "platform", platform),
            patch.object(_download.ctypes, "CDLL", lambda name, use_errno: Libc()),
        ):
            assert _download._owners_made_up(7) is made_up

    @pytest.mark.parametrize(
        ("result", "flags", "name", "fresh"),
        [
            (0, _download._MNT_LOCAL, b"apfs", True),
            (0, _download._MNT_LOCAL, b"hfs", True),
            (0, 0, b"smbfs", False),
            (0, 0, b"nfs", False),
            (0, _download._MNT_LOCAL, b"msdos", False),
            (0, _download._MNT_LOCAL, b"macfuse", False),
            (0, 0, b"apfs", False),
            (-1, _download._MNT_LOCAL, b"apfs", False),
        ],
        ids=["apfs", "hfs", "smbfs", "nfs", "msdos", "fuse", "not-local", "failed"],
    )
    def test_whether_lookups_show_what_is_there_is_told_by_statfs_on_macos(
        self, file_ops_mode: bool, result: int, flags: int, name: bytes, fresh: bool
    ):
        # Only on a filesystem stored on this machine (MNT_LOCAL) of a type whose lookups
        # the kernel answers itself (f_fstypename); a path is not told (see _lookups_fresh).
        def fstatfs(fd: int, found: Any) -> int:
            assert fd == 7
            found._obj.f_flags, found._obj.f_names = flags, name
            return result

        class Libc:
            def __getitem__(self, symbol: str) -> Any:
                return fstatfs

        with (
            patch.object(_download.sys, "platform", "darwin"),
            patch.object(_download.ctypes, "CDLL", lambda name, use_errno: Libc()),
        ):
            assert _download._lookups_fresh(7) is fresh
            assert _download._lookups_fresh(Path("/")) is False

    @pytest.mark.parametrize(
        ("mode", "staging_mode", "dirs", "name", "refused"),
        [
            (0o770, 0o770, [("sub", 0o700, False)], "sub/a.json", True),
            (0o770, 0o770, [("sub", 0o700, False)], "sub/new.json", True),
            (
                0o770,
                0o770,
                [("sub", 0o700, False), ("sub/in", 0o770, False)],
                "sub/in/a.json",
                True,
            ),
            (0o770, 0o770, [("sub", 0o770, True)], "sub/a.json", True),
            (0o777, 0o777, [("sub", 0o770, False)], "sub/a.json", True),
            (0o770, 0o770, [("sub", 0o710, False)], "sub/a.json", False),
            (0o770, 0o770, [("sub", 0o771, True)], "sub/a.json", False),
            (0o770, 0o777, [("sub", 0o770, False)], "sub/a.json", False),
            (0o777, 0o770, [("sub", 0o770, False)], "sub/a.json", False),
            (0o700, 0o770, [("sub", 0o700, False)], "sub/a.json", False),
            (0o700, 0o770, [("sub", 0o700, True)], "sub/a.json", False),
            (0o770, 0o770, [], "sub/new.json", False),
            (0o755, 0o755, [("sub", 0o700, False)], "sub/a.json", True),
            (0o755, 0o755, [("sub", 0o700, False)], "sub/new.json", True),
            (0o755, 0o750, [("sub", 0o700, False)], "sub/a.json", True),
            (0o755, 0o701, [("sub", 0o700, False)], "sub/a.json", True),
            (0o755, 0o755, [("sub", 0o755, False)], "sub/a.json", False),
            (0o755, 0o750, [("sub", 0o750, False)], "sub/a.json", False),
        ],
        ids=[
            "private",
            "private-without-original",
            "private-on-the-way",
            "another-group",
            "others-can-search-staging",
            "searchable-by-its-group",
            "another-group-searchable-by-others",
            "others-cannot-search-output-dir",
            "others-cannot-search-staging",
            "private-output-dir",
            "private-output-dir-another-group",
            "made-by-the-download",
            "others-can-search-but-not-change-staging",
            "others-can-search-but-not-change-staging-without-original",
            "group-can-search-but-not-change-staging",
            "only-others-can-search-staging",
            "others-can-search-but-not-change-staging-and-sub",
            "group-can-search-but-not-change-staging-and-sub",
        ],
    )
    def test_staging_others_can_change_is_used_only_where_they_can_enter_where_files_go(
        self,
        tmp_path: Path,
        file_ops_mode: bool,
        mode: int,
        staging_mode: int,
        dirs: list[tuple[str, int, bool]],
        name: str,
        refused: bool,
    ):
        # Whoever can search the staging directory can read what is moved through it:
        # the originals moved aside from a directory they cannot enter (a private
        # subdirectory of a team's output dir, behind bindfs --create-with-perms=g+rwX
        # --chmod-ignore), and the files downloaded for it. Also where they cannot change
        # it (with --create-with-perms=go+rX). A user in one group of two directories with
        # different groups can be in either class of the other.
        if not file_ops_mode:
            pytest.skip("with paths, the mode is not checked")
        out = tmp_path / "out"
        out.mkdir()
        for rel, _, _ in dirs:
            (out / rel).mkdir()
        original = out / name
        if name.endswith("a.json"):
            original.write_bytes(b"old")
        for rel, dir_mode, another_group in reversed(dirs):
            # The output dir's group (see _shared_staging), not the one BSD semantics give.
            _give_group(out / rel, _not_our_group() if another_group else os.getegid())
            (out / rel).chmod(dir_mode)
        service_client, _, _ = _clients(_urls_response({name: "https://storage/a"}))
        with (
            _patched(service_client, {"https://storage/a": b"new"}) as urlopen,
            _shared_staging(out, mode, staging_mode=staging_mode),
        ):
            if refused:
                with pytest.raises(WeightsDownloadError, match="could read the files") as raised:
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(out))
                # Before anything is downloaded, or moved aside.
                urlopen.assert_not_called()
                assert f"{(out / 'sub').resolve()} (" in str(raised.value)
            else:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        if refused:
            assert not original.exists() or original.read_bytes() == b"old"
        else:
            assert original.read_bytes() == b"new"
        assert [p.name for p in out.iterdir()] == ["sub"]

    @pytest.mark.parametrize(
        ("out_owner", "out_mode", "sub_owner", "sub_mode", "staging_mode", "refused"),
        [
            ("another", 0o770, "ours", 0o770, 0o777, True),
            ("another", 0o700, "ours", 0o705, 0o777, True),
            ("ours", 0o770, "ours", 0o770, 0o777, False),
            ("another", 0o770, "the output dir's", 0o770, 0o777, False),
            ("another", 0o670, "ours", 0o770, 0o777, False),
            ("ours", 0o770, "another", 0o770, 0o777, False),
            ("another", 0o770, "ours", 0o770, 0o770, False),
        ],
        ids=[
            "another-owner",
            "only-the-owner-maybe-in-the-group-of-a-subdirectory-open-to-others",
            "own",
            "owner-of-subdirectory",
            "owner-cannot-search-it",
            "subdirectory-of-another-owner",
            "staging-searchable-by-the-group",
        ],
    )
    @pytest.mark.parametrize("server_decides", [False, True], ids=["local", "network"])
    def test_staging_others_can_change_is_used_only_where_the_output_dir_owner_can_enter(
        self,
        tmp_path: Path,
        file_ops_mode: bool,
        server_decides: bool,
        out_owner: str,
        out_mode: int,
        sub_owner: str,
        sub_mode: int,
        staging_mode: int,
        refused: bool,
    ):
        # The output dir (the current user's group) can have another owner, faked as in
        # test_staging_others_can_change_is_used_only_where_the_output_dir_owner_can_
        # replace_files, who can search it by its owner bits, and the staging directory
        # (0777) by its bits for others. Not known to be in the group of "sub" (0770),
        # they may not enter it, but could read its originals once moved aside; unless
        # they own it too. The current user, who owns staging, does not count. Where
        # staging (0770) lets only the group of "sub" search it, they reach it only if
        # they are in that group, and then they can enter "sub" anyway. Where only its
        # owner can search the output dir (0700), and "sub" (0705) lets others in, they
        # may still be in the group of "sub", which it keeps out.
        if not file_ops_mode:
            pytest.skip("with paths, the mode is not checked")
        out = tmp_path / "out"
        out.mkdir()
        (out / "sub").mkdir()
        (out / "sub" / "a.json").write_bytes(b"old")
        _give_group(out / "sub", os.getegid())
        (out / "sub").chmod(sub_mode)
        out_identity, sub_identity = _identity(out.stat()), _identity((out / "sub").stat())
        real_fstat, real_lstat = os.fstat, _Dir.lstat

        def faked(found: os.stat_result | None) -> os.stat_result | None:
            if found is None or _identity(found) not in (out_identity, sub_identity):
                return found
            values = list(found)
            if _identity(found) == out_identity:
                values[0] = stat.S_IFMT(found.st_mode) | out_mode
                values[4] = found.st_uid + int(out_owner == "another")  # st_uid
            elif sub_owner != "ours":
                values[4] = found.st_uid + (1 if sub_owner == "the output dir's" else 2)
            return _restat(values, found)

        def fstat(fd: int) -> os.stat_result | None:
            return faked(real_fstat(fd))

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            return faked(real_lstat(self, name))

        service_client, _, _ = _clients(_urls_response({"sub/a.json": "https://storage/a"}))
        with (
            _patched(service_client, {"https://storage/a": b"new"}) as urlopen,
            _shared_staging(out, 0o770, staging_mode=staging_mode),
            # Also where a server decides access and the owners shown can be made up
            # (smbfs), but no ACL entry applies to staging (fixed modes): its owner is
            # judged all the same.
            patch.object(_download, "_server_decides_access", lambda fd: server_decides),
            patch.object(_download, "_owners_made_up", lambda fd: server_decides),
            patch.object(os, "fstat", fstat),
            patch.object(_Dir, "lstat", lstat),
        ):
            if refused:
                with pytest.raises(WeightsDownloadError, match="could read the files"):
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(out))
                urlopen.assert_not_called()
            else:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        assert (out / "sub" / "a.json").read_bytes() == (b"old" if refused else b"new")
        assert [p.name for p in out.iterdir()] == ["sub"]

    def test_a_directory_put_in_place_of_one_files_go_into_is_not_judged_for_it(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # Someone who can write to the output dir, and so to the staging directory, puts
        # a directory open to them in place of the private one a file goes into, once
        # staging is made: it is not judged for the private one, and the download is
        # refused, before anything is fetched, as the private one was replaced.
        if not file_ops_mode:
            pytest.skip("with paths, the mode is not checked")
        out = tmp_path / "out"
        out.mkdir()
        (out / "sub").mkdir()
        (out / "sub" / "a.json").write_bytes(b"old")
        _give_group(out / "sub", os.getegid())
        (out / "sub").chmod(0o700)
        service_client, _, _ = _clients(_urls_response({"sub/a.json": "https://storage/a"}))

        with (
            _patched(service_client, {"https://storage/a": b"new"}) as urlopen,
            _shared_staging(out),
        ):
            real_mkdir = _Dir._mkdir

            def mkdir_then_swap(self: _Dir, name: str, mode: int) -> None:
                real_mkdir(self, name, mode)
                if name.endswith(".download"):
                    (out / "sub").rename(out / "mine")
                    (out / "sub").mkdir()
                    (out / "sub").chmod(0o770)

            with (
                patch.object(_Dir, "_mkdir", mkdir_then_swap),
                pytest.raises(WeightsDownloadError, match="renamed or replaced"),
            ):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        urlopen.assert_not_called()
        assert (out / "mine" / "a.json").read_bytes() == b"old"
        assert sorted(p.name for p in out.iterdir()) == ["mine", "sub"]

    def test_a_staged_file_given_a_new_number_is_moved_into_place_with_descriptors(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # A filesystem that numbers a file afresh once it has forgotten it (sshfs, under
        # memory pressure). With paths, another directory can have taken staging's name
        # by then, so the staged file must still be the one downloaded.
        (tmp_path / "a.json").write_bytes(b"old-a")
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        real_lstat = _Dir.lstat

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            found = real_lstat(self, name)
            if name == "file-0" and found is not None:
                values = list(found)
                values[1] += 1000  # st_ino
                return _restat(values, found)
            return found

        with (
            _patched(service_client, {"https://storage/a": b"new-a"}),
            patch.object(_Dir, "lstat", lstat),
        ):
            if file_ops_mode:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))
            else:
                with pytest.raises(WeightsDownloadError, match=r"removed or replaced.*restored"):
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.json").read_bytes() == (b"new-a" if file_ops_mode else b"old-a")
        assert [p.name for p in tmp_path.iterdir()] == ["a.json"]

    def test_a_staged_file_given_a_new_number_is_taken_out_again_when_interrupted(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # Renumbered after it was downloaded (sshfs, under memory pressure), a file with
        # no original is interrupted just after it is moved into place.
        if not file_ops_mode:
            pytest.skip("with paths, a renumbered staged file is not moved into place")
        (tmp_path / "a.json").write_bytes(b"old-a")
        urls = {"a.json": "https://storage/a", "b.bin": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_download_file, real_move, real_lstat = (
            _download._download_file,
            _Dir.move,
            _Dir.lstat,
        )
        downloaded: set[int] = set()

        def download_file(*args: Any, **kwargs: Any) -> tuple[int, int] | None:
            identity = real_download_file(*args, **kwargs)
            assert identity is not None
            downloaded.add(identity[1])
            return identity

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            found = real_lstat(self, name)
            if found is not None and found.st_ino in downloaded:
                values = list(found)
                values[1] += 1000  # st_ino, wherever the file is now.
                return _restat(values, found)
            return found

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            real_move(self, name, dst, dst_name)
            if dst_name == "b.bin":
                raise KeyboardInterrupt

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_download, "_download_file", download_file),
            patch.object(_Dir, "lstat", lstat),
            patch.object(_Dir, "move", move),
        ):
            with pytest.raises(KeyboardInterrupt):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.json").read_bytes() == b"old-a"
        assert [p.name for p in tmp_path.iterdir()] == ["a.json"]

    @pytest.mark.parametrize("error", [errno.EIO, errno.ENOENT], ids=["eio", "enoent"])
    @pytest.mark.parametrize("staging", ["private", "shared"])
    def test_a_move_back_reported_failed_that_took_effect_counts_as_restored(
        self, tmp_path: Path, file_ops_mode: bool, error: int, staging: str
    ):
        # The reply to the rename that moves the original back was lost (EIO), or the
        # rename was retried (ENOENT). The original is in place, and gone from staging,
        # though with a descriptor a lookup still finds it there (sshfs keeps what it had
        # cached when a rename fails). With paths, a failed rename is taken at its word.
        (tmp_path / "a.json").write_bytes(b"old-a")
        (tmp_path / "b.json").write_bytes(b"old-b")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_lstat = _Dir.move, _Dir.lstat
        cached: dict[str, os.stat_result | None] = {}

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if name == "file-1":
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            if name == "backup-0" and file_ops_mode:
                cached[name] = real_lstat(self, name)
            real_move(self, name, dst, dst_name)
            if name == "backup-0":
                raise OSError(error, os.strerror(error))

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            return cached[name] if name in cached else real_lstat(self, name)

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            _shared_staging(tmp_path) if staging == "shared" else nullcontext(),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "lstat", lstat),
        ):
            with pytest.raises(WeightsDownloadError) as raised:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert ("were restored" in str(raised.value)) is file_ops_mode
        assert "kept" not in str(raised.value)
        assert (tmp_path / "a.json").read_bytes() == b"old-a"
        assert (tmp_path / "b.json").read_bytes() == b"old-b"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json", "b.json"]

    @pytest.mark.parametrize(
        "listed",
        [
            "as named",
            "in upper case",
            "in upper case, same time",
            "not at all",
            "not at all, same time",
            "not at all, same time and size",
        ],
    )
    def test_a_move_back_that_failed_is_not_called_restored(
        self, tmp_path: Path, file_ops_mode: bool, listed: str
    ):
        # The rename that moves the original back fails without taking effect: staging,
        # listed afresh, still holds the original, even where it lists it in upper case
        # (an SMB server set not to keep the case of names), or does not list it at all
        # (an SMB server set to hide unwriteable files leaves out one the user cannot
        # write, such as a teammate's), also where the new file there has the original's
        # modification time (a 2 s FAT clock, or one that ticks once a jiffy) and size.
        # It is kept there, with the manifest that says what it is, and the error says
        # so.
        same_time = "same time" in listed
        new_a = b"new-a, longer" if listed == "not at all, same time" else b"new-a"
        (tmp_path / "a.json").write_bytes(b"old-a")
        if not same_time:
            # Dated well before the new file: written within one tick of a coarse clock
            # (the kernel's before Linux 6.13), the two could get the same time.
            os.utime(tmp_path / "a.json", ns=(10**18, 10**18))
        (tmp_path / "b.json").write_bytes(b"old-b")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_listdir = _Dir.move, _Dir.listdir

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if name in ("file-1", "backup-0"):
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            real_move(self, name, dst, dst_name)
            if dst_name == "backup-0" and same_time:
                # As if written within one tick of the original, before the staged copy
                # is looked up to be moved in.
                old = os.lstat(dst.path / "backup-0").st_mtime_ns
                os.utime(dst.path / "file-0", ns=(old, old))

        def listdir(self: _Dir) -> list[str]:
            found = real_listdir(self)
            if listed.startswith("in upper case") and _is_staging_name(self.path.name):
                return [entry.upper() for entry in found]
            if listed.startswith("not at all") and _is_staging_name(self.path.name):
                return [entry for entry in found if not entry.startswith("backup-")]
            return found

        bodies = {"https://storage/a": new_a, "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "listdir", listdir),
        ):
            with pytest.raises(WeightsDownloadError) as raised:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert "were restored" not in str(raised.value)
        assert "a.json as backup-0" in str(raised.value)
        (staging,) = [p for p in tmp_path.iterdir() if _is_staging_name(p.name)]
        assert (staging / "backup-0").read_bytes() == b"old-a"
        assert json.loads((staging / "manifest.json").read_text())["backup-0"] == "a.json"
        assert (tmp_path / "a.json").read_bytes() == new_a
        assert (tmp_path / "b.json").read_bytes() == b"old-b"

    def test_a_move_back_that_failed_where_the_new_file_was_renumbered_is_not_called_restored(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # As test_a_move_back_that_failed_is_not_called_restored[not at all, same time and
        # size], where the new file was given a new number as it moved in (as sshfs, or
        # FAT on Windows, can): what is there after the failed move back is still the
        # entry found there before it, though not by the staged file's number.
        if not file_ops_mode:
            pytest.skip("with paths, a failed move back is taken at its word")
        (tmp_path / "a.json").write_bytes(b"old-a")
        (tmp_path / "b.json").write_bytes(b"old-b")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_lstat, real_listdir = _Dir.move, _Dir.lstat, _Dir.listdir
        moved_in: list[str] = []

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if name in ("file-1", "backup-0"):
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            real_move(self, name, dst, dst_name)
            if dst_name == "backup-0":
                old = os.lstat(dst.path / "backup-0").st_mtime_ns
                os.utime(dst.path / "file-0", ns=(old, old))
            if name == "file-0":
                moved_in.append(dst_name)

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            found = real_lstat(self, name)
            if name == "a.json" and moved_in and found is not None:
                values = list(found)
                values[1] = found.st_ino + 2**40  # st_ino, renumbered as it moved in
                return _restat(values, found)
            return found

        def listdir(self: _Dir) -> list[str]:
            found = real_listdir(self)
            if _is_staging_name(self.path.name):
                return [entry for entry in found if not entry.startswith("backup-")]
            return found

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "lstat", lstat),
            patch.object(_Dir, "listdir", listdir),
            pytest.raises(WeightsDownloadError, match="not entirely undone"),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert moved_in == ["a.json"]
        (staging,) = [p for p in tmp_path.iterdir() if _is_staging_name(p.name)]
        assert (staging / "backup-0").read_bytes() == b"old-a"
        assert (tmp_path / "a.json").read_bytes() == b"new-a"

    @pytest.mark.parametrize("original", ["older", "as old, longer", "as old, a link"])
    def test_a_move_back_that_took_effect_where_the_name_keeps_its_number_is_restored(
        self, tmp_path: Path, file_ops_mode: bool, original: str
    ):
        # The rename that moves the original back takes effect though it reports a
        # failure, and the destination keeps the number the new file had there (sshfs
        # keeps the number it gave a name when a rename it saw fail took effect). It
        # has the original's type, size and time, and the new file found there before
        # did not: the original is in place. Where the original is as old as the new
        # file, its size or type tells them apart.
        if not file_ops_mode:
            pytest.skip("with paths, a failed move back is taken at its word")
        same_time = original.startswith("as old")
        if original == "as old, a link":
            (tmp_path / "a.json").symlink_to("old-a")  # As long as the new file.
        else:
            (tmp_path / "a.json").write_bytes(b"old-a, longer" if same_time else b"old-a")
        if not same_time:
            os.utime(tmp_path / "a.json", ns=(10**18, 10**18))
        (tmp_path / "b.json").write_bytes(b"old-b")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_lstat = _Dir.move, _Dir.lstat
        new: list[os.stat_result] = []

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if name == "file-1":
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            if name == "backup-0":
                found = real_lstat(dst, dst_name)
                assert found is not None
                new.append(found)
                real_move(self, name, dst, dst_name)
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            real_move(self, name, dst, dst_name)
            if dst_name == "backup-0" and same_time:
                # Before the staged copy is looked up to be moved in.
                aside = os.lstat(dst.path / "backup-0").st_mtime_ns
                os.utime(dst.path / "file-0", ns=(aside, aside))

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            found = real_lstat(self, name)
            if name == "a.json" and new and found is not None:
                return _resembling(found, new[0])
            return found

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "lstat", lstat),
        ):
            with pytest.raises(WeightsDownloadError, match="Files already there were restored"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))
        assert len(new) == 1
        if original == "as old, a link":
            assert os.readlink(tmp_path / "a.json") == "old-a"
        else:
            restored = b"old-a, longer" if same_time else b"old-a"
            assert (tmp_path / "a.json").read_bytes() == restored
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json", "b.json"]

    def test_a_new_file_removed_by_another_process_is_not_named_as_changed(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # Another process removes the new a.json before a later move fails: nothing is
        # left there to undo or to name.
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move = _Dir.move

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if dst_name == "b.json" and name.startswith("file-"):
                (tmp_path / "a.json").unlink()
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            real_move(self, name, dst, dst_name)

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with _patched(service_client, bodies), patch.object(_Dir, "move", move):
            with pytest.raises(WeightsDownloadError, match="Files already there were restored"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize("lookup_fails", [False, True], ids=["looked-up", "lookup-failed"])
    def test_a_move_back_that_took_effect_though_it_failed_is_not_said_to_be_lost(
        self, tmp_path: Path, file_ops_mode: bool, lookup_fails: bool
    ):
        # The rename that moves the original back takes effect, but reports a failure (a
        # lost reply), and the lookup of its destination that tells so with descriptors
        # can fail too. With paths, or then, whether it took effect is not known, and the
        # error does not say that another process removed it from staging.
        (tmp_path / "a.json").write_bytes(b"old-a")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_lstat = _Dir.move, _Dir.lstat
        events: list[str] = []

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if name == "file-1":
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            real_move(self, name, dst, dst_name)
            if name == "backup-0":
                events.append("moved back")
                raise OSError(errno.EIO, os.strerror(errno.EIO))

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            if lookup_fails and name == "a.json" and events == ["moved back"]:
                events.append("lookup failed")
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            return real_lstat(self, name)

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "lstat", lstat),
            pytest.raises(WeightsDownloadError) as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        told = file_ops_mode and not lookup_fails
        assert events == ["moved back"] + ["lookup failed"] * (lookup_fails and file_ops_mode)
        assert "removed from it by another process" not in str(raised.value)
        assert ("were restored" in str(raised.value)) is told
        assert ("the originals of a.json are not in" in str(raised.value)) is not told
        assert (tmp_path / "a.json").read_bytes() == b"old-a"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json"]

    @pytest.mark.parametrize("error", [errno.EIO, errno.ENOENT], ids=["EIO", "ENOENT"])
    def test_a_move_aside_that_took_effect_though_it_failed_is_undone(
        self, tmp_path: Path, file_ops_mode: bool, error: int
    ):
        # The rename that moves the original aside takes effect, but reports a failure (a
        # lost reply; a retried rename reports ENOENT), and with descriptors the lookup
        # in staging that tells so fails too. The name no longer finds the original, so
        # the rollback looks for it in staging, and puts it back. After ENOENT, the
        # download goes on (another download may have moved the original), until a
        # later move fails.
        (tmp_path / "a.json").write_bytes(b"old-a")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_lstat = _Dir.move, _Dir.lstat
        events: list[str] = []

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if name == "file-1":
                events.append("failed")
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            real_move(self, name, dst, dst_name)
            events.append(f"{name} to {dst_name}")
            if dst_name == "backup-0":
                raise OSError(error, os.strerror(error))

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            if name == "backup-0" and events == ["a.json to backup-0"] and file_ops_mode:
                events.append("lookup failed")
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            return real_lstat(self, name)

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "lstat", lstat),
            pytest.raises(WeightsDownloadError, match="Files already there were restored"),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        went_on = ["file-0 to a.json", "failed"] if error == errno.ENOENT else []
        assert events == (
            ["a.json to backup-0"]
            + ["lookup failed"] * file_ops_mode
            + went_on
            + ["backup-0 to a.json"]
        )
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {"a.json": b"old-a"}

    def test_an_original_moved_aside_as_the_download_is_interrupted_twice_is_put_back(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # The rename that moves the original aside takes effect, and the download is
        # interrupted as it returns, and again as staging is looked up for the original:
        # the rollback looks for it there all the same, and puts it back.
        (tmp_path / "a.json").write_bytes(b"old-a")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_lstat = _Dir.move, _Dir.lstat
        events: list[str] = []

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            real_move(self, name, dst, dst_name)
            events.append(f"{name} to {dst_name}")
            if dst_name == "backup-0":
                raise KeyboardInterrupt

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            if name == "backup-0" and events == ["a.json to backup-0"]:
                events.append("interrupted again")
                raise KeyboardInterrupt
            return real_lstat(self, name)

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "lstat", lstat),
            pytest.raises(KeyboardInterrupt),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert events == ["a.json to backup-0", "interrupted again", "backup-0 to a.json"]
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {"a.json": b"old-a"}

    def test_a_removal_that_took_effect_though_it_failed_is_not_said_to_have_failed(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # The rollback removes the new a.json, and the removal takes effect but reports a
        # failure (a lost reply): a.json gone, it is not named as a new file that could
        # not be removed.
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_unlink = _Dir.move, _Dir.unlink
        events: list[str] = []

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if name == "file-1":
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            real_move(self, name, dst, dst_name)

        def unlink(self: _Dir, name: str) -> None:
            real_unlink(self, name)
            if name == "a.json":
                events.append("removed")
                raise OSError(errno.EIO, os.strerror(errno.EIO))

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "unlink", unlink),
            pytest.raises(WeightsDownloadError, match="Files already there were restored"),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert events == ["removed"]
        assert list(tmp_path.iterdir()) == []

    def test_an_original_whose_move_aside_was_interrupted_is_not_said_to_be_lost(
        self, tmp_path: Path, file_ops_mode: bool, caplog: pytest.LogCaptureFixture
    ):
        # Interrupted just before the original is moved aside, its backup cannot be
        # looked up: staging may hold it. Not found there afterwards, it is not said to
        # have been removed from it by another process.
        (tmp_path / "a.json").write_bytes(b"old-a")
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        real_move, real_lstat = _Dir.move, _Dir.lstat
        events: list[str] = []

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if dst_name == "backup-0":
                events.append("interrupted")
                raise KeyboardInterrupt
            real_move(self, name, dst, dst_name)

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            if name == "backup-0" and events == ["interrupted"]:
                events.append("lookup failed")
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            return real_lstat(self, name)

        with (
            _patched(service_client, {"https://storage/a": b"new-a"}),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "lstat", lstat),
            caplog.at_level(logging.WARNING, logger=_download.__name__),
            pytest.raises(KeyboardInterrupt),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert events == ["interrupted", "lookup failed"]
        assert "removed from it by another process" not in caplog.text
        assert "the originals of a.json are not in" in caplog.text
        assert (tmp_path / "a.json").read_bytes() == b"old-a"

    @pytest.mark.parametrize("lookup", ["fails", "is interrupted"])
    @pytest.mark.parametrize("when", ["as it returns", "once recorded"])
    @pytest.mark.parametrize("with_original", [False, True], ids=["new", "replacing"])
    def test_an_interrupt_as_a_file_moves_in_is_not_replaced_by_a_failed_lookup_after(
        self, tmp_path: Path, file_ops_mode: bool, with_original: bool, when: str, lookup: str
    ):
        # The rename that moves a file in takes effect, and the download is interrupted
        # as it returns, or once the move has been recorded; the lookup of the file there
        # then fails, or is interrupted again. The interrupt still ends the download, and
        # the move is undone.
        if with_original:
            (tmp_path / "a.json").write_bytes(b"old-a")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_lstat, real_as_read = _Dir.move, _Dir.lstat, _download._as_read
        interrupted = ["moved in"] + ["interrupted"] * (when == "once recorded")
        events: list[str] = []

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            real_move(self, name, dst, dst_name)
            if name == "file-0":
                events.append("moved in")
                if when == "as it returns":
                    raise KeyboardInterrupt

        def as_read(name: str) -> str:
            # Called just after the move is recorded.
            if events == ["moved in"] and when == "once recorded":
                events.append("interrupted")
                raise KeyboardInterrupt
            return real_as_read(name)

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            if name == "a.json" and events == interrupted:
                events.append(f"lookup {lookup}")
                if lookup == "fails":
                    raise OSError(errno.EIO, os.strerror(errno.EIO))
                raise KeyboardInterrupt
            return real_lstat(self, name)

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "lstat", lstat),
            patch.object(_download, "_as_read", as_read),
            pytest.raises(KeyboardInterrupt),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert events == [*interrupted, f"lookup {lookup}"]
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json"] * with_original
        if with_original:
            assert (tmp_path / "a.json").read_bytes() == b"old-a"

    @pytest.mark.parametrize("listing_fails", [False, True], ids=["listed", "listing-failed"])
    def test_a_move_in_that_took_effect_though_it_failed_is_undone_if_the_lookup_after_fails(
        self, tmp_path: Path, file_ops_mode: bool, listing_fails: bool
    ):
        # The rename that moves a file in takes effect but reports a failure (a lost
        # reply). With paths, or with descriptors where staging cannot be listed, only
        # the lookup of the file there after it tells, and it fails: the rollback looks
        # again, and undoes the move.
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_lstat, real_listdir = _Dir.move, _Dir.lstat, _Dir.listdir
        events: list[str] = []

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            real_move(self, name, dst, dst_name)
            if name == "file-0":
                events.append("moved in")
                raise OSError(errno.EIO, os.strerror(errno.EIO))

        def listdir(self: _Dir) -> list[str]:
            if listing_fails and events and _is_staging_name(self.path.name):
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            return real_listdir(self)

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            # The lookup after the move (in its finally), not one that tells whether a
            # failed move took effect.
            caller = traceback.extract_stack()[-2]
            after = caller.name == "_move_all" and (caller.line or "").startswith("there = ")
            if name == "a.json" and events == ["moved in"] and after:
                events.append("lookup failed")
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            return real_lstat(self, name)

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "lstat", lstat),
            patch.object(_Dir, "listdir", listdir),
            pytest.raises(WeightsDownloadError) as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert events == ["moved in", "lookup failed"]
        assert "were restored" in str(raised.value)
        assert not (tmp_path / "a.json").exists()

    def test_a_move_in_known_not_to_have_taken_effect_is_not_taken_as_one_after_a_lookup_fails(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # The rename that moves a.json in fails without taking effect (staging still lists
        # the staged file) as another process makes a.json, and the lookup after it
        # fails: the file there is not named as one where a new file was moved.
        if not file_ops_mode:
            pytest.skip("with paths, only the lookup after the move tells")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_lstat = _Dir.move, _Dir.lstat
        events: list[str] = []

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if name == "file-0":
                (tmp_path / "a.json").write_bytes(b"theirs")
                events.append("failed")
                raise PermissionError(errno.EACCES, os.strerror(errno.EACCES))
            real_move(self, name, dst, dst_name)

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            if name == "a.json" and events == ["failed"]:
                events.append("lookup failed")
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            return real_lstat(self, name)

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "lstat", lstat),
            pytest.raises(WeightsDownloadError, match="were restored"),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert events == ["failed", "lookup failed"]
        assert (tmp_path / "a.json").read_bytes() == b"theirs"

    def test_a_move_aside_that_took_effect_though_it_failed_keeps_the_original_another_replaced(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # As test_a_move_aside_that_took_effect_though_it_failed_is_undone[EIO], where
        # another download of the checkpoint (with paths, downloads do not take turns)
        # moves its own a.json in before the name is looked up: the name finds a file, but
        # not the original, which is kept in staging, and not said to be restored.
        (tmp_path / "a.json").write_bytes(b"old-a")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_lstat = _Dir.move, _Dir.lstat
        events: list[str] = []

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            real_move(self, name, dst, dst_name)
            if dst_name == "backup-0":
                events.append("moved aside")
                (tmp_path / "a.json").write_bytes(b"theirs")
                raise OSError(errno.EIO, os.strerror(errno.EIO))

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            if name == "backup-0" and events == ["moved aside"] and file_ops_mode:
                events.append("lookup failed")
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            return real_lstat(self, name)

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "lstat", lstat),
            pytest.raises(WeightsDownloadError, match="not entirely undone") as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert "the originals are kept in" in str(raised.value)
        assert (tmp_path / "a.json").read_bytes() == b"theirs"
        (staging,) = [p for p in tmp_path.iterdir() if _is_staging_name(p.name)]
        assert (staging / "backup-0").read_bytes() == b"old-a"

    @pytest.mark.parametrize("error", [errno.EIO, errno.ENOENT], ids=["EIO", "ENOENT"])
    def test_an_entry_of_another_owner_alike_the_original_is_not_moved_back_once_it_is_gone(
        self, tmp_path: Path, file_ops_mode: bool, error: int
    ):
        # Where staging could not be made private, someone else puts an entry with the
        # original's size and modification time under the backup name, takes the
        # original away, and the rename fails. Staging, looked up, tells that the entry
        # there is not the original (another owner): it is not moved to a.json, though
        # the name no longer finds the original.
        if not file_ops_mode:
            pytest.skip("with paths, staging is not looked up after a failed rename")
        (tmp_path / "a.json").write_bytes(b"old-a")
        original = os.lstat(tmp_path / "a.json")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_lstat = _Dir.move, _Dir.lstat

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if dst_name == "backup-0":
                planted = dst.path / dst_name
                planted.write_bytes(b"other")
                os.utime(planted, ns=(original.st_atime_ns, original.st_mtime_ns))
                (self.path / name).unlink()
                raise OSError(error, os.strerror(error))
            if name == "file-1":
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            real_move(self, name, dst, dst_name)

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            found = real_lstat(self, name)
            if name == "backup-0" and found is not None:
                return _resembling(found, found, uid=1)  # Theirs.
            return found

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            _shared_staging(tmp_path),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "lstat", lstat),
            pytest.raises(WeightsDownloadError) as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert "kept" not in str(raised.value)
        if error == errno.ENOENT:
            # The download went on: the new file is left in place of the original.
            assert "left in place of originals" in str(raised.value)
            assert (tmp_path / "a.json").read_bytes() == b"new-a"
        else:
            assert "were restored" in str(raised.value)
            assert not (tmp_path / "a.json").exists()

    def test_an_entry_under_the_backup_name_is_not_moved_back_after_a_cross_device_failure(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # The rename fails with EXDEV (the original is on another filesystem), which
        # says that it moved nothing, as the original is taken away by another process:
        # an entry under the backup name, though the name no longer finds the original,
        # is not taken for it.
        (tmp_path / "a.json").write_bytes(b"old-a")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move = _Dir.move

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if dst_name == "backup-0":
                (dst.path / dst_name).write_bytes(b"theirs")
                (self.path / name).unlink()
                raise OSError(errno.EXDEV, os.strerror(errno.EXDEV))
            real_move(self, name, dst, dst_name)

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            pytest.raises(WeightsDownloadError, match="were restored"),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert not (tmp_path / "a.json").exists()

    def test_a_failed_move_aside_of_a_name_made_while_the_download_ran_is_not_unsure(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # a.json is new, so nothing was found there; another process makes it as the
        # rename that would move an entry made since aside runs, and the rename fails
        # (EIO), moving nothing. Not told from staging (with descriptors, its lookup
        # fails), the name finding an entry is not taken as a sign that the rename took
        # effect: the rollback says the files were restored and leaves theirs alone.
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_lstat = _Dir.move, _Dir.lstat
        events: list[str] = []

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if dst_name == "backup-0":
                events.append("failed")
                (tmp_path / "a.json").write_bytes(b"theirs")
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            real_move(self, name, dst, dst_name)

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            if name == "backup-0" and events == ["failed"]:
                events.append("looked up")
                if file_ops_mode:
                    raise OSError(errno.EIO, os.strerror(errno.EIO))
            return real_lstat(self, name)

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "lstat", lstat),
            pytest.raises(WeightsDownloadError, match="were restored") as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert "kept" not in str(raised.value)
        assert (tmp_path / "a.json").read_bytes() == b"theirs"
        assert [p.name for p in tmp_path.iterdir()] == ["a.json"]

    @pytest.mark.parametrize("with_original", [False, True], ids=["new", "replacing"])
    def test_an_interrupt_as_the_lookup_after_a_failed_move_in_runs_ends_the_download(
        self, tmp_path: Path, file_ops_mode: bool, with_original: bool
    ):
        # The rename that moves a.json in reports a failure that is not told apart from
        # one that took effect (with descriptors, staging cannot be listed then), and the
        # download is interrupted as a.json is looked up after it: the interrupt, not
        # the failure, ends the download, once the move is undone.
        if with_original:
            (tmp_path / "a.json").write_bytes(b"old-a")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_lstat, real_listdir = _Dir.move, _Dir.lstat, _Dir.listdir
        events: list[str] = []

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if name == "file-0":
                events.append("failed")
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            real_move(self, name, dst, dst_name)

        def listdir(self: _Dir) -> list[str]:
            if events == ["failed"] and _is_staging_name(self.path.name):
                events.append("not listed")
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            return real_listdir(self)

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            if name == "a.json" and events[:1] == ["failed"] and "interrupted" not in events:
                events.append("interrupted")
                raise KeyboardInterrupt
            return real_lstat(self, name)

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "lstat", lstat),
            patch.object(_Dir, "listdir", listdir),
            pytest.raises(KeyboardInterrupt),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert events == ["failed"] + ["not listed"] * file_ops_mode + ["interrupted"]
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json"] * with_original
        if with_original:
            assert (tmp_path / "a.json").read_bytes() == b"old-a"

    @pytest.mark.parametrize(
        "listing", ["lists it", "fails, then lists it", "fails", "fails, then theirs goes"]
    )
    def test_a_failed_move_in_is_not_taken_for_one_where_another_download_moved_a_file_alike(
        self, tmp_path: Path, file_ops_mode: bool, listing: str
    ):
        # The rename that moves a.json in fails without taking effect (a.json is in use),
        # and with descriptors staging cannot be listed then, so the failure is not told
        # apart from one that took effect. Another download of the checkpoint (with
        # paths, downloads do not take turns) has just moved its own a.json in: the same
        # size and, where the clock is coarse (FAT keeps 2 s), modification time, under
        # another number. Staging, listed afresh, still holds the staged file, so the
        # other download's file is not taken for this one's, nor removed; nor if staging
        # can only be listed as the move is undone, nor if it cannot be listed then
        # either, which the error says, unless the file is gone by the time the move is
        # undone (the other download undid its own).
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_listdir, real_lstat = _Dir.move, _Dir.listdir, _Dir.lstat
        events: list[str] = []
        unlisted = [int(file_ops_mode) + (listing != "lists it") + (listing == "fails")]

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if name == "file-0":
                staged = os.lstat(self.path / name)
                theirs = tmp_path / "a.json"
                theirs.write_bytes(b"new-a")
                os.utime(theirs, ns=(staged.st_atime_ns, staged.st_mtime_ns))
                events.append("failed")
                raise PermissionError(errno.EACCES, "In use by another process")
            real_move(self, name, dst, dst_name)

        def listdir(self: _Dir) -> list[str]:
            if events == ["failed"] and unlisted[0] and _is_staging_name(self.path.name):
                unlisted[0] -= 1
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            return real_listdir(self)

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            # Once the listings have failed, the next lookup of a.json is the rollback's.
            if (
                listing == "fails, then theirs goes"
                and name == "a.json"
                and not unlisted[0]
                and events == ["failed"]
            ):
                (tmp_path / "a.json").unlink()
                events.append("theirs removed")
            return real_lstat(self, name)

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "listdir", listdir),
            patch.object(_Dir, "lstat", lstat),
            pytest.raises(WeightsDownloadError) as raised,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        message = str(raised.value)
        assert unlisted == [0]
        if listing == "fails":
            assert "these destinations may hold the new files" in message
            assert "could not be told" in message and message.endswith(": a.json.")
        else:
            assert message.endswith("Files already there were restored.")
        if listing == "fails, then theirs goes":
            assert events == ["failed", "theirs removed"]
            assert list(tmp_path.iterdir()) == []
        else:
            assert events == ["failed"]
            assert [p.name for p in tmp_path.iterdir()] == ["a.json"]
            assert (tmp_path / "a.json").read_bytes() == b"new-a"

    def test_a_failed_move_in_is_not_taken_for_one_where_a_file_unlike_the_new_one_is_there(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # The rename that moves a.json in fails, not told apart from one that took
        # effect (with descriptors, staging cannot be listed then); the staged file has
        # been taken from staging, and another process has made a.json, unlike the new
        # file: it is not named as a destination where a new file was moved.
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_listdir = _Dir.move, _Dir.listdir
        events: list[str] = []

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if name == "file-0":
                # Made before the staged file is taken, so that it cannot get its number.
                (tmp_path / "a.json").write_bytes(b"theirs, longer")
                (self.path / name).unlink()
                events.append("failed")
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            real_move(self, name, dst, dst_name)

        def listdir(self: _Dir) -> list[str]:
            if events == ["failed"] and file_ops_mode and _is_staging_name(self.path.name):
                events.append("not listed")
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            return real_listdir(self)

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "listdir", listdir),
            pytest.raises(WeightsDownloadError, match="were restored"),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert events == ["failed"] + ["not listed"] * file_ops_mode
        assert (tmp_path / "a.json").read_bytes() == b"theirs, longer"

    def test_a_failed_move_in_told_apart_is_not_taken_for_one_where_another_owner_s_file_alike_is(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # Where staging could not be made private, someone else takes the staged file
        # from it and puts a file with its size and modification time where it goes; the
        # rename fails. Staging no longer holds the staged file, but the file there has
        # another owner: the failure is told apart from one that took effect, and their
        # file is neither taken for the new one nor removed.
        if not file_ops_mode:
            pytest.skip("with paths, only the lookup after the move tells")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_lstat = _Dir.move, _Dir.lstat
        events: list[str] = []

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if name == "file-0":
                staged = os.lstat(self.path / name)
                # Made before the staged file is taken, so that it cannot get its number.
                theirs = tmp_path / "a.json"
                theirs.write_bytes(b"new-a")
                os.utime(theirs, ns=(staged.st_atime_ns, staged.st_mtime_ns))
                (self.path / name).unlink()
                events.append("failed")
                raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT))
            real_move(self, name, dst, dst_name)

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            found = real_lstat(self, name)
            if name == "a.json" and found is not None and events == ["failed"]:
                return _resembling(found, found, uid=1)  # Theirs.
            return found

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            _shared_staging(tmp_path),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "lstat", lstat),
            pytest.raises(WeightsDownloadError, match="were restored"),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.json").read_bytes() == b"new-a"

    def test_a_removal_that_took_effect_though_it_failed_is_not_said_to_fail_once_a_file_is_made(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # As test_a_removal_that_took_effect_though_it_failed_is_not_said_to_have_failed,
        # where another process makes a.json just after the removal (under another
        # number): the name finds a file, but not the new one, so the removal took effect.
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_unlink = _Dir.move, _Dir.unlink

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if name == "file-1":
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            real_move(self, name, dst, dst_name)

        def unlink(self: _Dir, name: str) -> None:
            if name != "a.json":
                return real_unlink(self, name)
            # Made before the new file is removed, so that it cannot get its number.
            (tmp_path / "theirs.tmp").write_bytes(b"theirs")
            real_unlink(self, name)
            os.rename(tmp_path / "theirs.tmp", tmp_path / "a.json")
            raise OSError(errno.EIO, os.strerror(errno.EIO))

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "unlink", unlink),
            pytest.raises(WeightsDownloadError, match="Files already there were restored"),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {"a.json": b"theirs"}

    @pytest.mark.parametrize("during", ["move back", "removal", "description"])
    def test_an_interrupt_while_the_move_is_undone_says_where_the_files_are(
        self, tmp_path: Path, file_ops_mode: bool, during: str, caplog: pytest.LogCaptureFixture
    ):
        # A move fails, and the download is interrupted while it is undone, or while what
        # could not be undone (a.json's original, here) is described: the warning names
        # the new files moved in, and the originals kept in staging.
        (tmp_path / "a.json").write_bytes(b"old-a")
        urls = {name: f"https://storage/{name[0]}" for name in ["a.json", "b.json", "c.json"]}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_unlink = _Dir.move, _Dir.unlink

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if name == "file-2":
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            if during == "move back" and name == "backup-0":
                raise KeyboardInterrupt
            if during == "description" and name == "backup-0":
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            real_move(self, name, dst, dst_name)

        def unlink(self: _Dir, name: str) -> None:
            if during == "removal" and name == "b.json":
                raise KeyboardInterrupt
            real_unlink(self, name)

        def describe(staging: _Dir, failed: list[Any]) -> str:
            raise KeyboardInterrupt

        bodies = {
            "https://storage/a": b"new-a",
            "https://storage/b": b"new-b",
            "https://storage/c": b"new-c",
        }
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "unlink", unlink),
            patch.object(_download, "_describe", describe)
            if during == "description"
            else nullcontext(),
            caplog.at_level(logging.WARNING, logger=_download.__name__),
            pytest.raises(KeyboardInterrupt),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert "Interrupted while undoing the move" in caplog.text
        assert "may still be there (a.json, b.json)" in caplog.text
        assert "lists them): a.json as backup-0." in caplog.text
        (staging,) = [p for p in tmp_path.iterdir() if _is_staging_name(p.name)]
        assert (staging / "backup-0").read_bytes() == b"old-a"
        assert json.loads((staging / "manifest.json").read_text())["backup-0"] == "a.json"
        assert (tmp_path / "a.json").read_bytes() == b"new-a"

    @pytest.mark.parametrize("max_open", [32, 3])
    def test_existing_directories_are_held_open_while_the_files_download(
        self, tmp_path: Path, file_ops_mode: bool, max_open: int
    ):
        # A filesystem that numbers a directory afresh once it has forgotten it (sshfs,
        # exfat-fuse) does not forget one held open, so it still looks like the
        # directory that was checked when the files are moved into it. With fewer
        # descriptors than holding them all needs (at MAX_OPEN 3, _Tree also needs one
        # for new/, which files go into first), the first in the order the files are
        # moved in are.
        if not file_ops_mode:
            pytest.skip("with paths, no directory is held open")
        (tmp_path / "sub" / "deeper").mkdir(parents=True)
        (tmp_path / "sub" / "b.json").write_bytes(b"old-b")
        (tmp_path / "zzz").mkdir()
        urls = {
            "sub/deeper/a.json": "https://storage/a",
            "sub/b.json": "https://storage/b",
            "new/c.json": "https://storage/c",
            "zzz/d.json": "https://storage/d",
        }
        service_client, _, _ = _clients(_urls_response(urls))
        first = {_identity(os.lstat(tmp_path / d)) for d in ["sub", "sub/deeper"]}
        last = _identity(os.lstat(tmp_path / "zzz"))
        real_download_file = _download._download_file
        held_while_downloading: list[tuple[bool, bool]] = []

        def download_file(*args: Any, **kwargs: Any) -> tuple[int, int] | None:
            open_now = _open_directories()
            held_while_downloading.append((first <= open_now, last in open_now))
            return real_download_file(*args, **kwargs)

        bodies = {
            "https://storage/a": b"new-a",
            "https://storage/b": b"new-b",
            "https://storage/c": b"new-c",
            "https://storage/d": b"new-d",
        }
        with (
            _patched(service_client, bodies),
            patch.object(_download, "_download_file", download_file),
            patch.object(_download._Tree, "MAX_OPEN", max_open),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert held_while_downloading == [(True, max_open > 3)] * 4
        assert not (first | {last}) & _open_directories()
        assert (tmp_path / "sub" / "deeper" / "a.json").read_bytes() == b"new-a"
        assert (tmp_path / "sub" / "b.json").read_bytes() == b"new-b"
        assert (tmp_path / "new" / "c.json").read_bytes() == b"new-c"
        assert (tmp_path / "zzz" / "d.json").read_bytes() == b"new-d"

    @pytest.mark.parametrize(
        ("new_file", "held"),
        [
            ("a/f.json", ["d0", "d1", "d2"]),
            ("a/b/c/f.json", ["d0"]),
            ("z/a/b/f.json", ["d0", "d1", "d2", "d3"]),
        ],
    )
    def test_directories_held_open_are_still_held_when_files_are_moved_into_them(
        self, tmp_path: Path, file_ops_mode: bool, new_file: str, held: list[str]
    ):
        # Only as many are held as leave _Tree room, at each directory files go into,
        # for those on the way there and those held that it has not reached yet. So none
        # is closed to make room before the files are moved into it, whether new
        # directories come first or last, and _Tree stays within MAX_OPEN.
        if not file_ops_mode:
            pytest.skip("with paths, no directory is held open")
        dirs = ["d0", "d1", "d2", "d3"]
        for d in dirs:
            (tmp_path / d).mkdir()
            (tmp_path / d / "w.bin").write_bytes(b"old")
        urls = {new_file: "https://storage/new"}
        urls.update({f"{d}/w.bin": f"https://storage/{d}" for d in dirs})
        service_client, _, _ = _clients(_urls_response(urls))
        existing = {d: _identity(os.lstat(tmp_path / d)) for d in dirs}
        real_subdir, real_download_file = _Dir.subdir, _download._download_file
        real_used = _download._Tree._used
        held_while_downloading: list[list[str]] = []
        held_when_reached: dict[str, bool] = {}
        most_open = [0]

        def used(self: Any, rel: tuple[str, ...]) -> _Dir:
            directory = real_used(self, rel)
            most_open[0] = max(most_open[0], len(self._open) + len(self._held))
            return directory

        def download_file(*args: Any, **kwargs: Any) -> tuple[int, int] | None:
            open_now = _open_directories()
            held_while_downloading.append([d for d, i in existing.items() if i in open_now])
            return real_download_file(*args, **kwargs)

        def subdir(self: _Dir, name: str, *, listable: bool = False) -> _Dir:
            if len(held_while_downloading) == len(urls) and name in existing:
                held_when_reached[name] = existing[name] in _open_directories()
            return real_subdir(self, name, listable=listable)

        bodies = {f"https://storage/{key}": key.encode() for key in ["new", *dirs]}
        with (
            _patched(service_client, bodies),
            patch.object(_download, "_download_file", download_file),
            patch.object(_Dir, "subdir", subdir),
            patch.object(_download._Tree, "MAX_OPEN", 4),
            patch.object(_download._Tree, "_used", used),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert held_while_downloading == [held] * 5
        assert held_when_reached == {d: d in held for d in dirs}
        assert most_open[0] <= 4
        assert (tmp_path / new_file).read_bytes() == b"new"
        for d in dirs:
            assert (tmp_path / d / "w.bin").read_bytes() == d.encode()

    @pytest.mark.parametrize(
        ("existing", "files", "max_open", "failing", "held"),
        [
            # A chain deeper than MAX_OPEN: as many as _Tree has descriptors for.
            (["a", "a/b", "a/b/c"], ["a/b/c/f.json"], 2, None, ["a", "a/b"]),
            # Held only until _Tree first gets to it, not until the last files below it.
            (["a", "a/x"], ["a/f.json", "a/x/g.json"], 2, None, ["a", "a/x"]),
            # Room _Tree needs only once it has got to a directory is not that one's.
            (["a"], ["a/f.json", "b/c/d/e/g.json"], 4, None, ["a"]),
            # One that cannot be opened takes no room.
            (["x", "y"], ["a/f.json", "x/f.json", "y/f.json"], 2, "x", ["y"]),
        ],
    )
    def test_which_existing_directories_are_held_open(
        self,
        tmp_path: Path,
        file_ops_mode: bool,
        existing: list[str],
        files: list[str],
        max_open: int,
        failing: str | None,
        held: list[str],
    ):
        if not file_ops_mode:
            pytest.skip("with paths, no directory is held open")
        for d in existing:
            (tmp_path / d).mkdir(parents=True, exist_ok=True)
        urls = {f: f"https://storage/{f}" for f in files}
        service_client, _, _ = _clients(_urls_response(urls))
        real_held_open, real_subdir = _download._held_open, _Dir.subdir
        held_open: list[list[str]] = []
        failed: list[str] = []

        @contextmanager
        def recorded_held_open(*args: Any) -> Iterator[dict[tuple[str, ...], _Dir]]:
            with real_held_open(*args) as directories:
                held_open.append(["/".join(rel) for rel in directories])
                yield directories

        def subdir(self: _Dir, name: str, *, listable: bool = False) -> _Dir:
            if name == failing and not failed:
                failed.append(name)
                raise PermissionError(errno.EACCES, "Permission denied", str(self.path / name))
            return real_subdir(self, name, listable=listable)

        bodies = {url: f.encode() for f, url in urls.items()}
        with (
            _patched(service_client, bodies),
            patch.object(_download, "_held_open", recorded_held_open),
            patch.object(_Dir, "subdir", subdir),
            patch.object(_download._Tree, "MAX_OPEN", max_open),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert held_open == [held]
        assert failed == ([failing] if failing else [])
        for f in files:
            assert (tmp_path / f).read_bytes() == f.encode()

    def test_an_interrupt_once_the_staging_directory_is_made_leaves_nothing(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # A signal that comes in while the staging directory is made is raised at the
        # next point Python checks for one: the next call, once it has returned.
        (tmp_path / "a.json").write_bytes(b"old")
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        made: list[_Dir] = []

        def profile(frame: Any, event: str, arg: Any) -> None:
            if made and event in ("call", "c_call"):
                sys.setprofile(None)
                raise KeyboardInterrupt
            if event == "return" and frame.f_code.co_name == "new_staging_subdir":
                made.append(arg)

        with _patched(service_client, {"https://storage/a": b"new"}):
            sys.setprofile(profile)
            try:
                with pytest.raises(KeyboardInterrupt):
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))
            finally:
                sys.setprofile(None)

        assert len(made) == 1
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json"]
        assert (tmp_path / "a.json").read_bytes() == b"old"
        if file_ops_mode:
            assert made[0]._identity not in _open_directories()

    @pytest.mark.parametrize("later_ones_fail", [False, True])
    def test_an_interrupt_while_directories_are_closed_still_closes_the_rest(
        self, tmp_path: Path, file_ops_mode: bool, later_ones_fail: bool
    ):
        # And it is the interrupt that is raised, whatever closing the rest does.
        if not file_ops_mode:
            pytest.skip("with paths, no directory is held open")
        dirs = ["d0", "d1", "d2", "d3"]
        for d in dirs:
            (tmp_path / d).mkdir()
        urls = {f"{d}/w.bin": f"https://storage/{d}" for d in dirs}
        service_client, _, _ = _clients(_urls_response(urls))
        identities = {_identity(os.lstat(tmp_path / d)) for d in dirs}
        real_close, real_tree_close = _Dir.close, _download._Tree.close
        closing: list[bool] = []
        interrupted: list[bool] = []

        def tree_close(self: Any) -> None:
            closing.append(True)
            real_tree_close(self)

        def close(self: _Dir) -> None:
            # The first of them closed when the download ends is interrupted; from then
            # on, closing them fails, also in whatever cleans up after that.
            identity = self._identity
            real_close(self)
            if closing and identity in identities:
                if not interrupted:
                    interrupted.append(True)
                    raise KeyboardInterrupt
                if later_ones_fail:
                    raise OSError(errno.EIO, "Input/output error")

        bodies = {f"https://storage/{d}": d.encode() for d in dirs}
        with (
            _patched(service_client, bodies),
            patch.object(_download._Tree, "close", tree_close),
            patch.object(_Dir, "close", close),
        ):
            with pytest.raises(KeyboardInterrupt):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert interrupted
        assert not identities & _open_directories()

    def test_an_interrupt_while_directories_are_closed_leaves_at_most_one_open(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # At each point where Python takes one once the directories start to be closed: as
        # a function is entered, as a call into C returns and (from Python 3.12, through
        # sys.monitoring) as a loop jumps back. The one being closed may be lost, but no
        # others.
        if not file_ops_mode:
            pytest.skip("with paths, no directory is held open")
        monitoring = getattr(sys, "monitoring", None)
        tool = None
        if monitoring is not None:
            tool = next((i for i in range(6) if monitoring.get_tool(i) is None), None)
        tree_close, dir_close = _download._Tree.close.__code__, _Dir.close.__code__
        closing_code = {tree_close, _download._close_all.__code__}
        dirs = ["d0", "d1", "d2", "d3"]
        jumps_seen = False
        point = 0
        while True:
            output_dir = tmp_path / str(point)
            for d in dirs:
                (output_dir / d).mkdir(parents=True)
            identities = {_identity(os.lstat(output_dir / d)) for d in dirs}
            urls = {f"{d}/w.bin": f"https://storage/{d}" for d in dirs}
            service_client, _, _ = _clients(_urls_response(urls))
            closing: list[bool] = []
            seen: list[str] = []

            def check(ours: bool, kind: str, point: int = point) -> None:
                if closing and ours and len(seen) <= point:
                    seen.append(kind)
                    if len(seen) == point + 1:
                        raise KeyboardInterrupt

            def profile(frame: Any, event: str, arg: Any, ids: set[Any] = identities) -> None:
                if event == "call" and frame.f_code is tree_close:
                    closing.append(True)
                if event in ("call", "c_return"):
                    # In closing, or in closing one of the directories.
                    ours = frame.f_code in closing_code or (
                        frame.f_code is dir_close and frame.f_locals["self"]._identity in ids
                    )
                    check(ours, event)

            def on_jump(code: Any, offset: int, destination: int) -> None:
                if destination < offset:
                    check(code in closing_code, "jump")

            bodies = {f"https://storage/{d}": d.encode() for d in dirs}
            with _patched(service_client, bodies):
                if monitoring is not None and tool is not None:
                    monitoring.use_tool_id(tool, "download_test")
                    monitoring.register_callback(tool, monitoring.events.JUMP, on_jump)
                    monitoring.set_local_events(
                        tool, _download._close_all.__code__, monitoring.events.JUMP
                    )
                sys.setprofile(profile)
                try:
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(output_dir))
                except KeyboardInterrupt:
                    pass
                finally:
                    sys.setprofile(None)
                    if monitoring is not None and tool is not None:
                        monitoring.set_local_events(tool, _download._close_all.__code__, 0)
                        monitoring.register_callback(tool, monitoring.events.JUMP, None)
                        monitoring.free_tool_id(tool)

            assert closing
            if len(seen) <= point:
                break  # Past the last point.
            jumps_seen = jumps_seen or seen[-1] == "jump"
            assert len(identities & _open_directories()) <= 1, (point, seen)
            for fd, st in _descriptors():  # The one lost, so as not to leak it.
                if stat.S_ISDIR(st.st_mode) and _identity(st) in identities:
                    os.close(fd)
            assert sorted(os.listdir(output_dir)) == dirs
            point += 1
        assert point >= len(dirs)
        assert jumps_seen or tool is None

    def test_an_interrupt_while_the_held_directories_are_released_still_cleans_up(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "a.json").write_bytes(b"old")
        service_client, _, _ = _clients(_urls_response({"sub/a.json": "https://storage/a"}))
        real_close_all = _download._close_all
        staging: list[_Dir] = []
        released: list[int] = []

        def new_staging_subdir(self: _Dir) -> _Dir:
            staging.append(real_new_staging_subdir(self))
            return staging[-1]

        def close_all(*opened: dict[tuple[str, ...], _Dir]) -> None:
            # The download's own release, once the files are in place.
            caller = sys._getframe(1).f_code
            if caller is _download._download_external_weights.__code__ and not released:
                released.append(1)
                raise KeyboardInterrupt
            real_close_all(*opened)

        real_new_staging_subdir = _Dir.new_staging_subdir
        with (
            _patched(service_client, {"https://storage/a": b"new"}),
            patch.object(_download, "_close_all", close_all),
            patch.object(_Dir, "new_staging_subdir", new_staging_subdir),
        ):
            with pytest.raises(KeyboardInterrupt):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert released
        assert sorted(p.name for p in tmp_path.iterdir()) == ["sub"]
        assert (tmp_path / "sub" / "a.json").read_bytes() == b"new"
        assert len(staging) == 1 and staging[0]._fd is None

    @pytest.mark.parametrize("max_open", [4, 3])
    def test_the_directories_above_one_in_use_stay_open(self, tmp_path: Path, max_open: int):
        # Closed to make room only once no other is left to close (a/b/x here, not a), so
        # the next file below them is reached without opening (and checking) them again,
        # unless the path is deeper than MAX_OPEN.
        names = ["a/b/x/f.json", "a/b/y/z/g.json", "a/c/h.json"]
        urls = {name: f"https://storage/{i}" for i, name in enumerate(names)}
        service_client, _, _ = _clients(_urls_response(urls))
        real_open_checked = _download._Tree._open_checked
        opened: list[str] = []

        def open_checked(self: Any, parent: _Dir, rel: tuple[str, ...], create: bool) -> _Dir:
            opened.append("/".join(rel))
            return real_open_checked(self, parent, rel, create)

        with (
            _patched(service_client, dict.fromkeys(urls.values(), b"new")),
            patch.object(_download._Tree, "_open_checked", open_checked),
            patch.object(_download._Tree, "MAX_OPEN", max_open),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        again = ["a"] if max_open < 4 else []
        assert opened == ["a", "a/b", "a/b/x", "a/b/y", "a/b/y/z", *again, "a/c"]
        assert all((tmp_path / name).read_bytes() == b"new" for name in names)

    def test_directories_held_open_are_released_before_cleaning_up(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # Cleaning up may need the descriptors (the download may have run out of them).
        if not file_ops_mode:
            pytest.skip("with paths, no directory is held open")
        (tmp_path / "sub").mkdir()
        urls = {"sub/a.json": "https://storage/a", "sub/b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        existing = _identity(os.lstat(tmp_path / "sub"))
        real_download_file, real_remove_staging = _download._download_file, _Dir.remove_staging
        held_while_cleaning_up: list[bool] = []

        def download_file(url: str, *args: Any, **kwargs: Any) -> tuple[int, int] | None:
            if url == "https://storage/b":
                raise WeightsDownloadError("Failed to download b.json")
            return real_download_file(url, *args, **kwargs)

        def remove_staging(
            self: _Dir, staging: _Dir, *, keep_backups: bool, backups: Sequence[str] = ()
        ) -> None:
            held_while_cleaning_up.append(existing in _open_directories())
            real_remove_staging(self, staging, keep_backups=keep_backups, backups=backups)

        with (
            _patched(service_client, {"https://storage/a": b"new-a"}),
            patch.object(_download, "_download_file", download_file),
            patch.object(_Dir, "remove_staging", remove_staging),
        ):
            with pytest.raises(WeightsDownloadError, match="Failed to download"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert held_while_cleaning_up == [False]
        assert [p.name for p in tmp_path.iterdir()] == ["sub"]

    def test_no_directory_is_left_held_open_when_staging_cannot_be_created(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        if not file_ops_mode:
            pytest.skip("with paths, no directory is held open")
        (tmp_path / "sub").mkdir()
        service_client, _, _ = _clients(_urls_response({"sub/a.json": "https://storage/a"}))
        existing = _identity(os.lstat(tmp_path / "sub"))
        real_mkdir = _Dir._mkdir

        def mkdir(self: _Dir, name: str, mode: int) -> None:
            if name.endswith(".download"):
                raise PermissionError(errno.EACCES, os.strerror(errno.EACCES))
            real_mkdir(self, name, mode)

        with (
            _patched(service_client, {"https://storage/a": b"new-a"}),
            patch.object(_Dir, "_mkdir", mkdir),
        ):
            with pytest.raises(WeightsDownloadError, match="Permission denied"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert existing not in _open_directories()
        assert [p.name for p in tmp_path.iterdir()] == ["sub"]

    def test_an_interrupt_while_existing_directories_are_held_open_leaves_nothing(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # They are opened before the staging directory is created, so an interrupt
        # there (on a slow network filesystem, say) leaves nothing to clean up.
        if not file_ops_mode:
            pytest.skip("with paths, no directory is held open")
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "a.json").write_bytes(b"old-a")
        service_client, _, _ = _clients(_urls_response({"sub/a.json": "https://storage/a"}))
        real_subdir = _Dir.subdir

        def subdir(self: _Dir, name: str, *, listable: bool = False) -> _Dir:
            if name == "sub":
                raise KeyboardInterrupt
            return real_subdir(self, name, listable=listable)

        with (
            _patched(service_client, {"https://storage/a": b"new-a"}),
            patch.object(_Dir, "subdir", subdir),
        ):
            with pytest.raises(KeyboardInterrupt):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert [p.name for p in tmp_path.iterdir()] == ["sub"]
        assert (tmp_path / "sub" / "a.json").read_bytes() == b"old-a"

    def test_no_directory_is_held_open_once_descriptors_run_out(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # Holding them is a precaution, not worth the descriptors the download needs.
        if not file_ops_mode:
            pytest.skip("with paths, no directory is held open")
        for d in ["a", "b", "c"]:
            (tmp_path / d).mkdir()
            (tmp_path / d / "w.bin").write_bytes(b"old")
        urls = {f"{d}/w.bin": f"https://storage/{d}" for d in ["a", "b", "c"]}
        service_client, _, _ = _clients(_urls_response(urls))
        existing = {_identity(os.lstat(tmp_path / d)) for d in ["a", "b", "c"]}
        real_subdir, real_download_file = _Dir.subdir, _download._download_file
        opened: list[str] = []
        held_while_downloading: list[bool] = []

        def subdir(self: _Dir, name: str, *, listable: bool = False) -> _Dir:
            opened.append(name)
            if opened.count("b") == 1 and name == "b":
                raise OSError(errno.EMFILE, os.strerror(errno.EMFILE))
            return real_subdir(self, name, listable=listable)

        def download_file(*args: Any, **kwargs: Any) -> tuple[int, int] | None:
            held_while_downloading.append(bool(existing & _open_directories()))
            return real_download_file(*args, **kwargs)

        bodies = {f"https://storage/{d}": f"new-{d}".encode() for d in ["a", "b", "c"]}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "subdir", subdir),
            patch.object(_download, "_download_file", download_file),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert held_while_downloading == [False, False, False]
        for d in ["a", "b", "c"]:
            assert (tmp_path / d / "w.bin").read_bytes() == f"new-{d}".encode()

    def test_a_directory_that_cannot_be_held_open_is_left_out(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # With the ones below it, which are not looked for elsewhere. The others are
        # still held, once each.
        if not file_ops_mode:
            pytest.skip("with paths, no directory is held open")
        (tmp_path / "a" / "x").mkdir(parents=True)
        (tmp_path / "x").mkdir()
        urls = {"a/x/w.bin": "https://storage/a", "x/w.bin": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        existing = {d: _identity(os.lstat(tmp_path / d)) for d in ["a", "a/x", "x"]}
        real_subdir, real_download_file = _Dir.subdir, _download._download_file
        opened: list[str] = []
        held_while_downloading: list[dict[str, int]] = []

        def subdir(self: _Dir, name: str, *, listable: bool = False) -> _Dir:
            opened.append(name)
            if opened.count("a") == 1 and name == "a":
                raise OSError(errno.EACCES, os.strerror(errno.EACCES))
            return real_subdir(self, name, listable=listable)

        def download_file(*args: Any, **kwargs: Any) -> tuple[int, int] | None:
            counts = _directory_descriptors()
            held_while_downloading.append({d: counts.get(i, 0) for d, i in existing.items()})
            return real_download_file(*args, **kwargs)

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "subdir", subdir),
            patch.object(_download, "_download_file", download_file),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert held_while_downloading == [{"a": 0, "a/x": 0, "x": 1}] * 2
        assert (tmp_path / "a" / "x" / "w.bin").read_bytes() == b"new-a"
        assert (tmp_path / "x" / "w.bin").read_bytes() == b"new-b"

    def test_directories_that_cannot_be_held_open_leave_no_descriptor_open(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # A FUSE filesystem asks its server for a directory's attributes again when it is
        # fstat-ed (sshfs with -o attr_timeout=0), which can fail (EIO) once it is open.
        # Each such directory is left out, however many there are, and not kept open.
        if not file_ops_mode:
            pytest.skip("with paths, no directory is held open")
        dirs = ["a", "b", "c"]
        for d in dirs:
            (tmp_path / d).mkdir()
            (tmp_path / d / "w.bin").write_bytes(b"old")
        service_client, _, _ = _clients(
            _urls_response({f"{d}/w.bin": f"https://storage/{d}" for d in dirs})
        )
        existing = {_identity(os.lstat(tmp_path / d)) for d in dirs}
        failed: set[tuple[int, int] | None] = set()
        real_fstat = os.fstat

        def fstat(fd: int) -> os.stat_result:
            found = real_fstat(fd)
            if _identity(found) in existing - failed:
                failed.add(_identity(found))
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            return found

        before = _directory_descriptors()
        bodies = {f"https://storage/{d}": f"new-{d}".encode() for d in dirs}
        with _patched(service_client, bodies), patch.object(os, "fstat", fstat):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert failed == existing
        assert _directory_descriptors() == before
        for d in dirs:
            assert (tmp_path / d / "w.bin").read_bytes() == f"new-{d}".encode()

    @pytest.mark.parametrize("failure", ["error", "interrupt"])
    @pytest.mark.parametrize("opened", ["directory", "subdirectory"])
    def test_a_directory_that_cannot_be_stat_ed_once_open_is_closed(
        self, tmp_path: Path, file_ops_mode: bool, failure: str, opened: str
    ):
        # fstat can fail on a filesystem that asks a server (see above), or be interrupted
        # while it waits for one.
        if not file_ops_mode:
            pytest.skip("with paths, no descriptor is opened")
        (tmp_path / "sub").mkdir()
        target = _identity(os.lstat(tmp_path / "sub" if opened == "subdirectory" else tmp_path))
        real_fstat = os.fstat

        def fstat(fd: int) -> os.stat_result:
            found = real_fstat(fd)
            if _identity(found) == target:
                if failure == "interrupt":
                    raise KeyboardInterrupt
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            return found

        raised = KeyboardInterrupt if failure == "interrupt" else OSError
        before = _directory_descriptors()
        with _Dir.open(tmp_path) as root:
            with patch.object(os, "fstat", fstat), pytest.raises(raised):
                if opened == "subdirectory":
                    root.subdir("sub")
                else:
                    _Dir.open(tmp_path)
        assert _directory_descriptors() == before

    def test_no_directory_is_open_twice_while_files_are_moved_into_it(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # One held open is closed once it is opened to move files into, so holding it
        # costs no descriptor then.
        if not file_ops_mode:
            pytest.skip("with paths, no directory is held open")
        (tmp_path / "sub" / "deeper").mkdir(parents=True)
        urls = {"sub/a.json": "https://storage/a", "sub/deeper/b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        existing = {_identity(os.lstat(tmp_path / d)) for d in ["sub", "sub/deeper"]}
        real_move = _Dir.move
        most_open: list[int] = []

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            counts = _directory_descriptors()
            most_open.append(max(counts.get(identity, 0) for identity in existing))
            real_move(self, name, dst, dst_name)

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with _patched(service_client, bodies), patch.object(_Dir, "move", move):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert set(most_open) == {1}
        assert (tmp_path / "sub" / "a.json").read_bytes() == b"new-a"
        assert (tmp_path / "sub" / "deeper" / "b.json").read_bytes() == b"new-b"

    def test_an_interrupt_while_a_held_directory_is_handed_over_leaves_none_open(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # The directory has just been opened to move files into, and the descriptor
        # that held it is being closed.
        if not file_ops_mode:
            pytest.skip("with paths, no directory is held open")
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "a.json").write_bytes(b"old-a")
        (tmp_path / "b.json").write_bytes(b"old-b")
        urls = {"b.json": "https://storage/b", "sub/a.json": "https://storage/a"}
        service_client, _, _ = _clients(_urls_response(urls))
        sub = _identity(os.lstat(tmp_path / "sub"))
        real_close, real_download_file = _Dir.close, _download._download_file
        downloaded: list[str] = []
        interrupted: list[str] = []

        def download_file(url: str, *args: Any, **kwargs: Any) -> tuple[int, int] | None:
            downloaded.append(url)
            return real_download_file(url, *args, **kwargs)

        def close(self: _Dir) -> None:
            handed_over = self._identity == sub and len(downloaded) == len(urls)
            real_close(self)
            if handed_over and not interrupted:
                interrupted.append(self.name)
                raise KeyboardInterrupt

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_download, "_download_file", download_file),
            patch.object(_Dir, "close", close),
        ):
            with pytest.raises(KeyboardInterrupt):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert interrupted == ["sub"]
        assert sub not in _open_directories()
        assert (tmp_path / "sub" / "a.json").read_bytes() == b"old-a"
        assert (tmp_path / "b.json").read_bytes() == b"old-b"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["b.json", "sub"]

    def test_a_directory_whose_close_was_interrupted_is_not_closed_again(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # Its number may have been given to another file since.
        if not file_ops_mode:
            pytest.skip("with paths, no directory is held open")
        (tmp_path / "sub").mkdir()
        urls = {"sub/a.json": "https://storage/a", "sub/b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        sub = _identity(os.lstat(tmp_path / "sub"))
        real_close, real_download_file = os.close, _download._download_file
        failed: list[str] = []
        interrupted: list[int] = []

        def download_file(url: str, *args: Any, **kwargs: Any) -> tuple[int, int] | None:
            if url == "https://storage/b":
                failed.append(url)
                raise WeightsDownloadError("Failed to download b.json")
            return real_download_file(url, *args, **kwargs)

        def close(fd: int) -> None:
            held = False
            if failed and not interrupted:
                with suppress(OSError):
                    held = _identity(os.fstat(fd)) == sub
            real_close(fd)
            if held:
                interrupted.append(fd)
                raise KeyboardInterrupt

        with (
            _patched(service_client, {"https://storage/a": b"new-a"}),
            patch.object(_download, "_download_file", download_file),
            patch.object(os, "close", close),
        ):
            # Not an error from closing it again.
            with pytest.raises(KeyboardInterrupt):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert len(interrupted) == 1

    def test_a_file_put_in_place_of_one_moved_in_before_it_is_undone_is_left_alone(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # The reply to the rename that moves c.json into place was lost, and the file
        # was given a new inode number (sshfs). Someone else then replaces it before the
        # download undoes its moves: their file stays, and so does the original, in
        # staging.
        (tmp_path / "a.json").write_bytes(b"old-a")
        (tmp_path / "c.json").write_bytes(b"old-c")
        urls = {
            "a.json": "https://storage/a",
            "b.json": "https://storage/b",
            "c.json": "https://storage/c",
        }
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_lstat, real_roll_back = _Dir.move, _Dir.lstat, _download._roll_back
        lost: list[str] = []

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            real_move(self, name, dst, dst_name)
            if dst_name == "c.json":
                lost.append(name)
                raise OSError(errno.EIO, os.strerror(errno.EIO))

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            found = real_lstat(self, name)
            if name == "c.json" and found is not None and lost:
                values = list(found)
                values[1] += 1000  # st_ino
                return _restat(values, found)
            return found

        def roll_back(*args: Any) -> list[Any]:
            (tmp_path / "theirs").write_bytes(b"another")
            os.replace(tmp_path / "theirs", tmp_path / "c.json")
            return real_roll_back(*args)

        bodies = {
            "https://storage/a": b"new-a",
            "https://storage/b": b"new-b",
            "https://storage/c": b"new-c",
        }
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "lstat", lstat),
            patch.object(_download, "_roll_back", roll_back),
        ):
            with pytest.raises(WeightsDownloadError, match=r"c\.json as backup-"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.json").read_bytes() == b"old-a"
        assert (tmp_path / "c.json").read_bytes() == b"another"
        assert not (tmp_path / "b.json").exists()
        (staging,) = tmp_path.glob(".*.download")
        assert b"old-c" in [p.read_bytes() for p in staging.glob("backup-*")]

    @pytest.mark.parametrize("lookup", ["fresh", "cached"])
    @pytest.mark.parametrize("error", [errno.EIO, errno.ENOENT], ids=["eio", "enoent"])
    @pytest.mark.parametrize("staging", ["private", "shared", "shared-theirs"])
    @pytest.mark.parametrize("which", ["new", "replaced"])
    def test_a_move_into_place_reported_failed_that_took_effect_is_undone(
        self,
        tmp_path: Path,
        file_ops_mode: bool,
        error: int,
        staging: str,
        which: str,
        lookup: str,
    ):
        if not file_ops_mode:
            pytest.skip("with paths, a failed rename is taken at its word")
        # The reply to the rename that moves a staged file into place was lost (EIO), or
        # the rename was retried (ENOENT), and a filesystem that did not see it (sshfs)
        # gives the file a new inode number. A lookup in staging may still find the
        # staged file (sshfs keeps what it had cached when a rename fails). The file
        # there is taken for the staged one if it has the staged file's owner, which
        # need not be the current user (a filesystem may map owners).
        (tmp_path / "a.json").write_bytes(b"old-a")
        (tmp_path / "c.json").write_bytes(b"old-c")
        urls = {
            "a.json": "https://storage/a",
            "b.json": "https://storage/b",
            "c.json": "https://storage/c",
        }
        service_client, _, _ = _clients(_urls_response(urls))
        staged_name, target = ("file-1", "b.json") if which == "new" else ("file-2", "c.json")
        real_move, real_lstat = _Dir.move, _Dir.lstat
        lost: list[str] = []
        cached: dict[str, os.stat_result | None] = {}

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if name == staged_name and lookup == "cached":
                cached[name] = lstat(self, name)
            real_move(self, name, dst, dst_name)
            if name == staged_name:
                lost.append(name)
                raise OSError(error, os.strerror(error))

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            if name in cached:
                return cached[name]
            found = real_lstat(self, name)
            moved_in = name == target and bool(lost)
            if found is None or not (moved_in or name == staged_name):
                return found
            values = list(found)
            if moved_in:
                values[1] += 1000  # st_ino
            if staging == "shared-theirs":
                values[4] += 1  # st_uid
            return _restat(values, found)

        bodies = {
            "https://storage/a": b"new-a",
            "https://storage/b": b"new-b",
            "https://storage/c": b"new-c",
        }
        with (
            _patched(service_client, bodies),
            _shared_staging(tmp_path) if staging != "private" else nullcontext(),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "lstat", lstat),
        ):
            with pytest.raises(WeightsDownloadError, match="were restored"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.json").read_bytes() == b"old-a"
        assert (tmp_path / "c.json").read_bytes() == b"old-c"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json", "c.json"]

    @pytest.mark.parametrize(
        "planted",
        ["theirs", "theirs-private", "same-user", "same-user-upper-case", "same-user-directory"],
    )
    def test_a_file_put_in_place_of_a_staged_one_is_not_taken_for_it(
        self, tmp_path: Path, file_ops_mode: bool, planted: str
    ):
        # Where staging is shared, someone else takes a staged file away (its move then
        # fails) and puts their own at its destination: it has another owner. Or, with
        # private staging, the move takes effect but its reply is lost, and someone else
        # who can write to the output directory replaces the file there: it too has
        # another owner. Or the move fails without moving anything, and another download
        # by the same user puts a file there, as long as the staged one and of the same
        # modification time (a filesystem keeping it to 2 seconds, FAT): the staged file
        # is still in staging, even where staging lists it in upper case (an SMB server
        # set not to keep the case of names). Or the same user removes the staged file
        # and makes a directory there: it is not a file.
        if not file_ops_mode:
            pytest.skip("with paths, a failed rename is taken at its word")
        (tmp_path / "a.json").write_bytes(b"old-a")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_lstat, real_listdir = _Dir.move, _Dir.lstat, _Dir.listdir

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if name == "file-1" and planted == "theirs-private":
                real_move(self, name, dst, dst_name)
                (tmp_path / "theirs").write_bytes(b"another")
                os.replace(tmp_path / "theirs", dst.path / dst_name)
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            if name == "file-1":
                if planted == "same-user-directory":
                    (dst.path / dst_name).mkdir()
                elif planted in ("same-user", "same-user-upper-case"):
                    mtime = (self.path / name).stat().st_mtime_ns
                    (dst.path / dst_name).write_bytes(b"other")
                    os.utime(dst.path / dst_name, ns=(mtime, mtime))
                    raise OSError(errno.EIO, os.strerror(errno.EIO))
                else:
                    (dst.path / dst_name).write_bytes(b"another")
                (self.path / name).unlink()
            real_move(self, name, dst, dst_name)

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            found = real_lstat(self, name)
            if name == "b.json" and found is not None and planted.startswith("theirs"):
                values = list(found)
                values[4] += 1  # st_uid
                return _restat(values, found)
            return found

        def listdir(self: _Dir) -> list[str]:
            listed = real_listdir(self)
            if planted == "same-user-upper-case" and _is_staging_name(self.path.name):
                return [entry.upper() for entry in listed]
            return listed

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            _shared_staging(tmp_path) if planted == "theirs" else nullcontext(),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "lstat", lstat),
            patch.object(_Dir, "listdir", listdir),
        ):
            with pytest.raises(WeightsDownloadError, match="were restored"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.json").read_bytes() == b"old-a"
        if planted == "same-user-directory":
            assert (tmp_path / "b.json").is_dir()
        elif planted.startswith("same-user"):
            assert (tmp_path / "b.json").read_bytes() == b"other"
        else:
            assert (tmp_path / "b.json").read_bytes() == b"another"

    def test_a_staged_file_that_vanished_is_not_taken_for_a_file_that_appears_later(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # The move into place fails because the staged file is gone, and the destination
        # is empty: nothing was moved in. A file that appears there before the download
        # undoes its moves is someone else's.
        if not file_ops_mode:
            pytest.skip("with paths, a failed rename is taken at its word")
        (tmp_path / "a.json").write_bytes(b"old-a")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_roll_back = _Dir.move, _download._roll_back

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if name == "file-1":
                (self.path / name).unlink()
            real_move(self, name, dst, dst_name)

        def roll_back(*args: Any) -> list[Any]:
            (tmp_path / "b.json").write_bytes(b"another")
            return real_roll_back(*args)

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            patch.object(_download, "_roll_back", roll_back),
        ):
            with pytest.raises(WeightsDownloadError, match="were restored"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.json").read_bytes() == b"old-a"
        assert (tmp_path / "b.json").read_bytes() == b"another"

    @pytest.mark.parametrize("which", ["new", "replaced"])
    def test_a_file_moved_into_place_is_taken_out_when_interrupted_before_it_is_looked_up(
        self, tmp_path: Path, file_ops_mode: bool, which: str
    ):
        # Interrupted right after the move into place took effect, while the file there
        # is looked up (a network round trip on sshfs).
        (tmp_path / "a.json").write_bytes(b"old-a")
        (tmp_path / "c.json").write_bytes(b"old-c")
        urls = {
            "a.json": "https://storage/a",
            "b.json": "https://storage/b",
            "c.json": "https://storage/c",
        }
        service_client, _, _ = _clients(_urls_response(urls))
        target = "b.json" if which == "new" else "c.json"
        real_move, real_lstat = _Dir.move, _Dir.lstat
        moved: list[str] = []
        interrupted: list[str] = []

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            real_move(self, name, dst, dst_name)
            if dst_name == target:
                moved.append(dst_name)

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            if name == target and moved and not interrupted:
                interrupted.append(name)
                raise KeyboardInterrupt
            return real_lstat(self, name)

        bodies = {
            "https://storage/a": b"new-a",
            "https://storage/b": b"new-b",
            "https://storage/c": b"new-c",
        }
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "lstat", lstat),
        ):
            with pytest.raises(KeyboardInterrupt):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert interrupted == [target]
        assert (tmp_path / "a.json").read_bytes() == b"old-a"
        assert (tmp_path / "c.json").read_bytes() == b"old-c"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json", "c.json"]

    def test_an_interrupt_while_the_staging_directory_is_checked_leaves_nothing(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        if not file_ops_mode:
            pytest.skip("with paths, the staging directory is not checked")
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        real_unlink = _Dir.unlink
        interrupted: list[str] = []

        def unlink(self: _Dir, name: str) -> None:
            if name == "probe" and not interrupted:
                interrupted.append(name)
                raise KeyboardInterrupt
            real_unlink(self, name)

        with (
            _patched(service_client, {"https://storage/a": b"new-a"}),
            patch.object(_Dir, "unlink", unlink),
        ):
            with pytest.raises(KeyboardInterrupt):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert interrupted == ["probe"]
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize("when", ["mkdir", "open", "emfile", "probe"])
    def test_an_interrupt_while_the_staging_directory_is_created_leaves_nothing(
        self, tmp_path: Path, file_ops_mode: bool, when: str
    ):
        # Right after the directory is made, once it is opened, or once the file that
        # checks it is created (each a network round trip on a network filesystem); or
        # no descriptor is left to open it with.
        if when == "probe" and not file_ops_mode:
            pytest.skip("with paths, the staging directory is not checked")
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        real_mkdir, real_subdir, real_create_file = _Dir._mkdir, _Dir.subdir, _Dir.create_file
        interrupted: list[str] = []

        def mkdir(self: _Dir, name: str, mode: int) -> None:
            real_mkdir(self, name, mode)
            if when == "mkdir" and name.endswith(".download"):
                interrupted.append(when)
                raise KeyboardInterrupt

        def subdir(self: _Dir, name: str, *, listable: bool = False) -> _Dir:
            if when == "emfile" and name.endswith(".download"):
                interrupted.append(when)
                raise OSError(errno.EMFILE, os.strerror(errno.EMFILE))
            directory = real_subdir(self, name, listable=listable)
            if when == "open" and name.endswith(".download"):
                directory.close()
                interrupted.append(when)
                raise KeyboardInterrupt
            return directory

        def create_file(self: _Dir, name: str) -> Any:
            file = real_create_file(self, name)
            if when == "probe" and name == "probe":
                file.close()
                interrupted.append(when)
                raise KeyboardInterrupt
            return file

        with (
            _patched(service_client, {"https://storage/a": b"new-a"}) as urlopen,
            patch.object(_Dir, "_mkdir", mkdir),
            patch.object(_Dir, "subdir", subdir),
            patch.object(_Dir, "create_file", create_file),
        ):
            with pytest.raises(WeightsDownloadError if when == "emfile" else KeyboardInterrupt):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert interrupted == [when]
        urlopen.assert_not_called()
        assert list(tmp_path.iterdir()) == []

    def test_a_staging_directory_that_cannot_be_opened_is_left_alone(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # Another directory may have been put under its name.
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        real_subdir = _Dir.subdir

        def subdir(self: _Dir, name: str, *, listable: bool = False) -> _Dir:
            if name.endswith(".download"):
                raise PermissionError(errno.EACCES, os.strerror(errno.EACCES))
            return real_subdir(self, name, listable=listable)

        with (
            _patched(service_client, {"https://storage/a": b"new-a"}) as urlopen,
            patch.object(_Dir, "subdir", subdir),
        ):
            with pytest.raises(WeightsDownloadError, match="Permission denied"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        urlopen.assert_not_called()
        (staging,) = tmp_path.iterdir()
        assert staging.name.endswith(".download")

    @pytest.mark.parametrize("busy", [2, 20])
    def test_the_probe_file_is_deleted_once_the_filesystem_lets_go_of_it(
        self, tmp_path: Path, file_ops_mode: bool, busy: int
    ):
        # Through an SMB client that closes files in the background (smbnetfs), the
        # server can refuse for a moment to delete a file just closed (EBUSY): tried
        # again, for a second at most.
        if not file_ops_mode:
            pytest.skip("with paths, the staging directory is not checked")
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        real_unlink = _Dir.unlink
        refused: list[str] = []

        def unlink(self: _Dir, name: str) -> None:
            if name == "probe" and len(refused) < busy:
                refused.append(name)
                raise OSError(errno.EBUSY, os.strerror(errno.EBUSY))
            real_unlink(self, name)

        with (
            _patched(service_client, {"https://storage/a": b"new-a"}) as urlopen,
            patch.object(_Dir, "unlink", unlink),
        ):
            if busy < 20:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))
            else:
                with pytest.raises((OSError, WeightsDownloadError), match=os.strerror(errno.EBUSY)):
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert len(refused) == busy
        if busy < 20:
            assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {"a.json": b"new-a"}
        else:
            urlopen.assert_not_called()

    def test_the_probe_file_is_not_deleted_again_after_another_error(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        if not file_ops_mode:
            pytest.skip("with paths, the staging directory is not checked")
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        real_unlink = _Dir.unlink
        tried: list[str] = []

        def unlink(self: _Dir, name: str) -> None:
            if name == "probe":
                tried.append(name)
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            real_unlink(self, name)

        with (
            _patched(service_client, {"https://storage/a": b"new-a"}) as urlopen,
            patch.object(_Dir, "unlink", unlink),
        ):
            with pytest.raises((OSError, WeightsDownloadError), match=os.strerror(errno.EIO)):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        # Once, and once more to clean up.
        assert tried == ["probe", "probe"]
        urlopen.assert_not_called()

    def test_a_file_already_under_the_probe_name_is_left_alone(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # It is not this download's (someone else's, where staging cannot be made
        # private), so neither it nor the staging directory is deleted.
        if not file_ops_mode:
            pytest.skip("with paths, the staging directory is not checked")
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        real_create_file = _Dir.create_file

        def create_file(self: _Dir, name: str) -> Any:
            if name == "probe":
                (self.path / name).write_bytes(b"theirs")
            return real_create_file(self, name)

        with (
            _patched(service_client, {"https://storage/a": b"new-a"}) as urlopen,
            patch.object(_Dir, "create_file", create_file),
        ):
            with pytest.raises(WeightsDownloadError, match="File exists"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        urlopen.assert_not_called()
        (staging,) = tmp_path.iterdir()
        assert (staging / "probe").read_bytes() == b"theirs"

    def test_a_staging_directory_left_after_a_failed_check_is_named_in_a_warning(
        self, tmp_path: Path, file_ops_mode: bool, caplog: pytest.LogCaptureFixture
    ):
        # The file that checks it cannot be removed (on a network filesystem, say), so
        # neither can the directory.
        if not file_ops_mode:
            pytest.skip("with paths, the staging directory is not checked")
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        real_create_file = _Dir.create_file

        def create_file(self: _Dir, name: str) -> Any:
            file = real_create_file(self, name)
            if name == "probe":
                file.close()
                raise KeyboardInterrupt
            return file

        def unlink(self: _Dir, name: str) -> None:
            raise OSError(errno.EIO, os.strerror(errno.EIO))

        with (
            _patched(service_client, {"https://storage/a": b"new-a"}),
            patch.object(_Dir, "create_file", create_file),
            patch.object(_Dir, "unlink", unlink),
            caplog.at_level(logging.WARNING, logger="tinker_cookbook.weights._download"),
        ):
            with pytest.raises(KeyboardInterrupt):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        (staging,) = tmp_path.iterdir()
        assert [p.name for p in staging.iterdir()] == ["probe"]
        assert f"Failed to remove the staging directory {staging}" in caplog.text

    def test_a_failed_move_aside_whose_backup_cannot_be_looked_up_is_restored(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        (tmp_path / "a.json").write_bytes(b"old-a")
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        real_lstat = _Dir.lstat
        looked_up: list[str] = []

        def move_fails(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            raise OSError(errno.EIO, "Input/output error")

        def lstat_fails(self: _Dir, name: str) -> os.stat_result | None:
            if name == "backup-0":
                looked_up.append(name)
                raise OSError(errno.ESTALE, "Stale file handle")
            return real_lstat(self, name)

        with (
            _patched(service_client, {"https://storage/a": b"new-a"}),
            patch.object(_Dir, "move", move_fails),
            patch.object(_Dir, "lstat", lstat_fails),
        ):
            # The rename's own error, not the lookup's.
            with pytest.raises(WeightsDownloadError, match=r"\[Errno 5\].*were restored"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.json").read_bytes() == b"old-a"
        # With paths, where identities can be 0, the failure is taken at its word.
        assert looked_up == (["backup-0"] if file_ops_mode else [])

    @pytest.mark.parametrize("existing", [False, True], ids=["new-parent", "existing-parent"])
    def test_a_directory_renamed_to_a_parent_of_a_destination_is_not_written_into(
        self, tmp_path: Path, existing: bool
    ):
        # The user's own directory, which someone else can rename but not write into.
        (tmp_path / "private").mkdir()
        (tmp_path / "private" / "model.bin").write_bytes(b"mine")
        if existing:
            (tmp_path / "sub").mkdir()
        service_client, _, _ = _clients(_urls_response({"sub/model.bin": "https://storage/a"}))
        renamed: list[bool] = []

        def rename_private_to_sub() -> None:
            if not renamed:
                renamed.append(True)
                if existing:
                    (tmp_path / "sub").rename(tmp_path / "old-sub")
                (tmp_path / "private").rename(tmp_path / "sub")

        with _patched(service_client, {"https://storage/a": b"new"}, on_read=rename_private_to_sub):
            with pytest.raises(WeightsDownloadError, match="Failed to move"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "sub" / "model.bin").read_bytes() == b"mine"
        assert sorted(p.name for p in (tmp_path / "sub").iterdir()) == ["model.bin"]

    @pytest.mark.parametrize("when", ["after-a", "after-c", "as-d-moves-in"])
    def test_a_directory_renamed_as_files_are_moved_in_does_not_split_them(
        self, tmp_path: Path, file_ops_mode: bool, when: str
    ):
        # Another process renames sub as the files are moved into it, and puts a
        # directory of its own in its place. With descriptors, they all go into the
        # renamed one, as if it had been renamed once the download finished. With paths,
        # which find sub by its name again for each file, the rest would go into the
        # other one, and an undone move could replace its files: the move fails instead
        # (also once the last file is in), and leaves that directory alone.
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "a.bin").write_bytes(b"old-a")
        names = ["a.bin", "b/c.bin", "d.bin"]
        urls = {f"sub/{name}": f"https://storage/{name}" for name in names}
        service_client, _, _ = _clients(_urls_response(urls))
        trigger = {"after-a": "a.bin", "after-c": "c.bin", "as-d-moves-in": "d.bin"}[when]
        real_move = _Dir.move

        def theirs_in_place_of_sub() -> None:
            (tmp_path / "sub").rename(tmp_path / "renamed")
            (tmp_path / "sub").mkdir()
            (tmp_path / "sub" / "a.bin").write_bytes(b"theirs")

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            renaming = name.startswith("file-") and dst_name == trigger
            if renaming and when == "as-d-moves-in":
                theirs_in_place_of_sub()
            real_move(self, name, dst, dst_name)
            if renaming and when != "as-d-moves-in":
                theirs_in_place_of_sub()

        with (
            _patched(service_client, dict.fromkeys(urls.values(), b"new")),
            patch.object(_Dir, "move", move),
        ):
            message = ""
            if file_ops_mode:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))
            else:
                with pytest.raises(WeightsDownloadError, match="was renamed or replaced") as raised:
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))
                message = str(raised.value)

        theirs = sorted(p.name for p in (tmp_path / "sub").iterdir())
        assert (tmp_path / "sub" / "a.bin").read_bytes() == b"theirs"
        if file_ops_mode:
            assert theirs == ["a.bin"]
            for name in names:
                assert (tmp_path / "renamed" / name).read_bytes() == b"new"
            assert sorted(p.name for p in tmp_path.iterdir()) == ["renamed", "sub"]
        else:
            # Only the file moved in after the last check is there.
            assert theirs == (["a.bin", "d.bin"] if when == "as-d-moves-in" else ["a.bin"])
            assert "sub/a.bin as backup-0" in message
            (staging,) = tmp_path.glob(".*.download")
            assert (staging / "backup-0").read_bytes() == b"old-a"

    @pytest.mark.parametrize("theirs", [False, True], ids=["gone", "replaced"])
    def test_a_directory_renamed_after_its_last_file_is_noticed_once_all_are_in(
        self, tmp_path: Path, file_ops_mode: bool, theirs: bool
    ):
        # sub is renamed just after its last file moves in (and, if *theirs*, another
        # directory is put in its place); a file of another directory, z, is moved in
        # after, so sub is not looked up again. With paths, the check once all files are
        # in must look at every directory moved into, not only the last, and take one
        # that is gone for one renamed.
        names = ["sub/a.bin", "sub/d.bin", "z/e.bin"]
        urls = {name: f"https://storage/{i}" for i, name in enumerate(names)}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move = _Dir.move

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            real_move(self, name, dst, dst_name)
            if name.startswith("file-") and dst_name == "d.bin":
                (tmp_path / "sub").rename(tmp_path / "renamed")
                if theirs:
                    (tmp_path / "sub").mkdir()

        with (
            _patched(service_client, dict.fromkeys(urls.values(), b"new")),
            patch.object(_Dir, "move", move),
        ):
            if file_ops_mode:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))
            else:
                with pytest.raises(WeightsDownloadError, match="was renamed or replaced"):
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        for name in ("a.bin", "d.bin"):
            assert (tmp_path / "renamed" / name).read_bytes() == b"new"
        if file_ops_mode:
            assert (tmp_path / "z" / "e.bin").read_bytes() == b"new"
        else:
            # Taken out again, with the directory made for it.
            assert not (tmp_path / "z").exists()
        if theirs:
            assert list((tmp_path / "sub").iterdir()) == []

    def test_a_new_parent_swapped_for_a_link_is_not_followed(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # An empty directory of the user's, which would pass the checks for a new one.
        (tmp_path / "other").mkdir()
        service_client, _, _ = _clients(_urls_response({"sub/w.bin": "https://storage/w"}))
        real_mkdir, real_stat = _Dir._mkdir, Path.stat
        swapped: list[bool] = []

        def mkdir_then_swap(self: _Dir, name: str, mode: int) -> None:
            real_mkdir(self, name, mode)
            if name == "sub":
                swapped.append(True)
                if file_ops_mode:
                    (tmp_path / "sub").rmdir()
                    (tmp_path / "sub").symlink_to("other", target_is_directory=True)

        def sub_is_a_junction_once_swapped(self: Path, *, follow_symlinks: bool = True) -> object:
            # Junctions exist only where the path fallback is used (Windows).
            result = real_stat(self, follow_symlinks=follow_symlinks)
            if file_ops_mode or not swapped or self.name != "sub" or follow_symlinks:
                return result
            return MagicMock(
                st_mode=result.st_mode,
                st_dev=result.st_dev,
                st_ino=result.st_ino,
                st_reparse_tag=0xA0000003,
            )

        with (
            _patched(service_client, {"https://storage/w": b"new"}),
            patch.object(_Dir, "_mkdir", mkdir_then_swap),
            patch.object(Path, "stat", sub_is_a_junction_once_swapped),
        ):
            with pytest.raises(WeightsDownloadError, match="Failed to move"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert list((tmp_path / "other").iterdir()) == []
        assert not (tmp_path / "sub" / "w.bin").exists()

    def test_a_directory_created_by_someone_else_during_the_download_is_refused(
        self, tmp_path: Path
    ):
        service_client, _, _ = _clients(_urls_response({"sub/model.bin": "https://storage/a"}))

        def someone_creates_sub() -> None:
            (tmp_path / "sub").mkdir(exist_ok=True)

        with _patched(service_client, {"https://storage/a": b"new"}, on_read=someone_creates_sub):
            with pytest.raises(WeightsDownloadError, match="Created by another process"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert list((tmp_path / "sub").iterdir()) == []

    @pytest.mark.parametrize("decoy", ["non-empty", "other-owner"])
    def test_a_directory_swapped_in_for_a_new_parent_is_refused(
        self, tmp_path: Path, file_ops_mode: bool, decoy: str
    ):
        if not file_ops_mode:
            pytest.skip("the path fallback does not reopen directories through a descriptor")
        (tmp_path / "decoy").mkdir()
        if decoy == "non-empty":
            (tmp_path / "decoy" / "notes.txt").write_bytes(b"mine")
        decoy_id = _identity(os.stat(tmp_path / "decoy"))
        service_client, _, _ = _clients(_urls_response({"sub/model.bin": "https://storage/a"}))
        real_mkdir, real_fstat = _Dir._mkdir, os.fstat

        def mkdir_then_swap(self: _Dir, name: str, mode: int) -> None:
            real_mkdir(self, name, mode)
            if name == "sub":
                (tmp_path / "sub").rename(tmp_path / "made")
                (tmp_path / "decoy").rename(tmp_path / "sub")

        def decoy_owned_by_someone_else(fd: int) -> os.stat_result:
            found = real_fstat(fd)
            if decoy != "other-owner" or _identity(found) != decoy_id:
                return found
            fields = list(found)
            fields[4] = found.st_uid + 1  # st_uid
            return _restat(fields, found)

        with (
            _patched(service_client, {"https://storage/a": b"new"}),
            patch.object(_Dir, "_mkdir", mkdir_then_swap),
            patch.object(os, "fstat", decoy_owned_by_someone_else),
        ):
            with pytest.raises(WeightsDownloadError, match="was replaced"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert not (tmp_path / "sub" / "model.bin").exists()

    @pytest.mark.parametrize("max_open", [0, 3])
    @pytest.mark.parametrize(
        "case", ["succeeds", "rolled-back", "new-dirs-rolled-back", "new-dirs-first-succeeds"]
    )
    def test_many_directories_use_a_bounded_number_of_descriptors(
        self, tmp_path: Path, file_ops_mode: bool, case: str, max_open: int
    ):
        names = [f"layer_{i:02}/{part}/w.bin" for i in range(12) for part in ("q", "k")]
        fail = case.endswith("rolled-back")
        if case != "new-dirs-rolled-back":
            for name in names:
                (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
                (tmp_path / name).write_bytes(b"old")
        if case == "new-dirs-first-succeeds":
            # Moved into before the existing ones, which are held open meanwhile.
            names += [f"a_{i}/b/w.bin" for i in range(4)]
        urls = {name: f"https://storage/{i}" for i, name in enumerate(names)}
        service_client, _, _ = _clients(_urls_response(urls))
        bodies = dict.fromkeys(urls.values(), b"new")
        real_open_dir_fd, real_close, real_move = (
            _download._open_dir_fd,
            _Dir.close,
            _Dir.move,
        )
        open_now, peak = [0], [0]

        def counting_open(*args: Any, **kwargs: Any) -> int:
            open_now[0] += 1
            peak[0] = max(peak[0], open_now[0])
            return real_open_dir_fd(*args, **kwargs)

        def counting_close(self: _Dir) -> None:
            if self._fd is not None:
                open_now[0] -= 1
            real_close(self)

        def last_move_fails(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if file_ops_mode:
                # Also directories opened again after being closed move through descriptors.
                assert self._fd is not None and dst._fd is not None
            last = (dst.path.parent.name, dst.path.name, dst_name) == ("layer_11", "q", "w.bin")
            if fail and last and name.startswith("file-"):
                raise OSError("disk full")
            real_move(self, name, dst, dst_name)

        with (
            _patched(service_client, bodies),
            patch.object(_download._Tree, "MAX_OPEN", max_open),
            patch.object(_download, "_open_dir_fd", counting_open),
            patch.object(_Dir, "close", counting_close),
            patch.object(_Dir, "move", last_move_fails),
        ):
            if fail:
                with pytest.raises(WeightsDownloadError, match="were restored"):
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))
            else:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        if case == "new-dirs-rolled-back":
            assert not any((tmp_path / name).exists() for name in names)
        elif case == "new-dirs-first-succeeds":
            assert all((tmp_path / name).read_bytes() == b"new" for name in names)
        else:
            expected = b"old" if fail else b"new"
            assert all((tmp_path / name).read_bytes() == expected for name in names)
        # The output dir, staging, MAX_OPEN directories (held open, or open to move files
        # into; or the one being used, if none) and the one being opened.
        assert peak[0] <= 2 + max(max_open, 1) + 1
        assert open_now[0] == 0

    @pytest.mark.skipif(sys.platform == "win32", reason="the path is longer than MAX_PATH")
    @pytest.mark.parametrize("existing", [False, True])
    @pytest.mark.parametrize("fail", [False, True])
    def test_a_path_deeper_than_max_open_uses_a_bounded_number_of_descriptors(
        self, tmp_path: Path, file_ops_mode: bool, existing: bool, fail: bool
    ):
        # Once no other is left to close, the directories above the one used are closed
        # too, and opened again (and checked) when they are needed: for a file higher up
        # the path, and to undo the move. Otherwise each directory on the path takes a
        # descriptor: one deep enough runs the process out of them, and undoing the move
        # can then fail too, for want of one to open "0" again.
        parts = ["d"] * 80
        names = ["0/x.bin", "/".join([*parts, "w.bin"]), "/".join([*parts[:40], "v.bin"])]
        names.append("z/y.bin")
        (tmp_path / "0").mkdir()
        (tmp_path / "0" / "x.bin").write_bytes(b"old")
        if existing:
            for name in names[1:3]:
                (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
                (tmp_path / name).write_bytes(b"old")
        urls = {name: f"https://storage/{i}" for i, name in enumerate(names)}
        service_client, _, _ = _clients(_urls_response(urls))
        real_open_dir_fd, real_close, real_move = _download._open_dir_fd, _Dir.close, _Dir.move
        open_now, peak = [0], [0]

        def counting_open(*args: Any, **kwargs: Any) -> int:
            open_now[0] += 1
            peak[0] = max(peak[0], open_now[0])
            return real_open_dir_fd(*args, **kwargs)

        def counting_close(self: _Dir) -> None:
            if self._fd is not None:
                open_now[0] -= 1
            real_close(self)

        def last_move_fails(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if fail and dst.path.name == "z" and name.startswith("file-"):
                raise OSError(errno.ENOSPC, "No space left on device")
            real_move(self, name, dst, dst_name)

        with (
            _patched(service_client, dict.fromkeys(urls.values(), b"new")),
            patch.object(_download, "_open_dir_fd", counting_open),
            patch.object(_Dir, "close", counting_close),
            patch.object(_Dir, "move", last_move_fails),
        ):
            if fail:
                with pytest.raises(WeightsDownloadError, match="were restored"):
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))
            else:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        if not fail:
            assert all((tmp_path / name).read_bytes() == b"new" for name in names)
        elif existing:
            assert all((tmp_path / name).read_bytes() == b"old" for name in names[:3])
            assert sorted(p.name for p in tmp_path.iterdir()) == ["0", "d"]
        else:
            # The directories it made are removed again.
            assert sorted(p.name for p in tmp_path.iterdir()) == ["0"]
            assert (tmp_path / "0" / "x.bin").read_bytes() == b"old"
        # The output dir, staging, MAX_OPEN directories (held open, or open to move files
        # into) and the one being opened.
        assert peak[0] <= 2 + _download._Tree.MAX_OPEN + 1
        assert open_now[0] == 0

    def test_the_manifest_is_kept_while_staging_cannot_be_emptied(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ):
        (tmp_path / "a.bin").write_bytes(b"old")
        service_client, _, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))
        real_unlink = _Dir.unlink

        def backup_cannot_be_deleted(self: _Dir, name: str) -> None:
            if name.startswith("backup-"):
                raise PermissionError(errno.EACCES, "Permission denied", name)
            real_unlink(self, name)

        with (
            _patched(service_client, {"https://storage/a": b"new"}),
            patch.object(_Dir, "unlink", backup_cannot_be_deleted),
            caplog.at_level(logging.WARNING),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.bin").read_bytes() == b"new"
        assert "Failed to remove the staging directory" in caplog.text
        (staging,) = tmp_path.glob(".*.download")
        assert json.loads((staging / "manifest.json").read_text())["backup-0"] == "a.bin"

    def test_a_staging_directory_with_another_default_acl_is_not_used(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        if not file_ops_mode:
            pytest.skip("the path fallback does not reopen staging through a descriptor")
        # The user's own empty directory, whose default ACL would let others read and
        # write what is created in it.
        (tmp_path / "team").mkdir()
        team_id = _identity(os.stat(tmp_path / "team"))
        service_client, _, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))
        real_mkdir = _Dir._mkdir

        def mkdir_then_swap(self: _Dir, name: str, mode: int) -> None:
            real_mkdir(self, name, mode)
            if name.endswith(".download"):
                (tmp_path / name).rename(tmp_path / "made")
                (tmp_path / "team").rename(tmp_path / name)

        def default_acl(fd: int | None) -> bytes | None:
            if fd is not None and _identity(os.fstat(fd)) == team_id:
                return b"group:team:rwx"
            return b""

        with (
            _patched(service_client, {"https://storage/a": b"x"}) as urlopen,
            patch.object(_Dir, "_mkdir", mkdir_then_swap),
            patch.object(_download, "_default_acl", default_acl),
        ):
            with pytest.raises(WeightsDownloadError, match="was replaced"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        urlopen.assert_not_called()
        # Refused and left as it is, under the name it was put at.
        assert team_id in {_identity(p.stat()) for p in tmp_path.iterdir()}

    def test_a_directory_that_is_plainly_not_the_new_one_is_left_as_it_was(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        if not file_ops_mode:
            pytest.skip("the path fallback does not reopen staging through a descriptor")
        # A shared directory of the user's, with files the team uses.
        (tmp_path / "team").mkdir()
        (tmp_path / "team" / "notes.txt").write_bytes(b"ours")
        (tmp_path / "team").chmod(0o2775)
        team_mode = stat.S_IMODE((tmp_path / "team").stat().st_mode)
        service_client, _, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))
        real_mkdir = _Dir._mkdir

        def mkdir_then_swap(self: _Dir, name: str, mode: int) -> None:
            real_mkdir(self, name, mode)
            if name.endswith(".download"):
                (tmp_path / name).rename(tmp_path / "made")
                (tmp_path / "team").rename(tmp_path / name)
                (tmp_path / "made").rename(tmp_path / "team-made")
                swapped.append(name)

        swapped: list[str] = []
        with (
            _patched(service_client, {"https://storage/a": b"x"}),
            patch.object(_Dir, "_mkdir", mkdir_then_swap),
            patch.object(os, "fchmod", wraps=os.fchmod) as fchmod,
        ):
            with pytest.raises(WeightsDownloadError, match="was replaced"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        fchmod.assert_not_called()
        assert stat.S_IMODE((tmp_path / swapped[0]).stat().st_mode) == team_mode
        assert (tmp_path / swapped[0] / "notes.txt").read_bytes() == b"ours"

    def test_a_mode_change_is_undone_when_the_directory_fails_the_second_check(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        if not file_ops_mode:
            pytest.skip("the path fallback does not reopen staging through a descriptor")
        (tmp_path / "shared").mkdir()
        (tmp_path / "shared").chmod(0o775)
        service_client, _, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))
        real_mkdir, real_fchmod = _Dir._mkdir, os.fchmod
        swapped: list[str] = []

        def mkdir_then_swap(self: _Dir, name: str, mode: int) -> None:
            real_mkdir(self, name, mode)
            if name.endswith(".download"):
                (tmp_path / name).rename(tmp_path / "made")
                (tmp_path / "shared").rename(tmp_path / name)
                swapped.append(name)

        def fchmod_then_filled(fd: int, mode: int) -> None:
            real_fchmod(fd, mode)
            if swapped and mode & 0o077 == 0:
                # Someone else adds a file just before the mode change takes effect.
                (tmp_path / swapped[0] / "theirs").write_bytes(b"x")

        with (
            _patched(service_client, {"https://storage/a": b"x"}),
            patch.object(_Dir, "_mkdir", mkdir_then_swap),
            patch.object(os, "fchmod", fchmod_then_filled),
        ):
            with pytest.raises(WeightsDownloadError, match="was replaced"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert stat.S_IMODE((tmp_path / swapped[0]).stat().st_mode) == 0o775

    def test_a_staging_directory_made_private_is_not_changed(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # Changing the mode would also clear its setgid bit where the user is not in
        # the output directory's group.
        service_client, _, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))
        with (
            _patched(service_client, {"https://storage/a": b"x"}),
            # os.fchmod exists on Windows only from Python 3.13.
            patch.object(os, "fchmod", wraps=getattr(os, "fchmod", None), create=True) as fchmod,
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        fchmod.assert_not_called()
        assert (tmp_path / "a.bin").read_bytes() == b"x"

    @pytest.mark.skipif(not hasattr(os, "O_PATH"), reason="needs O_PATH")
    @pytest.mark.parametrize("unreadable", ["output-dir", "subdir"])
    def test_a_directory_that_can_be_written_but_not_listed_works(
        self, tmp_path: Path, unreadable: str
    ):
        (tmp_path / "weights").mkdir()
        (tmp_path / "weights" / "w.bin").write_bytes(b"old")
        refused = str(tmp_path) if unreadable == "output-dir" else "weights"
        urls = {"a.json": "https://storage/a", "weights/w.bin": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_open = os.open

        def no_read_access(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
            # Simulates a -wx directory, which even root could read.
            reading_dir = flags & os.O_DIRECTORY and not flags & os.O_PATH
            if reading_dir and os.fsdecode(path) == refused:
                raise PermissionError(errno.EACCES, "Permission denied", path)
            return real_open(path, flags, *args, **kwargs)

        bodies = {"https://storage/a": b"{}", "https://storage/b": b"new"}
        with _patched(service_client, bodies), patch.object(os, "open", no_read_access):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "weights" / "w.bin").read_bytes() == b"new"
        assert (tmp_path / "a.json").read_bytes() == b"{}"

    def test_move_errors_name_full_paths(self, tmp_path: Path):
        for part in ("policy", "value"):
            (tmp_path / part).mkdir()
            (tmp_path / part / "model.bin").write_bytes(b"old")
        urls = {"policy/model.bin": "https://storage/a", "value/model.bin": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_rename, real_replace = os.rename, os.replace

        def refuse_second_move_aside(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
            if os.fsdecode(dst).endswith("backup-1"):
                # As os.rename reports it: only the names it was given.
                raise PermissionError(
                    errno.EACCES, "Permission denied", os.fsdecode(src), None, os.fsdecode(dst)
                )
            (real_rename if "src_dir_fd" in kwargs else real_replace)(src, dst, *args, **kwargs)

        bodies = {"https://storage/a": b"new", "https://storage/b": b"new"}
        with (
            _patched(service_client, bodies),
            patch.object(os, "rename", refuse_second_move_aside),
            patch.object(os, "replace", refuse_second_move_aside),
        ):
            with pytest.raises(WeightsDownloadError, match="were restored") as raised:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert str(tmp_path.resolve() / "value" / "model.bin") in str(raised.value)
        assert (tmp_path / "policy" / "model.bin").read_bytes() == b"old"

    @pytest.mark.parametrize("with_originals", [False, True])
    def test_a_destination_another_download_replaced_is_left_alone_on_rollback(
        self, tmp_path: Path, with_originals: bool
    ):
        if with_originals:
            (tmp_path / "a.json").write_bytes(b"old a")
            (tmp_path / "b.json").write_bytes(b"old b")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move = _Dir.move

        def other_download_finishes_then_move_fails(
            self: _Dir, name: str, dst: _Dir, dst_name: str
        ) -> None:
            if dst_name == "b.json" and name.startswith("file-"):
                # Another download into the same directory puts its own a.json in place.
                (tmp_path / "other").write_bytes(b"other download's a")
                (tmp_path / "other").replace(tmp_path / "a.json")
                raise OSError("disk full")
            real_move(self, name, dst, dst_name)

        bodies = {"https://storage/a": b"new a", "https://storage/b": b"new b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", other_download_finishes_then_move_fails),
        ):
            with pytest.raises(WeightsDownloadError, match="Failed to move") as raised:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.json").read_bytes() == b"other download's a"
        if with_originals:
            assert (tmp_path / "b.json").read_bytes() == b"old b"
            assert "a.json as backup-0" in str(raised.value)
            (staging,) = tmp_path.glob(".*.download")
            assert (staging / "backup-0").read_bytes() == b"old a"
        else:
            assert not (tmp_path / "b.json").exists()

    def test_a_new_file_another_download_moves_aside_and_back_is_still_undone(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # Another download of the checkpoint moves the new a.json aside (as its original)
        # just after it lands, before it is looked up, and moves its own in (as long, but
        # written later). That one then fails, and moves the new a.json back over its own.
        # When this download then fails, the a.json there is the one it moved in, and is
        # taken out: there was none before.
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move = _Dir.move
        aside = tmp_path / "aside"
        aside.mkdir()

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if dst_name == "b.json" and name.startswith("file-"):
                os.replace(aside / "a.json", tmp_path / "a.json")
                raise OSError("disk full")
            real_move(self, name, dst, dst_name)
            if dst_name == "a.json" and name.startswith("file-"):
                os.rename(tmp_path / "a.json", aside / "a.json")
                (aside / "theirs").write_bytes(b"new-a")
                later = (aside / "a.json").stat().st_mtime_ns + 10**10
                os.utime(aside / "theirs", ns=(later, later))
                os.rename(aside / "theirs", tmp_path / "a.json")

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with _patched(service_client, bodies), patch.object(_Dir, "move", move):
            with pytest.raises(WeightsDownloadError, match="Files already there were restored"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert sorted(p.name for p in tmp_path.iterdir()) == ["aside"]

    def test_a_file_seen_as_theirs_just_after_the_move_is_not_taken_for_the_new_one_later(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        # Just after a.json is moved in, another process moves it away (another download
        # of the checkpoint, holding it aside) and puts a file of its own there (another
        # size): the lookup after the move sees that it is not the new file. Later,
        # before the rollback, that process replaces it again, with a file as long as the
        # new one and of the same modification time (a 2 s FAT clock). The download saw
        # that the file there was not its own: the rollback does not take the later one
        # for it, though it looks like it (but for its number).
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move = _Dir.move
        aside = tmp_path / "aside"
        aside.mkdir()
        staged_mtime: list[int] = []

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if dst_name == "b.json" and name.startswith("file-"):
                (aside / "later").write_bytes(b"NEW-A")
                os.utime(aside / "later", ns=(staged_mtime[0], staged_mtime[0]))
                os.replace(aside / "later", tmp_path / "a.json")
                raise OSError("disk full")
            if dst_name == "a.json" and name.startswith("file-"):
                staged_mtime.append((self.path / name).stat().st_mtime_ns)
            real_move(self, name, dst, dst_name)
            if dst_name == "a.json" and name.startswith("file-"):
                os.rename(tmp_path / "a.json", aside / "a.json")
                (aside / "theirs").write_bytes(b"theirs, longer")
                os.rename(aside / "theirs", tmp_path / "a.json")

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with _patched(service_client, bodies), patch.object(_Dir, "move", move):
            with pytest.raises(WeightsDownloadError, match=r"left as they are: a\.json"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.json").read_bytes() == b"NEW-A"
        assert (aside / "a.json").read_bytes() == b"new-a"

    @pytest.mark.parametrize("interrupted", [False, True])
    @pytest.mark.parametrize("with_original", [False, True])
    def test_a_new_file_whose_time_changes_as_it_moves_in_is_named_where_left_on_rollback(
        self,
        tmp_path: Path,
        file_ops_mode: bool,
        with_original: bool,
        interrupted: bool,
        caplog: pytest.LogCaptureFixture,
    ):
        # The filesystem sets a written file's modification time when it really closes
        # it, which the rename makes it do (an SMB client that defers the close of a file
        # it holds a lease on, and a server that sets the write time then): the new
        # a.json, looked up just after it moves in, does not look like the staged copy
        # did just before. Nothing tells it from a file another process has written there
        # since, so when a later move fails, or the download is interrupted as the rename
        # takes effect, it is left there, but named, and the original kept in staging.
        if with_original:
            (tmp_path / "a.json").write_bytes(b"old-a")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move = _Dir.move

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if name.startswith("file-") and dst_name == "b.json":
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            real_move(self, name, dst, dst_name)
            if name.startswith("file-") and dst_name == "a.json":
                later = os.stat(dst.path / dst_name).st_mtime_ns + 1_500_000_000
                os.utime(dst.path / dst_name, ns=(later, later))
                if interrupted:
                    raise KeyboardInterrupt

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            caplog.at_level(logging.WARNING, logger="tinker_cookbook.weights._download"),
        ):
            with pytest.raises(
                KeyboardInterrupt if interrupted else WeightsDownloadError
            ) as raised:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        said = caplog.text if interrupted else str(raised.value)
        assert (tmp_path / "a.json").read_bytes() == b"new-a"
        if with_original:
            assert "a.json as backup-0" in said
            (staging,) = tmp_path.glob(".*.download")
            assert (staging / "backup-0").read_bytes() == b"old-a"
        else:
            assert "do not look like them" in said
            assert "left as they are: a.json." in said
            assert "were restored" not in said
            assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json"]

    @pytest.mark.parametrize("with_originals", [False, True])
    @pytest.mark.parametrize(
        "how", ["replaced", "removed_then_made", "rewritten", "same_time_resized", "same_time_link"]
    )
    def test_a_file_written_where_a_new_one_has_just_moved_in_is_left_alone_on_rollback(
        self, tmp_path: Path, with_originals: bool, how: str
    ):
        # Just after this download moves its a.json in, before it looks the file up,
        # another process replaces it, removes it (and later puts its own there, which
        # can be given the same inode number), or writes into it. Or it replaces it with
        # an entry of the same modification time (a filesystem keeping it to 2 seconds,
        # FAT) that only its size, or its type, tells apart.
        if how == "same_time_link" and os.utime not in os.supports_follow_symlinks:
            pytest.skip("the modification time of a symlink cannot be set here")
        if with_originals:
            (tmp_path / "a.json").write_bytes(b"old a")
            (tmp_path / "b.json").write_bytes(b"old b")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move = _Dir.move
        written: list[str] = []

        def write_theirs(path: Path) -> None:
            # Another download of the checkpoint: as many bytes, written at another time.
            path.write_bytes(b"new A")
            os.utime(path, ns=(10**18, 10**18))
            if path.name == "other":
                path.replace(tmp_path / "a.json")
            written.append(how)

        def put_theirs_at_the_same_time() -> None:
            mtime = (tmp_path / "a.json").stat().st_mtime_ns
            other = tmp_path / "other"
            if how == "same_time_resized":
                other.write_bytes(b"new A, longer")
            else:
                other.symlink_to("new A")  # As long as the new file.
            # Not following the link only for the link: Windows cannot (os.utime is
            # not in os.supports_follow_symlinks there).
            os.utime(other, ns=(mtime, mtime), follow_symlinks=how != "same_time_link")
            other.replace(tmp_path / "a.json")
            written.append(how)

        def other_writer_then_move_fails(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if dst_name == "b.json" and name.startswith("file-"):
                if how == "removed_then_made":
                    write_theirs(tmp_path / "a.json")
                raise OSError("disk full")
            real_move(self, name, dst, dst_name)
            if dst_name == "a.json" and name.startswith("file-"):
                if how == "replaced":
                    write_theirs(tmp_path / "other")
                elif how == "rewritten":
                    write_theirs(tmp_path / "a.json")
                elif how.startswith("same_time"):
                    put_theirs_at_the_same_time()
                else:
                    (tmp_path / "a.json").unlink()

        bodies = {"https://storage/a": b"new a", "https://storage/b": b"new b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", other_writer_then_move_fails),
        ):
            with pytest.raises(WeightsDownloadError, match="Failed to move") as raised:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert written == [how]
        if how == "same_time_link":
            assert os.readlink(tmp_path / "a.json") == "new A"
        elif how == "same_time_resized":
            assert (tmp_path / "a.json").read_bytes() == b"new A, longer"
        else:
            assert (tmp_path / "a.json").read_bytes() == b"new A"
        if with_originals:
            assert (tmp_path / "b.json").read_bytes() == b"old b"
            assert "a.json as backup-0" in str(raised.value)
            (staging,) = tmp_path.glob(".*.download")
            assert (staging / "backup-0").read_bytes() == b"old a"
        else:
            assert not (tmp_path / "b.json").exists()

    @pytest.mark.parametrize("theirs", [None, "replaced", "rewritten"])
    def test_a_new_file_whose_staged_copy_could_not_be_looked_up_is_known_by_its_number(
        self, tmp_path: Path, file_ops_mode: bool, theirs: str | None
    ):
        # With a descriptor, the staged copy of a.json cannot be looked up just before it
        # is moved in (the share drops for a moment), so what it looks like is not known:
        # the new file is told apart from another process's by its identity, taken as it
        # was staged, and by how it looks once moved in. A later move fails, and the
        # rollback takes the new file out, but leaves one another process has put in its
        # place, or written into it in place (keeping its number) since.
        if not file_ops_mode:
            pytest.skip("with paths, the staged copy must be found before it is moved")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_lstat = _Dir.move, _Dir.lstat
        missed: list[str] = []
        moved: dict[str, str] = {}

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            caller = sys._getframe(1).f_code
            if name.startswith("file-") and not missed and caller is _download._move_all.__code__:
                missed.append(name)
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            return real_lstat(self, name)

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if dst_name == "b.json":
                if theirs == "rewritten":
                    (tmp_path / "a.json").write_bytes(b"new A")
                    os.utime(tmp_path / "a.json", ns=(10**18, 10**18))
                raise OSError("disk full")
            real_move(self, name, dst, dst_name)
            moved[name] = dst_name
            if theirs == "replaced":
                (tmp_path / "other").write_bytes(b"new A")
                (tmp_path / "other").replace(tmp_path / "a.json")

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "lstat", lstat),
        ):
            with pytest.raises(WeightsDownloadError, match="disk full"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert moved == {missed[0]: "a.json"}
        assert sorted(p.name for p in tmp_path.iterdir()) == (["a.json"] if theirs else [])
        if theirs:
            assert (tmp_path / "a.json").read_bytes() == b"new A"

    @pytest.mark.parametrize("with_originals", [False, True])
    @pytest.mark.parametrize("staged", ["looked-up", "not-looked-up"])
    @pytest.mark.parametrize("staging", ["private", "shared"])
    def test_a_file_put_in_place_of_a_new_one_that_cannot_be_looked_up_is_left_alone(
        self, tmp_path: Path, file_ops_mode: bool, with_originals: bool, staged: str, staging: str
    ):
        # The rename that moves a.json into place takes effect, and another download of
        # the checkpoint at once puts its own a.json there: as many bytes, written at
        # another time. The lookup of the file there then fails (the share drops for a
        # moment), so the new file's identity is not taken, and the move fails (or a
        # later one does). With a descriptor, the staged copy may not have been looked
        # up just before the move either: the file there is then told apart by its
        # identity. The rollback leaves their file, and keeps the original in staging.
        if staged == "not-looked-up" and not file_ops_mode:
            pytest.skip("with paths, the staged copy must be found before it is moved")
        if with_originals:
            (tmp_path / "a.json").write_bytes(b"old a")
            (tmp_path / "b.json").write_bytes(b"old b")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_lstat = _Dir.move, _Dir.lstat
        events: list[str] = []

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if dst_name == "b.json" and name.startswith("file-"):
                raise OSError("disk full")
            real_move(self, name, dst, dst_name)
            if dst_name == "a.json" and name.startswith("file-"):
                events.append("moved in")
                (tmp_path / "other").write_bytes(b"new A")
                os.utime(tmp_path / "other", ns=(10**18, 10**18))
                (tmp_path / "other").replace(tmp_path / "a.json")

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            # The staged copy of a.json, just before it is moved; the file there, just after.
            if sys._getframe(1).f_code is _download._move_all.__code__ and (
                (name.startswith("file-") and staged == "not-looked-up" and not events)
                or (name == "a.json" and events[-1:] == ["moved in"])
            ):
                events.append(f"{name} not looked up")
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            return real_lstat(self, name)

        bodies = {"https://storage/a": b"new a", "https://storage/b": b"new b"}
        with (
            _patched(service_client, bodies),
            _shared_staging(tmp_path) if staging == "shared" else nullcontext(),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "lstat", lstat),
        ):
            with pytest.raises(WeightsDownloadError, match="Failed to move") as raised:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert events == (["file-0 not looked up"] if staged == "not-looked-up" else []) + [
            "moved in",
            "a.json not looked up",
        ]
        assert (tmp_path / "a.json").read_bytes() == b"new A"
        if with_originals:
            assert (tmp_path / "b.json").read_bytes() == b"old b"
            assert "a.json as backup-0" in str(raised.value)
            (staging_dir,) = tmp_path.glob(".*.download")
            assert (staging_dir / "backup-0").read_bytes() == b"old a"
        else:
            assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json"]

    @pytest.mark.parametrize("with_original", [False, True])
    def test_a_move_in_that_took_effect_is_undone_though_it_cannot_be_looked_up_after(
        self, tmp_path: Path, file_ops_mode: bool, with_original: bool
    ):
        # The rename of a.json into place takes effect but reports a failure (its reply
        # was lost), and the lookup just after it fails too (the share drops for a
        # moment). Staging, listed afresh, no longer holds the staged file: it was moved
        # in, and the rollback takes it out, as it does once a move has taken effect.
        if not file_ops_mode:
            pytest.skip("with paths, a failed rename is taken at its word")
        if with_original:
            (tmp_path / "a.json").write_bytes(b"old-a")
        urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_lstat = _Dir.move, _Dir.lstat
        events: list[str] = []

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            real_move(self, name, dst, dst_name)
            if dst_name == "a.json" and name.startswith("file-"):
                events.append("moved in")
                raise OSError(errno.EIO, os.strerror(errno.EIO))

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            caller = sys._getframe(1).f_code
            if events and name == "a.json" and caller is _download._move_all.__code__:
                events.append("looked up")
                if len(events) == 3:  # Just after the one that finds it moved in.
                    raise OSError(errno.EIO, os.strerror(errno.EIO))
            return real_lstat(self, name)

        bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move),
            patch.object(_Dir, "lstat", lstat),
        ):
            with pytest.raises(WeightsDownloadError, match="Failed to move"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert events == ["moved in", "looked up", "looked up"]
        assert sorted(p.name for p in tmp_path.iterdir()) == (["a.json"] if with_original else [])
        if with_original:
            assert (tmp_path / "a.json").read_bytes() == b"old-a"

    def test_a_file_name_that_is_not_utf_8_is_refused(self, tmp_path: Path):
        # os.fsdecode's form of the Latin-1 name b"caf\xe9.bin".
        name = "caf\udce9.bin"
        service_client, _, _ = _clients(_urls_response({name: "https://storage/a"}))

        with _patched(service_client, {}) as urlopen:
            with pytest.raises(WeightsDownloadError, match="may only use ASCII letters"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        urlopen.assert_not_called()
        assert not list(tmp_path.iterdir())

    def test_a_filesystem_numbering_empty_files_alike_is_supported(self, tmp_path: Path):
        # FAT on macOS numbers a file by its first cluster, and all empty files alike.
        real_stat, real_fstat = os.stat, os.fstat

        def fat(found: os.stat_result) -> os.stat_result:
            if not stat.S_ISREG(found.st_mode) or found.st_size:
                return found
            fields = list(found)
            fields[1] = 999999999  # st_ino
            return _restat(fields, found)

        urls = {"adapter_config.json": "https://storage/a", "weights.bin": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        bodies = {"https://storage/a": b'{"r": 8}', "https://storage/b": b"w" * 5000}
        with (
            _patched(service_client, bodies),
            patch.object(os, "stat", lambda *a, **k: fat(real_stat(*a, **k))),
            patch.object(os, "fstat", lambda fd: fat(real_fstat(fd))),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "weights.bin").read_bytes() == b"w" * 5000

    @pytest.mark.skipif(sys.platform != "linux", reason="finds open files through /proc")
    @pytest.mark.parametrize(
        "in_use", ["nothing", "original", "destination", "lookup", "interrupted", "lost reply"]
    )
    def test_a_filesystem_where_moving_a_file_changes_its_id_is_rolled_back(
        self, tmp_path: Path, file_ops_mode: bool, in_use: str
    ):
        if file_ops_mode and not os.path.isdir("/proc/self/fd"):
            pytest.skip("needs /proc")
        # FAT on Windows numbers a file by its directory and its place in it.
        real_stat, real_fstat = os.stat, os.fstat

        def fat(found: os.stat_result, parent: int, name: str) -> os.stat_result:
            if not stat.S_ISREG(found.st_mode):
                return found
            fields = list(found)
            fields[1] = zlib.crc32(f"{parent}/{name}".encode()) + 2**40  # st_ino
            return _restat(fields, found)

        def fake_stat(path: Any, *, dir_fd: int | None = None, **kwargs: Any) -> os.stat_result:
            found = real_stat(path, dir_fd=dir_fd, **kwargs)
            if dir_fd is not None:
                return fat(found, real_fstat(dir_fd).st_ino, os.fsdecode(path))
            where = Path(os.fsdecode(path))
            return fat(found, real_stat(where.parent).st_ino, where.name)

        def fake_fstat(fd: int) -> os.stat_result:
            where = Path(os.readlink(f"/proc/self/fd/{fd}"))
            return fat(real_fstat(fd), real_stat(where.parent).st_ino, where.name)

        (tmp_path / "config.json").write_bytes(b"old config")
        urls = {"adapter.bin": "https://storage/a", "config.json": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move, real_lstat, real_listdir = _Dir.move, _Dir.lstat, _Dir.listdir
        moved: list[str] = []

        def config_in_use(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            # The original, before it is moved aside; or the name, once it has been.
            if (name == "config.json" and in_use == "original") or (
                name == "file-1" and in_use == "destination"
            ):
                raise PermissionError(errno.EACCES, "In use by another process")
            real_move(self, name, dst, dst_name)
            moved.append(dst_name)
            # Or the move of adapter.bin in is interrupted as it returns, or reports a
            # failure though it took effect (a lost reply), and with descriptors staging
            # cannot be listed then: the file there does not have the staged file's
            # number, and only staging, listed afresh, tells that it was moved in.
            if dst_name == "adapter.bin" and in_use == "interrupted":
                raise KeyboardInterrupt
            if dst_name == "adapter.bin" and in_use == "lost reply":
                raise OSError(errno.EIO, os.strerror(errno.EIO))

        def listdir(self: _Dir) -> list[str]:
            if (
                in_use == "lost reply"
                and file_ops_mode
                and moved == ["adapter.bin"]
                and _is_staging_name(self.path.name)
            ):
                moved.append("not listed")
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            return real_listdir(self)

        def lstat(self: _Dir, name: str) -> os.stat_result | None:
            # Or the lookup of adapter.bin just after it moves in fails (the share drops
            # for a moment): what its new number is is not known before the rollback.
            if (
                in_use == "lookup"
                and moved[-1:] == ["adapter.bin"]
                and sys._getframe(1).f_code is _download._move_all.__code__
            ):
                moved.append("not looked up")
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            return real_lstat(self, name)

        bodies = {"https://storage/a": b"new", "https://storage/b": b"new config"}
        with (
            _patched(service_client, bodies),
            patch.object(os, "stat", fake_stat),
            patch.object(os, "fstat", fake_fstat),
            patch.object(_Dir, "move", config_in_use),
            patch.object(_Dir, "lstat", lstat),
            patch.object(_Dir, "listdir", listdir),
        ):
            if in_use == "nothing":
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))
            elif in_use == "interrupted":
                with pytest.raises(KeyboardInterrupt):
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))
            else:
                with pytest.raises(WeightsDownloadError, match="were restored"):
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        if in_use == "nothing":
            assert sorted(p.name for p in tmp_path.iterdir()) == ["adapter.bin", "config.json"]
            assert (tmp_path / "config.json").read_bytes() == b"new config"
        else:
            assert sorted(p.name for p in tmp_path.iterdir()) == ["config.json"]
            assert (tmp_path / "config.json").read_bytes() == b"old config"

    @pytest.mark.skipif(sys.platform == "win32", reason="Windows has no POSIX directory modes")
    def test_staging_directory_is_private(self, tmp_path: Path):
        service_client, _, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))
        modes: list[int] = []

        def record_staging_mode() -> None:
            (staging,) = tmp_path.glob(".*.download")
            modes.append(staging.stat().st_mode & 0o777)

        with _patched(service_client, {"https://storage/a": b"x"}, on_read=record_staging_mode):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert modes and set(modes) == {0o700}

    def test_an_output_dir_that_is_a_file_raises_weights_download_error(self, tmp_path: Path):
        out = tmp_path / "out"
        out.write_bytes(b"not a directory")
        service_client, _, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))

        with _patched(service_client, {"https://storage/a": b"x"}):
            with pytest.raises(WeightsDownloadError, match="Failed to write the checkpoint"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        assert out.read_bytes() == b"not a directory"
        service_client.close.assert_called_once_with("errored")

    def test_redownload_replaces_existing_files(self, tmp_path: Path):
        urls = {
            "adapter_config.json": "https://storage/a",
            "weights/model.bin": "https://storage/b",
        }
        service_client, _, _ = _clients(_urls_response(urls))
        (tmp_path / "weights").mkdir()
        (tmp_path / "adapter_config.json").write_bytes(b"old")
        (tmp_path / "weights" / "model.bin").write_bytes(b"old weights")

        bodies = {"https://storage/a": b"new", "https://storage/b": b"new weights"}
        with _patched(service_client, bodies):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "adapter_config.json").read_bytes() == b"new"
        assert (tmp_path / "weights" / "model.bin").read_bytes() == b"new weights"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["adapter_config.json", "weights"]
        assert sorted(p.name for p in (tmp_path / "weights").iterdir()) == ["model.bin"]

    def test_a_file_where_a_directory_is_needed_is_refused_before_downloading(self, tmp_path: Path):
        service_client, _, _ = _clients(_urls_response({"x/y.bin": "https://storage/y"}))
        (tmp_path / "x").write_bytes(b"mine")

        with _patched(service_client, {}) as urlopen:
            with pytest.raises(WeightsDownloadError, match="is not a directory"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        urlopen.assert_not_called()
        assert (tmp_path / "x").read_bytes() == b"mine"

    def test_a_name_listed_as_file_and_directory_is_refused_before_downloading(
        self, tmp_path: Path
    ):
        urls = {"x": "https://storage/x", "x/y.bin": "https://storage/y"}
        service_client, _, _ = _clients(_urls_response(urls))

        with _patched(service_client, {}) as urlopen:
            with pytest.raises(WeightsDownloadError, match="both as a file and as a directory"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        urlopen.assert_not_called()

    def test_a_mount_point_inside_the_output_dir_is_refused_before_downloading(
        self, tmp_path: Path
    ):
        service_client, _, _ = _clients(_urls_response({"weights/w.bin": "https://storage/w"}))
        (tmp_path / "weights").mkdir()
        real_stat = Path.stat

        def weights_on_another_device(
            self: Path, *, follow_symlinks: bool = True
        ) -> os.stat_result:
            result = real_stat(self, follow_symlinks=follow_symlinks)
            if self.name != "weights":
                return result
            fields = list(result)
            fields[2] = result.st_dev + 1  # st_dev
            return _restat(fields, result)

        with (
            _patched(service_client, {}) as urlopen,
            patch.object(Path, "stat", weights_on_another_device),
        ):
            with pytest.raises(WeightsDownloadError, match="different filesystem"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        urlopen.assert_not_called()

    def test_a_local_write_error_is_not_reported_as_a_network_error(self, tmp_path: Path):
        service_client, _, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))

        def disk_full(self: _Dir, name: str) -> object:
            raise OSError(errno.ENOSPC, "No space left on device")

        with (
            _patched(service_client, {"https://storage/a": b"x"}),
            patch.object(_Dir, "create_file", disk_full),
        ):
            with pytest.raises(
                WeightsDownloadError, match="Failed to write the checkpoint"
            ) as raised:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert "signed URL" not in str(raised.value)
        assert list(tmp_path.iterdir()) == []

    def test_an_interrupt_just_after_an_original_is_moved_aside_restores_it(self, tmp_path: Path):
        (tmp_path / "a.json").write_bytes(b"old")
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        real_move = _Dir.move

        def interrupted_after_moving_aside(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            real_move(self, name, dst, dst_name)
            if dst_name.startswith("backup-"):
                raise KeyboardInterrupt

        with (
            _patched(service_client, {"https://storage/a": b"new"}),
            patch.object(_Dir, "move", interrupted_after_moving_aside),
        ):
            with pytest.raises(KeyboardInterrupt):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.json").read_bytes() == b"old"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json"]

    def test_an_interrupt_before_an_original_is_moved_aside_leaves_it_in_place(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ):
        (tmp_path / "a.json").write_bytes(b"old")
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        real_move = _Dir.move

        def interrupted_before_moving_aside(
            self: _Dir, name: str, dst: _Dir, dst_name: str
        ) -> None:
            if dst_name.startswith("backup-"):
                raise KeyboardInterrupt
            real_move(self, name, dst, dst_name)

        with (
            _patched(service_client, {"https://storage/a": b"new"}),
            patch.object(_Dir, "move", interrupted_before_moving_aside),
            caplog.at_level(logging.WARNING),
        ):
            with pytest.raises(KeyboardInterrupt):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.json").read_bytes() == b"old"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json"]
        assert "moved aside" not in caplog.text

    def test_an_original_moved_aside_is_kept_when_interrupted_and_it_cannot_be_looked_up(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ):
        (tmp_path / "a.json").write_bytes(b"old")
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        real_move, real_lstat = _Dir.move, _Dir.lstat

        def interrupted_after_moving_aside(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            real_move(self, name, dst, dst_name)
            if dst_name.startswith("backup-"):
                raise KeyboardInterrupt

        def lstat_fails(self: _Dir, name: str) -> os.stat_result | None:
            if name == "backup-0":
                raise OSError(errno.EIO, "Input/output error")
            return real_lstat(self, name)

        with (
            _patched(service_client, {"https://storage/a": b"new"}),
            patch.object(_Dir, "move", interrupted_after_moving_aside),
            patch.object(_Dir, "lstat", lstat_fails),
            caplog.at_level(logging.WARNING),
        ):
            with pytest.raises(KeyboardInterrupt):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        (backup,) = tmp_path.glob(".*.download/backup-0")
        assert backup.read_bytes() == b"old"
        assert "a.json as backup-0" in caplog.text

    def test_an_interrupted_move_is_rolled_back(self, tmp_path: Path):
        urls = {"a.json": "https://storage/a", "b.bin": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        (tmp_path / "a.json").write_bytes(b"old")
        (tmp_path / "b.bin").write_bytes(b"old weights")
        real_move = _Dir.move
        interrupted = False

        def move_interrupted_onto_b(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            nonlocal interrupted
            if dst_name == "b.bin" and not interrupted:
                interrupted = True
                raise KeyboardInterrupt
            real_move(self, name, dst, dst_name)

        bodies = {"https://storage/a": b"new", "https://storage/b": b"new weights"}
        with (
            _patched(service_client, bodies),
            patch.object(_Dir, "move", move_interrupted_onto_b),
        ):
            with pytest.raises(KeyboardInterrupt):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.json").read_bytes() == b"old"
        assert (tmp_path / "b.bin").read_bytes() == b"old weights"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json", "b.bin"]

    def test_a_long_download_never_touches_the_ttl(self, tmp_path: Path):
        service_client, rest_client, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))

        with _slow_clock(seconds_per_read=400) as advance:
            with _patched(service_client, {"https://storage/a": b"abcd"}, on_read=advance):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.bin").read_bytes() == b"abcd"
        rest_client.set_checkpoint_ttl_from_tinker_path.assert_not_called()

    def test_sdk_errors_become_weights_download_errors(self, tmp_path: Path):
        service_client, rest_client, _ = _clients()
        rest_client.get_external_weights_urls.side_effect = RuntimeError("not found")

        with _patched(service_client, {}):
            with pytest.raises(WeightsDownloadError, match="download URLs"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

    @pytest.mark.parametrize("listable", [True, False], ids=["listable", "write-only"])
    def test_a_staging_directory_with_a_real_other_default_acl_is_not_used(
        self, tmp_path: Path, file_ops_mode: bool, listable: bool
    ):
        if not file_ops_mode:
            pytest.skip("the path fallback does not reopen staging through a descriptor")
        if not listable and not hasattr(os, "O_PATH"):
            pytest.skip("needs O_PATH")
        if not listable and not os.path.isdir("/proc/self/fd"):
            pytest.skip("needs /proc")  # Without it, the check is skipped (see _default_acl).
        (tmp_path / "team").mkdir()
        _set_default_acl(tmp_path / "team", _TEAM_ACL)
        team_id = _identity(os.stat(tmp_path / "team"))
        service_client, _, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))
        real_mkdir, real_open = _Dir._mkdir, os.open

        def mkdir_then_swap(self: _Dir, name: str, mode: int) -> None:
            real_mkdir(self, name, mode)
            if name.endswith(".download"):
                (tmp_path / name).rename(tmp_path / "made")
                (tmp_path / "team").rename(tmp_path / name)

        def no_read_access(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
            # Simulates an output directory that can be written but not listed.
            reading_dir = flags & os.O_DIRECTORY and not flags & getattr(os, "O_PATH", 0)
            if not listable and reading_dir and os.fsdecode(path) == str(tmp_path):
                raise PermissionError(errno.EACCES, "Permission denied", path)
            return real_open(path, flags, *args, **kwargs)

        with (
            _patched(service_client, {"https://storage/a": b"x"}) as urlopen,
            patch.object(_Dir, "_mkdir", mkdir_then_swap),
            patch.object(os, "open", no_read_access),
        ):
            with pytest.raises(WeightsDownloadError, match="was replaced"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        urlopen.assert_not_called()
        assert team_id in {_identity(p.stat()) for p in tmp_path.iterdir()}

    @pytest.mark.parametrize("listable", [True, False], ids=["listable", "write-only"])
    def test_an_output_dir_with_a_default_acl_is_downloaded_into(
        self, tmp_path: Path, listable: bool
    ):
        if not listable and not hasattr(os, "O_PATH"):
            pytest.skip("needs O_PATH")
        out = tmp_path / "out"
        out.mkdir()
        _set_default_acl(out, _TEAM_ACL)
        urls = {"a.bin": "https://storage/a", "sub/b.bin": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_open = os.open

        def no_read_access(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
            reading_dir = flags & os.O_DIRECTORY and not flags & getattr(os, "O_PATH", 0)
            if not listable and reading_dir and os.fsdecode(path) == str(out):
                raise PermissionError(errno.EACCES, "Permission denied", path)
            return real_open(path, flags, *args, **kwargs)

        bodies = {"https://storage/a": b"a", "https://storage/b": b"b"}
        with _patched(service_client, bodies), patch.object(os, "open", no_read_access):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        assert (out / "a.bin").read_bytes() == b"a"
        assert (out / "sub" / "b.bin").read_bytes() == b"b"

    @pytest.mark.parametrize("parent", ["plain", "setgid"])
    def test_a_setgid_directory_of_another_group_is_not_used_for_staging(
        self, tmp_path: Path, file_ops_mode: bool, parent: str
    ):
        if not file_ops_mode:
            pytest.skip("the path fallback does not reopen staging through a descriptor")
        # Files made in a setgid directory get its group, which would let that group
        # read what is downloaded.
        out = tmp_path / "out"
        out.mkdir()
        group = _other_group(out)
        if parent == "setgid":
            _give_group(out, group)
            out.chmod(0o2775)
            group = _other_group(out)
        (out / "team").mkdir()
        _give_group(out / "team", group)
        (out / "team").chmod(0o2770)
        if not (out / "team").stat().st_mode & stat.S_ISGID:
            pytest.skip("cannot make a setgid directory here")
        team_id = _identity(os.stat(out / "team"))
        service_client, _, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))
        real_mkdir = _Dir._mkdir

        def mkdir_then_swap(self: _Dir, name: str, mode: int) -> None:
            real_mkdir(self, name, mode)
            if name.endswith(".download"):
                (out / name).rename(out / "made")
                (out / "team").rename(out / name)

        with (
            _patched(service_client, {"https://storage/a": b"x"}) as urlopen,
            patch.object(_Dir, "_mkdir", mkdir_then_swap),
            patch.object(os, "fchmod", wraps=os.fchmod) as fchmod,
        ):
            with pytest.raises(WeightsDownloadError, match="was replaced"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        urlopen.assert_not_called()
        fchmod.assert_not_called()  # Plainly not the new one: refused before any change.
        (team,) = (p for p in out.iterdir() if _identity(p.stat()) == team_id)
        assert team.stat().st_mode & stat.S_ISGID and team.stat().st_gid == group

    @pytest.mark.parametrize("may_give_group", [True, False], ids=["member", "not-member"])
    @pytest.mark.parametrize("made_in", ["elsewhere", "output-dir"])
    def test_a_plain_directory_in_a_setgid_output_dir_is_used_only_if_files_get_its_group(
        self, tmp_path: Path, file_ops_mode: bool, made_in: str, may_give_group: bool
    ):
        if not file_ops_mode:
            pytest.skip("the path fallback does not reopen staging through a descriptor")
        # Files made in it would not get the output directory's group, as they would in
        # one made there, but the current user's: a group that may let others read them.
        out = tmp_path / "out"
        out.mkdir()
        group = _not_our_group()
        _give_group(out, group)
        out.chmod(0o2775)
        if not out.stat().st_mode & stat.S_ISGID:
            pytest.skip("cannot make a setgid directory here")
        team = (tmp_path if made_in == "elsewhere" else out) / "team"
        team.mkdir()
        team.chmod(0o770)  # The user's own, and not setgid.
        (team / "probe").touch()
        if (team / "probe").stat().st_gid == group:
            # BSD group semantics (macOS, or a grpid mount): harmless, as in one made there.
            pytest.skip("files get their directory's group here")
        (team / "probe").unlink()
        if made_in == "elsewhere":
            team = team.rename(out / "team")
        team_id = _identity(team.stat())
        service_client, _, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))
        real_mkdir, real_fchown = _Dir._mkdir, os.fchown
        given: list[int] = []

        def mkdir_then_swap(self: _Dir, name: str, mode: int) -> None:
            real_mkdir(self, name, mode)
            if name.endswith(".download"):
                (out / name).rename(out / "made")
                (out / "team").rename(out / name)

        def fchown(fd: int, uid: int, gid: int) -> None:
            if not may_give_group:
                raise PermissionError(errno.EPERM, "Operation not permitted")
            real_fchown(fd, uid, gid)
            given.append(gid)

        with (
            _patched(service_client, {"https://storage/a": b"x"}) as urlopen,
            patch.object(_Dir, "_mkdir", mkdir_then_swap),
            patch.object(os, "fchown", fchown),
        ):
            if may_give_group:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(out))
            else:
                with pytest.raises(WeightsDownloadError, match="do not get the group"):
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        if may_give_group:
            # Used, and what is downloaded gets the output directory's group.
            assert (out / "a.bin").read_bytes() == b"x"
            assert (out / "a.bin").stat().st_gid == group and set(given) == {group}
            assert sorted(p.name for p in out.iterdir()) == ["a.bin", "made"]
            return
        urlopen.assert_not_called()
        (team,) = (p for p in out.iterdir() if _identity(p.stat()) == team_id)
        assert stat.S_IMODE(team.stat().st_mode) == 0o770 and not list(team.iterdir())

    @pytest.mark.parametrize("may_give_group", [True, False], ids=["member", "not-member"])
    def test_files_get_a_setgid_output_dirs_group_where_the_filesystem_ignores_it(
        self, tmp_path: Path, file_ops_mode: bool, may_give_group: bool
    ):
        if not file_ops_mode:
            pytest.skip("the path fallback does not reopen staging through a descriptor")
        # fuse-overlayfs gives new directories and files the creator's group, setgid
        # parent or not.
        out = tmp_path / "out"
        out.mkdir()
        group = _not_our_group()
        _give_group(out, group)
        out.chmod(0o2775)
        if not out.stat().st_mode & stat.S_ISGID:
            pytest.skip("cannot make a setgid directory here")
        urls = {"a.bin": "https://storage/a", "sub/b.bin": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_mkdir, real_fchown = _Dir._mkdir, os.fchown

        def mkdir_ignoring_setgid(self: _Dir, name: str, mode: int) -> None:
            real_mkdir(self, name, mode)
            made = self.path / name
            os.chown(made, -1, os.getegid())
            made.chmod(stat.S_IMODE(made.stat().st_mode) & ~stat.S_ISGID)
            if made.stat().st_mode & stat.S_ISGID:
                pytest.skip("cannot clear a directory's setgid bit here")

        def fchown(fd: int, uid: int, gid: int) -> None:
            if not may_give_group:
                raise PermissionError(errno.EPERM, "Operation not permitted")
            real_fchown(fd, uid, gid)

        bodies = {"https://storage/a": b"a", "https://storage/b": b"b"}
        with (
            _patched(service_client, bodies) as urlopen,
            patch.object(_Dir, "_mkdir", mkdir_ignoring_setgid),
            patch.object(os, "fchown", fchown),
        ):
            if may_give_group:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(out))
            else:
                with pytest.raises(WeightsDownloadError, match="does not apply the setgid"):
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        if may_give_group:
            assert (out / "a.bin").read_bytes() == b"a"
            assert (out / "sub" / "b.bin").read_bytes() == b"b"
            assert (out / "a.bin").stat().st_gid == group
            assert (out / "sub" / "b.bin").stat().st_gid == group
            assert sorted(p.name for p in out.iterdir()) == ["a.bin", "sub"]
        else:
            urlopen.assert_not_called()
            # Could also be someone else's: left as it is.
            (left,) = out.iterdir()
            assert left.name.endswith(".download") and not list(left.iterdir())

    def test_a_file_that_cannot_be_given_the_group_fails_the_download(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        if not file_ops_mode:
            pytest.skip("the path fallback does not reopen staging through a descriptor")
        fds = next((d for d in ("/proc/self/fd", "/dev/fd") if os.path.isdir(d)), None)
        out = tmp_path / "out"
        out.mkdir()
        _give_group(out, _not_our_group())
        out.chmod(0o2775)
        if not out.stat().st_mode & stat.S_ISGID:
            pytest.skip("cannot make a setgid directory here")
        service_client, _, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))
        real_mkdir, real_fchown = _Dir._mkdir, os.fchown
        calls: list[int] = []

        def mkdir_ignoring_setgid(self: _Dir, name: str, mode: int) -> None:
            real_mkdir(self, name, mode)
            made = self.path / name
            os.chown(made, -1, os.getegid())
            made.chmod(stat.S_IMODE(made.stat().st_mode) & ~stat.S_ISGID)

        def fchown_once(fd: int, uid: int, gid: int) -> None:
            calls.append(fd)
            if len(calls) > 1:  # The probe's succeeds.
                raise PermissionError(errno.EPERM, "Operation not permitted")
            real_fchown(fd, uid, gid)

        before = len(os.listdir(fds)) if fds is not None else None
        with (
            _patched(service_client, {"https://storage/a": b"x"}),
            patch.object(_Dir, "_mkdir", mkdir_ignoring_setgid),
            patch.object(os, "fchown", fchown_once),
        ):
            with pytest.raises(WeightsDownloadError, match="Operation not permitted"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        assert len(calls) == 2
        if fds is not None:
            assert len(os.listdir(fds)) == before
        assert list(out.iterdir()) == []

    def test_a_staging_directory_that_loses_its_setgid_bit_is_removed(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        if not file_ops_mode:
            pytest.skip("the path fallback does not reopen staging through a descriptor")
        # Where new directories get group bits whatever mode is asked for (bindfs
        # --create-with-perms), making one private clears its setgid bit if the current
        # user is not in its group, and files made in it would not get that group.
        out = tmp_path / "out"
        out.mkdir()
        _give_group(out, _other_group(out))
        out.chmod(0o2775)
        if not out.stat().st_mode & stat.S_ISGID:
            pytest.skip("cannot make a setgid directory here")
        service_client, _, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))
        real_mkdir, real_fchmod = _Dir._mkdir, os.fchmod

        def mkdir_with_group_bits(self: _Dir, name: str, mode: int) -> None:
            real_mkdir(self, name, mode)
            if name.endswith(".download"):
                # With out's group, also where the filesystem does not apply the bit.
                os.chown(out / name, -1, out.stat().st_gid)
                (out / name).chmod(0o2770)

        def fchmod_as_non_member(fd: int, mode: int) -> None:
            real_fchmod(fd, mode & ~stat.S_ISGID)

        real_rmdir_if_same = _Dir._rmdir_if_same
        modes: list[int] = []

        def rmdir_if_same(self: _Dir, sub: _Dir) -> None:
            assert sub._fd is not None
            modes.append(stat.S_IMODE(os.fstat(sub._fd).st_mode))
            real_rmdir_if_same(self, sub)

        with (
            _patched(service_client, {"https://storage/a": b"x"}) as urlopen,
            patch.object(_Dir, "_mkdir", mkdir_with_group_bits),
            patch.object(os, "fchmod", fchmod_as_non_member),
            patch.object(_Dir, "_rmdir_if_same", rmdir_if_same),
        ):
            with pytest.raises(WeightsDownloadError, match="not in its group") as raised:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        assert not isinstance(raised.value, _NotTheNewDirectory)
        urlopen.assert_not_called()
        assert list(out.iterdir()) == []
        assert modes == [0o700]  # Private until it was removed.

    def test_a_directory_that_cannot_be_searched_is_left_as_it_was(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        if not file_ops_mode:
            pytest.skip("the path fallback does not reopen staging through a descriptor")
        (tmp_path / "team").mkdir()
        team_id = _identity((tmp_path / "team").stat())
        service_client, _, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))
        real_mkdir, real_stat, real_fstat = _Dir._mkdir, os.stat, os.fstat

        def mkdir_then_swap(self: _Dir, name: str, mode: int) -> None:
            real_mkdir(self, name, mode)
            if name.endswith(".download"):
                (tmp_path / name).rename(tmp_path / "made")
                (tmp_path / "team").rename(tmp_path / name)

        def team_not_searchable(path: Any, *args: Any, dir_fd: int | None = None, **kwargs: Any):
            # As for a mode 0600 directory, to anyone but root.
            if dir_fd is not None and _identity(real_fstat(dir_fd)) == team_id:
                raise PermissionError(errno.EACCES, "Permission denied", path)
            return real_stat(path, *args, dir_fd=dir_fd, **kwargs)

        with (
            _patched(service_client, {"https://storage/a": b"x"}) as urlopen,
            patch.object(_Dir, "_mkdir", mkdir_then_swap),
            patch.object(os, "stat", team_not_searchable),
        ):
            with pytest.raises(WeightsDownloadError, match="Cannot check") as raised:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        urlopen.assert_not_called()
        # Why, with the full path.
        cause = raised.value.__cause__
        assert isinstance(cause, PermissionError)
        assert Path(cause.filename).relative_to(tmp_path.resolve()).parts[0].endswith(".download")
        assert team_id in {_identity(p.stat()) for p in tmp_path.iterdir()}

    @pytest.mark.parametrize("mode", [0o2775, 0o775], ids=["setgid", "plain"])
    def test_an_output_dir_of_another_group_is_downloaded_into(
        self, tmp_path: Path, file_ops_mode: bool, mode: int
    ):
        out = tmp_path / "out"
        out.mkdir()
        group = _other_group(out)
        _give_group(out, group)
        out.chmod(mode)
        if stat.S_IMODE(out.stat().st_mode) != mode:
            pytest.skip("cannot make a setgid directory here")
        urls = {"a.bin": "https://storage/a", "sub/b.bin": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))

        (out / "made-here").touch()
        made_here = (out / "made-here").stat().st_gid
        (out / "made-here").unlink()
        (out / "made-here").mkdir()
        made_dir = (out / "made-here").stat().st_gid
        (out / "made-here").rmdir()
        applied = made_here == group and made_dir == group
        if mode & stat.S_ISGID and not applied and not file_ops_mode:
            pytest.skip("the path fallback relies on the filesystem applying the setgid bit")

        bodies = {"https://storage/a": b"a", "https://storage/b": b"b"}
        with _patched(service_client, bodies):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        assert (out / "a.bin").read_bytes() == b"a"
        assert (out / "sub" / "b.bin").read_bytes() == b"b"
        # What is downloaded gets the output directory's group if it is setgid, also
        # where the filesystem does not apply the bit (fuse-overlayfs); otherwise the
        # group a file made there gets.
        expected = group if mode & stat.S_ISGID else made_here
        assert (out / "a.bin").stat().st_gid == expected
        assert (out / "sub" / "b.bin").stat().st_gid == expected

    def test_a_directory_that_cannot_be_checked_is_closed(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        if not file_ops_mode:
            pytest.skip("the path fallback holds no descriptors")
        service_client, _, _ = _clients(_urls_response({"sub/a.bin": "https://storage/a"}))
        real_subdir, real_is_new_in = _Dir.subdir, _Dir.is_new_in
        opened: list[_Dir] = []

        def subdir(self: _Dir, name: str, **kwargs: bool) -> _Dir:
            opened.append(real_subdir(self, name, **kwargs))
            return opened[-1]

        def is_new_in(self: _Dir, parent: _Dir, owner: int | None = None) -> bool:
            if self.name == "sub":
                raise PermissionError(errno.EACCES, "Permission denied")
            return real_is_new_in(self, parent, owner)

        with (
            _patched(service_client, {"https://storage/a": b"x"}),
            patch.object(_Dir, "subdir", subdir),
            patch.object(_Dir, "is_new_in", is_new_in),
        ):
            with pytest.raises(WeightsDownloadError, match="Permission denied"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert any(d.name == "sub" for d in opened)
        assert all(d._fd is None for d in opened)

    @pytest.mark.parametrize("kind", ["known", "created"])
    def test_a_directory_swapped_after_it_was_closed_is_not_used_again(
        self, tmp_path: Path, kind: str
    ):
        # With no directories kept open, "a" is closed once the next one is used and
        # opened again on rollback; by then someone has put the user's "private" there.
        if kind == "known":
            (tmp_path / "a").mkdir()
            (tmp_path / "a" / "w.bin").write_bytes(b"old")
        (tmp_path / "private").mkdir()
        (tmp_path / "private" / "notes.txt").write_bytes(b"mine")
        names = ["a/w.bin", "d0/x.bin", "d1/x.bin"]
        urls = {name: f"https://storage/{i}" for i, name in enumerate(names)}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move = _Dir.move

        def swap_then_fail(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if name.startswith("file-") and dst.path.name == "d1":
                (tmp_path / "a").rename(tmp_path / "a-moved")
                (tmp_path / "private").rename(tmp_path / "a")
                raise OSError(errno.ENOSPC, "No space left on device")
            real_move(self, name, dst, dst_name)

        with (
            _patched(service_client, dict.fromkeys(urls.values(), b"new")),
            patch.object(_download._Tree, "MAX_OPEN", 0),
            patch.object(_Dir, "move", swap_then_fail),
        ):
            with pytest.raises(WeightsDownloadError, match="not entirely undone") as raised:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert "were restored" not in str(raised.value)
        # The directory swapped in is left as it was.
        assert sorted(p.name for p in (tmp_path / "a").iterdir()) == ["notes.txt"]
        assert (tmp_path / "a" / "notes.txt").read_bytes() == b"mine"
        if kind == "known":
            (staging,) = tmp_path.glob(".*.download")
            assert (staging / "backup-0").read_bytes() == b"old"
            assert "a/w.bin as backup-0" in str(raised.value)
        else:
            assert "these new files could not be removed: a/w.bin" in str(raised.value)
        assert not (tmp_path / "d0" / "x.bin").exists()

    @pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc")
    @pytest.mark.parametrize("outcome", ["succeeds", "fails"])
    def test_a_filesystem_whose_listings_lag_is_supported(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture, outcome: str
    ):
        (tmp_path / "weights").mkdir()
        (tmp_path / "weights" / "a.bin").write_bytes(b"old a")
        (tmp_path / "b.bin").write_bytes(b"old b")
        urls = {"weights/a.bin": "https://storage/a", "b.bin": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        real_move = _Dir.move

        def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
            if outcome == "fails" and name == "file-1":
                raise OSError(errno.ENOSPC, "No space left on device")
            if outcome == "fails" and name == "backup-0":
                raise PermissionError(errno.EACCES, "in use")
            real_move(self, name, dst, dst_name)

        bodies = {"https://storage/a": b"new a", "https://storage/b": b"new b"}
        with (
            _patched(service_client, bodies),
            _lagging_listings(),
            patch.object(_Dir, "move", move),
        ):
            if outcome == "succeeds":
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))
            else:
                with pytest.raises(WeightsDownloadError, match=r"b\.bin as backup-0"):
                    download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert "Failed to remove the staging directory" not in caplog.text
        if outcome == "succeeds":
            assert not list(tmp_path.glob(".*.download"))
            assert (tmp_path / "b.bin").read_bytes() == b"new b"
        else:
            # The original that could not be put back is kept, with the manifest.
            (staging,) = tmp_path.glob(".*.download")
            assert (staging / "backup-0").read_bytes() == b"old b"
            assert json.loads((staging / "manifest.json").read_text())["backup-0"] == "b.bin"
            assert (tmp_path / "weights" / "a.bin").read_bytes() == b"old a"

    @pytest.mark.skipif(sys.platform == "win32", reason="the path is longer than MAX_PATH")
    def test_a_path_deeper_than_the_recursion_limit_is_downloaded(self, tmp_path: Path):
        parts = ["d"] * 150
        service_client, _, _ = _clients(
            _urls_response({"/".join([*parts, "w.bin"]): "https://s/w"})
        )
        limit = sys.getrecursionlimit()
        with _patched(service_client, {"https://s/w": b"new"}):
            sys.setrecursionlimit(len(inspect.stack(0)) + 100)
            try:
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))
            finally:
                sys.setrecursionlimit(limit)

        assert tmp_path.joinpath(*parts, "w.bin").read_bytes() == b"new"

    def test_a_file_that_cannot_be_fstat_ed_is_found_by_name(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        if file_ops_mode:
            pytest.skip("only the path fallback (Windows) meets this")
        # CPython 3.12.0 on Windows cannot fstat a file on FAT or exFAT.
        (tmp_path / "a.bin").write_bytes(b"old")
        service_client, _, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))
        real_fstat = os.fstat

        def fstat(fd: int) -> os.stat_result:
            found = real_fstat(fd)
            if stat.S_ISREG(found.st_mode):
                raise OSError(errno.EINVAL, "The parameter is incorrect")
            return found

        with (
            _patched(service_client, {"https://storage/a": b"new"}),
            patch.object(os, "fstat", fstat),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.bin").read_bytes() == b"new"


class TestManifest:
    def test_names_are_readable_and_read_back_the_same(self, tmp_path: Path):
        readable, undecodable = "\u6a21\u578b/\u6743\u91cd.bin", "caf\udce9.bin"
        staged = [
            _Staged(tuple(readable.split("/")), "file-0", "backup-0"),
            _Staged((undecodable,), "file-1", "backup-1"),
        ]
        with _Dir.open(tmp_path) as directory:
            _write_manifest(directory, staged)

        raw = (tmp_path / "manifest.json").read_bytes()
        assert readable.encode() in raw
        assert json.loads(raw.decode()) == {
            "file-0": readable,
            "backup-0": readable,
            "file-1": undecodable,
            "backup-1": undecodable,
        }


class TestTrainingAndSamplerCheckpoints:
    def test_exports_downloads_then_cleans_up(self, tmp_path: Path):
        service_client, rest_client, training_client = _clients(
            _urls_response({"adapter_model.safetensors": "https://storage/w"})
        )
        events = MagicMock()
        events.attach_mock(rest_client.delete_checkpoint_from_tinker_path, "delete")
        events.attach_mock(service_client.close, "close")

        with _patched(service_client, {"https://storage/w": b"weights"}):
            download(tinker_path=SAMPLER_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "adapter_model.safetensors").read_bytes() == b"weights"
        service_client.create_training_client_from_state.assert_called_once()
        assert service_client.create_training_client_from_state.call_args.args == (SAMPLER_PATH,)
        training_client.save_weights_external.assert_called_once_with("download", ttl_seconds=3600)
        rest_client.get_external_weights_urls.assert_called_once_with(EXPORT_PATH)
        # The export's TTL is renewed whenever its URLs are signed, so it outlives them.
        rest_client.set_checkpoint_ttl_from_tinker_path.assert_called_once_with(EXPORT_PATH, 3600)
        # The temporary export is deleted, then the session is closed.
        assert events.mock_calls[0] == call.delete(EXPORT_PATH)
        assert events.mock_calls[2] == call.close("success")

    def test_export_is_deleted_and_session_closed_when_download_fails(self, tmp_path: Path):
        service_client, rest_client, _ = _clients(
            _urls_response({"adapter_model.safetensors": "https://storage/w"})
        )

        with _patched(service_client, {}) as urlopen:
            urlopen.side_effect = urllib.error.URLError("boom")
            with pytest.raises(WeightsDownloadError):
                download(tinker_path=SAMPLER_PATH, output_dir=str(tmp_path))

        rest_client.delete_checkpoint_from_tinker_path.assert_called_once_with(EXPORT_PATH)
        service_client.close.assert_called_once_with("errored")

    def test_export_failure_becomes_weights_download_error(self, tmp_path: Path):
        service_client, rest_client, _ = _clients()
        service_client.create_training_client_from_state.side_effect = RuntimeError("expired")

        with _patched(service_client, {}):
            with pytest.raises(WeightsDownloadError, match="Failed to export") as excinfo:
                download(tinker_path=SAMPLER_PATH, output_dir=str(tmp_path))

        # The underlying error is in the message, for callers that show only that.
        assert "RuntimeError: expired" in str(excinfo.value)
        assert "training session" in str(excinfo.value)
        rest_client.delete_checkpoint_from_tinker_path.assert_not_called()
        service_client.close.assert_called_once_with("errored")

    def test_export_ttl_is_renewed_during_a_long_download(self, tmp_path: Path):
        service_client, rest_client, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))

        # Four one-byte chunks, each taking 400 s (renewed at most every 600 s): the TTL
        # is set when the URLs are signed, then renewed after 800 s and after 1600 s.
        with _slow_clock(seconds_per_read=400) as advance:
            with _patched(service_client, {"https://storage/a": b"abcd"}, on_read=advance):
                download(tinker_path=SAMPLER_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.bin").read_bytes() == b"abcd"
        assert (
            rest_client.set_checkpoint_ttl_from_tinker_path.call_args_list
            == [call(EXPORT_PATH, 3600)] * 3
        )

    def test_failed_ttl_renewals_do_not_stop_the_download(self, tmp_path: Path):
        service_client, rest_client, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))
        # Every renewal fails, including the one made when the URLs are signed.
        rest_client.set_checkpoint_ttl_from_tinker_path.side_effect = RuntimeError("busy")

        # Eight one-byte chunks at 400 s each: a failed renewal is still retried only
        # every 600 s (after 800, 1600, 2400 and 3200 s), not on every chunk.
        with _slow_clock(seconds_per_read=400) as advance:
            with _patched(service_client, {"https://storage/a": b"abcdefgh"}, on_read=advance):
                download(tinker_path=SAMPLER_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.bin").read_bytes() == b"abcdefgh"
        assert rest_client.set_checkpoint_ttl_from_tinker_path.call_count == 5

    def test_export_ttl_is_renewed_while_a_slow_file_trickles_in(self, tmp_path: Path):
        service_client, rest_client, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))
        now = [0.0]
        renewed_at: list[float] = []
        rest_client.set_checkpoint_ttl_from_tinker_path.side_effect = lambda *_: (
            renewed_at.append(now[0]) or _future(None)
        )

        def byte_arrives() -> None:
            now[0] += 400

        # Ten bytes, one every 400 s, read in chunks of the real size: the file takes
        # longer than the export's TTL to arrive, so the TTL must be renewed while it does.
        body = b"0123456789"
        with (
            patch("tinker_cookbook.weights._download.time") as fake_time,
            _patched(
                service_client,
                {"https://storage/a": body},
                on_read=byte_arrives,
                response=_TricklingHTTPResponse,
            ),
        ):
            fake_time.monotonic.side_effect = lambda: now[0]
            download(tinker_path=SAMPLER_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.bin").read_bytes() == body
        # Renewed when the URLs are signed, then by the first byte to arrive 600 s or more
        # after each renewal; reading whole chunks would renew it only at 4400 s.
        assert renewed_at == [0, 800, 1600, 2400, 3200, 4000]

    def test_cleanup_failures_do_not_mask_success(self, tmp_path: Path):
        service_client, rest_client, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))
        rest_client.delete_checkpoint_from_tinker_path.side_effect = RuntimeError("gone")
        service_client.close.side_effect = RuntimeError("closed")

        with _patched(service_client, {"https://storage/a": b"x"}):
            download(tinker_path=SAMPLER_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.bin").read_bytes() == b"x"


class TestSetup:
    def test_invalid_path_is_rejected_without_connecting(self, tmp_path: Path):
        with patch("tinker_cookbook.weights._download.tinker.ServiceClient") as service_client:
            with pytest.raises(WeightsDownloadError, match="Invalid checkpoint path"):
                download(tinker_path="not-a-tinker-path", output_dir=str(tmp_path))

        service_client.assert_not_called()

    def test_connection_failure(self, tmp_path: Path):
        with patch(
            "tinker_cookbook.weights._download.tinker.ServiceClient",
            side_effect=RuntimeError("no key"),
        ):
            with pytest.raises(WeightsDownloadError, match="Failed to connect"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

    def test_custom_base_url_is_passed_to_the_service_client(self, tmp_path: Path):
        service_client, _, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))

        with _patched(service_client, {"https://storage/a": b"x"}):
            with patch(
                "tinker_cookbook.weights._download.tinker.ServiceClient",
                return_value=service_client,
            ) as constructor:
                download(
                    tinker_path=EXTERNAL_PATH,
                    output_dir=str(tmp_path),
                    base_url="https://tinker.example.com",
                )

        constructor.assert_called_once_with(base_url="https://tinker.example.com")


class _RedirectingHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/weights":
            body = b"weights"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        targets = {"/to-ftp": "ftp://127.0.0.1/weights", "/to-http": "/weights"}
        self.send_response(302)
        self.send_header("Location", targets[self.path])
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        return None


class _TricklingHandler(http.server.BaseHTTPRequestHandler):
    """Sends a body a byte at a time, each once the client reports the one before."""

    # Released by the client each time it reports progress.
    progress = threading.Semaphore(0)

    def do_GET(self) -> None:
        chunked = self.path == "/chunked"
        self.send_response(200)
        if chunked:
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.send_header("Content-Length", "4")
        self.end_headers()
        for byte in b"abcd":
            piece = bytes([byte])
            self.wfile.write(b"1\r\n%s\r\n" % piece if chunked else piece)
            # The body ends early unless the client reports the byte before it waits
            # for more.
            if not self.progress.acquire(timeout=10):
                return
        if chunked:
            self.wfile.write(b"0\r\n\r\n")

    def log_message(self, format: str, *args: object) -> None:
        return None


class _ContentLengthHandler(http.server.BaseHTTPRequestHandler):
    """Sends a body with the Content-Length fields its path names, then closes."""

    # The values of the Content-Length fields (one header line each) and the body sent.
    # Not named responses, which BaseHTTPRequestHandler uses for the status messages.
    sent: dict[str, tuple[list[str], bytes]] = {
        "/joined-whole": (["5, 5"], b"abcde"),
        "/joined-short": (["5, 5"], b"abc"),
        "/repeated-short": (["5", "5"], b"abc"),
        "/joined-conflicting": (["3, 5"], b"abcde"),
        "/repeated-conflicting": (["3", "5"], b"abcde"),
        "/not-a-length": (["abc"], b"abc"),
    }

    def do_GET(self) -> None:
        lengths, body = self.sent[self.path]
        self.send_response(200)
        for length in lengths:
            self.send_header("Content-Length", length)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        return None


@contextmanager
def _local_server(
    handler: type[http.server.BaseHTTPRequestHandler], monkeypatch: pytest.MonkeyPatch
) -> Iterator[str]:
    """Serve *handler* on a local port, reached without a proxy; yields its base URL."""
    for var in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(var, raising=False)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.fixture
def redirecting_server(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """A local HTTP server that redirects; yields its base URL."""
    with _local_server(_RedirectingHandler, monkeypatch) as url:
        yield url


@pytest.fixture
def trickling_server(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """A local HTTP server that sends bodies a byte at a time; yields its base URL."""
    _TricklingHandler.progress = threading.Semaphore(0)
    with _local_server(_TricklingHandler, monkeypatch) as url:
        yield url


@pytest.fixture
def content_length_server(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """A local HTTP server that sends odd Content-Length fields; yields its base URL."""
    with _local_server(_ContentLengthHandler, monkeypatch) as url:
        yield url


class TestRedirects:
    def _redirect(self, newurl: str) -> urllib.request.Request | None:
        request = urllib.request.Request("https://storage/a")
        return _HttpOnlyRedirectHandler().redirect_request(
            request, io.BytesIO(), 302, "Found", http.client.HTTPMessage(), newurl
        )

    def test_refuses_a_redirect_away_from_http(self):
        # urllib itself follows a redirect to ftp:// (it refuses other schemes earlier).
        with pytest.raises(WeightsDownloadError, match="non-HTTP"):
            self._redirect("ftp://storage/a")

    def test_follows_a_redirect_to_https(self):
        redirected = self._redirect("https://mirror/a")
        assert redirected is not None
        assert redirected.full_url == "https://mirror/a"

    def test_urls_are_opened_with_the_http_only_handler(self):
        with patch("tinker_cookbook.weights._download.urllib.request.build_opener") as build_opener:
            _open_url("https://storage/a")

        build_opener.assert_called_once_with(_HttpOnlyRedirectHandler)
        build_opener.return_value.open.assert_called_once_with("https://storage/a", timeout=60)


class TestLeftoverStaging:
    """Staging directories left by a download that was killed before cleaning up."""

    def _download_one_file(self, out: Path) -> None:
        service_client, _, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))
        with _patched(service_client, {"https://storage/a": b"x"}):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

    # Also as an SMB server set not to keep the case of names lists it (upper case, say).
    @pytest.mark.parametrize("named", [".0123456789abcdef.download", ".0123456789ABCDEF.DOWNLOAD"])
    def test_a_leftover_staging_directory_is_kept_and_named_in_a_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture, named: str
    ):
        (tmp_path / named).mkdir()
        (tmp_path / named / "backup-0").write_bytes(b"original")

        with caplog.at_level(logging.WARNING, logger="tinker_cookbook.weights._download"):
            self._download_one_file(tmp_path)

        assert (tmp_path / named / "backup-0").read_bytes() == b"original"
        assert named in caplog.text
        assert "manifest.json" in caplog.text
        assert f"Trust them only if no other user can write to {tmp_path.resolve()}" in (
            caplog.text
        )
        assert (tmp_path / "a.bin").read_bytes() == b"x"

    def test_no_warning_without_leftovers(self, tmp_path: Path, caplog: pytest.LogCaptureFixture):
        (tmp_path / ".cache.download").mkdir()

        with caplog.at_level(logging.WARNING, logger="tinker_cookbook.weights._download"):
            self._download_one_file(tmp_path)
            self._download_one_file(tmp_path)

        assert caplog.text == ""
        assert sorted(p.name for p in tmp_path.iterdir()) == [".cache.download", "a.bin"]


class TestIsLink:
    def test_symlinks_and_junctions_are_links_and_directories_are_not(self):
        directory = MagicMock(st_mode=stat.S_IFDIR | 0o755, st_reparse_tag=0)
        symlink = MagicMock(st_mode=stat.S_IFLNK | 0o777, st_reparse_tag=0)
        junction = MagicMock(st_mode=stat.S_IFDIR | 0o755, st_reparse_tag=0xA0000003)
        assert not _is_link(directory)
        assert _is_link(symlink)
        assert _is_link(junction)
        assert not _is_link(os.stat(".", follow_symlinks=False))


class TestContentLength:
    @pytest.mark.parametrize(
        ("fields", "expected"),
        [
            (["5"], 5),
            (["0"], 0),
            (None, None),
            # One length repeated, in a list or in fields of its own (RFC 9110, 8.6).
            (["5, 5"], 5),
            (["5,5", " 5 "], 5),
            (["5", "05"], 5),
        ],
    )
    def test_parses_one_length_given_once_or_repeated(
        self, fields: list[str] | None, expected: int | None
    ):
        assert _content_length(fields) == expected

    @pytest.mark.parametrize(
        "fields",
        [["3, 5"], ["3", "5"], ["abc"], ["-1"], ["+5"], ["1_0"], ["5,"], [""]],
    )
    def test_refuses_lengths_that_differ_and_text_that_is_not_a_length(self, fields: list[str]):
        with pytest.raises(ValueError):
            _content_length(fields)

    def test_refuses_more_digits_than_int_reads(self):
        # int refuses more digits than sys.get_int_max_str_digits(), a limit that
        # PYTHONINTMAXSTRDIGITS=0 lifts, so the default one is set for the test.
        limit = sys.get_int_max_str_digits()
        sys.set_int_max_str_digits(4300)
        try:
            with pytest.raises(ValueError):
                _content_length(["1" * 5000])
        finally:
            sys.set_int_max_str_digits(limit)


class TestContentLengthOverHTTP:
    """Content-Length fields that http.client ignores (a list) or reads only the first of."""

    @pytest.mark.parametrize("path", ["/joined-short", "/repeated-short"])
    def test_a_short_body_with_a_repeated_length_is_incomplete(
        self, content_length_server: str, tmp_path: Path, path: str
    ):
        with _Dir.open(tmp_path) as directory:
            with pytest.raises(WeightsDownloadError, match=r"incomplete \(3 of 5 bytes\)"):
                _download_file(f"{content_length_server}{path}", directory, "staged", "a.bin")

    def test_a_whole_body_with_a_joined_length_is_kept(
        self, content_length_server: str, tmp_path: Path
    ):
        with _Dir.open(tmp_path) as directory:
            _download_file(f"{content_length_server}/joined-whole", directory, "staged", "a.bin")

        assert (tmp_path / "staged").read_bytes() == b"abcde"

    @pytest.mark.parametrize(
        "path", ["/joined-conflicting", "/repeated-conflicting", "/not-a-length"]
    )
    def test_a_length_that_is_not_one_length_fails(
        self, content_length_server: str, tmp_path: Path, path: str
    ):
        with _Dir.open(tmp_path) as directory:
            with pytest.raises(WeightsDownloadError, match="malformed Content-Length"):
                _download_file(f"{content_length_server}{path}", directory, "staged", "a.bin")


class TestRedirectsOverHTTP:
    def test_a_redirect_to_ftp_is_refused(self, redirecting_server: str, tmp_path: Path):
        with _Dir.open(tmp_path) as directory:
            with pytest.raises(WeightsDownloadError, match="redirect to a non-HTTP URL"):
                _download_file(f"{redirecting_server}/to-ftp", directory, "staged", "a.bin")

        assert list(tmp_path.iterdir()) == []

    def test_a_redirect_to_http_is_followed(self, redirecting_server: str, tmp_path: Path):
        with _Dir.open(tmp_path) as directory:
            _download_file(f"{redirecting_server}/to-http", directory, "staged", "a.bin")

        assert (tmp_path / "staged").read_bytes() == b"weights"


class TestSlowBodiesOverHTTP:
    @pytest.mark.parametrize("framing", ["content-length", "chunked"])
    def test_progress_is_reported_as_the_body_arrives(
        self, trickling_server: str, tmp_path: Path, framing: str
    ):
        # Each byte is sent only once the one before is reported, so a read that waits
        # for a whole chunk before returning never gets the rest of the body.
        with _Dir.open(tmp_path) as directory:
            _download_file(
                f"{trickling_server}/{framing}",
                directory,
                "staged",
                "a.bin",
                on_progress=_TricklingHandler.progress.release,
            )

        assert (tmp_path / "staged").read_bytes() == b"abcd"


# Move-phase bookkeeping when lookups that would tell what a failed rename did fail too.


def _originals_in_staging(root: Path) -> dict[str, bytes]:
    found: dict[str, bytes] = {}
    for staging in root.iterdir():
        if _is_staging_name(staging.name):
            for entry in staging.iterdir():
                if entry.name.startswith("backup-"):
                    found[entry.name] = entry.read_bytes()
    return found


@pytest.mark.parametrize("lookups", ["fail", "are interrupted"])
def test_a_lost_reply_moving_aside_then_failed_lookups_does_not_hide_the_original(
    tmp_path: Path, file_ops_mode: bool, lookups: str, caplog: pytest.LogCaptureFixture
) -> None:
    # The rename that moves a.json's original aside takes effect but reports a failure
    # (a lost reply: the share dropped), and the lookups that would tell where the
    # original went fail too (the share is still down), or the download is interrupted
    # in the first of them. With descriptors, those are the lookup in staging and the
    # lookup of a.json; with paths, the lookup of a.json. The original is put back (the
    # rollback, once the lookups work again, finds it in staging), and where the lookups
    # fail rather than being interrupted, the error says the files were restored.
    (tmp_path / "a.json").write_bytes(b"old-a")
    urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
    service_client, _, _ = _clients(_urls_response(urls))
    real_move, real_lstat = _Dir.move, _Dir.lstat
    events: list[str] = []
    failing = {"backup-0", "a.json"} if file_ops_mode else {"a.json"}

    def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
        real_move(self, name, dst, dst_name)
        if dst_name == "backup-0" and not events:
            events.append("moved aside, reply lost")
            raise OSError(errno.EIO, os.strerror(errno.EIO))

    def lstat(self: _Dir, name: str) -> os.stat_result | None:
        if events and events[0] == "moved aside, reply lost" and name in failing:
            failing.discard(name)
            events.append(f"lookup of {name}")
            if lookups == "are interrupted":
                failing.clear()
                raise KeyboardInterrupt
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real_lstat(self, name)

    bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
    message = ""
    with (
        _patched(service_client, bodies),
        patch.object(_Dir, "move", move),
        patch.object(_Dir, "lstat", lstat),
        caplog.at_level(logging.WARNING, logger=_download.__name__),
    ):
        try:
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))
        except WeightsDownloadError as e:
            assert lookups == "fail"
            message = str(e)
        except KeyboardInterrupt:
            assert lookups == "are interrupted"

    assert events[0] == "moved aside, reply lost" and len(events) >= 2, events
    # Once the lookups work again, the rollback finds the original in staging and puts
    # it back.
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {"a.json": b"old-a"}, (
        f"original in staging {_originals_in_staging(tmp_path)}, "
        f"message={message!r}, logs={caplog.text!r}"
    )
    if lookups == "fail":
        assert message.endswith("Files already there were restored."), message


def test_a_lost_reply_moving_aside_with_enoent_then_a_failed_lookup_of_the_name_goes_on(
    tmp_path: Path, file_ops_mode: bool
) -> None:
    # The rename that moves a.json's original aside takes effect but reports ENOENT (a
    # retried rename), and the lookup of a.json that would tell fails (with
    # descriptors, so does the lookup in staging first). After ENOENT the download
    # goes on: staging's entry under the backup name looks like the original, so it is
    # taken for it, and the download ends as any other, replacing it.
    (tmp_path / "a.json").write_bytes(b"old-a")
    urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
    service_client, _, _ = _clients(_urls_response(urls))
    real_move, real_lstat = _Dir.move, _Dir.lstat
    events: list[str] = []
    failing = {"backup-0", "a.json"} if file_ops_mode else {"a.json"}

    def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
        real_move(self, name, dst, dst_name)
        if dst_name == "backup-0" and not events:
            events.append("moved aside, ENOENT")
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT))

    def lstat(self: _Dir, name: str) -> os.stat_result | None:
        if events and name in failing:
            failing.discard(name)
            events.append(f"lookup of {name} failed")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real_lstat(self, name)

    bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
    with (
        _patched(service_client, bodies),
        patch.object(_Dir, "move", move),
        patch.object(_Dir, "lstat", lstat),
    ):
        download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

    assert events == ["moved aside, ENOENT"] + ["lookup of backup-0 failed"] * file_ops_mode + [
        "lookup of a.json failed"
    ]
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {
        "a.json": b"new-a",
        "b.json": b"new-b",
    }


@pytest.mark.parametrize("again", ["interrupted", "failed"])
def test_an_interrupt_twice_where_no_file_was_is_not_said_to_hide_an_original(
    tmp_path: Path, file_ops_mode: bool, again: str, caplog: pytest.LogCaptureFixture
) -> None:
    # b.json has no original. The download is interrupted as its (absent) entry is to
    # be moved aside, and staging's lookup for it is interrupted again, or fails:
    # nothing is said about an original of b.json, which never existed.
    (tmp_path / "a.json").write_bytes(b"old-a")
    urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
    service_client, _, _ = _clients(_urls_response(urls))
    real_move, real_lstat = _Dir.move, _Dir.lstat
    events: list[str] = []

    def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
        if name == "b.json" and dst_name == "backup-1":
            events.append("interrupted")
            raise KeyboardInterrupt
        real_move(self, name, dst, dst_name)

    def lstat(self: _Dir, name: str) -> os.stat_result | None:
        if name == "backup-1" and events == ["interrupted"]:
            events.append(f"lookup {again}")
            if again == "failed":
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            raise KeyboardInterrupt
        return real_lstat(self, name)

    bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
    with (
        _patched(service_client, bodies),
        patch.object(_Dir, "move", move),
        patch.object(_Dir, "lstat", lstat),
        caplog.at_level(logging.WARNING, logger=_download.__name__),
        pytest.raises(KeyboardInterrupt),
    ):
        download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

    assert events == ["interrupted", f"lookup {again}"]
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {"a.json": b"old-a"}
    assert "originals of b.json" not in caplog.text, caplog.text


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc")
@pytest.mark.parametrize("moved", ["interrupted", "reply lost"])
@pytest.mark.parametrize("listing", ["fails", "is interrupted"])
@pytest.mark.parametrize("as_undone", ["lists it", "fails"])
def test_a_renumbered_file_moved_in_as_staging_cannot_be_listed_is_not_left_unsaid(
    tmp_path: Path,
    file_ops_mode: bool,
    listing: str,
    moved: str,
    as_undone: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # FAT on Windows numbers a file by its directory and its place in it. The move of
    # adapter.bin in takes effect, and the download is interrupted as it returns, or
    # the move reports a failure (a lost reply; with descriptors, the listing of
    # staging that would tell then fails); the listing that would tell (the file there
    # does not have the staged file's number) fails, or is interrupted (which ends the
    # download). Elsewhere, a file under another number would be another process's.
    # The rollback lists staging again: if it can, adapter.bin, gone from staging, is
    # the new file, and removed; if it cannot either, adapter.bin is left as it is, but
    # named.
    real_stat, real_fstat = os.stat, os.fstat

    def fat(found: os.stat_result, parent: int, name: str) -> os.stat_result:
        if not stat.S_ISREG(found.st_mode):
            return found
        fields = list(found)
        fields[1] = zlib.crc32(f"{parent}/{name}".encode()) + 2**40  # st_ino
        return _restat(fields, found)

    def fake_stat(path: Any, *, dir_fd: int | None = None, **kwargs: Any) -> os.stat_result:
        found = real_stat(path, dir_fd=dir_fd, **kwargs)
        if dir_fd is not None:
            return fat(found, real_fstat(dir_fd).st_ino, os.fsdecode(path))
        where = Path(os.fsdecode(path))
        return fat(found, real_stat(where.parent).st_ino, where.name)

    def fake_fstat(fd: int) -> os.stat_result:
        where = Path(os.readlink(f"/proc/self/fd/{fd}"))
        return fat(real_fstat(fd), real_stat(where.parent).st_ino, where.name)

    (tmp_path / "config.json").write_bytes(b"old config")
    urls = {"adapter.bin": "https://storage/a", "config.json": "https://storage/b"}
    service_client, _, _ = _clients(_urls_response(urls))
    real_move, real_listdir = _Dir.move, _Dir.listdir
    events: list[str] = []

    def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
        real_move(self, name, dst, dst_name)
        if dst_name == "adapter.bin":
            events.append(f"moved in, {moved}")
            if moved == "interrupted":
                raise KeyboardInterrupt
            raise OSError(errno.EIO, os.strerror(errno.EIO))

    def listdir(self: _Dir) -> list[str]:
        if events and events[0].startswith("moved in") and _is_staging_name(self.path.name):
            if not events[-1].startswith("listing"):
                if moved == "reply lost" and file_ops_mode and len(events) == 1:
                    events.append("first listing failed")
                    raise OSError(errno.EIO, os.strerror(errno.EIO))
                events.append(f"listing {listing}")
                if listing == "fails":
                    raise OSError(errno.EIO, os.strerror(errno.EIO))
                raise KeyboardInterrupt
            if as_undone == "fails" and events[-1] == f"listing {listing}":
                events.append("listing fails again")
                raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real_listdir(self)

    bodies = {"https://storage/a": b"new", "https://storage/b": b"new config"}
    with (
        _patched(service_client, bodies),
        patch.object(os, "stat", fake_stat),
        patch.object(os, "fstat", fake_fstat),
        patch.object(_Dir, "move", move),
        patch.object(_Dir, "listdir", listdir),
        caplog.at_level(logging.WARNING, logger=_download.__name__),
    ):
        try:
            download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))
        except KeyboardInterrupt:
            said = caplog.text
            assert moved == "interrupted" or listing == "is interrupted", said
        except WeightsDownloadError as e:
            said = str(e)
            assert moved == "reply lost" and listing == "fails", said
        else:
            pytest.fail("the download did not fail")

    assert events == [f"moved in, {moved}"] + ["first listing failed"] * (
        moved == "reply lost" and file_ops_mode
    ) + [f"listing {listing}"] + ["listing fails again"] * (as_undone == "fails")
    if as_undone == "lists it":
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {
            "config.json": b"old config"
        }
        assert "adapter.bin" not in said, said
        return
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {
        "adapter.bin": b"new",
        "config.json": b"old config",
    }
    assert "these destinations may hold the new files" in said, said
    assert said.rstrip().endswith("): adapter.bin."), said


def test_an_original_moved_back_that_staging_cannot_show_is_not_said_to_be_kept_there(
    tmp_path: Path, file_ops_mode: bool
) -> None:
    # Moving b.json in fails, so the move is undone: a.json's original is moved back,
    # and that rename takes effect but reports a failure (a lost reply). Nothing tells
    # that it took effect (with descriptors, the listing of staging fails too), and the
    # lookup of backup-0 as the error is written fails. The error does not say that
    # a.json's original is kept in staging, where it is not.
    (tmp_path / "a.json").write_bytes(b"old-a")
    urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
    service_client, _, _ = _clients(_urls_response(urls))
    real_move, real_lstat, real_listdir = _Dir.move, _Dir.lstat, _Dir.listdir
    events: list[str] = []

    def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
        if dst_name == "b.json":
            events.append("moving b.json in failed")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        real_move(self, name, dst, dst_name)
        if name == "backup-0" and events == ["moving b.json in failed"]:
            events.append("moved back, reply lost")
            raise OSError(errno.EIO, os.strerror(errno.EIO))

    def lstat(self: _Dir, name: str) -> os.stat_result | None:
        if (
            name == "backup-0"
            and events
            and events[-1]
            in (
                "moved back, reply lost",
                "listing failed",
            )
        ):
            events.append("lookup of backup-0 failed")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real_lstat(self, name)

    def listdir(self: _Dir) -> list[str]:
        if events and events[-1] == "moved back, reply lost":
            events.append("listing failed")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real_listdir(self)

    bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
    with (
        _patched(service_client, bodies),
        patch.object(_Dir, "move", move),
        patch.object(_Dir, "lstat", lstat),
        patch.object(_Dir, "listdir", listdir),
        pytest.raises(WeightsDownloadError) as raised,
    ):
        download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

    assert events[:2] == ["moving b.json in failed", "moved back, reply lost"], events
    assert events[-1] == "lookup of backup-0 failed", events
    assert (tmp_path / "a.json").read_bytes() == b"old-a"
    assert "backup-0" not in _originals_in_staging(tmp_path)
    assert "the originals are kept in" not in str(raised.value), str(raised.value)
    assert "a.json" in str(raised.value), str(raised.value)


@pytest.mark.parametrize("error", [errno.EIO, errno.ENOENT], ids=["EIO", "ENOENT"])
def test_a_share_that_goes_down_as_an_original_is_moved_aside_is_not_said_restored(
    tmp_path: Path, file_ops_mode: bool, error: int
) -> None:
    # The share drops as a.json's original is moved aside (the rename takes effect,
    # its reply is lost, or a retry of it reports ENOENT) and stays down for the next
    # operations, so every lookup that would tell where the original went fails: the
    # error does not say the files were restored while a.json is missing, and names it.
    (tmp_path / "a.json").write_bytes(b"old-a")
    urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
    service_client, _, _ = _clients(_urls_response(urls))
    methods = ("move", "lstat", "listdir", "unlink", "_rmdir", "_unlink_closed", "create_file")
    real = {m: getattr(_Dir, m) for m in methods}
    failed: list[str] = []

    def down(method: str) -> Callable[..., Any]:
        def call(self: _Dir, *args: Any) -> Any:
            if method == "move" and args[2] == "backup-0" and not failed:
                real[method](self, *args)
                failed.append("move aside, reply lost")
                raise OSError(error, "the reply was lost")
            if failed:
                failed.append(method)
                raise OSError(errno.EIO, "the share is down")
            return real[method](self, *args)

        return call

    bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
    with (
        _patched(service_client, bodies),
        patch.object(_Dir, "move", down("move")),
        patch.object(_Dir, "lstat", down("lstat")),
        patch.object(_Dir, "listdir", down("listdir")),
        patch.object(_Dir, "unlink", down("unlink")),
        patch.object(_Dir, "_rmdir", down("_rmdir")),
        patch.object(_Dir, "_unlink_closed", down("_unlink_closed")),
        patch.object(_Dir, "create_file", down("create_file")),
        pytest.raises(WeightsDownloadError) as raised,
    ):
        download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

    assert failed[0] == "move aside, reply lost" and len(failed) > 1, failed
    assert not (tmp_path / "a.json").exists()
    assert _originals_in_staging(tmp_path) == {"backup-0": b"old-a"}
    message = str(raised.value)
    # The rename's error, not that of a lookup after it, is the one reported (after
    # ENOENT the download goes on, and the next operation's is), and the original,
    # which staging could not be looked in for, is not said to be gone from it.
    assert ("the reply was lost" in message) is (error != errno.ENOENT), message
    assert "were restored" not in message, message
    assert "may be kept in" in message and "a.json as backup-0" in message, message


def test_a_failed_move_aside_as_another_process_takes_the_original_is_not_said_restored(
    tmp_path: Path, file_ops_mode: bool
) -> None:
    # The rename that would move a.json's original aside fails (EIO) without taking
    # effect, as another process takes a.json away; with descriptors, the lookup in
    # staging that would tell fails. The name no longer finds the original, and staging,
    # looked in again, does not hold it either: where it went could not be told, which
    # the error says, rather than that the files were restored.
    (tmp_path / "a.json").write_bytes(b"old-a")
    urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
    service_client, _, _ = _clients(_urls_response(urls))
    real_move, real_lstat = _Dir.move, _Dir.lstat
    events: list[str] = []

    def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
        if dst_name == "backup-0":
            (self.path / name).unlink()
            events.append("failed")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        real_move(self, name, dst, dst_name)

    def lstat(self: _Dir, name: str) -> os.stat_result | None:
        if name == "backup-0" and events == ["failed"] and file_ops_mode:
            events.append("lookup failed")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real_lstat(self, name)

    bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
    with (
        _patched(service_client, bodies),
        patch.object(_Dir, "move", move),
        patch.object(_Dir, "lstat", lstat),
        pytest.raises(WeightsDownloadError) as raised,
    ):
        download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

    message = str(raised.value)
    assert events == ["failed"] + ["lookup failed"] * file_ops_mode
    assert "were restored" not in message, message
    assert "the originals of a.json are not in" in message, message
    assert "could not be told" in message, message
    assert not (tmp_path / "a.json").exists()


@pytest.mark.parametrize("as_undone", ["lists it", "fails"])
def test_a_failed_move_in_whose_lookup_fails_does_not_remove_another_downloads_file(
    tmp_path: Path, file_ops_mode: bool, as_undone: str
) -> None:
    # As in TestExternalWeights.test_a_failed_move_in_is_not_taken_for_one_where_another_
    # download_moved_a_file_alike: the rename moving a.json in fails without taking
    # effect, as another download of the checkpoint (one that does not take turns) has
    # just moved its own a.json in, alike under another number; with descriptors,
    # staging cannot be listed then. Here a.json cannot be looked up just after the
    # failed move either (the share hiccups). The rollback, which lists staging again,
    # does not remove the other download's a.json; if staging cannot be listed then
    # either, it names a.json.
    urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
    service_client, _, _ = _clients(_urls_response(urls))
    real_move, real_listdir, real_lstat = _Dir.move, _Dir.listdir, _Dir.lstat
    events: list[str] = []
    unlisted = [int(file_ops_mode), int(as_undone == "fails")]

    def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
        if name == "file-0":
            staged = os.lstat(self.path / name)
            theirs = tmp_path / "a.json"
            theirs.write_bytes(b"new-a")
            os.utime(theirs, ns=(staged.st_atime_ns, staged.st_mtime_ns))
            events.append("failed")
            raise PermissionError(errno.EACCES, "In use by another process")
        real_move(self, name, dst, dst_name)

    def listdir(self: _Dir) -> list[str]:
        when = int("lookup failed" in events)
        if events and unlisted[when] and _is_staging_name(self.path.name):
            unlisted[when] -= 1
            events.append("not listed")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real_listdir(self)

    def lstat(self: _Dir, name: str) -> os.stat_result | None:
        if name == "a.json" and events and "lookup failed" not in events:
            events.append("lookup failed")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real_lstat(self, name)

    bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
    with (
        _patched(service_client, bodies),
        patch.object(_Dir, "move", move),
        patch.object(_Dir, "listdir", listdir),
        patch.object(_Dir, "lstat", lstat),
        pytest.raises(WeightsDownloadError) as raised,
    ):
        download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

    assert events == (
        ["failed"]
        + ["not listed"] * file_ops_mode
        + ["lookup failed"]
        + ["not listed"] * (as_undone == "fails")
    )
    assert unlisted == [0, 0]
    assert [p.name for p in tmp_path.iterdir()] == ["a.json"]
    assert (tmp_path / "a.json").read_bytes() == b"new-a"
    message = str(raised.value)
    if as_undone == "fails":
        assert "looked like them under other numbers" in message, message
        assert message.endswith(": a.json."), message
    else:
        assert message.endswith("Files already there were restored."), message


@pytest.mark.parametrize(
    ("listed_later", "with_original"),
    [(False, False), (True, False), (True, True)],
    ids=["never-listed", "listed-later", "replacing"],
)
def test_a_failed_move_in_whose_destination_cannot_be_looked_up_is_not_said_left(
    tmp_path: Path, file_ops_mode: bool, listed_later: bool, with_original: bool
) -> None:
    # The rename moving a.json in fails without taking effect; with descriptors, staging
    # cannot be listed then; and a.json cannot be looked up, just after the move or by
    # the rollback. Nothing is there: the message does not say a new file could not be
    # removed from it, nor that what was there looked like one. If staging can be
    # listed by the rollback, it still holds the staged file, which tells the move did
    # not take effect: a.json is not named at all. Unless an original was moved aside
    # from a.json: it cannot be moved back to a destination that cannot be looked up,
    # so it is named as kept in staging, not said to be restored.
    if with_original:
        (tmp_path / "a.json").write_bytes(b"old-a")
    urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
    service_client, _, _ = _clients(_urls_response(urls))
    real_move, real_listdir, real_lstat = _Dir.move, _Dir.listdir, _Dir.lstat
    events: list[str] = []

    def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
        if name == "file-0":
            events.append("failed")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        real_move(self, name, dst, dst_name)

    def listdir(self: _Dir) -> list[str]:
        if _is_staging_name(self.path.name) and (
            events == ["failed"]
            or (not listed_later and events[-1:] == ["lookup failed"] and len(events) > 2)
        ):
            events.append("not listed")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real_listdir(self)

    def lstat(self: _Dir, name: str) -> os.stat_result | None:
        if name == "a.json" and events:
            events.append("lookup failed")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real_lstat(self, name)

    bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
    with (
        _patched(service_client, bodies),
        patch.object(_Dir, "move", move),
        patch.object(_Dir, "listdir", listdir),
        patch.object(_Dir, "lstat", lstat),
        pytest.raises(WeightsDownloadError) as raised,
    ):
        download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

    assert events == (
        ["failed"]
        + ["not listed"] * file_ops_mode
        + ["lookup failed"] * 2
        + ["not listed"] * (not listed_later)
    )
    message = str(raised.value)
    assert "could not be removed" not in message, message
    assert "looked like them" not in message, message
    if with_original:
        (staging,) = tmp_path.glob(".*.download")
        assert list(tmp_path.iterdir()) == [staging]
        assert (staging / "backup-0").read_bytes() == b"old-a"
        assert message.endswith(
            f"kept in {staging} (manifest.json there lists them): a.json as backup-0" + _TO_FINISH
        ), message
        return
    assert list(tmp_path.iterdir()) == []
    if listed_later:
        assert message.endswith("Files already there were restored."), message
    else:
        assert message.endswith("and they could not be looked up): a.json."), message


@pytest.mark.parametrize("number", ["kept", "renumbered"])
@pytest.mark.parametrize("with_original", [False, True], ids=["new", "replacing"])
def test_a_move_in_whose_lookup_fails_is_undone_once_staging_no_longer_holds_it(
    tmp_path: Path, file_ops_mode: bool, with_original: bool, number: str
) -> None:
    # The rename moving a.json in takes effect but reports a failure (a lost reply),
    # and neither staging (with descriptors) nor a.json can be looked up just after it.
    # The rollback finds a.json under the staged file's number, or under another (as
    # FAT gives a file that moves) with staging no longer holding the staged file: the
    # move is undone.
    if with_original:
        (tmp_path / "a.json").write_bytes(b"old-a")
    urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
    service_client, _, _ = _clients(_urls_response(urls))
    real_move, real_listdir, real_lstat = _Dir.move, _Dir.listdir, _Dir.lstat
    events: list[str] = []

    def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
        real_move(self, name, dst, dst_name)
        if name == "file-0":
            events.append("moved in, reply lost")
            raise OSError(errno.EIO, os.strerror(errno.EIO))

    def listdir(self: _Dir) -> list[str]:
        if events == ["moved in, reply lost"] and _is_staging_name(self.path.name):
            events.append("not listed")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real_listdir(self)

    def lstat(self: _Dir, name: str) -> os.stat_result | None:
        if name == "a.json" and events and "lookup failed" not in events:
            events.append("lookup failed")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        found = real_lstat(self, name)
        if number == "renumbered" and name == "a.json" and events and found is not None:
            fields = list(found)
            fields[1] = found.st_ino + 2**40  # st_ino
            return _restat(fields, found)
        return found

    bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
    with (
        _patched(service_client, bodies),
        patch.object(_Dir, "move", move),
        patch.object(_Dir, "listdir", listdir),
        patch.object(_Dir, "lstat", lstat),
        pytest.raises(WeightsDownloadError, match="Files already there were restored"),
    ):
        download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

    assert events == ["moved in, reply lost"] + ["not listed"] * file_ops_mode + ["lookup failed"]
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == (
        {"a.json": b"old-a"} if with_original else {}
    )


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc")
def test_an_interrupted_rollback_names_a_destination_that_may_hold_the_new_file(
    tmp_path: Path, file_ops_mode: bool, caplog: pytest.LogCaptureFixture
) -> None:
    # As in test_a_renumbered_file_moved_in_as_staging_cannot_be_listed_is_not_left_
    # unsaid (FAT: the move of adapter.bin in takes effect and gives it a new number,
    # the download is interrupted as it returns, staging cannot be listed), and the
    # download is interrupted again as the rollback looks adapter.bin up: the warning
    # names adapter.bin, which holds the new file.
    real_stat, real_fstat = os.stat, os.fstat

    def fat(found: os.stat_result, parent: int, name: str) -> os.stat_result:
        if not stat.S_ISREG(found.st_mode):
            return found
        fields = list(found)
        fields[1] = zlib.crc32(f"{parent}/{name}".encode()) + 2**40  # st_ino
        return _restat(fields, found)

    def fake_stat(path: Any, *, dir_fd: int | None = None, **kwargs: Any) -> os.stat_result:
        found = real_stat(path, dir_fd=dir_fd, **kwargs)
        if dir_fd is not None:
            return fat(found, real_fstat(dir_fd).st_ino, os.fsdecode(path))
        where = Path(os.fsdecode(path))
        return fat(found, real_stat(where.parent).st_ino, where.name)

    def fake_fstat(fd: int) -> os.stat_result:
        where = Path(os.readlink(f"/proc/self/fd/{fd}"))
        return fat(real_fstat(fd), real_stat(where.parent).st_ino, where.name)

    (tmp_path / "config.json").write_bytes(b"old config")
    urls = {"adapter.bin": "https://storage/a", "config.json": "https://storage/b"}
    service_client, _, _ = _clients(_urls_response(urls))
    real_move, real_listdir, real_lstat = _Dir.move, _Dir.listdir, _Dir.lstat
    events: list[str] = []

    def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
        real_move(self, name, dst, dst_name)
        if dst_name == "adapter.bin":
            events.append("moved in, interrupted")
            raise KeyboardInterrupt

    def listdir(self: _Dir) -> list[str]:
        if events == ["moved in, interrupted"] and _is_staging_name(self.path.name):
            events.append("not listed")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real_listdir(self)

    def lstat(self: _Dir, name: str) -> os.stat_result | None:
        if name == "adapter.bin" and events == ["moved in, interrupted", "not listed"]:
            events.append("interrupted again")
            raise KeyboardInterrupt
        return real_lstat(self, name)

    bodies = {"https://storage/a": b"new", "https://storage/b": b"new config"}
    with (
        _patched(service_client, bodies),
        patch.object(os, "stat", fake_stat),
        patch.object(os, "fstat", fake_fstat),
        patch.object(_Dir, "move", move),
        patch.object(_Dir, "listdir", listdir),
        patch.object(_Dir, "lstat", lstat),
        caplog.at_level(logging.WARNING, logger=_download.__name__),
        pytest.raises(KeyboardInterrupt),
    ):
        download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

    assert events == ["moved in, interrupted", "not listed", "interrupted again"]
    assert (tmp_path / "adapter.bin").read_bytes() == b"new"
    assert "may still be there (adapter.bin)" in caplog.text, caplog.text


def test_a_retried_rename_aside_that_staging_cannot_show_is_not_said_restored(
    tmp_path: Path, file_ops_mode: bool, caplog: pytest.LogCaptureFixture
) -> None:
    # The rename moving a.json's original aside takes effect but reports ENOENT (a
    # rename retried after its reply was lost), a.json is found gone, and backup-0
    # cannot be looked up in staging; then the next lookup of a.json fails. The
    # original, in staging, is put back, or named: the error does not say the files
    # were restored while a.json is missing.
    (tmp_path / "a.json").write_bytes(b"old-a")
    urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
    service_client, _, _ = _clients(_urls_response(urls))
    real_move, real_lstat = _Dir.move, _Dir.lstat
    events: list[str] = []
    lookups_of_a = [0]

    def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
        real_move(self, name, dst, dst_name)
        if dst_name == "backup-0" and not events:
            events.append("moved aside, ENOENT")
            raise FileNotFoundError(errno.ENOENT, "retried rename")

    def lstat(self: _Dir, name: str) -> os.stat_result | None:
        if events and "a.json failed" not in events:
            if name == "backup-0":
                events.append("backup-0 failed")
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            if name == "a.json":
                lookups_of_a[0] += 1
                if lookups_of_a[0] == 2:
                    events.append("a.json failed")
                    raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real_lstat(self, name)

    bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
    with (
        _patched(service_client, bodies),
        patch.object(_Dir, "move", move),
        patch.object(_Dir, "lstat", lstat),
        caplog.at_level(logging.WARNING, logger=_download.__name__),
        pytest.raises(WeightsDownloadError) as raised,
    ):
        download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

    assert events == ["moved aside, ENOENT"] + ["backup-0 failed"] * (1 + file_ops_mode) + [
        "a.json failed"
    ]
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {"a.json": b"old-a"}
    assert str(raised.value).endswith("Files already there were restored."), raised.value


def test_an_interrupted_rollback_names_a_destination_a_move_in_may_have_reached(
    tmp_path: Path, file_ops_mode: bool, caplog: pytest.LogCaptureFixture
) -> None:
    # As test_an_interrupted_rollback_names_a_destination_that_may_hold_the_new_file,
    # without /proc: the rename moving a.json in takes effect but reports a failure (a
    # lost reply); with descriptors, staging cannot be listed then, and a.json cannot
    # be looked up after it. The download is interrupted as the rollback looks a.json
    # up: the warning names a.json, which holds the new file.
    urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
    service_client, _, _ = _clients(_urls_response(urls))
    real_move, real_listdir, real_lstat = _Dir.move, _Dir.listdir, _Dir.lstat
    events: list[str] = []

    def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
        real_move(self, name, dst, dst_name)
        if name == "file-0":
            events.append("moved in, reply lost")
            raise OSError(errno.EIO, os.strerror(errno.EIO))

    def listdir(self: _Dir) -> list[str]:
        if events == ["moved in, reply lost"] and _is_staging_name(self.path.name):
            events.append("not listed")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real_listdir(self)

    def lstat(self: _Dir, name: str) -> os.stat_result | None:
        if name == "a.json" and events:
            if "lookup failed" not in events:
                events.append("lookup failed")
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            events.append("interrupted")
            raise KeyboardInterrupt
        return real_lstat(self, name)

    bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
    with (
        _patched(service_client, bodies),
        patch.object(_Dir, "move", move),
        patch.object(_Dir, "listdir", listdir),
        patch.object(_Dir, "lstat", lstat),
        caplog.at_level(logging.WARNING, logger=_download.__name__),
        pytest.raises(KeyboardInterrupt),
    ):
        download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

    assert events == (
        ["moved in, reply lost"] + ["not listed"] * file_ops_mode + ["lookup failed", "interrupted"]
    )
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {"a.json": b"new-a"}
    assert "may still be there (a.json)" in caplog.text, caplog.text


def test_an_interrupted_rollback_names_a_renumbered_file_found_moved_in(
    tmp_path: Path, file_ops_mode: bool, caplog: pytest.LogCaptureFixture
) -> None:
    # The rename moving a.json in takes effect, gives it a new number (as FAT does) and
    # reports a failure (a lost reply); with descriptors, staging cannot be listed then,
    # and a.json cannot be looked up after it. The rollback finds a.json under the new
    # number and staging no longer holding the staged file: it is the new file. The
    # download is interrupted as it is removed: the warning names a.json, which may still
    # hold it.
    urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
    service_client, _, _ = _clients(_urls_response(urls))
    real_move, real_listdir, real_lstat, real_unlink = (
        _Dir.move,
        _Dir.listdir,
        _Dir.lstat,
        _Dir.unlink,
    )
    events: list[str] = []

    def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
        real_move(self, name, dst, dst_name)
        if name == "file-0":
            events.append("moved in, reply lost")
            raise OSError(errno.EIO, os.strerror(errno.EIO))

    def listdir(self: _Dir) -> list[str]:
        if events == ["moved in, reply lost"] and _is_staging_name(self.path.name):
            events.append("not listed")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real_listdir(self)

    def lstat(self: _Dir, name: str) -> os.stat_result | None:
        if name == "a.json" and events and "lookup failed" not in events:
            events.append("lookup failed")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        found = real_lstat(self, name)
        if name == "a.json" and events and found is not None:
            fields = list(found)
            fields[1] = found.st_ino + 2**40  # st_ino
            return _restat(fields, found)
        return found

    def unlink(self: _Dir, name: str) -> None:
        if name == "a.json" and events:
            events.append("interrupted")
            raise KeyboardInterrupt
        real_unlink(self, name)

    bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
    with (
        _patched(service_client, bodies),
        patch.object(_Dir, "move", move),
        patch.object(_Dir, "listdir", listdir),
        patch.object(_Dir, "lstat", lstat),
        patch.object(_Dir, "unlink", unlink),
        caplog.at_level(logging.WARNING, logger=_download.__name__),
        pytest.raises(KeyboardInterrupt),
    ):
        download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

    assert events == (
        ["moved in, reply lost"] + ["not listed"] * file_ops_mode + ["lookup failed", "interrupted"]
    )
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {"a.json": b"new-a"}
    assert "may still be there (a.json)" in caplog.text, caplog.text


@pytest.mark.parametrize("then", ["cannot be removed", "original was gone", "changed since"])
def test_a_move_in_whose_lookup_fails_found_under_its_number_is_taken_for_the_new_file(
    tmp_path: Path, file_ops_mode: bool, then: str
) -> None:
    # The rename moving a.json in takes effect but reports a failure (a lost reply), and
    # nothing tells it then (with descriptors, staging cannot be listed; a.json cannot be
    # looked up). The rollback finds a.json under the staged file's number: the file this
    # download moved in, whatever it looks like. It cannot be removed, or is left in place
    # of an original another download had moved aside first, or has been written into
    # since: the error says so, not that what is there looked like the new file under
    # another number, nor that the files were restored.
    if then == "original was gone":
        (tmp_path / "a.json").write_bytes(b"old-a")
    urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
    service_client, _, _ = _clients(_urls_response(urls))
    real_move, real_listdir, real_lstat, real_unlink = (
        _Dir.move,
        _Dir.listdir,
        _Dir.lstat,
        _Dir.unlink,
    )
    events: list[str] = []

    def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
        if dst_name == "backup-0" and then == "original was gone":
            (tmp_path / "a.json").unlink()
            events.append("original gone")
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT))
        real_move(self, name, dst, dst_name)
        if name == "file-0":
            events.append("moved in, reply lost")
            raise OSError(errno.EIO, "lost reply")

    def listdir(self: _Dir) -> list[str]:
        if events[-1:] == ["moved in, reply lost"] and _is_staging_name(self.path.name):
            events.append("not listed")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real_listdir(self)

    def lstat(self: _Dir, name: str) -> os.stat_result | None:
        if name == "a.json" and events[-1:] in (["moved in, reply lost"], ["not listed"]):
            events.append("lookup failed")
            if then == "changed since":
                with open(tmp_path / "a.json", "ab") as f:
                    f.write(b" and more")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real_lstat(self, name)

    def unlink(self: _Dir, name: str) -> None:
        if name == "a.json" and then == "cannot be removed":
            events.append("not removed")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        real_unlink(self, name)

    bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
    with (
        _patched(service_client, bodies),
        patch.object(_Dir, "move", move),
        patch.object(_Dir, "listdir", listdir),
        patch.object(_Dir, "lstat", lstat),
        patch.object(_Dir, "unlink", unlink),
        pytest.raises(WeightsDownloadError) as raised,
    ):
        download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

    assert events == (
        ["original gone"] * (then == "original was gone")
        + ["moved in, reply lost"]
        + ["not listed"] * file_ops_mode
        + ["lookup failed"]
        + ["not removed"] * (then == "cannot be removed")
    )
    expected = b"new-a and more" if then == "changed since" else b"new-a"
    assert (tmp_path / "a.json").read_bytes() == expected
    message = str(raised.value)
    assert "under other numbers" not in message, message
    assert "were restored" not in message, message
    if then == "cannot be removed":
        assert message.endswith("these new files could not be removed: a.json."), message
    elif then == "original was gone":
        assert "in place of originals that were gone" in message, message
    else:
        assert "now hold files that do not look like them" in message, message


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc")
@pytest.mark.parametrize("there", ["the new file", "a directory", "another user's file"])
def test_a_renumbered_file_whose_staged_copy_could_not_be_looked_up_is_left_in_place(
    tmp_path: Path, file_ops_mode: bool, there: str
) -> None:
    # With descriptors, the staged file cannot be looked up just before it is moved in
    # (the share hiccups). The rename moving adapter.bin in takes effect, reports a
    # failure (a lost reply), and gives the file a new number (as sshfs does with a name
    # it did not see renamed; FAT here): staging, listed afresh, no longer holds it, and
    # adapter.bin is a regular file owned as staging is, so the move took effect. But
    # what adapter.bin holds is not known to be the new file (another process of the
    # same user may have put its own there since), so it is left in place, and named.
    # A directory put there instead, or another user's file, is not taken for it.
    if not file_ops_mode:
        pytest.skip("with paths, the move is refused when the staged copy is not found")
    real_stat, real_fstat = os.stat, os.fstat

    def fat(found: os.stat_result, parent: int, name: str) -> os.stat_result:
        if not stat.S_ISREG(found.st_mode):
            return found
        fields = list(found)
        fields[1] = zlib.crc32(f"{parent}/{name}".encode()) + 2**40  # st_ino
        return _restat(fields, found)

    def fake_stat(path: Any, *, dir_fd: int | None = None, **kwargs: Any) -> os.stat_result:
        found = real_stat(path, dir_fd=dir_fd, **kwargs)
        if dir_fd is not None:
            return fat(found, real_fstat(dir_fd).st_ino, os.fsdecode(path))
        where = Path(os.fsdecode(path))
        return fat(found, real_stat(where.parent).st_ino, where.name)

    def fake_fstat(fd: int) -> os.stat_result:
        where = Path(os.readlink(f"/proc/self/fd/{fd}"))
        return fat(real_fstat(fd), real_stat(where.parent).st_ino, where.name)

    (tmp_path / "config.json").write_bytes(b"old config")
    urls = {"adapter.bin": "https://storage/a", "config.json": "https://storage/b"}
    service_client, _, _ = _clients(_urls_response(urls))
    real_move, real_lstat, real_move_all = _Dir.move, _Dir.lstat, _download._move_all
    events: list[str] = []
    moving = [False]

    def move_all(*args: Any, **kwargs: Any) -> None:
        moving[0] = True
        real_move_all(*args, **kwargs)

    def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
        if dst_name == "adapter.bin" and there != "the new file":
            real_move(self, name, self, "elsewhere")
            if there == "a directory":
                (tmp_path / "adapter.bin").mkdir()
            else:
                (tmp_path / "adapter.bin").write_bytes(b"theirs")
            events.append(f"moved elsewhere, {there} put there")
            raise OSError(errno.EIO, "lost reply")
        real_move(self, name, dst, dst_name)
        if dst_name == "adapter.bin":
            events.append("moved in, reply lost")
            raise OSError(errno.EIO, "lost reply")

    def lstat(self: _Dir, name: str) -> os.stat_result | None:
        if name == "file-0" and moving[0] and not events:
            events.append("staged copy not found")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        found = real_lstat(self, name)
        if name == "adapter.bin" and there == "another user's file" and found is not None:
            fields = list(found)
            fields[4] = found.st_uid + 1  # st_uid
            return _restat(fields, found)
        return found

    bodies = {"https://storage/a": b"new", "https://storage/b": b"new config"}
    with (
        _patched(service_client, bodies),
        patch.object(os, "stat", fake_stat),
        patch.object(os, "fstat", fake_fstat),
        patch.object(_Dir, "move", move),
        patch.object(_Dir, "lstat", lstat),
        patch.object(_download, "_move_all", move_all),
        pytest.raises(WeightsDownloadError) as raised,
    ):
        download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

    if there != "the new file":
        assert events == ["staged copy not found", f"moved elsewhere, {there} put there"]
        if there == "a directory":
            assert (tmp_path / "adapter.bin").is_dir()
        else:
            assert (tmp_path / "adapter.bin").read_bytes() == b"theirs"
        assert str(raised.value).endswith("Files already there were restored."), raised.value
        return
    assert events == ["staged copy not found", "moved in, reply lost"]
    left = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert left == {"adapter.bin": b"new", "config.json": b"old config"}, raised.value
    assert str(raised.value).endswith("left as they are: adapter.bin."), raised.value


@pytest.mark.parametrize(
    "there", ["another owner's file", "a directory", "the new file, owners squashed"]
)
def test_a_move_in_whose_staged_copy_could_not_be_looked_up_goes_by_staging_s_owner(
    tmp_path: Path, file_ops_mode: bool, there: str
) -> None:
    # With descriptors, the staged file cannot be looked up just before it is moved in
    # (the share hiccups). The rename moving a.json in takes effect and reports a
    # failure (a lost reply): staging, listed afresh, no longer holds it. What a.json
    # holds is taken for the new file only if it is a regular file owned as staging is.
    # Another user's file put there at once is left alone, as is a directory (owned as
    # staging is) put there instead of the moved file; where the server gives every file
    # one owner (NFS with root_squash), the new file, given a new number, is owned as
    # staging is, though not by this process's user, so the move took effect. Under
    # another number, it is not known to be the new file: it is left in place, and named.
    if not file_ops_mode:
        pytest.skip("with paths, the move is refused when the staged copy is not found")
    squashed = there == "the new file, owners squashed"
    directory = there == "a directory"
    owner = 65534 if squashed else 4242
    urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
    service_client, _, _ = _clients(_urls_response(urls))
    real_move, real_lstat, real_move_all = _Dir.move, _Dir.lstat, _download._move_all
    real_fstat = os.fstat
    events: list[str] = []
    moving = [False]
    staging_ids: list[tuple[int, int]] = []
    theirs = tmp_path.with_name(f"{tmp_path.name}-theirs")

    def owned(found: os.stat_result, *, renumbered: bool = False) -> os.stat_result:
        fields = list(found)
        fields[1] += 2**40 * renumbered  # st_ino
        fields[4] = owner  # st_uid
        return _restat(fields, found)

    def fstat(fd: int) -> os.stat_result:
        found = real_fstat(fd)
        return owned(found) if squashed and (found.st_dev, found.st_ino) in staging_ids else found

    def move_all(*args: Any, **kwargs: Any) -> None:
        moving[0] = True
        real_move_all(*args, **kwargs)

    def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
        if name == "file-0":
            assert self._fd is not None
            staging_ids.append((real_fstat(self._fd).st_dev, real_fstat(self._fd).st_ino))
            theirs.write_bytes(b"theirs")
            if directory:
                real_move(self, name, self, "elsewhere")
                (tmp_path / "a.json").mkdir()
                events.append("moved in, reply lost")
                raise OSError(errno.EIO, "lost reply")
        real_move(self, name, dst, dst_name)
        if name == "file-0":
            if not squashed:
                os.replace(theirs, tmp_path / "a.json")
            events.append("moved in, reply lost")
            raise OSError(errno.EIO, "lost reply")

    def lstat(self: _Dir, name: str) -> os.stat_result | None:
        if name == "file-0" and moving[0] and not events and not staging_ids:
            events.append("staged copy not found")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        found = real_lstat(self, name)
        if name == "a.json" and "moved in, reply lost" in events and found and not directory:
            return owned(found, renumbered=squashed)
        return found

    bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
    with (
        _patched(service_client, bodies),
        patch.object(os, "fstat", fstat),
        patch.object(_Dir, "move", move),
        patch.object(_Dir, "lstat", lstat),
        patch.object(_download, "_move_all", move_all),
        pytest.raises(WeightsDownloadError) as raised,
    ):
        download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))
    theirs.unlink(missing_ok=True)

    assert events == ["staged copy not found", "moved in, reply lost"]
    if directory:
        assert (tmp_path / "a.json").is_dir(), raised.value
    else:
        left = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
        assert left == {"a.json": b"new-a" if squashed else b"theirs"}, raised.value
    message = str(raised.value)
    assert "lost reply" in message, message
    if squashed:
        assert message.endswith("left as they are: a.json."), message
    else:
        assert message.endswith("Files already there were restored."), message


def test_a_told_failed_move_in_keeps_its_error_when_the_lookup_after_it_fails(
    tmp_path: Path, file_ops_mode: bool
) -> None:
    # The rename moving a.json in fails without taking effect (a.json is in use); with
    # descriptors, staging, listed afresh, still holds the staged file, which tells the
    # failure apart from one that took effect. Every lookup of a.json after it fails
    # (the share hiccups): the move's error, not the lookup's, is the one reported, and
    # a.json, known not to have been moved into, is not named. With paths, nothing tells
    # the failure apart until the rollback lists staging, which still holds the staged
    # file: a.json is not named either.
    urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
    service_client, _, _ = _clients(_urls_response(urls))
    real_move, real_lstat = _Dir.move, _Dir.lstat
    events: list[str] = []

    def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
        if name == "file-0":
            events.append("failed")
            raise PermissionError(errno.EACCES, "In use by another process")
        real_move(self, name, dst, dst_name)

    def lstat(self: _Dir, name: str) -> os.stat_result | None:
        if name == "a.json" and events:
            events.append("lookup failed")
            raise OSError(errno.EIO, "the share hiccups")
        return real_lstat(self, name)

    bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
    with (
        _patched(service_client, bodies),
        patch.object(_Dir, "move", move),
        patch.object(_Dir, "lstat", lstat),
        pytest.raises(WeightsDownloadError) as raised,
    ):
        download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

    message = str(raised.value)
    assert "In use by another process" in message and "hiccups" not in message, message
    assert list(tmp_path.iterdir()) == []
    assert events == ["failed", "lookup failed"] + ["lookup failed"] * (not file_ops_mode)
    assert message.endswith("Files already there were restored."), message


def test_an_unlike_file_put_where_a_move_in_may_have_taken_effect_is_left_alone(
    tmp_path: Path, file_ops_mode: bool
) -> None:
    # The rename moving a.json in takes effect but reports a failure (a lost reply);
    # with descriptors, staging cannot be listed then, and a.json cannot be looked up
    # after it. Meanwhile another process puts its own a.json there, unlike the new
    # file (made before the new file is replaced, so that it cannot get its number).
    # Staging no longer holds the staged file, but what is there does not look like
    # it: it is another process's, and left alone.
    urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
    service_client, _, _ = _clients(_urls_response(urls))
    real_move, real_listdir, real_lstat = _Dir.move, _Dir.listdir, _Dir.lstat
    events: list[str] = []
    theirs = tmp_path.with_name(f"{tmp_path.name}-theirs")

    def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
        if name == "file-0":
            theirs.write_bytes(b"theirs, not alike")
        real_move(self, name, dst, dst_name)
        if name == "file-0":
            events.append("moved in, reply lost")
            raise OSError(errno.EIO, "lost reply")

    def listdir(self: _Dir) -> list[str]:
        if events == ["moved in, reply lost"] and _is_staging_name(self.path.name):
            events.append("not listed")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real_listdir(self)

    def lstat(self: _Dir, name: str) -> os.stat_result | None:
        if name == "a.json" and events and "lookup failed" not in events:
            events.append("lookup failed")
            (tmp_path / "theirs").write_bytes(b"theirs, not alike")
            os.replace(tmp_path / "theirs", tmp_path / "a.json")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real_lstat(self, name)

    bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
    with (
        _patched(service_client, bodies),
        patch.object(_Dir, "move", move),
        patch.object(_Dir, "listdir", listdir),
        patch.object(_Dir, "lstat", lstat),
        pytest.raises(WeightsDownloadError) as raised,
    ):
        download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

    assert events == ["moved in, reply lost"] + ["not listed"] * file_ops_mode + ["lookup failed"]
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {"a.json": b"theirs, not alike"}
    message = str(raised.value)
    assert "lost reply" in message, message
    assert message.endswith("Files already there were restored."), message


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc")
def test_an_interrupt_once_a_renumbered_move_in_is_recorded_names_it_if_not_removed(
    tmp_path: Path, file_ops_mode: bool, caplog: pytest.LogCaptureFixture
) -> None:
    # FAT gives adapter.bin a new number as it moves in. The download is interrupted
    # once the move is recorded, before it is done with, and adapter.bin cannot be
    # looked up then. The rollback finds it, the file this download moved in, but
    # cannot remove it: the warning says so, not that what is there only looked like
    # the new file under another number.
    real_stat, real_fstat = os.stat, os.fstat

    def fat(found: os.stat_result, parent: int, name: str) -> os.stat_result:
        if not stat.S_ISREG(found.st_mode):
            return found
        fields = list(found)
        fields[1] = zlib.crc32(f"{parent}/{name}".encode()) + 2**40  # st_ino
        return _restat(fields, found)

    def fake_stat(path: Any, *, dir_fd: int | None = None, **kwargs: Any) -> os.stat_result:
        found = real_stat(path, dir_fd=dir_fd, **kwargs)
        if dir_fd is not None:
            return fat(found, real_fstat(dir_fd).st_ino, os.fsdecode(path))
        where = Path(os.fsdecode(path))
        return fat(found, real_stat(where.parent).st_ino, where.name)

    def fake_fstat(fd: int) -> os.stat_result:
        where = Path(os.readlink(f"/proc/self/fd/{fd}"))
        return fat(real_fstat(fd), real_stat(where.parent).st_ino, where.name)

    urls = {"adapter.bin": "https://storage/a", "config.json": "https://storage/b"}
    service_client, _, _ = _clients(_urls_response(urls))
    real_move, real_lstat, real_unlink = _Dir.move, _Dir.lstat, _Dir.unlink
    real_as_read = _download._as_read
    events: list[str] = []

    def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
        real_move(self, name, dst, dst_name)
        if dst_name == "adapter.bin":
            events.append("moved in")

    def as_read(name: str) -> str:
        if events == ["moved in"] and name == "adapter.bin":
            events.append("interrupted")
            raise KeyboardInterrupt
        return real_as_read(name)

    def lstat(self: _Dir, name: str) -> os.stat_result | None:
        if name == "adapter.bin" and events == ["moved in", "interrupted"]:
            events.append("lookup failed")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real_lstat(self, name)

    def unlink(self: _Dir, name: str) -> None:
        if name == "adapter.bin" and events:
            events.append("not removed")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        real_unlink(self, name)

    bodies = {"https://storage/a": b"new", "https://storage/b": b"new config"}
    with (
        _patched(service_client, bodies),
        patch.object(os, "stat", fake_stat),
        patch.object(os, "fstat", fake_fstat),
        patch.object(_Dir, "move", move),
        patch.object(_Dir, "lstat", lstat),
        patch.object(_Dir, "unlink", unlink),
        patch.object(_download, "_as_read", as_read),
        caplog.at_level(logging.WARNING, logger=_download.__name__),
        pytest.raises(KeyboardInterrupt),
    ):
        download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

    assert events == ["moved in", "interrupted", "lookup failed", "not removed"]
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {"adapter.bin": b"new"}
    assert "these new files could not be removed: adapter.bin" in caplog.text, caplog.text
    assert "under other numbers" not in caplog.text, caplog.text


@pytest.mark.parametrize("original", [False, True], ids=["no-original", "original"])
def test_a_same_owners_file_put_in_place_of_a_move_in_whose_staged_copy_was_not_found_is_kept(
    tmp_path: Path, file_ops_mode: bool, original: bool
) -> None:
    # With descriptors, the staged file cannot be looked up just before it is moved in
    # (the share hiccups). The rename moving a.json in takes effect and reports a
    # failure (a lost reply), and at once another process of the same user puts its
    # own file at a.json: staging, listed afresh, no longer holds the staged file, and
    # a.json is a regular file owned as staging is. Nothing tells it from the new file
    # given a new number, so it is not taken for the new file: the rollback neither
    # removes it nor moves the original back over it. It is named, and the original, if
    # any, kept in staging.
    if not file_ops_mode:
        pytest.skip("with paths, the move is refused when the staged copy is not found")
    if original:
        (tmp_path / "a.json").write_bytes(b"old")
    urls = {"a.json": "https://storage/a", "b.json": "https://storage/b"}
    service_client, _, _ = _clients(_urls_response(urls))
    real_move, real_lstat, real_move_all = _Dir.move, _Dir.lstat, _download._move_all
    events: list[str] = []
    moving = [False]
    theirs = tmp_path.with_name(f"{tmp_path.name}-theirs")

    def move_all(*args: Any, **kwargs: Any) -> None:
        moving[0] = True
        real_move_all(*args, **kwargs)

    def move(self: _Dir, name: str, dst: _Dir, dst_name: str) -> None:
        real_move(self, name, dst, dst_name)
        if name == "file-0":
            theirs.write_bytes(b"their own file")
            os.replace(theirs, tmp_path / "a.json")
            events.append("moved in, replaced, reply lost")
            raise OSError(errno.EIO, "lost reply")

    def lstat(self: _Dir, name: str) -> os.stat_result | None:
        if name == "file-0" and moving[0] and not events:
            events.append("staged copy not found")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real_lstat(self, name)

    bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
    with (
        _patched(service_client, bodies),
        patch.object(_Dir, "move", move),
        patch.object(_Dir, "lstat", lstat),
        patch.object(_download, "_move_all", move_all),
        pytest.raises(WeightsDownloadError) as raised,
    ):
        download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

    assert events == ["staged copy not found", "moved in, replaced, reply lost"]
    message = str(raised.value)
    assert (tmp_path / "a.json").read_bytes() == b"their own file", message
    assert not (tmp_path / "b.json").exists(), message
    if original:
        (staging,) = [p for p in tmp_path.iterdir() if p.name != "a.json"]
        assert (staging / "backup-0").read_bytes() == b"old", message
        assert "a.json as backup-0" in message, message
    else:
        assert message.endswith("left as they are: a.json."), message


@pytest.mark.parametrize(
    ("platform", "version", "ignores"),
    [
        ("win32", (3, 11, 9), True),
        ("win32", (3, 11, 10), False),
        ("win32", (3, 12, 0), True),
        ("win32", (3, 12, 3), True),
        ("win32", (3, 12, 4), False),
        ("win32", (3, 13, 0), False),
        ("linux", (3, 11, 0), False),
        ("darwin", (3, 12, 0), False),
    ],
)
def test_mkdir_ignores_a_private_mode_on_windows_before_python_3_11_10_and_3_12_4(
    platform: str, version: tuple[int, int, int], ignores: bool
):
    # gh-118486 (CVE-2024-4030) made os.mkdir apply mode 0o700 on Windows.
    assert _download._mkdir_ignores_private_mode(platform, version) == ignores


def test_staging_is_made_private_where_mkdir_ignores_its_mode(tmp_path: Path, file_ops_mode: bool):
    # On Windows before Python 3.11.10 and 3.12.4, os.mkdir(path, 0o700) leaves the
    # staging directory with the entries of output_dir's ACL that directories inherit:
    # one that applies only to what is made in output_dir can let users change the files
    # staged and the originals moved aside, though they cannot change output_dir.
    urls = {"a.json": "https://storage/a", "sub/b.json": "https://storage/b"}
    service_client, _, _ = _clients(_urls_response(urls))
    made_private: list[Path] = []

    def mkdir_private(path: str | Path) -> None:
        made_private.append(Path(path))
        os.mkdir(path, 0o700)

    bodies = {"https://storage/a": b"new-a", "https://storage/b": b"new-b"}
    with (
        _patched(service_client, bodies),
        patch.object(_download, "_mkdir_ignores_private_mode", lambda platform, version: True),
        patch.object(_download, "_mkdir_private_on_windows", mkdir_private),
    ):
        download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

    # Only the staging directory, and only with paths (Windows has no descriptors).
    if file_ops_mode:
        assert made_private == []
    else:
        (made,) = made_private
        assert made.parent == tmp_path and _is_staging_name(made.name)
    assert (tmp_path / "a.json").read_bytes() == b"new-a"
    assert (tmp_path / "sub" / "b.json").read_bytes() == b"new-b"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json", "sub"]


class _FakeWinFunction:
    """A function of a DLL as ctypes gives it, calling *function*."""

    def __init__(self, function: Callable[..., Any]):
        self.function = function
        self.argtypes: Any = None
        self.restype: Any = None

    def __call__(self, *args: Any) -> Any:
        return self.function(*args)


class _FakeWinApi:
    """advapi32 and kernel32 as _mkdir_private_on_windows uses them: directories are made
    with os.mkdir, and the security descriptors asked for are recorded."""

    DESCRIPTOR = 0xD5C

    def __init__(self, failing: str | None):
        self.failing = failing
        self.loaded: list[tuple[str, bool]] = []
        self.converted: list[tuple[str, int]] = []
        self.created: list[tuple[str, int | None]] = []
        self.freed: list[int | None] = []
        self.last_error = 0
        self.ConvertStringSecurityDescriptorToSecurityDescriptorW = _FakeWinFunction(self._convert)
        self.CreateDirectoryW = _FakeWinFunction(self._create)
        self.LocalFree = _FakeWinFunction(self._free)

    def load(self, name: str, use_last_error: bool = False) -> _FakeWinApi:
        self.loaded.append((name, use_last_error))
        return self

    def _convert(self, sddl: str, revision: int, descriptor_p: Any, size_p: Any) -> int:
        self.converted.append((sddl, revision))
        if self.failing == "convert":
            self.last_error = 1336  # ERROR_INVALID_ACL
            return 0
        descriptor_p._obj.value = self.DESCRIPTOR
        return 1

    def _create(self, path: str, attributes_p: Any) -> int:
        attributes = attributes_p._obj
        assert attributes.nLength == ctypes.sizeof(attributes)
        assert not attributes.bInheritHandle
        self.created.append((path, attributes.lpSecurityDescriptor))
        if self.failing == "create":
            self.last_error = 183  # ERROR_ALREADY_EXISTS
            return 0
        os.mkdir(path)
        return 1

    def _free(self, descriptor: Any) -> None:
        self.freed.append(descriptor.value)


@pytest.mark.parametrize("failing", [None, "convert", "create"])
def test_a_private_directory_is_made_on_windows_with_the_acl_python_gives_mode_0o700(
    tmp_path: Path, failing: str | None
):
    api = _FakeWinApi(failing)
    errors = {
        1336: OSError(errno.EINVAL, "The access control list (ACL) structure is invalid"),
        183: FileExistsError(errno.EEXIST, "Cannot create a file when that file already exists"),
    }
    path = tmp_path / "d"
    with (
        patch.object(ctypes, "WinDLL", api.load, create=True),
        patch.object(ctypes, "get_last_error", lambda: api.last_error, create=True),
        patch.object(ctypes, "WinError", errors.__getitem__, create=True),
    ):
        if failing is None:
            _download._mkdir_private_on_windows(path)
        else:
            with pytest.raises(OSError) as raised:
                _download._mkdir_private_on_windows(path)
            assert raised.value is errors[api.last_error]

    assert api.loaded == [("advapi32", True), ("kernel32", True)]
    # Not inherited (P); SYSTEM, Administrators and the owner, for what is made in it too.
    sddl = "D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;OW)"
    assert api.converted == [(sddl, 1)]
    if failing == "convert":
        assert api.created == [] and api.freed == []
        assert not path.exists()
        return
    assert api.created == [(str(path), api.DESCRIPTOR)]
    assert api.freed == [api.DESCRIPTOR]
    assert path.is_dir() == (failing is None)


def _acl_entries(path: Path) -> list[str]:
    """The entries of *path*'s ACL on macOS as `ls -le` shows them, without their numbers."""
    shown = subprocess.run(
        ["ls", "-led", str(path)], check=True, capture_output=True, text=True
    ).stdout
    return re.findall(r"^\s*\d+: (.*)$", shown, re.MULTILINE)


def _add_acl_entry(path: Path, entry: str) -> None:
    """Add *entry*, in the syntax of chmod +a, to the ACL of *path* on macOS."""
    subprocess.run(["chmod", "+a", entry, str(path)], check=True)


@contextmanager
def _descriptor_dir(path: Path) -> Iterator[_Dir]:
    """*path* as a _Dir that holds a descriptor, whether or not the download uses them."""
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    with _Dir(path, fd, _identity(os.fstat(fd))) as directory:
        yield directory


@pytest.mark.skipif(sys.platform != "darwin", reason="uses the C library and ACLs of macOS")
class TestOnMacOS:
    """What the download reads and changes through the C library on macOS, for real: the
    tests above give it a fake that follows kauth_acl_inherit in xnu."""

    def test_the_filesystem_a_directory_is_on_is_told(self, tmp_path: Path):
        with _descriptor_dir(tmp_path) as directory:
            assert directory._fd is not None
            found = _download._macos_statfs(directory._fd)
            assert found is not None
            # The type, where it is mounted and what from, as df tells them.
            names = ctypes.addressof(found) + _download._MacStatFs.f_names.offset
            shown = subprocess.run(
                ["df", str(tmp_path)], check=True, capture_output=True, text=True
            ).stdout.splitlines()[-1]
            assert found.f_names == b"apfs"
            assert ctypes.string_at(names + 16).decode() == shown.split()[-1]
            assert ctypes.string_at(names + 16 + 1024).decode() == shown.split()[0]
            assert found.f_flags & _download._MNT_LOCAL
            assert not _download._server_decides_access(directory._fd)
            assert not _download._owners_made_up(directory._fd)
            assert _download._lookups_fresh(directory._fd)

    def test_the_entries_of_an_acl_that_apply_to_a_directory_are_told(self, tmp_path: Path):
        directory = tmp_path / "d"
        directory.mkdir()
        directory.chmod(0o700)
        assert _acl_entries(directory) == []
        with _descriptor_dir(directory) as opened:
            assert opened._fd is not None
            assert not _download._macos_acl(opened._fd)
            assert not _others_can_change(opened)
            _add_acl_entry(directory, "everyone allow readattr,directory_inherit,only_inherit")
            assert not _download._macos_acl(opened._fd)
            assert not _others_can_change(opened)
            _add_acl_entry(directory, "everyone allow add_file,delete_child,file_inherit")
            assert _download._macos_acl(opened._fd)
            assert _others_can_change(opened)
            assert len(_acl_entries(directory)) == 2  # Only read.
            # Made inherit-only, they no longer apply, and are still given to what is made
            # in it.
            assert _download._macos_acl(opened._fd, inherit_only=True)
            assert not _download._macos_acl(opened._fd)
            assert not _others_can_change(opened)
            entries = _acl_entries(directory)
            assert len(entries) == 2 and all("only_inherit" in e for e in entries), entries
            assert any("file_inherit" in e for e in entries), entries
        (directory / "f").write_bytes(b"")
        # The entry that inherits to files, without its inheritance flags (add_file is
        # write for a file); not the one that inherits to directories only.
        assert _acl_entries(directory / "f") == ["group:everyone inherited allow write"]

    @pytest.mark.parametrize(
        ("flags", "file_gets_it", "file_below_gets_it"),
        [
            ("file_inherit,directory_inherit", True, True),
            ("file_inherit,directory_inherit,limit_inherit", True, False),
            ("file_inherit", True, False),
            ("file_inherit,only_inherit", True, False),
            ("directory_inherit,limit_inherit", False, False),
            ("directory_inherit", False, False),
        ],
    )
    def test_entries_a_file_gets_but_one_in_a_directory_made_there_does_not_are_told(
        self, tmp_path: Path, flags: str, file_gets_it: bool, file_below_gets_it: bool
    ):
        # The kernel decides which entries each new file gets: the refusal before a
        # download (see _macos_acl_not_passed_on) must find just those that a file made
        # in the output dir gets but one made in a directory made there does not.
        out = tmp_path / "out"
        out.mkdir()
        _add_acl_entry(out, f"everyone allow readattr,{flags}")
        (out / "f").write_bytes(b"")
        (out / "d").mkdir()
        (out / "d" / "f").write_bytes(b"")
        assert bool(_acl_entries(out / "f")) == file_gets_it
        assert bool(_acl_entries(out / "d" / "f")) == file_below_gets_it
        with _descriptor_dir(out) as opened:
            assert opened._fd is not None
            not_passed_on = _download._macos_acl_not_passed_on(opened._fd)
        assert not_passed_on == (file_gets_it and not file_below_gets_it)

    def test_an_output_dir_with_an_entry_staging_would_not_pass_on_is_refused(
        self, tmp_path: Path, file_ops_mode: bool
    ):
        if not file_ops_mode:
            pytest.skip("with paths (Windows), ACLs are not looked at")
        out = tmp_path / "out"
        out.mkdir()
        (out / "a.json").write_bytes(b"old-a")
        _add_acl_entry(out, "everyone allow readattr,file_inherit,directory_inherit,limit_inherit")
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        with (
            _patched(service_client, {"https://storage/a": b"new-a"}) as urlopen,
            pytest.raises(WeightsDownloadError, match="Choose an output directory without them"),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(out))
        urlopen.assert_not_called()
        assert (out / "a.json").read_bytes() == b"old-a"
        assert [p.name for p in out.iterdir()] == ["a.json"]

    @pytest.mark.parametrize(
        "entry",
        [
            "everyone allow readattr,file_inherit,directory_inherit",
            "everyone allow list,search,add_file,delete_child,directory_inherit,only_inherit",
            "everyone allow readattr,directory_inherit,limit_inherit",
        ],
        ids=["for-files-too", "for-directories-only", "for-directories-not-passed-on"],
    )
    def test_staged_files_get_the_acl_a_file_made_in_the_output_dir_gets(
        self, tmp_path: Path, file_ops_mode: bool, entry: str
    ):
        # Each entry applies to the staging directory, which inherits it (the last
        # without its inheritance flags): made inherit-only there, it no longer lets
        # others change what is staged, and still gives the files staged the entries a
        # file made in the output dir gets.
        if not file_ops_mode:
            pytest.skip("with paths (Windows), ACLs are not looked at")
        out = tmp_path / "out"
        out.mkdir()
        (out / "a.json").write_bytes(b"old-a")
        _add_acl_entry(out, entry)
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        real_write_manifest = _download._write_manifest
        seen: list[tuple[list[str], bool]] = []

        def write_manifest(staging: _Dir, staged: list[_Staged]) -> None:
            seen.append((_acl_entries(staging.path), _others_can_change(staging)))
            real_write_manifest(staging, staged)

        with (
            _patched(service_client, {"https://storage/a": b"new-a"}),
            patch.object(_download, "_write_manifest", write_manifest),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        ((staging_entries, others_can_change),) = seen
        assert len(staging_entries) == 1 and "only_inherit" in staging_entries[0], seen
        assert not others_can_change
        assert (out / "a.json").read_bytes() == b"new-a"
        assert [p.name for p in out.iterdir()] == ["a.json"]
        (out / "direct.json").write_bytes(b"")
        assert _acl_entries(out / "a.json") == _acl_entries(out / "direct.json")


def _dacl(path: Path) -> str:
    """The DACL of *path* on Windows, in SDDL, its entries in the order they are stored,
    as cacls shows it (as CPython's own test of os.mkdir with mode 0o700 reads it; Get-Acl
    sorts the entries)."""
    shown = subprocess.run(
        ["cacls.exe", str(path), "/s"], check=True, capture_output=True, encoding="oem"
    ).stdout
    # The path, then the DACL in quotes.
    sddl = shown.strip().rsplit(" ", 1)[1].strip('"')
    return sddl[sddl.index("D:") :]


def _let_everyone_change_what_is_made_in(path: Path) -> None:
    """Give Everyone (S-1-1-0) Modify on what is made in the directory *path* on Windows,
    but not on *path* itself (inherit-only)."""
    subprocess.run(
        ["icacls", str(path), "/grant", "*S-1-1-0:(OI)(CI)(IO)(M)"],
        check=True,
        capture_output=True,
    )


@pytest.mark.skipif(sys.platform != "win32", reason="uses the ACLs of Windows")
class TestOnWindows:
    """What the download does to keep its staging directory private on Windows, for
    real: os.mkdir ignores the mode there before Python 3.11.10 and 3.12.4."""

    def test_a_private_directory_is_made_with_the_acl_python_gives_mode_0o700(self, tmp_path: Path):
        out = tmp_path / "out"
        out.mkdir()
        _let_everyone_change_what_is_made_in(out)
        assert "WD" in _dacl(out)  # Everyone, as SDDL names it.
        _download._mkdir_private_on_windows(out / "made")
        made = _dacl(out / "made")
        # Protected (P): its parent's entries are not inherited.
        assert made == "D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;OW)"
        os.mkdir(out / "by-python", 0o700)
        if _download._mkdir_ignores_private_mode(sys.platform, tuple(sys.version_info[:3])):
            assert "WD" in _dacl(out / "by-python")  # Inherited: the mode is ignored.
        else:
            assert _dacl(out / "by-python") == made

    def test_staging_does_not_let_in_whom_output_dir_lets_change_what_is_made_in_it(
        self, tmp_path: Path
    ):
        out = tmp_path / "out"
        out.mkdir()
        (out / "a.json").write_bytes(b"old-a")
        _let_everyone_change_what_is_made_in(out)
        service_client, _, _ = _clients(_urls_response({"a.json": "https://storage/a"}))
        real_write_manifest = _download._write_manifest
        seen: list[str] = []

        def write_manifest(staging: _Dir, staged: list[_Staged]) -> None:
            seen.append(_dacl(staging.path))
            real_write_manifest(staging, staged)

        with (
            _patched(service_client, {"https://storage/a": b"new-a"}),
            patch.object(_download, "_write_manifest", write_manifest),
        ):
            download(tinker_path=EXTERNAL_PATH, output_dir=str(out))

        (staging,) = seen
        assert staging == "D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;OW)"
        assert (out / "a.json").read_bytes() == b"new-a"
        assert [p.name for p in out.iterdir()] == ["a.json"]
        assert "WD" not in _dacl(out / "a.json")
