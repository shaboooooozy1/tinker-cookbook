"""Download checkpoint weights from Tinker storage."""

from __future__ import annotations

import contextlib
import ctypes
import errno
import functools
import http.client
import json
import logging
import os
import re
import secrets
import stat
import sys
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Container, Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePath
from typing import IO, Literal

import tinker

from tinker_cookbook.exceptions import WeightsDownloadError

if sys.platform != "win32":
    import fcntl

logger = logging.getLogger(__name__)

# Lifetime of the temporary external-weights export made to download a training or
# sampler checkpoint (the same value the Tinker CLI uses). The export is deleted as
# soon as the download finishes; the TTL only bounds how long a failed cleanup lingers.
_EXPORT_TTL_SECONDS = 3600
# Signed URLs are fetched again when they are this close to expiring.
_RESIGN_MARGIN = timedelta(minutes=5)
# While a temporary export is being downloaded, its TTL is reset at least this often,
# so a long transfer never outlives it.
_KEEPALIVE_INTERVAL_SECONDS = 600
# The most read from a response at once. read1 allocates this much for every read, even
# one that returns a single TLS record (16 KiB); 1 MiB made reading up to twice as slow.
_CHUNK_SIZE = 1 << 16
_HTTP_SCHEMES = ("https", "http")
# Files are staged in a directory inside the output directory named with a random hex
# token and this suffix. The token comes first: the other names a filesystem may give a
# directory (8.3 short names on FAT and NTFS, mangled names on SMB) either keep the start
# of its name, and so need the token too, or contain ~ (some FAT drivers name it ~1),
# which _PORTABLE_NAME refuses.
_STAGING_SUFFIX = ".download"
_STAGING_NAME = re.compile(r"\.[0-9a-f]{16}" + re.escape(_STAGING_SUFFIX))
_STAGING_SHAPE = f".<16 hex digits>{_STAGING_SUFFIX}"
# The characters a name in a checkpoint may use (POSIX's portable filename characters).
# Others can name other files or directories: ~ in 8.3 short names and SMB's mangled names
# (DOWNLO~1, TCWF25~X.TXT), \ on Windows and SMB, and characters such as the yen sign
# that an SMB server using a legacy character set (Shift JIS, EUC-JP) turns into \.
_PORTABLE_NAME = re.compile(r"[A-Za-z0-9._-]+")
# Names Windows does not keep as they are: it drops a trailing dot, and reads these, with
# or without an extension, as devices. An SMB server lists an entry named so only under a
# mangled name.
_WINDOWS_DEVICE = re.compile(r"(?:con|prn|aux|nul|com[0-9]|lpt[0-9])(?:\..*)?", re.IGNORECASE)
# The inode number a FUSE filesystem that does not number the entries it lists (smbnetfs,
# sshfs) lists each of them with (FUSE_UNKNOWN_INO).
_UNKNOWN_INO = 0xFFFFFFFF
# What _same_entry compares.
_ENTRY_FIELDS = ("st_mode", "st_size", "st_nlink", "st_mtime_ns", "st_ctime_ns")
# What a download puts in its staging directory: staged files and the originals moved
# aside, and a manifest saying which checkpoint file each of them is.
_STAGED_ENTRY = re.compile(r"(?:file|backup)-[0-9]+")
_MANIFEST = "manifest.json"
# How long a download waits for others moving files into the same directory (see
# _one_move_at_a_time) before it moves its own in regardless.
_MOVE_WAIT_SECONDS = 60.0
# st_reparse_tag of a Windows directory junction (stat defines it only on Windows).
_IO_REPARSE_TAG_MOUNT_POINT = 0xA0000003
# Whether files can be written, moved and deleted relative to open directory descriptors
# without following symlinks (Linux, macOS). See _Dir.
_FD_OPS = (
    hasattr(os, "O_NOFOLLOW")
    and hasattr(os, "O_DIRECTORY")
    and {os.open, os.mkdir, os.rename, os.unlink, os.rmdir, os.stat} <= os.supports_dir_fd
    and os.stat in os.supports_follow_symlinks
)
# macOS's acl_type_t of the ACLs it keeps, and the flags of an ACL entry that files and
# directories made in the directory inherit, that what they inherit is not passed on
# further, and that it applies only to what is made in the directory (sys/acl.h).
_ACL_TYPE_EXTENDED = 0x100
_ACL_ENTRY_FILE_INHERIT = 1 << 5
_ACL_ENTRY_DIRECTORY_INHERIT = 1 << 6
_ACL_ENTRY_LIMIT_INHERIT = 1 << 7
_ACL_ENTRY_ONLY_INHERIT = 1 << 8
# The flag of a statfs on macOS for a filesystem stored on this machine (sys/mount.h).
_MNT_LOCAL = 0x1000
# The ACL that os.mkdir gives a directory made with mode 0o700 on Windows from Python
# 3.11.10 and 3.12.4 on (gh-118486), in SDDL: protected from inheriting its parent's
# entries (P), and letting in only SYSTEM, Administrators and its owner (OWNER RIGHTS),
# entries that what is made in it inherits (OICI).
_PRIVATE_DIRECTORY_SDDL = "D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;OW)"


def download(*, tinker_path: str, output_dir: str, base_url: str | None = None) -> str:
    """Download a checkpoint from Tinker storage to local disk.

    External weights checkpoints (``tinker://<run_id>/external_weights/<name>``) are
    downloaded directly. A training or sampler checkpoint is first exported as
    temporary external weights, the same way the ``tinker checkpoint download`` CLI
    does it: this loads the checkpoint into a short training session on its base
    model, downloads the exported files, then deletes the export and closes the
    session.

    Each file is fetched from a signed URL. A file whose path would land outside
    *output_dir*, or reach it through a symlink inside it, is rejected before anything
    is written, as is one whose path has a name with characters other than ASCII
    letters, digits, ``.``, ``_`` and ``-``, a name ending in ``.``, or a Windows device
    name (such as ``con`` or ``aux.json``). So is one whose path reaches an existing
    file or directory by a name that its directory does not list (checked in directories
    the download can list; a name listed only in another case counts if it is listed for
    the same file, or, where the filesystem lists no inode numbers, if it is the only
    one, the name does not have the shape of an 8.3 name, which an SMB server may read
    as another (eight characters at most before the last dot and three at most after it,
    such as ``README.md``), and it finds the only entry there of that mode, size, link
    count and times). Where the filesystem ignores case, names of a checkpoint that
    differ only in case are one name: two files whose paths differ only in case make the
    download fail (the second finds the file it has just moved in for the first), as
    does a directory it is to make beside a file or directory it has just moved in or
    made by a name that differs only in case (it cannot be made). A directory that
    already exists is one under every spelling of its name.

    Files are staged in a hidden ``.<random>.download`` directory inside *output_dir*
    and moved into place only once all of them have downloaded, and all together: if the
    download fails, files already in *output_dir* are left as they were (but for one
    gone when it was to be moved aside, which another download may have moved: the new
    file is left in its place) and the directories it made inside *output_dir* that are
    still empty are removed (not *output_dir* itself), unless it fails on finding an
    entry it did not expect where it moves a file or makes a directory (as when another
    download of the checkpoint moves files in at the same time): then nothing is moved
    back, and *output_dir* can hold new files and old ones. The files it moved in stay,
    and the originals it moved aside stay in the staging directory, all named in the
    error. To finish, download again (once a download succeeds, every file is the new
    one), then delete the staging directory, which also holds the files downloaded; or
    move the originals back by hand, as its ``manifest.json`` says. Replacing files
    therefore needs room for the new checkpoint while the old one is still there, and
    permission to rename entries in each directory that receives a file. Being created
    in the staging directory, the files get the group, mode and ACL (from its default
    ACL) that a file created directly in *output_dir* gets (in a setgid *output_dir*,
    its group), not those a subdirectory with another group, default ACL or (on macOS)
    ACL entries that files inherit would give, and a file that is replaced does not keep
    its own. On macOS, the download is refused where *output_dir*'s ACL has entries that
    files made in it inherit but a directory made in it would not pass on to its files
    (file_inherit without directory_inherit, or limit_inherit), as the files staged would
    not get them. On Windows, the staging directory is made private as os.mkdir makes a
    directory with mode 0o700 from Python 3.11.10 and 3.12.4 on (the download does the
    same on earlier versions, where os.mkdir ignores the mode): its ACL does not inherit
    *output_dir*'s entries and lets in only its owner, SYSTEM and Administrators, and the
    files staged get those entries instead of the ones a file made in *output_dir* gets.
    If the process is killed while files are moved into place, *output_dir* can be left
    with some new files, some original ones and some missing: the originals stay in the
    staging directory, whose ``manifest.json`` says which file each one is, and the next
    download into the same *output_dir* logs a warning naming it (if it can list
    *output_dir*).

    *output_dir* and the directories above it are trusted: a symlink in that path is
    followed. Inside it, the download checks that each directory it writes into is the
    one it saw when it started, and that the entry a file replaces, if any, is listed
    under that name as the files are moved in (as one another download of the checkpoint
    makes is). A directory is listed as the first file that replaces an entry there goes
    in, and again for each later one unless that listing showed the entry under its
    name, with its inode number, the entry's inode number and change time are as they
    were when the download started, that time being earlier than the one the staging
    directory's manifest, written just before the files are moved in, was given (making
    or removing another name for the entry changes its change time, as renaming it does
    on most filesystems, and an entry made later gets one no earlier than the
    manifest's), and the directory is on a filesystem stored on this machine (ext4, XFS,
    Btrfs, tmpfs, F2FS, ZFS, bcachefs or overlayfs on Linux; APFS or HFS+ on macOS).
    Elsewhere it is listed for each: on Windows, where Python gives no change time;
    where a filesystem lists no inode numbers; on a network filesystem, whose client can
    answer a lookup with what it was told a while before (cifs gives what a listing got
    for a second, by default), or a FUSE one, whose kernel module can too; and on any
    other (FAT, exFAT or NTFS, say). So changes another user makes there while it runs
    make it fail rather than write elsewhere or replace a file the name is only another
    name for (unless made in the instant between the last check of the entry a file
    replaces and the move, or, on a filesystem where renaming a file does not change its
    change time, a rename). Overlapping downloads into one *output_dir* move their files
    in one at a time on one machine (not on Windows, nor where *output_dir* cannot be
    read; each waits a minute at most for the others), but can fail when the checkpoint
    has subdirectories, when they run on different machines, or on an SMB share that
    does not keep the case of names, and those of different checkpoints can leave files
    of both. Changes made before it starts, such as renaming one of your subdirectories
    to a name the checkpoint writes into, cannot be told apart from your own layout:
    prefer an *output_dir* only you can write. On a filesystem with fixed modes, where
    the staging directory cannot be made private, the download is refused unless
    everyone who could change it can already rename and replace the entries of
    *output_dir*, and everyone who could enter it can enter each directory in
    *output_dir* that files go into. So it is on macOS where the entries of an ACL that
    the staging directory inherits from *output_dir* (which apply whatever its mode)
    cannot be made inherit-only, applying just to the files made in it, or are left as
    they are because a server decides access (an SMB share whose ACLs the Mac shows):
    only modes being compared, each class of other users whose mode bits let them enter
    *output_dir* must then be let write to it too, and it must not be sticky if anyone
    but its owner can enter it (as with 0700, 0770 or 0777). Nor is it looked at whom
    the ACLs of *output_dir* and the directories in it let in: a user they let search
    *output_dir*, but not a directory files go into, can read the originals moved aside
    from it through the staging directory, as far as each file's own mode (or, on a
    share, its own ACL) lets them; and one they let search *output_dir* but not replace
    its entries, whom an entry the staging directory inherits lets change the staging
    directory, can change the files moved through it into *output_dir*. Where entries of
    the staging directory's ACL apply on an SMB share (or on a filesystem macOS cannot
    tell), the owner *output_dir* shows is not counted among those who can search it
    (the Mac shows the user who mounted the share as the owner unless the server says
    otherwise), so a user who does own it on the server can read those originals too.

    Args:
        tinker_path: Tinker checkpoint path, e.g.
            ``"tinker://<run_id>/sampler_weights/final"``.
        output_dir: Local directory where the checkpoint files will be written.
        base_url: Custom Tinker service URL. If ``None`` (default), uses
            the default Tinker service endpoint (or ``TINKER_BASE_URL``
            environment variable if set).

    Returns:
        Path to the directory holding the downloaded checkpoint files.

    Raises:
        WeightsDownloadError: If the path is invalid, the service cannot be reached,
            the export or a download fails, the checkpoint lists an unsafe file path,
            a file would replace a directory in *output_dir*, or the files cannot be
            written there.

    Example::

        from tinker_cookbook import weights

        # Download from default Tinker service
        adapter_dir = weights.download(
            tinker_path="tinker://run-id/sampler_weights/final",
            output_dir="./adapter",
        )

        # Download from a custom Tinker deployment
        adapter_dir = weights.download(
            tinker_path="tinker://run-id/sampler_weights/final",
            output_dir="./adapter",
            base_url="https://tinker.my-company.com",
        )
    """
    try:
        parsed = tinker.ParsedCheckpointTinkerPath.from_tinker_path(tinker_path)
    except ValueError as e:
        raise WeightsDownloadError(f"Invalid checkpoint path {tinker_path!r}: {e}") from e

    try:
        service_client = (
            tinker.ServiceClient(base_url=base_url)
            if base_url is not None
            else tinker.ServiceClient()
        )
        rest_client = service_client.create_rest_client()
    except Exception as e:
        raise WeightsDownloadError(
            "Failed to connect to Tinker service. "
            "Ensure TINKER_API_KEY is set and the service is reachable."
        ) from e

    out = Path(output_dir)
    status: Literal["success", "errored"] = "errored"
    try:
        if parsed.checkpoint_type == "external":
            _download_external_weights(rest_client, tinker_path, out)
        else:
            _export_and_download(service_client, rest_client, tinker_path, out)
        status = "success"
    except OSError as e:
        # Creating the output or staging directory, or writing and moving files in it.
        raise WeightsDownloadError(f"Failed to write the checkpoint to {output_dir}: {e}") from e
    finally:
        try:
            service_client.close(status).result()
        except Exception:
            # The files are already written, and an earlier error must not be masked.
            logger.warning("Failed to close the Tinker session used for the download.")

    return output_dir


def _export_and_download(
    service_client: tinker.ServiceClient,
    rest_client: tinker.RestClient,
    tinker_path: str,
    out: Path,
) -> None:
    """Export a training or sampler checkpoint as external weights and download them."""
    try:
        training_client = service_client.create_training_client_from_state(
            tinker_path, user_metadata={"created_by": "tinker_cookbook.weights.download"}
        ).result()
        export_path = (
            training_client.save_weights_external("download", ttl_seconds=_EXPORT_TTL_SECONDS)
            .result()
            .path
        )
    except Exception as e:
        raise WeightsDownloadError(
            f"Failed to export {tinker_path!r} for download ({type(e).__name__}: {e}). "
            "Exporting starts a short training session on the checkpoint's base model: "
            "check that the checkpoint path is valid, the checkpoint has not expired, "
            "and you can start a training session on that model."
        ) from e

    try:
        _download_external_weights(
            rest_client, export_path, out, renew_ttl_seconds=_EXPORT_TTL_SECONDS
        )
    finally:
        try:
            rest_client.delete_checkpoint_from_tinker_path(export_path).result()
        except Exception:
            logger.warning(
                "Failed to delete the temporary export %s; it expires in %d seconds.",
                export_path,
                _EXPORT_TTL_SECONDS,
            )


def _download_external_weights(
    rest_client: tinker.RestClient,
    tinker_path: str,
    out: Path,
    *,
    renew_ttl_seconds: int | None = None,
) -> None:
    """Download every file of an external weights checkpoint into *out*.

    Signed URLs are fetched again when they are about to expire. With
    *renew_ttl_seconds*, the checkpoint's TTL is also reset each time, and at least
    every ``_KEEPALIVE_INTERVAL_SECONDS`` while files stream, so it outlives the
    download; a failed reset only logs a warning. Without it (a user's own
    checkpoint), the TTL is never touched.
    """
    last_renewal = time.monotonic()

    def renew_ttl(ttl_seconds: int) -> None:
        nonlocal last_renewal
        last_renewal = time.monotonic()
        try:
            rest_client.set_checkpoint_ttl_from_tinker_path(tinker_path, ttl_seconds).result()
        except Exception:
            # The export still has the rest of its TTL; the next renewal may succeed.
            logger.warning("Failed to renew the TTL of %s during the download.", tinker_path)

    def sign() -> tinker.types.ExternalWeightsUrlsResponse:
        try:
            response = rest_client.get_external_weights_urls(tinker_path).result()
        except Exception as e:
            raise WeightsDownloadError(
                f"Failed to get download URLs for {tinker_path!r}. "
                "Check that the checkpoint path is valid and the checkpoint has not expired."
            ) from e
        if renew_ttl_seconds is not None:
            renew_ttl(renew_ttl_seconds)
        return response

    def keepalive(ttl_seconds: int) -> None:
        if time.monotonic() - last_renewal >= _KEEPALIVE_INTERVAL_SECONDS:
            renew_ttl(ttl_seconds)

    on_progress = (lambda: keepalive(renew_ttl_seconds)) if renew_ttl_seconds is not None else None

    response = sign()
    if not response.urls:
        raise WeightsDownloadError(f"Checkpoint {tinker_path!r} has no files to download.")

    base = out.resolve()
    destinations, found_dirs, found_files = _check_destinations(base, response.urls)
    # The directories the files go into, in the order they are moved in (see below).
    order = list(dict.fromkeys(rel[:-1] for rel in sorted(destinations.values())))

    # Files are staged and moved into place only once all of them are complete, so a
    # failed download leaves whatever *out* already holds untouched. Staging inside
    # *out* keeps the moves on one filesystem. Every write, move and delete below goes
    # through directory handles that never follow a symlink, and each directory is
    # checked to be the one seen above (see _Dir and _Tree), so a directory swapped
    # while the download runs cannot redirect them.
    base.mkdir(parents=True, exist_ok=True)
    with _Dir.open(base) as root:
        _warn_about_leftover_staging(root)
        # The directories are held open before staging exists, so that an interrupt
        # while they are opened leaves nothing behind.
        with _held_open(root, found_dirs, order) as held:
            staging: _Dir | None = None
            # The directories _Tree opens, so that any an interrupt leaves open are
            # closed below.
            opened: dict[tuple[str, ...], _Dir] = {}
            staged: list[_Staged] = []
            # The names in staging of the originals a failed move could not put back (of
            # all it moved aside, if undoing it was interrupted or the move succeeded).
            kept: list[str] = []
            succeeded = False
            try:
                # Assigned, not entered with a with statement: an interrupt cannot come
                # between its return and the assignment (Python does not check for one
                # there, unless a tracer such as a debugger's runs Python code in
                # between), so from the moment it exists the cleanup below removes it.
                staging = root.new_staging_subdir()
                if _others_can_search(staging):
                    # Before anything is downloaded into it.
                    root._check_searchable_below(staging, found_dirs)
                # In path order, so that files in the same directory are moved together.
                for i, (name, rel) in enumerate(sorted(destinations.items(), key=lambda d: d[1])):
                    if datetime.now(UTC) >= _as_utc(response.expires) - _RESIGN_MARGIN:
                        response = sign()
                    url = response.urls.get(name)
                    if url is None:
                        raise WeightsDownloadError(
                            f"File {name!r} is no longer listed for {tinker_path!r}; "
                            "try downloading again."
                        )
                    file = _Staged(
                        rel,
                        f"file-{i}",
                        f"backup-{i}",
                        existed=rel in found_files,
                        checked=found_files.get(rel),
                    )
                    file.identity = _download_file(
                        url, staging, file.name, name, on_progress=on_progress
                    )
                    staged.append(file)
                _write_manifest(staging, staged)
                _move_into_place(root, staging, staged, found_dirs, held, opened, kept)
                succeeded = True
            finally:
                try:
                    # Closed first: removing staging may need the descriptors they hold.
                    _close_all(opened, held)
                finally:
                    if staging is not None:
                        # Originals that a failed move could not put back stay in staging.
                        try:
                            root.remove_staging(
                                staging,
                                keep_backups=not succeeded,
                                backups=kept,
                            )
                        except OSError:
                            logger.warning(
                                "Failed to remove the staging directory %s.", staging.path
                            )
                        finally:
                            staging.close()


# A directory's listing: the names it lists, each with the inode number it lists it
# with (see _list_numbered), or None if it cannot be listed; and (st_dev, st_ino) of the
# staging directories in it.
_Listing = tuple[dict[str, int | None] | None, set[tuple[int, int]]]


def _check_destinations(
    base: Path, names: Iterable[str]
) -> tuple[
    dict[str, tuple[str, ...]],
    dict[tuple[str, ...], tuple[int, int]],
    dict[tuple[str, ...], tuple[int, int] | None],
]:
    """Map each checkpoint file name to its path parts under *base*, refusing unsafe ones.

    Names are read lexically: a symlink inside *base* is never followed to find where a
    file goes. Everything that would make the download fail once all files are fetched
    is refused here, before any file is fetched. Also returns (st_dev, st_ino) of each
    directory under *base* that a file goes into and that already exists, and the path
    parts of each file that already exists, with what _change_key gives for the entry
    found there, listed under its name.
    """
    destinations: dict[str, tuple[str, ...]] = {}
    listed_as: dict[tuple[str, ...], str] = {}
    for name in names:
        pure = PurePath(name)
        rel = pure.parts
        # A backslash separates names on Windows, and SMB reads it so on any system.
        if not rel or pure.anchor or ".." in rel or "\0" in name or "\\" in name:
            raise WeightsDownloadError(
                f"Unsafe file path {name!r} in checkpoint (path traversal). "
                "The checkpoint may be corrupted or malicious."
            )
        # In any directory: a download into a subdirectory stages there. Spelled as a
        # filesystem may read it (see _as_read).
        if any(_is_staging_name(part) for part in rel):
            raise WeightsDownloadError(
                f"Cannot download {name!r}: names like {_STAGING_SHAPE} are used for "
                "staging. The checkpoint may be corrupted or malicious."
            )
        # Others may name another file or directory. Refused by their characters,
        # whatever the filesystem: it need not report the same inode number for both
        # names (sshfs numbers each name it is given), and the directory a name is in may
        # not be one the download can list (see below for those it can).
        if not all(_PORTABLE_NAME.fullmatch(part) for part in rel):
            raise WeightsDownloadError(
                f"Cannot download {name!r}: names in a checkpoint may only use ASCII "
                "letters, digits, '.', '_' and '-'. Others (such as ~, \\ or ¥) can stand "
                "for other files and directories on some filesystems and SMB servers. The "
                "checkpoint may be corrupted or malicious."
            )
        if any(part.endswith(".") or _WINDOWS_DEVICE.fullmatch(part) for part in rel):
            raise WeightsDownloadError(
                f"Cannot download {name!r}: names in a checkpoint cannot end in '.' or be "
                "a Windows device name (CON, PRN, AUX, NUL, COM0-9 or LPT0-9, with or "
                "without an extension), which Windows and SMB servers read as other names. "
                "The checkpoint may be corrupted or malicious."
            )
        if rel in listed_as:
            raise WeightsDownloadError(
                f"Checkpoint lists {listed_as[rel]!r} and {name!r}, which are the same file. "
                "The checkpoint may be corrupted."
            )
        listed_as[rel] = name
        destinations[name] = rel

    parents = {rel[:depth] for rel in destinations.values() for depth in range(1, len(rel))}
    base_device = base.stat().st_dev if base.is_dir() else None
    found_dirs: dict[tuple[str, ...], tuple[int, int]] = {}
    found_files: dict[tuple[str, ...], tuple[int, int] | None] = {}
    listings: dict[tuple[str, ...], _Listing] = {}

    def listing(rel: tuple[str, ...], *, again: bool = False) -> _Listing:
        if again or rel not in listings:
            directory = base.joinpath(*rel)
            try:
                numbered = _list_numbered(directory)
            except OSError as e:
                if rel not in listings:
                    raise WeightsDownloadError(
                        f"Cannot list {directory} to check the names in it ({e}); try again."
                    ) from e
                numbered = None
            # Listed again, a directory that cannot be listed now keeps what it listed
            # before: only one never listed is taken as one that cannot be.
            if numbered is None and rel in listings:
                return listings[rel]
            staging: set[tuple[int, int]] = set()
            for entry in numbered or ():
                if _is_staging_name(entry):
                    with contextlib.suppress(OSError):
                        entry_stat = directory.joinpath(entry).stat(follow_symlinks=False)
                        staging.add((entry_stat.st_dev, entry_stat.st_ino))
            listings[rel] = (numbered, staging)
        return listings[rel]

    def lists(rel: tuple[str, ...], found: os.stat_result, *, again: bool = False) -> bool:
        """Whether the directory holding the entry *rel* lists it as *found* (see
        _lists_as), or cannot be listed."""
        numbered = listing(rel[:-1], again=again)[0]
        if numbered is None:
            return True
        directory = base.joinpath(*rel[:-1])
        return _lists_as(
            numbered,
            rel[-1],
            found,
            lambda entry: directory.joinpath(entry).stat(follow_symlinks=False),
        )

    def look_up(rel: tuple[str, ...]) -> tuple[os.stat_result | None, bool]:
        """The entry the name *rel* finds (None if none), and whether its directory lists
        it (see lists).

        Listed afresh before an entry is taken not to be listed: it may have been made
        since. And looked up again before each listing: this check comes before
        downloads take turns, and another download of the checkpoint moving its files
        in moves each original aside, then its own file in, so the entry may have gone
        since, or been replaced (which the listing shows).
        """
        path = base.joinpath(*rel)
        found: os.stat_result | None = None
        for attempt in range(3):
            try:
                found = path.stat(follow_symlinks=False)
            except FileNotFoundError:
                return None, True
            if lists(rel, found, again=attempt > 0):
                return found, True
        return found, False

    for name, rel in destinations.items():
        if rel in parents:
            raise WeightsDownloadError(
                f"Checkpoint lists {name!r} both as a file and as a directory. "
                "The checkpoint may be corrupted."
            )
        for depth in range(1, len(rel) + 1):
            path = base.joinpath(*rel[:depth])
            found, listed = look_up(rel[:depth])
            if found is None:
                break
            if not listed:
                # Found, but its directory does not list it by that name: another name
                # for one of the entries there, which a checkpoint must not reach by it
                # (or one a network filesystem's cached listing does not show yet).
                key = _as_read(rel[depth - 1])
                spellings = [e for e in listing(rel[: depth - 1])[0] or () if _as_read(e) == key]
                if spellings:
                    raise WeightsDownloadError(
                        f"Cannot download {name!r}: {path} exists, but its directory does not "
                        f"list it under that name, only as {', '.join(map(repr, spellings))}, "
                        "and does not show that this is the same file or directory (it lists "
                        "another inode number for it, or none, and the name has the shape of "
                        "an 8.3 name, which an SMB server may read as another, or another "
                        "entry there looks the same). If it is, remove it or choose another "
                        f"output directory, or rename it to {rel[depth - 1]!r} where the "
                        "filesystem keeps the case of names (trying again helps only if it "
                        "changed just before, as a network filesystem may show late). If "
                        "not, the name finds another file or directory (an SMB mangled name, "
                        "say), and the checkpoint may be corrupted or malicious."
                    )
                raise WeightsDownloadError(
                    f"Cannot download {name!r}: {path} exists, but its directory does not "
                    "list it under that name. Either it is another name for a file or "
                    "directory there (an 8.3 short name or an SMB mangled name, say), and "
                    "the checkpoint may be corrupted or malicious, or it was made after "
                    "the directory was listed (by another process, or seen late through a "
                    "network filesystem's cache): then try again."
                )
            if depth == len(rel):
                if stat.S_ISDIR(found.st_mode):
                    raise WeightsDownloadError(
                        f"Cannot download {name!r}: {path} is a directory. "
                        "Move it away or choose another output directory."
                    )
                found_files[rel] = _change_key(found)
            elif _is_link(found):
                raise WeightsDownloadError(
                    f"Cannot download {name!r}: {path} is a symlink or junction, and files "
                    "are not written through links inside the output directory. "
                    "Replace it with a directory or choose another output directory."
                )
            elif not stat.S_ISDIR(found.st_mode):
                raise WeightsDownloadError(
                    f"Cannot download {name!r}: {path} is not a directory. "
                    "Move it away or choose another output directory."
                )
            elif base_device is not None and found.st_dev != base_device:
                raise WeightsDownloadError(
                    f"Cannot download {name!r}: {path} is on a different filesystem from "
                    f"{base}, where files are staged before they are moved into place. "
                    "Choose an output directory without mount points inside it."
                )
            elif (found.st_dev, found.st_ino) in listing(rel[: depth - 1])[1]:
                # Any other name the filesystem resolves to a staging directory, where it
                # reports that directory's inode number for it and the directory it is in
                # can be listed. (Such a name needs the staging directory's random digits.)
                raise WeightsDownloadError(
                    f"Cannot download {name!r}: {path} is a staging directory "
                    f"({_STAGING_SHAPE}) under another name. The checkpoint may be "
                    "corrupted or malicious."
                )
            else:
                found_dirs[rel[:depth]] = (found.st_dev, found.st_ino)
    return destinations, found_dirs, found_files


def _lists_as(
    listed: dict[str, int | None],
    name: str,
    found: os.stat_result,
    lstat: Callable[[str], os.stat_result | None],
    own: Container[str] = (),
) -> bool:
    """Whether a directory that lists *listed* (each name with the inode number it lists
    it with) lists the entry it finds by *name*, *found*: under *name*; under a name a
    filesystem may read as *name* (see _as_read), with *found*'s inode number; or, where
    it lists no inode numbers, under the only such name, in another letter case, if
    *name* does not have the shape of an 8.3 name (see _may_be_mangled) and either that
    name finds the only entry listed there that agrees with *found* (see _same_entry),
    or *name* reads as one of *own*. *lstat* stats a listed name without following a
    symlink.

    The last is for a FUSE filesystem that does not number the entries it lists and
    numbers each name it is asked for afresh (smbnetfs): an SMB server set not to keep
    the case of names (preserve case = no) lists them in its own case. Another name for
    an entry there (an SMB mangled name) finds one listed under its own name, which
    agrees with *found* as well, unless the server leaves that one out of its listings
    (hide unwriteable files): it has the shape of an 8.3 name. *own* are the names (as
    read) this download has moved its files to there: under another spelling of one, a
    FUSE filesystem can still show the details of the entry it replaced.
    """
    key = _as_read(name)
    spellings = {entry: number for entry, number in listed.items() if _as_read(entry) == key}
    if name in spellings or (found.st_ino != _UNKNOWN_INO and found.st_ino in spellings.values()):
        return True
    if len(spellings) != 1 or _may_be_mangled(name):
        return False
    ((spelling, number),) = spellings.items()
    if number != _UNKNOWN_INO or not spelling.isascii() or spelling.lower() != name.lower():
        return False
    if key in own:
        return True
    for entry in listed:
        try:
            other = lstat(entry)
        except FileNotFoundError:
            other = None  # Gone since it was listed: like nothing.
        except OSError:
            return False
        if (other is not None and _same_entry(other, found)) != (entry == spelling):
            return False
    return True


def _same_entry(a: os.stat_result, b: os.stat_result) -> bool:
    """Whether *a* and *b* agree on mode, size, link count and times, as two names of one
    file do. Two files can too: filesystems that list no inode numbers (sshfs, smbnetfs)
    may report times in whole seconds, the change time as the modification time, which
    whoever owns a file can set, and one link count for every file."""
    return all(getattr(a, field) == getattr(b, field) for field in _ENTRY_FIELDS)


def _may_be_mangled(name: str) -> bool:
    """Whether *name* has the shape of an 8.3 name, as every name an SMB server makes up
    for another, longer one and reads as that one has (mangling method = hash:
    TRAIN_YE.TXT, NOTES-UH, or TRAINXYE.TXT where the mangling char is a letter): eight
    characters at most before the last dot, and three at most after it."""
    base, dot, extension = name.rpartition(".")
    if not dot:
        base, extension = name, ""
    return 0 < len(base) <= 8 and len(extension) <= 3


def _list_numbered(directory: Path | int) -> dict[str, int | None] | None:
    """The names *directory* lists, each with the inode number it lists it with (None if
    that cannot be had: Windows looks it up, and the entry can be gone by then); None if
    it cannot be listed (reading it is not permitted, or it is gone).

    *directory* is a path, or a descriptor of the directory, which is then listed through
    a new descriptor of its own (as _Dir.listdir does). After any other error (an EIO
    from a network filesystem, say), it is listed once more, and the error raised if it
    fails again.
    """
    for attempt in range(2):
        try:
            if isinstance(directory, int):
                fd = os.open(".", os.O_RDONLY | os.O_DIRECTORY, dir_fd=directory)
                try:
                    return _scan_numbered(fd)
                finally:
                    os.close(fd)
            return _scan_numbered(directory)
        except (PermissionError, FileNotFoundError, NotADirectoryError):
            return None
        except OSError:
            if attempt:
                raise
    raise AssertionError("unreachable")


def _scan_numbered(directory: Path | int) -> dict[str, int | None]:
    numbered: dict[str, int | None] = {}
    with os.scandir(directory) as entries:
        for entry in entries:
            try:
                numbered[entry.name] = entry.inode()
            except OSError:
                numbered[entry.name] = None
    return numbered


def _is_staging_name(name: str) -> bool:
    """Whether *name* is a staging directory's, as a filesystem may read it."""
    return _STAGING_NAME.fullmatch(_as_read(name)) is not None


def _as_read(name: str) -> str:
    """*name* as a filesystem may read it: regardless of case, and as Windows reads it,
    without trailing dots and spaces or an NTFS stream (name::$INDEX_ALLOCATION)."""
    return name.split(":", 1)[0].rstrip(". ").lower()


@contextlib.contextmanager
def _held_open(
    root: _Dir, dirs: Iterable[tuple[str, ...]], order: Sequence[tuple[str, ...]]
) -> Iterator[dict[tuple[str, ...], _Dir]]:
    """Keep the existing directories *dirs* under *root* open until the files are in place.

    A filesystem that numbers a file afresh once it has forgotten it (sshfs, exfat-fuse)
    does not forget one held open. So a directory that sat unused while the files
    downloaded keeps the number it was checked with (see _Tree), which would otherwise
    make it look replaced. Yields the descriptors by path. They are only held, never
    used but to open the ones below them: _Tree takes them over and closes each once it
    has opened and checked that directory itself.

    They are opened in path order, the order the files are moved in (*order* lists the
    directories files go into in that order), and only while _Tree would have room for
    them: at each directory in *order*, for those on the way there and those held that
    it has not reached yet, within _Tree.MAX_OPEN. So it never has to close one before it
    gets there. Each takes a descriptor until then, which leaves fewer for the rest of
    the download. So one that cannot be opened is left out with those below it, and none
    is held if the process runs out of descriptors: holding them is a precaution, not
    worth failing the download for.
    """
    # Where in *order* _Tree reaches each directory: at the first one at or below it.
    # Directories in path order are reached in that order.
    reached: dict[tuple[str, ...], int] = {}
    for i, rel in enumerate(order):
        for depth in range(1, len(rel) + 1):
            reached.setdefault(rel[:depth], i)
    # How many more _Tree has room for at each directory in *order*.
    room = [_Tree.MAX_OPEN - len(rel) for rel in order]
    held: dict[tuple[str, ...], _Dir] = {}
    # The least room left at the directories in *order* before the next one to hold is
    # reached: each held takes room at every directory before it is reached. In path
    # order, _Tree reaches each no sooner than those before, so these are all of the
    # directories before those it reaches, at which none held so far takes room yet.
    least: float = float("inf")
    seen = 0
    try:
        if root._fd is not None:
            for rel in sorted(dirs):
                *above, name = rel
                parent = held.get(tuple(above)) if above else root
                if parent is None:
                    continue
                until = reached[rel]
                least = min([least, *room[seen:until]])
                seen = max(seen, until)
                if len(held) >= _Tree.MAX_OPEN or least < 1:
                    break  # Nor is any after it, which _Tree reaches no sooner.
                try:
                    held[rel] = parent.subdir(name)
                except OSError as e:
                    if e.errno in (errno.EMFILE, errno.ENFILE):
                        _close_all(held)
                        break
                    continue
                least -= 1
        yield held
    finally:
        _close_all(held)


def _close_all(*directories: dict[tuple[str, ...], _Dir]) -> None:
    """Close and forget the directories in each of *directories*, the rest too when
    closing one is interrupted or fails. Each is taken out as it is closed, so that those
    an interrupt between two of them leaves are closed by whoever else holds them."""
    error: BaseException | None = None
    for opened in directories:
        while opened:
            try:
                opened.popitem()[1].close()
            except BaseException as e:
                error = error or e
    if error is not None:
        raise error


def _is_link(found: os.stat_result) -> bool:
    """Whether *found*, from a stat that did not follow links, is a symlink or junction.

    Windows reports a directory junction as a plain directory, but follows it like a
    symlink.
    """
    junction = getattr(found, "st_reparse_tag", 0) == _IO_REPARSE_TAG_MOUNT_POINT
    return stat.S_ISLNK(found.st_mode) or junction


def _warn_about_leftover_staging(root: _Dir) -> None:
    """Point out what look like staging directories that downloads into *root* left.

    Nothing is deleted: one may belong to a download still running, one left by a
    download killed while moving files into place holds the originals it replaced, and
    a name alone does not show that a download made the directory.
    """
    try:
        leftovers = sorted(name for name in root.listdir() if _is_staging_name(name))
    except OSError:
        return
    if leftovers:
        logger.warning(
            "%s holds %s, which look like the staging directories of interrupted "
            "downloads (or of one still running). Check what they hold before deleting "
            "them: files named backup-* are originals that a download replaced, and the "
            "%s there says which file each one is. Trust them only if no other user can "
            "write to %s or to the directory they are in.",
            root.path,
            ", ".join(leftovers),
            _MANIFEST,
            root.path,
        )


def _identity(found: os.stat_result | None) -> tuple[int, int] | None:
    return None if found is None else (found.st_dev, found.st_ino)


# Whether st_ctime is the time an entry last changed, which linking or unlinking it
# sets (POSIX), as renaming it does on most filesystems (see _change_key); on Windows,
# Python gives its creation time instead.
_CTIME_CHANGES = sys.platform != "win32"
# Linux filesystems stored on this machine, by statfs f_type (linux/magic.h): ext2-4,
# XFS, Btrfs, tmpfs, F2FS, ZFS, bcachefs and overlayfs.
_LOCAL_FS_TYPES = frozenset(
    (0xEF53, 0x58465342, 0x9123683E, 0x01021994, 0xF2F52010, 0x2FC12FC1, 0xCA451A4E, 0x794C7630)
)
# macOS filesystems stored on this machine, by statfs f_fstypename, with MNT_LOCAL set.
_LOCAL_FS_NAMES = frozenset((b"apfs", b"hfs"))


def _change_key(found: os.stat_result) -> tuple[int, int] | None:
    """*found*'s inode number and change time: an entry made since (even one given its
    number once it is gone) has a later change time, and so has *found* once another
    name for it is made or removed, or (on most filesystems) once it is renamed; or the
    same, within one tick of a coarse clock (see _move_all). None where st_ctime is not
    a change time."""
    return (found.st_ino, found.st_ctime_ns) if _CTIME_CHANGES else None


def _lookups_fresh(directory: Path | int) -> bool:
    """Whether a lookup in *directory* (a path, or a descriptor) shows what is there now,
    as the kernel keeps it: on a filesystem stored on this machine, as statfs tells (see
    _LOCAL_FS_TYPES and _LOCAL_FS_NAMES). Not where a client keeps what a server said
    for a while: cifs answers a lookup from the details a listing got, for a second by
    default (actimeo), as NFS (actimeo) and FUSE (entry_timeout, attr_timeout) can, so
    changes made on the server since go unseen. Nor where the filesystem cannot be told,
    nor off Linux and macOS."""
    if sys.platform == "darwin":
        if not isinstance(directory, int):
            return False
        found = _macos_statfs(directory)
        return (
            found is not None
            and bool(found.f_flags & _MNT_LOCAL)
            and found.f_names in _LOCAL_FS_NAMES  # f_fstypename, NUL-terminated.
        )
    if not sys.platform.startswith("linux"):
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        # struct statfs starts with f_type: a long, or an unsigned int on s390.
        found = (ctypes.c_ulong * 64)()
        if isinstance(directory, int):
            failed = libc.fstatfs(directory, found)
        else:
            failed = libc.statfs(os.fsencode(directory), found)
    except (OSError, AttributeError):
        return False
    size = 4 if os.uname().machine.startswith("s390") else ctypes.sizeof(ctypes.c_ulong)
    fs_type = int.from_bytes(bytes(found)[:size], sys.byteorder) & 0xFFFFFFFF
    return failed == 0 and fs_type in _LOCAL_FS_TYPES


def _others_can_change(directory: _Dir) -> bool:
    """Whether users other than the owner may add, remove or rename entries in *directory*.

    For the staging directory, that is whether making it private did not take effect (a
    filesystem with fixed modes, or entries of its ACL on macOS that still apply to it).
    Where its mode cannot be read, they are taken to be able to. With paths (Windows,
    where a directory's mode always allows writing), it is not checked: there the
    identity checks only narrow races.
    """
    return _others_may(directory, 0o022)


def _others_can_search(directory: _Dir) -> bool:
    """Whether users other than the owner may search *directory*, and so read what is in
    it as far as each file's own mode lets them. Told as _others_can_change tells whether
    they may change it: the staging directory can be left searchable by them without
    being left writable (bindfs with --create-with-perms=go+rX and --chmod-ignore).
    """
    return _others_may(directory, 0o011)


def _others_may(directory: _Dir, bits: int) -> bool:
    """Whether the mode of *directory* gives users other than its owner any of *bits*, or
    entries of its ACL on macOS apply to it (see _others_can_change)."""
    if directory._fd is None:
        return False
    try:
        return bool(os.fstat(directory._fd).st_mode & bits) or _macos_acl(directory._fd)
    except OSError:
        return True


def _macos_libc() -> ctypes.CDLL | None:
    """The C library, with its ACL functions declared, on macOS; None elsewhere."""
    if sys.platform != "darwin":
        return None
    libc = ctypes.CDLL(None, use_errno=True)
    acl, out = ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
    libc.acl_get_fd_np.argtypes, libc.acl_get_fd_np.restype = (ctypes.c_int, ctypes.c_int), acl
    libc.acl_set_fd_np.argtypes = (ctypes.c_int, acl, ctypes.c_int)
    libc.acl_get_entry.argtypes = (acl, ctypes.c_int, out)
    libc.acl_get_flagset_np.argtypes = (acl, out)
    libc.acl_get_flag_np.argtypes = libc.acl_add_flag_np.argtypes = (acl, ctypes.c_int)
    libc.acl_set_flagset_np.argtypes = (acl, acl)
    libc.acl_free.argtypes = (acl,)
    return libc


def _macos_acl(fd: int, *, inherit_only: bool = False) -> bool:
    """Whether entries of the directory *fd*'s ACL on macOS apply to it (False elsewhere).

    They apply whatever its mode, which chmod changes without them: an entry that a new
    directory inherits (one that its parent applies only to what is made in it, say)
    can let others add, rename and remove entries in it though its mode is 0700. With
    *inherit_only*, those that apply are then made to apply only to what is made in it
    (those that also inherit to files are still given to the files made there), where
    the filesystem lets them be (_others_can_change reads them afresh). Not where a
    server decides access (see _server_decides_access): there the entries can be what
    lets the current user in, and the ACL the client shows is a translation that it
    sends back whole. Where the ACL cannot be read (but for a filesystem that keeps
    none), its entries are taken to apply.
    """
    try:
        libc = _macos_libc()
        if libc is None:
            return False
        acl = libc.acl_get_fd_np(fd, _ACL_TYPE_EXTENDED)
        if acl is None:
            # ENOENT: it has none; ENOTSUP: the filesystem keeps none (any its server
            # applies cannot be seen, as on other systems).
            return ctypes.get_errno() not in (errno.ENOENT, errno.ENOTSUP, errno.EOPNOTSUPP)
        try:
            entry, flags = ctypes.c_void_p(), ctypes.c_void_p()
            applies = False
            which = 0  # ACL_FIRST_ENTRY, then ACL_NEXT_ENTRY.
            while libc.acl_get_entry(acl, which, ctypes.pointer(entry)) == 0:
                which = -1
                if libc.acl_get_flagset_np(entry, ctypes.pointer(flags)) != 0:
                    return True
                if libc.acl_get_flag_np(flags, _ACL_ENTRY_ONLY_INHERIT) != 1:
                    applies = True
                    libc.acl_add_flag_np(flags, _ACL_ENTRY_ONLY_INHERIT)
                    libc.acl_set_flagset_np(entry, flags)
            if applies and inherit_only and not _server_decides_access(fd):
                libc.acl_set_fd_np(fd, acl, _ACL_TYPE_EXTENDED)
            return applies
        finally:
            libc.acl_free(acl)
    except (OSError, AttributeError):
        return True


def _macos_acl_not_passed_on(fd: int) -> bool:
    """Whether the directory *fd*'s ACL on macOS has entries that a file made in it gets
    but one made in a directory made in it does not (False elsewhere).

    A new directory gets only the entries that inherit to directories, and without
    their inheritance flags where they are limit_inherit (kauth_acl_inherit in xnu; a
    Windows server behind an SMB share clears them too, though it passes entries for
    files alone on, which are counted all the same), so an entry that inherits to files
    but is not one of those would be missing from the files staged, which keep their ACL
    when moved: a deny entry would no longer keep that user from reading them. Where the
    ACL or an entry's flags cannot be read (but for a filesystem that keeps none), it is
    taken to have such entries.
    """
    try:
        libc = _macos_libc()
        if libc is None:
            return False
        acl = libc.acl_get_fd_np(fd, _ACL_TYPE_EXTENDED)
        if acl is None:
            # As in _macos_acl.
            return ctypes.get_errno() not in (errno.ENOENT, errno.ENOTSUP, errno.EOPNOTSUPP)
        try:
            entry, flags = ctypes.c_void_p(), ctypes.c_void_p()
            which = 0  # ACL_FIRST_ENTRY, then ACL_NEXT_ENTRY.
            while libc.acl_get_entry(acl, which, ctypes.pointer(entry)) == 0:
                which = -1
                if libc.acl_get_flagset_np(entry, ctypes.pointer(flags)) != 0:
                    return True
                # acl_get_flag_np returns 1 if the flag is set, 0 if not, -1 on error.
                if libc.acl_get_flag_np(flags, _ACL_ENTRY_FILE_INHERIT) != 0 and (
                    libc.acl_get_flag_np(flags, _ACL_ENTRY_DIRECTORY_INHERIT) != 1
                    or libc.acl_get_flag_np(flags, _ACL_ENTRY_LIMIT_INHERIT) != 0
                ):
                    return True
            return False
        finally:
            libc.acl_free(acl)
    except (OSError, AttributeError):
        return True


class _MacStatFs(ctypes.Structure):
    """struct statfs on macOS, with 64-bit inode numbers (sys/mount.h)."""

    _fields_ = (
        ("f_bsize", ctypes.c_uint32),
        ("f_iosize", ctypes.c_int32),
        ("f_counts", ctypes.c_uint64 * 5),  # f_blocks, f_bfree, f_bavail, f_files, f_ffree
        ("f_fsid", ctypes.c_int32 * 2),
        ("f_owner", ctypes.c_uint32),
        ("f_type", ctypes.c_uint32),
        ("f_flags", ctypes.c_uint32),
        ("f_fssubtype", ctypes.c_uint32),
        ("f_names", ctypes.c_char * (16 + 1024 + 1024)),  # type, mounted on, mounted from
        ("f_flags_ext", ctypes.c_uint32),
        ("f_reserved", ctypes.c_uint32 * 7),
    )


def _server_decides_access(fd: int) -> bool:
    """Whether a server decides who may access the directory *fd* on macOS: a filesystem
    not stored on this machine (smbfs, nfs, afpfs, webdav), and any that cannot be told.

    smbfs shows the entries of the share's DACL as ACL entries (leaving out any whose SID
    it fails to map) and, when the ACL is changed, sends the server a new DACL made from
    it, so making them inherit-only there can take away the access the current user had
    through them (an owner keeps only READ_CONTROL and WRITE_DAC), and drop those it left
    out. False elsewhere.
    """
    if sys.platform != "darwin":
        return False
    found = _macos_statfs(fd)
    return found is None or not found.f_flags & _MNT_LOCAL


def _owners_made_up(fd: int) -> bool:
    """Whether the owners and modes shown for the directory *fd* on macOS need not say
    who may search it where a server decides access by the ACL the client shows: on
    smbfs, which gives every directory the mount's dir_mode unless the server sends
    modes, and on any filesystem that cannot be told. Not on nfs or afpfs, which show
    the modes the server keeps. False elsewhere.
    """
    if sys.platform != "darwin":
        return False
    found = _macos_statfs(fd)
    return found is None or found.f_names == b"smbfs"  # f_fstypename, NUL-terminated.


def _macos_statfs(fd: int) -> _MacStatFs | None:
    """The filesystem the descriptor *fd* is on, as fstatfs on macOS tells; None if it
    cannot be told."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        try:
            # On x86_64, fstatfs fills the layout with 32-bit inode numbers.
            fstatfs = libc["fstatfs$INODE64"]
        except AttributeError:
            fstatfs = libc.fstatfs
        fstatfs.argtypes = (ctypes.c_int, ctypes.POINTER(_MacStatFs))
        found = _MacStatFs()
        if fstatfs(fd, ctypes.byref(found)) != 0:
            return None
        return found
    except (OSError, AttributeError):
        return None


def _mkdir_ignores_private_mode(platform: str, version: tuple[int, ...]) -> bool:
    """Whether os.mkdir(path, 0o700) on *platform* under Python *version* leaves the new
    directory with the entries it inherits from its parent's ACL instead of making it
    private: on Windows before Python 3.11.10 and 3.12.4."""
    return platform == "win32" and (version < (3, 11, 10) or (3, 12) <= version < (3, 12, 4))


def _mkdir_private_on_windows(path: str | Path) -> None:
    """Make the directory *path* on Windows with the ACL os.mkdir gives one made with mode
    0o700 from Python 3.11.10 and 3.12.4 on (see _PRIVATE_DIRECTORY_SDDL), as it does.

    Earlier, os.mkdir ignores the mode there, and the directory gets the entries of its
    parent's ACL that directories inherit, which can let in users who cannot change the
    parent (one that applies only to what is made in it, say).
    """
    from ctypes import wintypes

    class SecurityAttributes(ctypes.Structure):
        _fields_ = (
            ("nLength", wintypes.DWORD),
            ("lpSecurityDescriptor", wintypes.LPVOID),
            ("bInheritHandle", wintypes.BOOL),
        )

    # Looked up at run time: they exist only on Windows.
    windll, last_error, win_error = (
        getattr(ctypes, name) for name in ("WinDLL", "get_last_error", "WinError")
    )
    advapi32 = windll("advapi32", use_last_error=True)
    kernel32 = windll("kernel32", use_last_error=True)
    convert = advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW
    convert.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.LPVOID),
        ctypes.POINTER(wintypes.ULONG),
    )
    convert.restype = wintypes.BOOL
    create = kernel32.CreateDirectoryW
    create.argtypes = (wintypes.LPCWSTR, ctypes.POINTER(SecurityAttributes))
    create.restype = wintypes.BOOL
    local_free = kernel32.LocalFree
    local_free.argtypes = (wintypes.HLOCAL,)
    local_free.restype = wintypes.HLOCAL
    descriptor = wintypes.LPVOID()
    # 1: SDDL_REVISION_1.
    if not convert(_PRIVATE_DIRECTORY_SDDL, 1, ctypes.byref(descriptor), None):
        raise win_error(last_error())
    try:
        attributes = SecurityAttributes(ctypes.sizeof(SecurityAttributes), descriptor, False)
        if not create(os.fspath(path), ctypes.byref(attributes)):
            raise win_error(last_error())
    finally:
        local_free(descriptor)


def _default_acl(fd: int | None) -> bytes | None:
    """The POSIX default ACL of the directory *fd*: b"" if it has none, None if unknown.

    A new directory gets its parent's (Linux; other systems report None).
    """
    getxattr = getattr(os, "getxattr", None)
    if fd is None or getxattr is None:
        return None
    try:
        try:
            return getxattr(fd, "system.posix_acl_default")
        except OSError as e:
            if e.errno != errno.EBADF:
                raise
            # An O_PATH descriptor (see _open_dir_fd) cannot be asked directly. Its
            # /proc link leads to the directory it holds, not to a name that can change.
            return getxattr(f"/proc/self/fd/{fd}", "system.posix_acl_default")
    except OSError as e:
        return b"" if e.errno == getattr(errno, "ENODATA", None) else None


@contextlib.contextmanager
def _named(path: Path, path2: Path | None = None) -> Iterator[None]:
    """Put full paths in an OSError from a file operation.

    One relative to a directory descriptor otherwise names only the entry, which does
    not say which directory it is in. Path-mode operations, which get full paths
    already, are wrapped too, so that both modes report errors the same way.
    """
    try:
        yield
    except OSError as e:
        e.filename = str(path)
        if path2 is not None:
            e.filename2 = str(path2)
        raise


def _open_dir_fd(path: str | Path, flags: int, *, dir_fd: int | None = None, listable: bool) -> int:
    """Open a directory descriptor for reading or, unless *listable*, for lookups only.

    A directory that can be written and searched but not read (a drop box) cannot be
    opened for reading. Where the OS has O_PATH (Linux), it is opened with that
    instead: the descriptor still works for operations relative to it, but cannot be
    listed or have its mode changed.
    """
    try:
        return os.open(path, os.O_RDONLY | flags, dir_fd=dir_fd)
    except PermissionError:
        o_path = getattr(os, "O_PATH", None)
        if listable or o_path is None:
            raise
        return os.open(path, o_path | flags, dir_fd=dir_fd)


class _NotTheNewDirectory(WeightsDownloadError):
    """The directory under a new staging directory's name is plainly someone else's."""


class _Dir:
    """A directory that files are created, moved and deleted relative to.

    Where the OS supports it (Linux, macOS), this holds an open directory descriptor,
    and no operation through it follows a symlink: a path component swapped for a
    symlink after the download started makes the operation fail instead of reaching
    outside the output directory. Elsewhere it holds a path, and refuses a symlinked
    subdirectory or junction when it opens one, which narrows that race but cannot
    close it.
    """

    def __init__(self, path: Path, fd: int | None, identity: tuple[int, int] | None):
        self.path = path
        self._fd = fd
        # (st_dev, st_ino) of the directory when it was opened.
        self._identity = identity
        # The group every file created in it is given (see create_file): a setgid
        # parent's, where files made in this directory do not get it, because the
        # filesystem does not apply the setgid bit or another directory was put in
        # place of this one (see _check_just_created).
        self._group: int | None = None

    @property
    def name(self) -> str:
        return self.path.name

    @classmethod
    def open(cls, path: Path) -> _Dir:
        """Open *path* itself, following symlinks in it as the caller resolved them."""
        if not _FD_OPS:
            return cls(path, None, _identity(path.stat()))
        fd = _open_dir_fd(path, os.O_DIRECTORY, listable=False)
        try:
            return cls(path, fd, _identity(os.fstat(fd)))
        except BaseException:
            # Nothing holds it yet: a filesystem that asks a server for the attributes
            # again (FUSE, NFS) can fail to give them, or be interrupted while it waits.
            os.close(fd)
            raise

    def __enter__(self) -> _Dir:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        # Forgotten first: an interrupt then leaks it at most, and never closes a number
        # that has since been reused for another file.
        fd, self._fd = self._fd, None
        if fd is not None:
            os.close(fd)

    def subdir(self, name: str, *, listable: bool = False) -> _Dir:
        """Open the subdirectory *name* (for listing too, if *listable*)."""
        if self._fd is not None:
            with _named(self.path / name):
                fd = _open_dir_fd(
                    name, os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=self._fd, listable=listable
                )
            try:
                return _Dir(self.path / name, fd, _identity(os.fstat(fd)))
            except BaseException:
                os.close(fd)  # As in open.
                raise
        path = self.path / name
        found = path.stat(follow_symlinks=False)
        if _is_link(found) or not stat.S_ISDIR(found.st_mode):
            raise NotADirectoryError(f"{path} is not a directory")
        return _Dir(path, None, _identity(found))

    def new_staging_subdir(self) -> _Dir:
        """Create a staging directory, private where the filesystem lets it be made so."""
        name = f".{secrets.token_hex(8)}{_STAGING_SUFFIX}"
        try:
            self._mkdir(name, 0o700)
            staging = self.subdir(name, listable=True)
        except BaseException as e:
            # After an interrupt, or with no descriptor left to open it, the directory
            # under the name is taken to be the one just made. Any other error may come
            # from one put in its place, which is left alone.
            if not isinstance(e, OSError) or e.errno in (errno.EMFILE, errno.ENFILE):
                with contextlib.suppress(OSError):
                    self._rmdir(name)
            raise
        if staging._fd is not None:
            try:
                staging._check_just_created(self)
                assert self._fd is not None  # The staging directory was opened through it.
                if _macos_acl_not_passed_on(self._fd):
                    raise WeightsDownloadError(
                        f"Cannot stage the download in {self.path}: its ACL has entries "
                        "that files made in it inherit but a directory made in it does not "
                        "pass on to its files (file_inherit without directory_inherit, or "
                        "limit_inherit), or it could not be read to rule them out. Files "
                        "staged in a directory made there would not get such entries. "
                        "Choose an output directory without them."
                    )
                if _others_can_change(staging):
                    self._check_as_open_as(staging)
            except _NotTheNewDirectory:
                staging.close()  # Left as it is.
                raise
            except BaseException:
                try:
                    self._rmdir_if_same(staging)
                except OSError:
                    logger.warning("Failed to remove the staging directory %s.", staging.path)
                staging.close()
                raise
        return staging

    def _check_as_open_as(self, staging: _Dir) -> None:
        """Refuse *staging*, which others can change, unless they can change this directory.

        Whoever can write to the staging directory can take, change or remove the
        originals moved aside into it, from any directory the download writes to, and
        the files about to replace them. That is accepted only where they can also
        rename and remove entries in this directory, and so replace its files and the
        directories that hold them anyway: each class of users that may write to the
        staging directory and search this one, and so reach the staging directory, may
        write to this one too, and this one is not sticky, unless the only such class is
        its owner, whom the sticky bit does not hold back. A user is judged by the first
        class they are in (owner, group, others), so where the two directories have
        different groups, a user who may write to the staging directory can be in either
        this one's group or others, and where they have different owners, this one's
        owner can be one of those that staging's group or other bits let write to it (a
        filesystem that keeps modes fixed can still show each directory's own owner, as
        bindfs with --chmod-ignore does). Only the mode bits are compared: where a
        filesystem that keeps modes fixed still applies ACL entries, the group bits are
        the ACL's mask, and named entries are not taken into account. Where entries of
        an ACL on macOS still apply to the staging directory (see _macos_acl), a user
        they let in can be in any class. Who could read those files is checked once the
        download knows where they go (see _check_searchable_below).
        """
        assert self._fd is not None and staging._fd is not None
        found, staging_found = os.fstat(self._fd), os.fstat(staging._fd)
        acl = _macos_acl(staging._fd)
        same_group = found.st_gid == staging_found.st_gid and not acl
        # This directory's classes that a user who may write to staging can be in, as
        # write bits, of those that may search it.
        writers = staging_found.st_mode & 0o022 if same_group else 0o022
        if found.st_uid != staging_found.st_uid:
            writers |= 0o200
        needed = writers & (found.st_mode & 0o111) << 1
        # Those that may rename and remove others' entries in this one.
        replacers = found.st_mode & (0o200 if found.st_mode & stat.S_ISVTX else 0o222)
        if not needed & ~replacers:
            return
        applies = (
            ", and entries of its ACL still apply to it (or the ACL cannot be read)" if acl else ""
        )
        raise WeightsDownloadError(
            f"Cannot stage the download in {self.path}: the filesystem does not let the "
            f"staging directory {staging.path} be made private (it stays "
            f"{stat.S_IMODE(staging_found.st_mode):04o}, owner {staging_found.st_uid}, group "
            f"{staging_found.st_gid}{applies}"
            "), so others who can reach it could change the files moved through it, which "
            f"{self.path} ({stat.S_IMODE(found.st_mode):04o}, owner {found.st_uid}, group "
            f"{found.st_gid}) does not let them replace. Choose an output directory that only "
            "you can enter, or one on a filesystem that keeps the modes "
            f"{'and ACLs ' if acl else ''}it is given."
        )

    def _check_searchable_below(
        self, staging: _Dir, dirs: dict[tuple[str, ...], tuple[int, int]]
    ) -> None:
        """Refuse *staging*, which others can search, unless whoever can reach it can also
        search *dirs*: the directories under this one that files go into and those on the
        way to them, each with the (st_dev, st_ino) it was found with.

        Whoever can search the staging directory, and this one, which holds it, can read
        what is moved through it as far as each file's own mode lets them: the originals
        moved aside from those directories and the files downloaded for them, also where
        they cannot search one of them (a private subdirectory of a shared output
        directory), and so could not read them there. Users are judged by class as in
        _check_as_open_as, also as to an ACL on macOS: the staging directory's, not this
        one's or those of the directories below it (an NFSv4 mount with ACLs shows the
        entries the server derives from each mode as an ACL of every directory). The
        directories the download makes are not checked: they get the mode the umask
        gives, as the files moved into them do.
        """
        assert self._fd is not None and staging._fd is not None
        found, staging_found = os.fstat(self._fd), os.fstat(staging._fd)
        acl = _macos_acl(staging._fd)
        # Where a server decides access by the ACL the client shows (smbfs), the owners
        # and modes shown need not say who may search a directory (smbfs gives every one
        # the mount's dir_mode unless the server sends modes), so the output dir's owner
        # is not taken to be one more user who can reach the staging directory. Where
        # they are the server's (nfs, afpfs), it is, as on a local disk.
        owners_known = not (acl and _owners_made_up(staging._fd))
        for rel, identity in sorted(dirs.items()):
            path = self.path.joinpath(*rel)
            below = self.lstat(os.path.join(*rel))
            if below is None or _identity(below) != identity:
                raise OSError(
                    f"{path} was renamed or replaced while the download ran "
                    "(or the filesystem renumbered it; try again)"
                )
            # The classes of *below* that a user who may search both the staging directory
            # and this one can be in, as search bits.
            reach = 0o011
            for other, let_in in ((found, False), (staging_found, acl)):
                searchers = other.st_mode & 0o011
                if (other.st_gid != below.st_gid and searchers) or let_in:
                    searchers = 0o011
                if (
                    owners_known
                    and other is found
                    and found.st_uid not in (staging_found.st_uid, below.st_uid)
                    and found.st_mode & 0o100
                ):
                    # Its owner (as in _check_as_open_as) is in a class of *below* not
                    # known here.
                    searchers = 0o011
                reach &= searchers
            if below.st_mode & reach != reach:
                raise WeightsDownloadError(
                    f"Cannot stage the download in {self.path}: the filesystem does not let "
                    f"the staging directory {staging.path} be made private (it stays "
                    f"{stat.S_IMODE(staging_found.st_mode):04o}, group {staging_found.st_gid}), "
                    "so others who can reach it could read the files moved through it from "
                    f"{path} ({stat.S_IMODE(below.st_mode):04o}, group {below.st_gid}), which "
                    "they cannot enter. Choose an output directory that only you can enter, "
                    "or one on a filesystem that keeps the modes it is given."
                )

    def is_new_in(self, parent: _Dir, owner: int | None = None) -> bool:
        """Whether this directory, opened by name in *parent*, can be one just made there.

        It must still be in *parent*, have the default ACL a new directory there gets,
        be setgid only as one made there would be, be empty, and have *owner* if given.
        Needs a descriptor.
        """
        assert self._fd is not None and parent._fd is not None
        acl, parent_acl = _default_acl(self._fd), _default_acl(parent._fd)
        found, parent_found = os.fstat(self._fd), os.fstat(parent._fd)
        # Files made in a setgid directory get its group, so another group's would
        # decide who can read them. A new one is setgid only in a setgid parent, whose
        # group it then has.
        setgid_as_new = not found.st_mode & stat.S_ISGID or (
            bool(parent_found.st_mode & stat.S_ISGID) and found.st_gid == parent_found.st_gid
        )
        with _named(self.path / ".."):
            above = _identity(os.stat("..", dir_fd=self._fd))
        return (
            above == parent._identity
            and (acl is None or parent_acl is None or acl == parent_acl)
            and setgid_as_new
            and (owner is None or found.st_uid == owner)
            and not self.listdir()
        )

    def _check_just_created(self, parent: _Dir) -> None:
        """Check that this is the directory just made in *parent*, not one put in its place.

        Opening it looked its name up again, so someone who can write to *parent* could
        have renamed another directory there in between. One that plainly is not the
        new one is refused without changing it. Otherwise it is made private if it is
        not already, so that from then on nobody else can add, rename or remove entries
        in it, or move it to another directory (that needs write permission on the
        directory itself), and checked again. Then a file created in it must get its
        owner: owners are compared with such a file, not with the current uid, because
        a filesystem may map them (NFS root squashing, for one). In a setgid *parent*,
        the downloaded files get its group, as files made there do wherever the setgid
        bit is applied. Where files made in this directory do not get it (fuse-overlayfs
        gives new directories neither the setgid bit nor the group, even for root, and
        gives a user other than root their own group even for files made directly in
        *parent*; or another directory was put in place of this one), they are given it
        (see create_file), and if the current user may not, the directory is refused.
        The mode change may not take effect where a filesystem has fixed modes; it is
        undone if the directory turns out not to be the new one, except for a setgid
        bit that the system cleared because the current user is not in its group. Once
        it is found to be the new one, entries of its ACL on macOS that apply to it are
        made inherit-only (see _macos_acl), and it must still be empty: until then,
        others they let in could add entries. Where the filesystem does not let them be
        made so, or a server decides access, others are judged by _check_as_open_as.
        On smbfs, the mode change also sends the server a DACL made from the ACL the
        client shows, without the entries it could not map (see _server_decides_access):
        only for this directory, whose entries the files staged in it get.
        """
        assert self._fd is not None and parent._fd is not None
        mode = stat.S_IMODE(os.fstat(self._fd).st_mode)
        refused: PermissionError | None = None
        try:
            new = self.is_new_in(parent)
        except PermissionError as e:
            new, refused = False, e
        changed = ok = False
        # Refused for anything but the probe's owner, it is plainly not the new one.
        error: type[WeightsDownloadError] = _NotTheNewDirectory
        message = (
            f"The staging directory {self.path} was replaced before it could be used: "
            f"another user or process is changing {parent.path}."
        )
        try:
            if new:
                if mode & 0o077:
                    with contextlib.suppress(OSError):
                        os.fchmod(self._fd, mode & ~0o077)
                        changed = True
                    cleared = not os.fstat(self._fd).st_mode & stat.S_ISGID
                    if changed and mode & stat.S_ISGID and cleared:
                        # The system cleared it: the current user is not in the group.
                        # This one is private now, and is removed.
                        changed = False
                        raise WeightsDownloadError(
                            f"Cannot make the staging directory {self.path} private: "
                            f"{parent.path} is setgid and the current user is not in its "
                            "group, so making it private clears its setgid bit, and the "
                            "downloaded files would not get that group."
                        )
                if self.is_new_in(parent):
                    parent_found = os.fstat(parent._fd)
                    setgid = bool(parent_found.st_mode & stat.S_ISGID)
                    given: int | None = None
                    try:
                        with self.create_file("probe") as probe:
                            created = os.fstat(probe.fileno())
                            if setgid and created.st_gid != parent_found.st_gid:
                                with contextlib.suppress(OSError):
                                    os.fchown(probe.fileno(), -1, parent_found.st_gid)
                                    created = os.fstat(probe.fileno())
                                    given = parent_found.st_gid
                        self._unlink_closed("probe")
                    except FileExistsError:
                        raise  # Not this one's.
                    except BaseException:
                        # So that the directory can be removed, also after an interrupt
                        # that came once the file was created.
                        with contextlib.suppress(OSError):
                            self.unlink("probe")
                        raise
                    if not setgid or created.st_gid == parent_found.st_gid:
                        error = WeightsDownloadError
                        ok = created.st_uid == os.fstat(self._fd).st_uid
                        if ok:
                            self._group = given
                        if ok and _macos_acl(self._fd, inherit_only=True):
                            ok = not self.listdir()
                            message = (
                                f"Others added entries to the staging directory {self.path} "
                                "before the ACL entries it inherited, which let them, could "
                                "be made to apply only to the files made in it."
                            )
                    else:
                        message = (
                            f"Files created in the staging directory {self.path} do not get "
                            f"the group of {parent.path}, which is setgid, and the current "
                            "user cannot give it to them: the filesystem does not apply the "
                            "setgid bit for this user, or another user or process put this "
                            "directory in place of the new one. It was left in place."
                        )
        finally:
            if changed and not ok:
                with contextlib.suppress(OSError):
                    os.fchmod(self._fd, mode)
        if refused is not None:
            raise error(
                f"Cannot check the staging directory {self.path} ({refused.strerror}), so it "
                f"was left in place: another user or process may be changing {parent.path}, "
                "or a default ACL there gives new directories no search permission."
            ) from refused
        if not ok:
            raise error(message)

    def remove_staging(
        self, staging: _Dir, *, keep_backups: bool, backups: Sequence[str] = ()
    ) -> None:
        """Delete *staging*, a subdirectory of this one opened with new_staging_subdir.

        Only what the download put there is deleted (staged files, the files or
        symlinks moved aside, and the manifest, last), then the directory itself:
        nothing is deleted recursively. *backups* are the names of the files moved aside
        that are left there (those a failed move could not put back, or all it moved
        aside if undoing it was interrupted, or if it succeeded): an SMB server can
        leave a file out of its listings (hide unwriteable files), so they are looked up
        by name too. If *keep_backups* and it holds files moved aside, nothing is
        deleted.
        With directory descriptors, the files are deleted through the staging
        directory's own; with paths, nothing is deleted if another directory has taken
        its name.
        """
        if staging._fd is None and not self._holds(staging):
            logger.warning("%s was replaced during the download; leaving it.", staging.path)
            return
        # One listing decides what is kept and what is deleted.
        # In any case: an SMB server set not to keep the case of names stores its own.
        entries = staging.listdir()
        if keep_backups and (
            any(entry.lower().startswith("backup-") for entry in entries)
            or any(_exists(staging, backup) for backup in backups)
        ):
            return
        listed = {entry.lower() for entry in entries}
        entries += [backup for backup in backups if backup.lower() not in listed]
        # The manifest goes last: until then, it says what the rest is. So it stays when
        # an original the listing leaves out cannot be deleted, as staging then does.
        for entry in sorted(entries, key=lambda entry: entry.lower() == _MANIFEST):
            found = staging.lstat(entry) if _is_staged_entry(entry.lower()) else None
            if found is not None and not stat.S_ISDIR(found.st_mode):
                staging.unlink(entry)
        self._rmdir_if_same(staging)

    def _unlink_closed(self, name: str) -> None:
        """Delete *name*, a file just closed: through an SMB client that closes it in the
        background (smbnetfs), it can still be open on the server for a moment, which
        then refuses to delete it (EBUSY)."""
        for attempt in range(20):
            try:
                self.unlink(name)
                return
            except OSError as e:
                if e.errno != errno.EBUSY or attempt == 19:
                    raise
                time.sleep(0.05)

    def _holds(self, sub: _Dir) -> bool:
        """Whether *sub* is still the directory under its name here."""
        return sub._identity is not None and _identity(self.lstat(sub.name)) == sub._identity

    def _rmdir_if_same(self, sub: _Dir) -> None:
        """Remove the subdirectory *sub* if it is still the one under its name, and empty."""
        if self._holds(sub):
            self._rmdir(sub.name)

    def _rmdir(self, name: str) -> None:
        # Fails, and so deletes nothing, unless the directory is empty.
        with _named(self.path / name):
            if self._fd is not None:
                os.rmdir(name, dir_fd=self._fd)
            else:
                (self.path / name).rmdir()

    def listdir(self) -> list[str]:
        if self._fd is None:
            return os.listdir(self.path)
        # Through a descriptor of its own: btrfs lists a directory as it was when the
        # descriptor was opened or last rewound, and os.listdir rewinds only after.
        fd = os.open(".", os.O_RDONLY | os.O_DIRECTORY, dir_fd=self._fd)
        try:
            return os.listdir(fd)
        finally:
            os.close(fd)

    def lists(
        self,
        name: str,
        found: os.stat_result,
        *,
        existed: bool,
        own: Container[str] = (),
        known: dict[str, int | None] | None = None,
        checked: tuple[int, int] | None = None,
    ) -> bool:
        """Whether this directory lists the entry *name* finds, *found*, as a listing of
        it afresh (as listdir does) shows (see _lists_as, which *own* is passed to). If it
        cannot be listed (see _list_numbered), whether an entry was there under *name*
        when the destinations were checked (*existed*), as a directory that cannot be
        listed is not checked then; False if listing it fails.

        *known*, if given, holds what the last listing of this directory here listed
        (each name with its inode number), and is updated when it is listed again. The
        directory is not listed again where *known* lists *name* with *found*'s inode
        number and *found* is unchanged since the destinations were checked
        (_change_key gives *checked* for it, as it did then): listing it for each of n
        files moved into it would read n² entries. (*checked* is given only where *found*
        shows what is there now, see _lookups_fresh.)
        """
        if (
            known is not None
            and checked is not None
            and found.st_ino != _UNKNOWN_INO
            and known.get(name) == found.st_ino
            and _change_key(found) == checked
        ):
            return True
        try:
            numbered = _list_numbered(self.path if self._fd is None else self._fd)
        except OSError:
            return False
        if numbered is None:
            return existed
        if known is not None:
            known.clear()
            known.update(numbered)
        return _lists_as(numbered, name, found, self.lstat, own)

    def lstat(self, name: str) -> os.stat_result | None:
        """Stat *name* without following a symlink; None if it does not exist."""
        try:
            with _named(self.path / name):
                if self._fd is not None:
                    return os.stat(name, dir_fd=self._fd, follow_symlinks=False)
                # Not Path.lstat(), which since Python 3.14 no longer goes through
                # Path.stat(): stat it one way on every version.
                return (self.path / name).stat(follow_symlinks=False)
        except FileNotFoundError:
            return None

    def create_file(self, name: str) -> IO[bytes]:
        """Create *name*, which must not exist yet, for writing.

        Where this directory has a group to give its files, the new file is given it
        before anything is written to it; if that fails, the file is closed (and left
        for the caller to remove) and the error raised.
        """
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        with _named(self.path / name):
            if self._fd is not None:
                fd = os.open(name, flags | os.O_NOFOLLOW, 0o666, dir_fd=self._fd)
            else:
                fd = os.open(self.path / name, flags, 0o666)
            if self._group is not None:
                try:
                    # Before anything is written to it.
                    os.fchown(fd, -1, self._group)
                except BaseException:
                    os.close(fd)
                    raise
        return os.fdopen(fd, "wb")

    def unlink(self, name: str) -> None:
        with _named(self.path / name):
            if self._fd is not None:
                os.unlink(name, dir_fd=self._fd)
            else:
                (self.path / name).unlink()

    def move(self, name: str, dst: _Dir, dst_name: str) -> None:
        """Move *name* to *dst_name* in *dst*, replacing a file or symlink (not following it)."""
        with _named(self.path / name, dst.path / dst_name):
            if self._fd is not None and dst._fd is not None:
                os.rename(name, dst_name, src_dir_fd=self._fd, dst_dir_fd=dst._fd)
            else:
                os.replace(self.path / name, dst.path / dst_name)

    def _mkdir(self, name: str, mode: int) -> None:
        """Make the directory *name*; one made as an interrupt comes in is removed again."""
        # A signal that comes in as the directory is made is raised once mkdir has
        # returned, at the next point where Python runs signal handlers (as the call into
        # C returns), before Python code could note that it did, and the caller could then
        # not tell the directory from one another process made. So C code notes it:
        # list.extend appends what mkdir, called through map, returns before control comes
        # back to Python code. Once noted, the directory there is taken to be the one just
        # made. (Not where it is made private on Windows by _mkdir_private_on_windows,
        # which is Python code: an interrupt as that returns can leave the directory.)
        mkdir: Callable[[str | Path], None] = functools.partial(
            os.mkdir, mode=mode, dir_fd=self._fd
        )
        if (
            mode == 0o700
            and self._fd is None
            and _mkdir_ignores_private_mode(sys.platform, tuple(sys.version_info[:3]))
        ):
            mkdir = _mkdir_private_on_windows
        made: list[None] = []
        try:
            with _named(self.path / name):
                path = name if self._fd is not None else self.path / name
                made.extend(map(mkdir, [path]))
        except BaseException:
            if made:
                with contextlib.suppress(OSError):
                    self._rmdir(name)
            raise


def _is_staged_entry(name: str) -> bool:
    return name == _MANIFEST or _STAGED_ENTRY.fullmatch(name) is not None


class _NamesCollide(FileExistsError):
    """A name of the checkpoint finds what the download has just moved or made for
    another of its names, one that differs only in case: the filesystem does not keep
    them apart. Trying again cannot help, and no other process need be moving files in.
    """


class _Tree:
    """The directories under the output directory that files are moved into.

    Each is opened through its parent, one level at a time, and checked: one that
    existed when the destinations were checked must still be that directory, and one
    that did not is created and must be the new one (also when opened again later).
    Only a few are kept open at a time, so that a checkpoint with many directories, or
    a deep one, does not use up the process's file descriptors. Those still held open
    by _held_open (*held*, which this takes over) count too, but are never closed to
    make room: few enough are held that they and the directories on the way to each
    one fit. Those it opens are kept in *opened*: like *held*, it belongs to the caller,
    who closes what an interrupt leaves in either.
    """

    MAX_OPEN = 32

    def __init__(
        self,
        root: _Dir,
        staging: _Dir,
        known: dict[tuple[str, ...], tuple[int, int]],
        held: dict[tuple[str, ...], _Dir] | None = None,
        opened: dict[tuple[str, ...], _Dir] | None = None,
    ) -> None:
        self._root = root
        self._staging = staging
        self._known = dict(known)
        # Those it has made, with the identity each had once made (None if it could not
        # be read).
        self._made: dict[tuple[str, ...], tuple[int, int] | None] = {}
        # The names (as read) that files have been moved to in each directory (by
        # _move_all).
        self.moved_to: dict[tuple[str, ...], set[str]] = {}
        # Whether this filesystem reads two directories files were moved to as one (see
        # moved_as_read), once both are there: told once for each pair.
        self._read_as_one: dict[tuple[tuple[str, ...], tuple[str, ...]], bool] = {}
        self._held = {} if held is None else held
        # Least recently used first.
        self._open = {} if opened is None else opened

    def get(self, rel: tuple[str, ...], *, create: bool = False) -> _Dir:
        """The directory *rel* under the root; created (with its parents) if *create*."""
        # From the deepest directory on the way that is open, one level at a time (in a
        # loop: a checkpoint can list a path deeper than Python's recursion limit).
        start = len(rel)
        while start and rel[:start] not in self._open:
            start -= 1
        directory = self._used(rel[:start]) if start else self._root
        if start and directory._fd is None:
            self.check_in_place(rel[:start])
        for depth in range(start + 1, len(rel) + 1):
            self._open[rel[:depth]] = self._open_checked(directory, rel[:depth], create)
            held = self._held.pop(rel[:depth], None)
            if held is not None:
                held.close()  # Open here now, the directory is held by this.
            directory = self._used(rel[:depth])
        return directory

    def check_in_place(self, rel: tuple[str, ...]) -> None:
        """With paths, which find a directory by its path again each time it is used,
        fail unless the directory *rel* (not the root) is still the one opened or made
        there: one renamed since, and another put in its place, would get the rest of
        its files, and have its own replaced by an undone move. That narrows the race
        (see _Dir)."""
        try:
            found = self._root.path.joinpath(*rel).stat(follow_symlinks=False)
        except FileNotFoundError:
            found = None
        if _identity(found) != self._known.get(rel):
            raise OSError(
                f"{self._root.path.joinpath(*rel)} was renamed or replaced while the "
                "download ran (or the filesystem renumbered it; try again)"
            )

    def _used(self, rel: tuple[str, ...]) -> _Dir:
        """Mark the open directory *rel* most recently used; close the least if too many."""
        directory = self._open[rel] = self._open.pop(rel)
        # Never closes *rel*, nor one still held open; one above *rel* only once no other
        # is left to close, as on a path deeper than MAX_OPEN, which would otherwise keep
        # every directory on it open. get opens it again, and checks it, when it is needed.
        while len(self._open) + len(self._held) > self.MAX_OPEN:
            unused = next((other for other in self._open if other != rel[: len(other)]), None)
            if unused is None:
                unused = next((other for other in self._open if other != rel), None)
            if unused is None:
                break
            self._open.pop(unused).close()
        return directory

    def _open_checked(self, parent: _Dir, rel: tuple[str, ...], create: bool) -> _Dir:
        name = rel[-1]
        expected = self._known.get(rel)
        if expected is None:
            if not create:
                raise FileNotFoundError(errno.ENOENT, "No such directory", str(parent.path / name))
            try:
                parent._mkdir(name, 0o777)
            except FileExistsError as e:
                raise self._made_already(parent, rel) from e
            self._made[rel] = None
            # Read before it is opened, which can fail, so that remove_made knows it.
            try:
                self._made[rel] = _identity(parent.lstat(name))
            except OSError:
                pass
            except BaseException:
                # Interrupted before it is known: the directory there is taken to be the
                # one just made, as it is once read (see _Dir._mkdir), and removed now, as
                # remove_made could not tell it from one another process made.
                with contextlib.suppress(OSError):
                    parent._rmdir(name)
                raise
        try:
            directory = parent.subdir(name)
        except FileNotFoundError as e:
            # Gone since the destinations were checked, or since it was made: removed by
            # another download of the checkpoint, say, that has failed.
            raise FileNotFoundError(
                errno.ENOENT,
                "Removed by another process while the download ran; try again",
                str(parent.path / name),
            ) from e
        try:
            if expected is None:
                # Its owner is compared with the staging directory's, which the download
                # also made and checked.
                owner = None if self._staging._fd is None else os.fstat(self._staging._fd).st_uid
                same = directory._fd is None or directory.is_new_in(parent, owner)
                if same:
                    assert directory._identity is not None
                    self._known[rel] = directory._identity
            else:
                same = directory._identity == expected
        except BaseException:
            directory.close()
            raise
        if not same:
            directory.close()
            raise OSError(
                f"{directory.path} was replaced while the download ran "
                "(or the filesystem renumbered it; try again)"
            )
        return directory

    def check_unmade(self, rel: tuple[str, ...]) -> None:
        """Fail if the first directory on the way to *rel* that did not exist when the
        destinations were checked, which the move is to make, exists now: another
        process has made it since (another download of the checkpoint, say, that has
        taken its turn first). Called before anything is moved, so that the download
        then fails with nothing to undo, and leaves no copy of the checkpoint behind."""
        for depth in range(1, len(rel) + 1):
            if rel[:depth] not in self._known:
                parent, name = self.get(rel[: depth - 1]), rel[depth - 1]
                if parent.lstat(name) is not None:
                    raise FileExistsError(
                        errno.EEXIST,
                        "Created by another process while the download ran; try again",
                        str(parent.path / name),
                    )
                return

    def _made_already(self, parent: _Dir, rel: tuple[str, ...]) -> FileExistsError:
        """The error for the directory *rel*, found made when it was to be made in
        *parent*: by another process, unless it is the checkpoint's own (see case_pair)."""
        return self.case_pair(parent, rel) or FileExistsError(
            errno.EEXIST,
            "Created by another process while the download ran; try again",
            str(parent.path / rel[-1]),
        )

    def case_pair(
        self, parent: _Dir, rel: tuple[str, ...], *, moved: bool = True
    ) -> _NamesCollide | None:
        """The error for *rel*, whose name finds an entry in *parent*, if this download
        has just made a directory (or, if *moved*, moved a file) there (in *parent* under
        any spelling this filesystem reads as its own, see read_as_one) by a name that
        differs only in case, and *parent*, listed afresh, lists only one entry by either
        name: the filesystem does not keep them apart. It may list that one as this
        download named it (exFAT) or in a case of its own, even as *rel* names it (an SMB
        share with "preserve case = no", lowntfs-3g with ignore_case). A filesystem that
        keeps case apart lists both."""
        key = _as_read(rel[-1])
        made = sorted(
            other[-1]
            for other in self._made
            if _as_read(other[-1]) == key and self.read_as_one(other[:-1], rel[:-1])
        )
        if made or (moved and key in self.moved_as_read(rel[:-1])):
            try:
                listed = [entry for entry in parent.listdir() if _as_read(entry) == key]
            except OSError:
                listed = []
            if len(listed) == 1:
                (entry,) = listed
                if entry in made:
                    what = f"lists it only as {entry!r}, which this download has just made"
                elif made:
                    what = (
                        f"lists only {entry!r} for it and {', '.join(map(repr, made))}, which "
                        "this download has just made"
                    )
                else:
                    what = (
                        f"lists only {entry!r} for it and another file of the checkpoint, "
                        "which this download has just moved there"
                    )
                if made:
                    what += " for another directory of the checkpoint"
                return _NamesCollide(
                    errno.EEXIST,
                    f"Its directory {what}: the checkpoint has names that differ only in "
                    "case, which this filesystem does not keep apart",
                    str(parent.path / rel[-1]),
                )
        return None

    def read_as_one(self, a: tuple[str, ...], b: tuple[str, ...], *, gone: bool = False) -> bool:
        """Whether this filesystem reads the paths *a* and *b* under the root, which were
        both found, as one: they are the same, or differ only in case (see _as_read), and
        wherever they differ, the directory they are in, listed afresh, lists only one
        entry by either name, or cannot be listed. A filesystem that keeps case apart
        lists both. If *gone*, the entry that *b* found has been moved away since, and
        then the directory it was in lists none by its name."""
        if len(a) != len(b):
            return False
        for depth, (x, y) in enumerate(zip(a, b)):
            if x == y:
                continue
            key = _as_read(x)
            if _as_read(y) != key:
                return False
            try:
                listed = sum(_as_read(entry) == key for entry in self.get(a[:depth]).listdir())
            except OSError:
                continue
            if listed != (0 if gone and depth == len(b) - 1 else 1):
                return False
        return True

    def moved_as_read(self, rel: tuple[str, ...]) -> set[str]:
        """The names (as read) that files have been moved to in the directory *rel*, under
        any spelling of its path this filesystem reads as it (see read_as_one)."""
        names = set(self.moved_to.get(rel, ()))
        for other, moved in self.moved_to.items():
            if other == rel or tuple(map(_as_read, other)) != tuple(map(_as_read, rel)):
                continue
            one = self._read_as_one.get((other, rel))
            if one is None:
                one = self._read_as_one[other, rel] = self.read_as_one(other, rel)
            if one:
                names |= moved
        return names

    def remove_made(self) -> None:
        """Remove the directories this download has made that are still the ones it made,
        and empty, deepest first: once the move is undone, nothing of it is left."""
        for rel, made in sorted(self._made.items(), key=lambda item: len(item[0]), reverse=True):
            with contextlib.suppress(OSError):
                directory = self._open.pop(rel, None)
                if directory is not None:
                    directory.close()
                parent = self.get(rel[:-1])
                if _identity(parent.lstat(rel[-1])) == self._known.get(rel, made):
                    parent._rmdir(rel[-1])

    def close(self) -> None:
        _close_all(self._open, self._held)


@dataclass
class _Staged:
    rel: tuple[str, ...]
    # Name in staging, the name its destination's original is moved aside to, and
    # (st_dev, st_ino) of the file created under the first.
    name: str
    backup: str
    # Whether a file was at its destination when the destinations were checked, and
    # what _change_key gave for it then.
    existed: bool = False
    identity: tuple[int, int] | None = None
    checked: tuple[int, int] | None = None


@dataclass
class _Placement:
    rel: tuple[str, ...]
    # Whether a file was at its destination when the destinations were checked.
    existed: bool = False
    # Name in staging that the file already at the destination was moved aside to.
    backup: str | None = None
    # Whether the new file was moved to the destination, and its (st_dev, st_ino) there.
    moved_in: bool = False
    installed: tuple[int, int] | None = None
    # Whether the new file may have been moved there though nothing could tell: an
    # entry there looks like it under another number, and staging could not be listed,
    # or the destination could not be looked up after the move (see _move_all).
    maybe_moved_in: bool = False
    # Whether, besides, the destination could not be looked up then, nor by the rollback:
    # nothing was seen there (see _describe).
    unseen: bool = False
    # The staged file's name in staging, which the rollback lists to tell whether a move
    # in that was not told apart took effect (see _roll_back).
    staged_name: str = ""
    # Whether the rollback left the new file in place on purpose (see _roll_back).
    left_in_place: bool = False
    # Whether the file now at the destination, where the new one was moved, does not
    # look like it, and was left alone (see _roll_back).
    changed: bool = False
    # Whether moving the original aside, or back, may have taken effect or not: it was
    # interrupted, or reported a failure that could not be told apart from one that took
    # effect (see _move_all and _roll_back).
    unsure: bool = False
    # The staged file's (st_dev, st_ino) just before it was moved in, and what it was
    # found to be then, if it could be looked up (see _is_new_file).
    identity: tuple[int, int] | None = None
    staged: os.stat_result | None = None
    # Where what was moved aside is not an original but the file moved in for another
    # name of the checkpoint, which this filesystem reads the same: that name's placement
    # (see _move_all).
    new_of: _Placement | None = None


def _moved_in_for_another(
    tree: _Tree,
    placements: list[_Placement],
    alike: dict[tuple[str, ...], tuple[str, ...]],
    rel: tuple[str, ...],
    found: os.stat_result | None,
    *,
    gone: bool = False,
) -> _Placement | None:
    """The placement of *placements* whose file this download has moved in *found* is,
    where it is for another path of the checkpoint that reads as *rel* does regardless
    of case (as *alike* tells, see _read_alike): the checkpoint has names that differ only
    in case. It is if it has that file's number; or if it looks like it (see
    _is_new_file), as on a FUSE filesystem that numbers each name it is given afresh
    (smbnetfs), and this filesystem reads the two paths as one (see _Tree.read_as_one;
    *gone* if the entry that *rel* found has been moved aside since): one that keeps
    case apart can hold a file alike under each, another download's, say."""
    key = alike.get(rel)
    if found is None or key is None:
        return None
    for placement in reversed(placements):
        if (
            placement.moved_in
            and placement.rel != rel
            and alike.get(placement.rel) == key
            and (
                _identity(found) == placement.installed
                or (
                    _is_new_file(placement, found)
                    and tree.read_as_one(placement.rel, rel, gone=gone)
                )
            )
        ):
            return placement
    return None


def _read_alike(paths: Iterable[tuple[str, ...]]) -> dict[tuple[str, ...], tuple[str, ...]]:
    """Those of *paths* that another of them reads as, regardless of case, each with how
    they read (see _as_read)."""
    by_read: dict[tuple[str, ...], set[tuple[str, ...]]] = {}
    for path in paths:
        by_read.setdefault(tuple(map(_as_read, path)), set()).add(path)
    return {path: read for read, alike in by_read.items() if len(alike) > 1 for path in alike}


def _twins_collide(path: Path, twin: _Placement) -> _NamesCollide:
    return _NamesCollide(
        f"{path} finds the file this download has just moved to {'/'.join(twin.rel)!r}: "
        "the checkpoint has names that differ only in case, which this filesystem does not "
        "keep apart"
    )


def _is_new_file(placement: _Placement, found: os.stat_result | None) -> bool:
    """Whether *found*, at *placement*'s destination, looks like the file moved there.

    It does if it has the staged file's type, size and modification time, as they were
    just before the move (or just after it, under its number, where the staged file
    could not be looked up before). Its identity does not tell: a file's can change as
    it moves to another directory (FAT on Windows), and a file made once the new one is
    removed can be given the one the new file had. Only where the staged file could be
    looked up neither before the move nor, under its number, after it is its identity
    compared. Another process can put its own file there at any time, also between the
    move and the lookup after it, or change the new file; one that differs when the
    rollback looks it up is not taken for the new file, and so is neither removed nor
    replaced. One put there after that lookup still can be: nothing removes or replaces
    a file only if it is still the one that was looked up.
    """
    if found is None:
        return False
    staged = placement.staged
    if staged is None:
        return _identity(found) == placement.identity
    return (
        stat.S_IFMT(found.st_mode) == stat.S_IFMT(staged.st_mode)
        and found.st_size == staged.st_size
        and found.st_mtime_ns == staged.st_mtime_ns
    )


def _looks_alike(found: os.stat_result | None, other: os.stat_result) -> bool:
    """Whether *found* has *other*'s type, size and modification time."""
    return (
        found is not None
        and stat.S_IFMT(found.st_mode) == stat.S_IFMT(other.st_mode)
        and found.st_size == other.st_size
        and found.st_mtime_ns == other.st_mtime_ns
    )


def _write_manifest(staging: _Dir, staged: list[_Staged]) -> None:
    """Say which checkpoint file each staged file and backup is, for recovery by hand."""
    entries: dict[str, str] = {}
    for file in staged:
        entries[file.name] = entries[file.backup] = "/".join(file.rel)
    with staging.create_file(_MANIFEST) as f:
        # Readable UTF-8. A name that is not valid UTF-8 holds lone surrogates, which
        # become \udcXX escapes, so the file is still JSON that reads back the same.
        f.write(
            json.dumps(entries, indent=1, ensure_ascii=False).encode("utf-8", "backslashreplace")
        )


def _move_into_place(
    root: _Dir,
    staging: _Dir,
    staged: list[_Staged],
    known_dirs: dict[tuple[str, ...], tuple[int, int]],
    held: dict[tuple[str, ...], _Dir] | None = None,
    opened: dict[tuple[str, ...], _Dir] | None = None,
    kept: list[str] | None = None,
) -> None:
    """Move each staged file to its destination under *root*, all or nothing.

    A file already at a destination is first moved aside into *staging*; one that its
    directory, listed as the files are moved in, does not list under that name (see
    _Dir.lists), one this download has just moved in for another name of the checkpoint
    (see _moved_in_for_another), or an entry the name still finds once it is aside,
    makes the move fail. If any move
    fails, or the process is interrupted, the files moved in so far are taken out
    again and the originals restored; any that cannot be are left in *staging*.
    *known_dirs* holds the identities of the directories that existed when the
    destinations were checked, and *held* those of them held open (see _held_open).
    The directories opened on the way are kept in *opened* (see _Tree), and the names
    in *staging* of originals left there in *kept*. Downloads into *root* on this
    machine move their files in one after another (see _one_move_at_a_time).
    """
    with _one_move_at_a_time(root):
        tree = _Tree(root, staging, known_dirs, held, opened)
        _move_all(root, staging, staged, tree, [] if kept is None else kept)


@contextlib.contextmanager
def _one_move_at_a_time(root: _Dir) -> Iterator[None]:
    """Hold an exclusive lock (flock) on *root*'s descriptor while files are moved in.

    Moving files in at the same time, downloads of a checkpoint into one directory can
    each find a file another has just moved in where they moved the one there aside,
    and fail. Taking turns, they do not. A download waits for the others for
    _MOVE_WAIT_SECONDS at most (one may hang, or another user hold the lock), and goes
    ahead without the lock where it cannot be taken: with paths (Windows), with a
    descriptor for lookups only (see _open_dir_fd), or on a filesystem without such
    locks. Downloads on other machines (into a shared filesystem) need not take turns.
    """
    fd = root._fd
    locked = False
    if sys.platform != "win32" and fd is not None:
        deadline = time.monotonic() + _MOVE_WAIT_SECONDS
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    logger.warning(
                        "Another process has been moving files into %s for %d seconds; "
                        "moving these in regardless.",
                        root.path,
                        _MOVE_WAIT_SECONDS,
                    )
                    break
                time.sleep(0.05)
            except OSError:
                break
    try:
        yield
    finally:
        if sys.platform != "win32" and locked and fd is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)


def _move_all(
    root: _Dir, staging: _Dir, staged: list[_Staged], tree: _Tree, kept: list[str]
) -> None:
    """Move *staged* into place under *root* through *tree* (see _move_into_place)."""
    placements: list[_Placement] = []
    moved_to = tree.moved_to
    # What each directory files go into listed when last listed (see _Dir.lists): a
    # directory is listed as the first file whose name finds an entry there goes in,
    # and again for each entry that cannot be told to be one it listed under that name,
    # unchanged since the destinations were checked (every entry, where listings give
    # no inode numbers, as on sshfs, st_ctime is not a change time, as on Windows, or
    # a lookup need not show what is there now, as on a network filesystem).
    listings: dict[tuple[str, ...], dict[str, int | None]] = {}
    # Whether a lookup in each of them shows what is there now (see _lookups_fresh).
    fresh: dict[tuple[str, ...], bool] = {}
    # The checkpoint's paths, and directories files go into, that read as others of them
    # do regardless of case, which a filesystem that ignores case reads as one.
    alike = _read_alike(file.rel for file in staged)
    alike_dirs = _read_alike({file.rel[:-1] for file in staged})
    # The manifest's change time: it was written just before the files are moved in, so
    # an entry made once a directory has been listed for them has a later one (or the
    # same, within one tick of a coarse clock). An entry is told unchanged since the
    # destinations were checked only if its change time is earlier (see _Dir.lists).
    try:
        manifest = staging.lstat(_MANIFEST)
    except OSError:
        manifest = None
    written = None if manifest is None else manifest.st_ctime_ns
    # Where staging could not be made private, others can add entries there. They can
    # then replace the files in *root* as well (see _check_as_open_as), and what they
    # put in staging is not told apart from this download's files, except by the
    # lookups below, which do not take an entry of theirs for one of this download's.
    shared = _others_can_change(staging)
    try:
        try:
            for rel in sorted({file.rel[:-1] for file in staged}):
                tree.check_unmade(rel)
            for file in staged:
                parent, name = tree.get(file.rel[:-1], create=True), file.rel[-1]
                found = parent.lstat(name)
                if found is not None and stat.S_ISDIR(found.st_mode):
                    # Checked before the download too; this catches one created since, or
                    # one this download has made for a name that differs only in case.
                    raise tree.case_pair(parent, file.rel, moved=False) or IsADirectoryError(
                        f"{parent.path / name} is a directory"
                    )
                own = moved_to.get(file.rel[:-1], set())
                # Also those moved to the directory under another spelling of its path
                # that the filesystem reads as its own.
                own_read = tree.moved_as_read(file.rel[:-1]) if file.rel[:-1] in alike_dirs else own
                if found is not None and file.rel[:-1] not in fresh:
                    fresh[file.rel[:-1]] = _lookups_fresh(
                        parent.path if parent._fd is None else parent._fd
                    )
                if found is not None and not parent.lists(
                    name,
                    found,
                    existed=file.existed,
                    own=own_read,
                    known=listings.setdefault(file.rel[:-1], {}),
                    checked=(
                        file.checked
                        if file.checked is not None
                        and written is not None
                        and file.checked[1] < written
                        and fresh[file.rel[:-1]]
                        else None
                    ),
                ):
                    # Not listed under that name: another entry the filesystem now reads
                    # the name as (see below), made, or left as the only one, since the
                    # destinations were checked. One listed under it, by another download
                    # of the checkpoint, is replaced like any other; one this download has
                    # moved in under another spelling a filesystem that ignores case
                    # reads the same (see _lists_as) is not (see below).
                    key = _as_read(name)
                    try:
                        spellings = [
                            entry
                            for entry in parent.listdir()
                            if _as_read(entry) == key and entry != name
                        ]
                    except OSError:
                        # Not listed (a drop box, say): the file this download has just
                        # moved in for another name is told apart from its details.
                        twin = _moved_in_for_another(tree, placements, alike, file.rel, found)
                        if twin is not None:
                            raise _twins_collide(parent.path / name, twin) from None
                        spellings = []
                    case_pair = bool(spellings) and key in own_read
                    raise (_NamesCollide if case_pair else FileExistsError)(
                        f"{parent.path / name} "
                        + (
                            "was there when the download started, but its directory no "
                            "longer lists it under that name"
                            if file.existed
                            else "was not there when the download started, and its "
                            "directory does not list it under that name"
                        )
                        + (
                            # Trying again cannot help: the checkpoint has another file
                            # by a name this filesystem reads the same.
                            f", only as {', '.join(map(repr, spellings))}, where this "
                            "download has just moved another file of the checkpoint: the "
                            "checkpoint has names that differ only in case, which this "
                            "filesystem does not keep apart"
                            if case_pair
                            # Nor where the filesystem does not keep the case of names
                            # and the name is never matched by case alone (see
                            # _lists_as), if another download made it.
                            else f", only as {', '.join(map(repr, spellings))}, which does "
                            "not show that it is the same file. If another download of "
                            "the checkpoint moved its file there, on a filesystem that "
                            "does not keep the case of names, download into an empty "
                            "directory, one download at a time; otherwise, try again"
                            if spellings
                            else "; try again"
                        )
                    )
                # The file this download has just moved in for another name of the
                # checkpoint, which this filesystem reads the same: replacing it would lose
                # it, and moving it aside, take it for an original.
                twin = _moved_in_for_another(tree, placements, alike, file.rel, found)
                if twin is not None:
                    raise _twins_collide(parent.path / name, twin)
                placement = _Placement(file.rel, file.existed, staged_name=file.name)
                placements.append(placement)
                moved_aside = told = maybe_aside = looked = False
                try:
                    parent.move(name, staging, file.backup)
                    moved_aside = True
                except OSError as e:
                    if (
                        staging._fd is not None
                        and e.errno != errno.EXDEV
                        and (found is not None or not shared)
                    ):
                        # A network filesystem can report a failure for a rename that
                        # took effect, but not EXDEV, which says that the original is on
                        # another filesystem than staging. An entry of the original's
                        # type under the backup name is the original, even if it was
                        # given a new inode number (sshfs numbers a name it did not see
                        # renamed afresh): only this download adds entries to staging,
                        # or where others can, theirs have another owner. Where nothing
                        # was found there, another process can have made an entry since,
                        # which the rename moved: in private staging, any entry under the
                        # backup name is that one, also after ENOENT (which a retried
                        # rename gives), at the cost of a lookup for each new file. Where
                        # others can add entries, nothing tells theirs from it, and the
                        # failure is taken at its word, as it is if the entry cannot be
                        # looked up, and with paths (Windows), where a name in staging
                        # may not be this one's.
                        with contextlib.suppress(OSError):
                            aside = staging.lstat(file.backup)
                            told = True
                            moved_aside = aside is not None and (
                                found is None
                                or (
                                    stat.S_IFMT(aside.st_mode) == stat.S_IFMT(found.st_mode)
                                    and (not shared or aside.st_uid == found.st_uid)
                                )
                            )
                    if not told and found is not None and e.errno != errno.EXDEV:
                        # Not told from staging (with paths, or the lookup there failed):
                        # once the name no longer finds the original, the rename may have
                        # taken effect. After a failure that stops the move, the rollback
                        # looks for the original in staging, and says it could not tell
                        # where it is if it is not there; after ENOENT the download goes
                        # on, and only an entry there with the original's type, size and
                        # modification time, which a rename keeps, is taken for it, or any
                        # if staging cannot be looked in. A name that cannot be looked up
                        # (the share still down) is taken not to.
                        try:
                            now = parent.lstat(name)
                        except OSError:
                            now = None
                        if _identity(now) != _identity(found):
                            try:
                                maybe_aside = not isinstance(e, FileNotFoundError) or (
                                    _looks_alike(staging.lstat(file.backup), found)
                                )
                            except OSError:
                                maybe_aside = True
                    # Told as far as it can be; interrupted before, it is looked for below.
                    looked = True
                    if not isinstance(e, FileNotFoundError):
                        raise
                    # Nothing there to keep (or staging is gone, and the move below fails).
                finally:
                    # Once the rename has returned, the original is in staging. When
                    # interrupted around it, or as its failure was being told apart, it
                    # is if staging holds it, or cannot say (also when interrupted again
                    # as it looks). Where there was none, only an entry found there is
                    # taken for one made since, which the rename moved.
                    try:
                        if not (moved_aside or maybe_aside or looked):
                            if found is not None:
                                maybe_aside = _exists(staging, file.backup)
                            else:
                                with contextlib.suppress(OSError):
                                    maybe_aside = staging.lstat(file.backup) is not None
                    except BaseException:
                        maybe_aside = found is not None
                        raise
                    finally:
                        if moved_aside or maybe_aside:
                            placement.backup = file.backup
                            placement.unsure = not moved_aside
                moved = staging.lstat(file.backup) if moved_aside else None
                if moved is not None and stat.S_ISDIR(moved.st_mode):
                    # A directory took the file's place after the check above; rolling
                    # back moves it back.
                    raise IsADirectoryError(f"{parent.path / name} is a directory")
                twin = _moved_in_for_another(tree, placements, alike, file.rel, moved, gone=True)
                if twin is not None:
                    # As above, told apart only once moved aside: under another spelling
                    # of a name, a FUSE filesystem can still show the details of the entry
                    # the file moved in replaced. Rolling back moves it back.
                    placement.new_of = twin
                    raise _twins_collide(parent.path / name, twin)
                if parent.lstat(name) is not None:
                    # The name finds an entry though the one there, if any, is aside: one
                    # made since, or one the filesystem reads the name as now that no entry
                    # has it (an SMB server with "mangling method = hash" reads a mangled
                    # name as the long name it stands for). Moving the file in would
                    # replace it.
                    raise FileExistsError(
                        f"{parent.path / name} finds another file or directory once the one "
                        "there, if any, is moved aside (one the filesystem also reads that "
                        "name as, or one made since)"
                    )
                # With paths, another directory can have taken staging's name. With a
                # descriptor, staging is the same directory, and a filesystem that
                # numbers files afresh once it has forgotten them (sshfs) can have
                # given the staged file a new number: it is taken as it is now, so that
                # an interrupted move below still recognizes it.
                staged_now: os.stat_result | None = None
                if staging._fd is None:
                    placement.staged = staging.lstat(file.name)
                    if _identity(placement.staged) != file.identity:
                        raise FileNotFoundError(
                            f"{staging.path / file.name}, the staged copy of "
                            f"{'/'.join(file.rel)}, was removed or replaced (or the "
                            "filesystem renumbered it; try again)"
                        )
                else:
                    with contextlib.suppress(OSError):
                        staged_now = staging.lstat(file.name)
                        file.identity = _identity(staged_now) or file.identity
                    placement.staged = staged_now
                placement.identity = file.identity
                # Whether a failure the move reported was told apart from one that took
                # effect.
                settled = returned = False
                try:
                    staging.move(file.name, parent, name)
                    placement.moved_in = True
                    own.add(_as_read(name))
                    moved_to[file.rel[:-1]] = own
                    returned = True
                except OSError:
                    # As when the original was moved aside, the rename may have taken
                    # effect though it reported a failure, and the file have been given
                    # a new number. It did if staging, listed afresh, no longer holds
                    # the staged file and the destination holds an entry of its type and
                    # owner (where it could not be looked up before the move, those of
                    # every staged file: a regular file, owned as staging is). With
                    # paths, the lookup below tells.
                    if staging._fd is not None:
                        with contextlib.suppress(OSError):
                            if not _still_staged(staging, file.name):
                                now = parent.lstat(name)
                                kind, owner = (
                                    (stat.S_IFMT(staged_now.st_mode), staged_now.st_uid)
                                    if staged_now is not None
                                    else (stat.S_IFREG, os.fstat(staging._fd).st_uid)
                                )
                                placement.moved_in = (
                                    now is not None
                                    and stat.S_IFMT(now.st_mode) == kind
                                    and now.st_uid == owner
                                )
                            settled = True
                    raise
                finally:
                    # Once the rename has taken effect, or when interrupted around it if
                    # it is the same file, the entry there is taken as the one moved in,
                    # even if it no longer looks like it: the rollback undoes it only if
                    # it is still that entry and looks like the new file (see
                    # _is_new_file), so one another process put there since is left
                    # alone, as is any it puts there later. A file's identity can change
                    # as it moves to another directory (FAT on Windows), so it is not
                    # compared once the rename has taken effect.
                    try:
                        there = parent.lstat(name)
                    except BaseException as e:
                        if returned:
                            raise
                        # Interrupted around the move (also once it has recorded it), or
                        # its failure reported: an error here must not replace that one.
                        # Where the failure was not told apart from one that took
                        # effect, nor can it be now, so the rollback looks again (see
                        # _roll_back): once the move is recorded, it undoes it if what
                        # is there looks like the new file; before, only if that is the
                        # staged file, under its number or, if staging no longer holds
                        # it, another (as below). An interrupt here replaces it, as the
                        # rollback runs all the same.
                        if not (placement.moved_in or settled):
                            placement.maybe_moved_in = placement.unseen = True
                        if not isinstance(e, OSError):
                            raise
                        there = None
                    same = placement.moved_in or _identity(there) == file.identity
                    if not same and not settled and _is_new_file(placement, there):
                        # Interrupted around the move, or its failure not told apart,
                        # and an entry there that looks like the new file under another
                        # number: the staged file, given a new one as it moved to another
                        # directory (FAT on Windows), if staging no longer holds it. If
                        # staging cannot be listed (or the download is interrupted again
                        # as it is), that cannot be told; and elsewhere than on such a
                        # filesystem, an entry under another number is not the one moved
                        # but another process's (another download of the checkpoint that
                        # does not take turns with this one, say). It is not taken for
                        # the new file here: the rollback lists staging again, and if it
                        # still cannot, leaves it alone, but names it (see _roll_back).
                        try:
                            same = not _still_staged(staging, file.name)
                        except BaseException as e:
                            placement.maybe_moved_in = True
                            if not isinstance(e, OSError):
                                raise
                    # The staged file found there: the rename has taken effect.
                    placement.moved_in = same
                    if same:
                        placement.installed = _identity(there)
                        if placement.staged is None and _is_new_file(placement, there):
                            # Known by its number alone so far: also by how it looks
                            # now, in case another process writes into it in place. Not
                            # by how an entry under another number looks, even once
                            # staging no longer holds the staged file (renumbered as it
                            # moved, as on FAT or sshfs): another process may have put
                            # its own there since the move took effect, and how the new
                            # file looked is not known to tell the two apart. The
                            # rollback leaves such an entry in place, and names it, as
                            # after a move that returned.
                            placement.staged = there
            if root._fd is None:
                # With paths, a directory renamed as the last of its files moved in (after
                # tree.get checked it) can have them split between it and another put in
                # its place: each must still be the one they went into.
                for rel in moved_to:
                    if rel:
                        tree.check_in_place(rel)
            # Every original moved aside is left in staging, to be deleted with it: by name
            # as well, as a server can leave one out of its listings (see
            # _Dir.remove_staging).
            kept.extend(p.backup for p in placements if p.backup is not None)
        except BaseException as e:
            # An entry where a file goes that this download did not expect (see the
            # checks above), or a directory made where it was to make one: another
            # process may be moving files in too, as another download of the checkpoint
            # does, and rely on the files this one has moved in (see _roll_back). Not
            # one this download moved or made for another name of the checkpoint.
            others = isinstance(e, FileExistsError) and not isinstance(e, _NamesCollide)
            # Until the rollback has returned, every original moved aside may still be in
            # staging, which need not list it (see _Dir.remove_staging): an interrupt
            # while it runs keeps them all.
            kept.extend(p.backup for p in placements if p.backup is not None)
            try:
                failed = _roll_back(tree, staging, placements, others)
                kept[:] = [p.backup for p in failed if p.backup is not None]
                unrestored = _describe(staging, failed)
            except BaseException:
                moved = ["/".join(p.rel) for p in placements if p.moved_in or p.maybe_moved_in]
                aside = [
                    f"{'/'.join(p.rel)} as {p.backup}"
                    if p.new_of is None
                    else f"{p.backup} (not an original: the file moved in for "
                    f"{'/'.join(p.new_of.rel)})"
                    for p in placements
                    if p.backup
                ]
                logger.warning(
                    "Interrupted while undoing the move into %s: the new files moved in "
                    "may still be there (%s), and the originals moved aside, unless already "
                    "put back, are kept in %s (%s there lists them): %s.",
                    root.path,
                    ", ".join(moved) or "none",
                    staging.path,
                    _MANIFEST,
                    ", ".join(aside) or "none",
                )
                raise
            interrupted = not isinstance(e, OSError)
            try:
                # Last, so that an interrupt here still leaves the originals in kept.
                if not others:
                    tree.remove_made()
            except BaseException:
                interrupted = True
                raise
            finally:
                # Where no error raised below names them, say where the originals are.
                if interrupted and unrestored:
                    logger.warning(
                        "Interrupted while moving files into %s; %s.", root.path, unrestored
                    )
            if interrupted:
                raise
            outcome = (
                f"The move was not entirely undone: {unrestored}."
                if unrestored
                else "Files already there were restored."
            )
            raise WeightsDownloadError(
                f"Failed to move the downloaded files into {root.path}: {e}. {outcome}"
            ) from e
    finally:
        tree.close()


def _roll_back(
    tree: _Tree, staging: _Dir, placements: list[_Placement], others: bool = False
) -> list[_Placement]:
    """Undo *placements* in reverse; return those that could not be undone.

    A destination that no longer holds the file this download put there (another
    download's, say) is left alone, and the original moved aside from it is kept in
    staging. So is one whose original was gone when it was to be moved aside. If
    *others* may be moving files into the same destinations, nothing is undone: every
    destination is left as it is, and every original moved aside kept in staging.
    """
    failed: list[_Placement] = []
    for placement in reversed(placements):
        if (
            placement.backup is None
            and placement.installed is None
            and not (placement.moved_in or placement.maybe_moved_in)
        ):
            # Nothing was changed there, even if its directory can no longer be reached.
            continue
        name = placement.rel[-1]
        try:
            parent = tree.get(placement.rel[:-1])
            found = parent.lstat(name)
            placement.unseen = False
            there = _identity(found)
            if placement.maybe_moved_in and there is not None and there == placement.identity:
                # The staged file, under its number: the move in took effect.
                placement.moved_in, placement.maybe_moved_in = True, False
            if placement.moved_in and placement.installed is None:
                # Its identity was not taken (interrupted before the lookup after the
                # move, or that lookup failed or found nothing): the file there is the
                # new one, as it is once the move has taken effect, if it looks like it.
                placement.installed = there
            # Not one another process has put there since (see _is_new_file): the entry
            # found there just after the move, or the staged file itself (which another
            # download of the checkpoint may have moved aside and back since), if it
            # still looks like the new file.
            ours = (
                there is not None
                and there in (placement.installed, placement.identity)
                and _is_new_file(placement, found)
            )
            if placement.maybe_moved_in and not ours and _is_new_file(placement, found):
                # Whether the move in took effect was not told (see _move_all), and what
                # is there looks like the new file under another number: the staged
                # file, renumbered as it moved (FAT), if staging, listed afresh, no
                # longer holds it; another process's if it does. If staging cannot be
                # listed, it is left alone, and named (see _describe). Where the move did
                # take effect, a file alike that another process has put there since in
                # place of the new one (another download of the checkpoint that does not
                # take turns with this one, having moved the new one aside) is not told
                # apart from it, and is removed, or replaced by the original.
                with contextlib.suppress(OSError):
                    ours = not _still_staged(staging, placement.staged_name)
                    placement.moved_in, placement.maybe_moved_in = ours, False
            if placement.backup is not None:
                aside = staging.lstat(placement.backup)
                if aside is None:
                    failed.append(placement)  # Something else removed it from staging.
                elif others:
                    # Another process moving files in may have moved one there after the
                    # original was moved aside, and this download replaced it (another
                    # download of the checkpoint, that may have finished), or may hold
                    # what is there aside, about to move its own in: moving the original
                    # back would replace the file that one relies on, or be left there
                    # once it has finished.
                    placement.left_in_place = ours
                    failed.append(placement)
                elif there is None or ours:
                    # Moving the original back also replaces the new file.
                    try:
                        staging.move(placement.backup, parent, name)
                    except OSError:
                        placement.unsure = True
                        # As when it was moved aside, the rename may have taken effect
                        # though it reported a failure. With a descriptor, it did if
                        # staging, listed afresh (a cached lookup can still show the
                        # name), no longer holds the original, and the destination holds
                        # an entry of its type, size and modification time, which a
                        # rename keeps: a listing can leave out an original that is
                        # still there (an SMB server set to hide unwriteable files leaves
                        # out one the user cannot write, such as a teammate's). Where the
                        # new file found there has all three too (written within one
                        # tick of a coarse clock), the entry must also be another one;
                        # elsewhere it need not be (sshfs keeps the number it gave a
                        # name when a rename it saw fail took effect). With paths,
                        # another directory may have taken staging's name.
                        if staging._fd is None or _still_staged(staging, placement.backup):
                            raise
                        back = parent.lstat(name)
                        if not (
                            _looks_alike(back, aside)
                            and (_identity(back) != there or not _looks_alike(found, aside))
                        ):
                            raise
                else:
                    failed.append(placement)
            elif ours and (placement.existed or others):
                # The file there when the download started was gone when it was to be
                # moved aside (another download of the checkpoint had moved it aside,
                # say, and may have finished), or another process moving files in may
                # have moved one there just before this download replaced it (as above):
                # the new file is left in its place.
                placement.left_in_place = True
                failed.append(placement)
            elif ours:
                try:
                    parent.unlink(name)
                except FileNotFoundError:
                    pass
                except OSError:
                    # A network filesystem can report a failure for a removal that took
                    # effect: it did if the name no longer finds the new file.
                    if _identity(parent.lstat(name)) == there:
                        raise
            elif found is not None and placement.moved_in:
                # The new file was moved there, but what is there now does not look like
                # it: changed or replaced since, by another process or the filesystem.
                # It is left alone, and said so.
                placement.changed = True
                failed.append(placement)
            elif placement.maybe_moved_in and _is_new_file(placement, found):
                # It may be the new file, or another process's that looks like it: it
                # is left alone, and said so.
                failed.append(placement)
        except OSError:
            if placement.unseen and placement.backup is None:
                # Whether the move in took effect was not told, and the destination
                # cannot be looked up: it did not if staging, listed afresh, still holds
                # the staged file, and then nothing was changed there.
                with contextlib.suppress(OSError):
                    if _still_staged(staging, placement.staged_name):
                        continue
            failed.append(placement)
    # A file moved in for another name of the checkpoint, which this filesystem reads the
    # same, and moved aside again (see _move_all) is not an original: one that could not
    # be moved back is given its staged name again, which the manifest says it is, and
    # deleted with staging.
    left: list[_Placement] = []
    for placement in failed:
        twin = placement.new_of
        if twin is not None and placement.backup is not None:
            with contextlib.suppress(OSError):
                if (
                    staging.lstat(placement.backup) is not None
                    and staging.lstat(twin.staged_name) is None
                ):
                    staging.move(placement.backup, staging, twin.staged_name)
                    continue
        left.append(placement)
    return left


def _describe(staging: _Dir, failed: list[_Placement]) -> str:
    """Say where the files of placements that could not be undone are; empty if none."""
    kept: list[str] = []
    lost: list[str] = []
    unsure: list[str] = []
    unknown: list[str] = []
    left: list[str] = []
    replaced: list[str] = []
    added: list[str] = []
    swapped: list[str] = []
    changed: list[str] = []
    alike: list[str] = []
    unseen: list[str] = []
    twins: list[str] = []
    for p in failed:
        path = "/".join(p.rel)
        if p.backup is None:
            if p.changed:
                changed.append(path)
            elif p.maybe_moved_in:
                (unseen if p.unseen else alike).append(path)
            elif not p.left_in_place:
                left.append(path)
            else:
                (replaced if p.existed else added).append(path)
            continue
        try:
            aside: bool | None = staging.lstat(p.backup) is not None
        except OSError:
            aside = None  # Unknown; not claimed gone.
        if p.new_of is not None:
            # Not an original, and not said to be one (see _move_all); once gone from
            # staging, it was moved back, or nothing is left of it to say.
            if aside is not False:
                twins.append(f"{'/'.join(p.new_of.rel)} as {p.backup}")
            continue
        if p.unsure and not aside:
            # Where the move may not have taken effect, or the move back may have, an
            # original that cannot be looked up in staging is not said to be kept there.
            if aside is False:
                unsure.append(path)
            else:
                unknown.append(f"{path} as {p.backup}")
        elif aside is False:
            lost.append(path)
        elif p.left_in_place:
            swapped.append(f"{path} as {p.backup}")
        else:
            kept.append(f"{path} as {p.backup}")
    notes: list[str] = []
    if kept:
        notes.append(
            f"the originals are kept in {staging.path} ({_MANIFEST} there lists them): "
            f"{', '.join(kept)}"
        )
    if lost:
        notes.append(
            f"the originals of {', '.join(lost)} were moved aside into {staging.path} "
            "and then removed from it by another process"
        )
    if unsure:
        notes.append(
            f"the originals of {', '.join(unsure)} are not in {staging.path}, but whether "
            "they were moved there, or back, could not be told (the move was interrupted "
            "or reported a failure that may have taken effect): check what their "
            "destinations hold"
        )
    if unknown:
        notes.append(
            f"these originals may be kept in {staging.path} ({_MANIFEST} there lists them), "
            "or be at their destinations: whether they were moved there, or back, could not "
            "be told (the move was interrupted or reported a failure that may have taken "
            f"effect, and {staging.path} could not be looked in): {', '.join(unknown)}; "
            "check both"
        )
    if twins:
        notes.append(
            f"these files moved in were moved aside into {staging.path} again, for names "
            "of the checkpoint that this filesystem reads as theirs, and could not be moved "
            f"back; they are not originals: {', '.join(twins)}"
        )
    if left:
        notes.append(f"these new files could not be removed: {', '.join(left)}")
    if changed:
        notes.append(
            "these destinations, where new files were moved, now hold files that do not "
            "look like them (changed or replaced since, by another process or the "
            f"filesystem), left as they are: {', '.join(changed)}"
        )
    if alike:
        notes.append(
            "these destinations may hold the new files, left as they are: what was found "
            "there looked like them under other numbers (as FAT gives a file that moves), "
            "and whether it was this download's or another process's could not be told "
            f"({staging.path} could not be listed after a move that was interrupted or "
            f"reported a failure): {', '.join(alike)}"
        )
    if unseen:
        notes.append(
            "these destinations may hold the new files, left as they are: whether the "
            "move into them took effect could not be told (it was interrupted or reported "
            f"a failure, and they could not be looked up): {', '.join(unseen)}"
        )
    if replaced:
        notes.append(
            "these new files were left in place of originals that were gone when they "
            f"were to be moved aside (another download may have moved them): {', '.join(replaced)}"
        )
    # Left in place as another process may be moving files in (see _roll_back).
    others = (
        "as another process may be moving files there too (another download of the "
        "checkpoint may have moved its own there, which this one replaced)"
    )
    if added:
        notes.append(
            "these new files were left where there were none when the download started, "
            f"{others}: {', '.join(added)}"
        )
    if swapped:
        notes.append(
            f"these new files were left in place, {others}, and the originals they "
            f"replaced are kept in {staging.path} ({_MANIFEST} there lists them): "
            f"{', '.join(swapped)}"
        )
    if kept or swapped:
        # The staging directory is kept whole (see _Dir.remove_staging).
        notes.append(
            "to finish, download again (then delete the staging directory, which also "
            "holds the files downloaded), or move the originals back by hand"
        )
    return "; ".join(notes)


def _still_staged(staging: _Dir, name: str) -> bool:
    """Whether *staging*, listed afresh, lists *name* (a name the download gives an entry
    there), in any case: an SMB server set not to keep the case of names stores its own."""
    return name in (entry.lower() for entry in staging.listdir())


def _exists(directory: _Dir, name: str) -> bool:
    try:
        return directory.lstat(name) is not None
    except OSError:
        return True  # Unknown; do not claim it is gone.


def _as_utc(moment: datetime) -> datetime:
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


class _HttpOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follow redirects only to http(s) URLs; urllib alone also follows them to ftp."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        if urllib.parse.urlsplit(newurl).scheme not in _HTTP_SCHEMES:
            raise WeightsDownloadError("Refusing to follow a redirect to a non-HTTP URL.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open_url(url: str) -> http.client.HTTPResponse:
    # Built per call so proxy settings are read from the environment as urlopen does.
    opener = urllib.request.build_opener(_HttpOnlyRedirectHandler)
    return opener.open(url, timeout=60)


def _download_file(
    url: str,
    directory: _Dir,
    file_name: str,
    name: str,
    *,
    on_progress: Callable[[], None] | None = None,
) -> tuple[int, int]:
    """Stream the signed URL of checkpoint file *name* to *file_name* in *directory*.

    Returns (st_dev, st_ino) of the file it created. Fails on a truncated body.
    *on_progress* is called after each chunk is written. Network failures become
    WeightsDownloadError here; local file errors propagate as OSError.
    """
    if urllib.parse.urlsplit(url).scheme not in _HTTP_SCHEMES:
        raise WeightsDownloadError(f"Refusing to download {name!r} from a non-HTTP URL.")

    def network_error(e: Exception) -> WeightsDownloadError:
        # OSError covers URLError/HTTPError, timeouts and dropped connections;
        # HTTPException covers a body that ends early (IncompleteRead).
        return WeightsDownloadError(
            f"Failed to download {name!r}: {e}. "
            "The signed URL may have expired or the connection dropped; try downloading again."
        )

    try:
        response = _open_url(url)
    except (OSError, http.client.HTTPException) as e:
        raise network_error(e) from e
    received = 0
    with response, directory.create_file(file_name) as f:
        # All the fields: http.client reads only the first, and ignores a list of lengths.
        fields = response.headers.get_all("Content-Length")
        try:
            expected = _content_length(fields)
        except ValueError:
            raise WeightsDownloadError(
                f"Failed to download {name!r}: the server sent a malformed Content-Length "
                f"({', '.join(fields or [])!r}), so whether all of it arrived cannot be "
                "checked. Try downloading again."
            ) from None
        while True:
            try:
                # read1, not read: read waits for a whole chunk, however long the body
                # takes to trickle in (the socket timeout bounds only each wait for more),
                # while read1 returns what has arrived. So on_progress, which keeps a
                # temporary export alive, runs at least once per socket timeout.
                chunk = response.read1(_CHUNK_SIZE)
            except (OSError, http.client.HTTPException) as e:
                raise network_error(e) from e
            if not chunk:
                break
            f.write(chunk)
            received += len(chunk)
            if on_progress is not None:
                on_progress()
        # Taken once the data is written: some filesystems number a file by where its
        # data starts (FAT on macOS), and an empty file has none yet.
        f.flush()
        try:
            found = os.fstat(f.fileno())
        except OSError:
            # CPython 3.12.0 cannot fstat a file on FAT or exFAT on Windows. Staging is
            # private, so the name still leads to the file just written.
            found = None
    if found is None:
        found = directory.lstat(file_name)
        if found is None:
            raise FileNotFoundError(
                errno.ENOENT, "Removed while it was written", str(directory.path / file_name)
            )
    if expected is not None and received != expected:
        raise WeightsDownloadError(
            f"Download of {name!r} is incomplete ({received} of {expected} bytes). "
            "Check your network connection and try again."
        )
    return (found.st_dev, found.st_ino)


def _content_length(fields: Sequence[str] | None) -> int | None:
    """The length the Content-Length *fields* give; None if there are none.

    A list of one length repeated, as an intermediary that joins repeated fields sends
    (RFC 9110, section 8.6), gives that length. Raises ValueError for any other value:
    lengths that differ, or text that is not a length, leave the body's length unknown,
    and a response framed so is to be discarded (RFC 9112, section 6.3).
    """
    if not fields:
        return None
    parts = [part.strip(" \t") for field in fields for part in field.split(",")]
    if not all(re.fullmatch(r"[0-9]+", part) for part in parts):
        raise ValueError(f"not a length: {fields!r}")
    # int raises ValueError too for more digits than sys.get_int_max_str_digits allows.
    lengths = {int(part) for part in parts}
    if len(lengths) != 1:
        raise ValueError(f"lengths that differ: {fields!r}")
    return lengths.pop()
