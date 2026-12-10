"""Download checkpoint weights from Tinker storage."""

from __future__ import annotations

import http.client
import logging
import shutil
import tempfile
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import IO, Literal

import tinker

from tinker_cookbook.exceptions import WeightsDownloadError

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
_CHUNK_SIZE = 1 << 20
_HTTP_SCHEMES = ("https", "http")


def download(*, tinker_path: str, output_dir: str, base_url: str | None = None) -> str:
    """Download a checkpoint from Tinker storage to local disk.

    External weights checkpoints (``tinker://<run_id>/external_weights/<name>``) are
    downloaded directly. A training or sampler checkpoint is first exported as
    temporary external weights, the same way the ``tinker checkpoint download`` CLI
    does it: this loads the checkpoint into a short training session on its base
    model, downloads the exported files, then deletes the export and closes the
    session.

    Each file is fetched from a signed URL. Files whose path would land outside
    *output_dir* are rejected before anything is written. Files are moved into
    *output_dir* only once all of them have downloaded, and all together: if the
    download fails, files already in *output_dir* are left as they were.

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
            or a file would replace a directory in *output_dir*.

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
            f"Failed to export {tinker_path!r} for download. "
            "Check that the checkpoint path is valid and the checkpoint has not expired."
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
    *renew_ttl_seconds*, the checkpoint's TTL is reset each time, and at least every
    ``_KEEPALIVE_INTERVAL_SECONDS`` while files stream, so it outlives the download.
    Without it (a user's own checkpoint), the TTL is never touched.
    """
    last_renewal = time.monotonic()

    def sign() -> tinker.types.ExternalWeightsUrlsResponse:
        nonlocal last_renewal
        try:
            response = rest_client.get_external_weights_urls(tinker_path).result()
            if renew_ttl_seconds is not None:
                rest_client.set_checkpoint_ttl_from_tinker_path(
                    tinker_path, renew_ttl_seconds
                ).result()
                last_renewal = time.monotonic()
        except Exception as e:
            raise WeightsDownloadError(
                f"Failed to get download URLs for {tinker_path!r}. "
                "Check that the checkpoint path is valid and the checkpoint has not expired."
            ) from e
        return response

    def keepalive(ttl_seconds: int) -> None:
        nonlocal last_renewal
        if time.monotonic() - last_renewal < _KEEPALIVE_INTERVAL_SECONDS:
            return
        last_renewal = time.monotonic()
        try:
            rest_client.set_checkpoint_ttl_from_tinker_path(tinker_path, ttl_seconds).result()
        except Exception:
            # The export still has the rest of its TTL; the next renewal may succeed.
            logger.warning("Failed to renew the TTL of %s during the download.", tinker_path)

    on_progress = (lambda: keepalive(renew_ttl_seconds)) if renew_ttl_seconds is not None else None

    response = sign()
    if not response.urls:
        raise WeightsDownloadError(f"Checkpoint {tinker_path!r} has no files to download.")

    base = out.resolve()
    destinations: dict[str, Path] = {}
    for name in response.urls:
        dest = (out / name).resolve()
        if dest == base or not dest.is_relative_to(base):
            raise WeightsDownloadError(
                f"Unsafe file path {name!r} in checkpoint (path traversal). "
                "The checkpoint may be corrupted or malicious."
            )
        if dest.is_dir():
            raise WeightsDownloadError(
                f"Cannot download {name!r}: {dest} is a directory. "
                "Move it away or choose another output directory."
            )
        destinations[name] = dest

    # Files are staged and moved into place only once all of them are complete, so a
    # failed download leaves whatever *out* already holds untouched. Staging inside
    # *out* keeps the moves on one filesystem.
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base, prefix=".download-") as staging_dir:
        staged: dict[Path, Path] = {}
        for name, dest in sorted(destinations.items()):
            if datetime.now(UTC) >= _as_utc(response.expires) - _RESIGN_MARGIN:
                response = sign()
            url = response.urls.get(name)
            if url is None:
                raise WeightsDownloadError(
                    f"File {name!r} is no longer listed for {tinker_path!r}; try downloading again."
                )
            staged[dest] = Path(staging_dir) / "files" / dest.relative_to(base)
            _download_file(url, staged[dest], name, on_progress=on_progress)
        _move_into_place(staged, base)


def _move_into_place(staged: dict[Path, Path], base: Path) -> None:
    """Move each staged file to its destination, all or nothing.

    A file already at a destination is first moved aside into a backup directory. If
    any move fails, the files moved so far are taken out again and the originals
    restored. The backup directory is deleted only once no original is left in it.
    """
    backup_dir = Path(tempfile.mkdtemp(dir=base, prefix=".download-backup-"))
    moved: list[tuple[Path, Path | None]] = []
    try:
        for dest, staged_file in staged.items():
            if dest.is_dir():
                # Checked before the download too; this catches one created since.
                raise IsADirectoryError(f"{dest} is a directory")
            backup: Path | None = None
            if dest.exists() or dest.is_symlink():
                backup = backup_dir / dest.relative_to(base)
                backup.parent.mkdir(parents=True, exist_ok=True)
                dest.replace(backup)
            moved.append((dest, backup))
            dest.parent.mkdir(parents=True, exist_ok=True)
            staged_file.replace(dest)
    except OSError as e:
        unrestored: list[Path] = []
        for dest, backup in reversed(moved):
            try:
                dest.unlink(missing_ok=True)
                if backup is not None:
                    backup.replace(dest)
            except OSError:
                unrestored.append(dest)
        if unrestored:
            # Keep the backups: they may be the only copy of the user's files.
            raise WeightsDownloadError(
                f"Failed to move the downloaded files into {base}: {e}. "
                f"Could not restore {', '.join(str(d) for d in unrestored)}; "
                f"the files they replaced are kept in {backup_dir}."
            ) from e
        shutil.rmtree(backup_dir, ignore_errors=True)
        raise WeightsDownloadError(
            f"Failed to move the downloaded files into {base}: {e}. "
            "Files already there were restored."
        ) from e
    shutil.rmtree(backup_dir, ignore_errors=True)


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
    url: str, dest: Path, name: str, *, on_progress: Callable[[], None] | None = None
) -> None:
    """Stream one signed URL to *dest*, failing on a truncated body.

    *on_progress* is called after each chunk is written.
    """
    if urllib.parse.urlsplit(url).scheme not in _HTTP_SCHEMES:
        raise WeightsDownloadError(f"Refusing to download {name!r} from a non-HTTP URL.")
    received = 0
    expected: int | None = None
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with _open_url(url) as response, open(dest, "wb") as f:
            content_length = response.headers.get("Content-Length")
            expected = int(content_length) if content_length is not None else None
            while chunk := response.read(_CHUNK_SIZE):
                f.write(chunk)
                received += len(chunk)
                if on_progress is not None:
                    on_progress()
    except (OSError, http.client.HTTPException) as e:
        # OSError covers URLError/HTTPError, timeouts, dropped connections and a full
        # disk; HTTPException covers a body that ends early (IncompleteRead).
        raise WeightsDownloadError(
            f"Failed to download {name!r}: {e}. "
            "The signed URL may have expired or the connection dropped; try downloading again."
        ) from e
    if expected is not None and received != expected:
        raise WeightsDownloadError(
            f"Download of {name!r} is incomplete ({received} of {expected} bytes). "
            "Check your network connection and try again."
        )
