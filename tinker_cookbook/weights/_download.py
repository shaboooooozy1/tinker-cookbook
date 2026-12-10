"""Download checkpoint weights from Tinker storage."""

from __future__ import annotations

import logging
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

import tinker

from tinker_cookbook.exceptions import WeightsDownloadError

logger = logging.getLogger(__name__)

# Lifetime of the temporary external-weights export made to download a training or
# sampler checkpoint (the same value the Tinker CLI uses). The export is deleted as
# soon as the download finishes; the TTL only bounds how long a failed cleanup lingers.
_EXPORT_TTL_SECONDS = 3600
# Signed URLs are fetched again when they are this close to expiring.
_RESIGN_MARGIN = timedelta(minutes=5)
_CHUNK_SIZE = 1 << 20


def download(*, tinker_path: str, output_dir: str, base_url: str | None = None) -> str:
    """Download a checkpoint from Tinker storage to local disk.

    External weights checkpoints (``tinker://<run_id>/external_weights/<name>``) are
    downloaded directly. A training or sampler checkpoint is first exported as
    temporary external weights, the same way the ``tinker checkpoint download`` CLI
    does it: this loads the checkpoint into a short training session on its base
    model, downloads the exported files, then deletes the export and closes the
    session.

    Each file is fetched from a signed URL. Files whose path would land outside
    *output_dir* are rejected before anything is written.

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
            the export or a download fails, or the checkpoint lists an unsafe file path.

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
    *renew_ttl_seconds*, the checkpoint's TTL is reset each time, so it outlives them.
    """

    def sign() -> tinker.types.ExternalWeightsUrlsResponse:
        try:
            response = rest_client.get_external_weights_urls(tinker_path).result()
            if renew_ttl_seconds is not None:
                rest_client.set_checkpoint_ttl_from_tinker_path(
                    tinker_path, renew_ttl_seconds
                ).result()
        except Exception as e:
            raise WeightsDownloadError(
                f"Failed to get download URLs for {tinker_path!r}. "
                "Check that the checkpoint path is valid and the checkpoint has not expired."
            ) from e
        return response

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
            staged[dest] = Path(staging_dir) / dest.relative_to(base)
            staged[dest].parent.mkdir(parents=True, exist_ok=True)
            _download_file(url, staged[dest], name)
        for dest, staged_file in staged.items():
            dest.parent.mkdir(parents=True, exist_ok=True)
            staged_file.replace(dest)


def _as_utc(moment: datetime) -> datetime:
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def _download_file(url: str, dest: Path, name: str) -> None:
    """Stream one signed URL to *dest*, failing on a truncated body."""
    if urllib.parse.urlsplit(url).scheme not in ("https", "http"):
        raise WeightsDownloadError(f"Refusing to download {name!r} from a non-HTTP URL.")
    received = 0
    expected: int | None = None
    try:
        with urllib.request.urlopen(url, timeout=60) as response, open(dest, "wb") as f:
            content_length = response.headers.get("Content-Length")
            expected = int(content_length) if content_length is not None else None
            while chunk := response.read(_CHUNK_SIZE):
                f.write(chunk)
                received += len(chunk)
    except urllib.error.URLError as e:
        raise WeightsDownloadError(
            f"Failed to download {name!r} from its signed URL. "
            "The URL may have expired — try downloading again."
        ) from e
    if expected is not None and received != expected:
        raise WeightsDownloadError(
            f"Download of {name!r} is incomplete ({received} of {expected} bytes). "
            "Check your network connection and try again."
        )
