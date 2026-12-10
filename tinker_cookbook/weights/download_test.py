"""Tests for the download function, with the Tinker SDK and HTTP mocked."""

from __future__ import annotations

import http.client
import io
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest
import tinker

from tinker_cookbook.exceptions import WeightsDownloadError
from tinker_cookbook.weights._download import _HttpOnlyRedirectHandler, _open_url, download

EXTERNAL_PATH = "tinker://run-1/external_weights/my-export"
SAMPLER_PATH = "tinker://run-1/sampler_weights/final"
EXPORT_PATH = "tinker://run-2/external_weights/download"


class _FakeHTTPResponse:
    def __init__(
        self,
        body: bytes,
        content_length: int | None,
        on_read: Callable[[], None] | None = None,
    ):
        self._body = body
        self._on_read = on_read
        self.headers = {} if content_length is None else {"Content-Length": str(content_length)}

    def read(self, size: int) -> bytes:
        if self._on_read is not None:
            self._on_read()
        chunk, self._body = self._body[:size], self._body[size:]
        return chunk

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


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
) -> Iterator[MagicMock]:
    """Patch the ServiceClient constructor and URL opening; yields the opener mock."""

    def fake_open_url(url: str) -> _FakeHTTPResponse:
        body = bodies[url]
        sent = body if truncate_to is None else body[:truncate_to]
        return _FakeHTTPResponse(sent, content_length=len(body), on_read=on_read)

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

    def test_rejects_path_traversal_before_writing(self, tmp_path: Path):
        urls = {"ok.json": "https://storage/a", "../../escape.txt": "https://storage/b"}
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

        with _patched(
            service_client, {"https://storage/a": b"{}"}, on_read=user_creates_a_directory
        ):
            with pytest.raises(WeightsDownloadError, match="is a directory"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.json" / "keep.txt").read_bytes() == b"mine"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json"]

    def test_failed_move_restores_the_files_already_moved(self, tmp_path: Path):
        urls = {"a.json": "https://storage/a", "b.bin": "https://storage/b"}
        service_client, _, _ = _clients(_urls_response(urls))
        (tmp_path / "a.json").write_bytes(b"old")
        (tmp_path / "b.bin").write_bytes(b"old weights")
        b_dest = (tmp_path / "b.bin").resolve()
        real_replace = Path.replace
        failed = False

        def replace_failing_once_on_b(self: Path, target: str | Path) -> Path:
            # a.json is already in place when the new b.bin fails to move in.
            nonlocal failed
            if Path(target) == b_dest and not failed:
                failed = True
                raise OSError("disk full")
            return real_replace(self, target)

        bodies = {"https://storage/a": b"new", "https://storage/b": b"new weights"}
        with (
            _patched(service_client, bodies),
            patch.object(Path, "replace", replace_failing_once_on_b),
        ):
            with pytest.raises(WeightsDownloadError, match="were restored"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        assert failed
        assert (tmp_path / "a.json").read_bytes() == b"old"
        assert (tmp_path / "b.bin").read_bytes() == b"old weights"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json", "b.bin"]

    def test_originals_that_cannot_be_restored_are_kept(self, tmp_path: Path):
        service_client, _, _ = _clients(_urls_response({"b.bin": "https://storage/b"}))
        (tmp_path / "b.bin").write_bytes(b"old weights")
        b_dest = (tmp_path / "b.bin").resolve()
        real_replace = Path.replace

        def replace_never_reaching_b(self: Path, target: str | Path) -> Path:
            # Both the new file and the restored original fail to move in.
            if Path(target) == b_dest:
                raise OSError("disk full")
            return real_replace(self, target)

        bodies = {"https://storage/b": b"new weights"}
        with (
            _patched(service_client, bodies),
            patch.object(Path, "replace", replace_never_reaching_b),
        ):
            with pytest.raises(WeightsDownloadError, match="files they replaced are kept in"):
                download(tinker_path=EXTERNAL_PATH, output_dir=str(tmp_path))

        (backup_dir,) = tmp_path.glob(".download-backup-*")
        assert (backup_dir / "b.bin").read_bytes() == b"old weights"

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
            with pytest.raises(WeightsDownloadError, match="Failed to export"):
                download(tinker_path=SAMPLER_PATH, output_dir=str(tmp_path))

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

    def test_a_failed_ttl_renewal_does_not_stop_the_download(self, tmp_path: Path):
        service_client, rest_client, _ = _clients(_urls_response({"a.bin": "https://storage/a"}))
        rest_client.set_checkpoint_ttl_from_tinker_path.side_effect = [
            _future(None),
            RuntimeError("busy"),
            _future(None),
        ]

        with _slow_clock(seconds_per_read=400) as advance:
            with _patched(service_client, {"https://storage/a": b"abcd"}, on_read=advance):
                download(tinker_path=SAMPLER_PATH, output_dir=str(tmp_path))

        assert (tmp_path / "a.bin").read_bytes() == b"abcd"
        assert rest_client.set_checkpoint_ttl_from_tinker_path.call_count == 3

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


class TestRedirects:
    def _redirect(self, newurl: str) -> urllib.request.Request | None:
        request = urllib.request.Request("https://storage/a")
        return _HttpOnlyRedirectHandler().redirect_request(
            request, io.BytesIO(), 302, "Found", http.client.HTTPMessage(), newurl
        )

    @pytest.mark.parametrize("newurl", ["ftp://storage/a", "file:///etc/passwd"])
    def test_refuses_a_redirect_away_from_http(self, newurl: str):
        with pytest.raises(WeightsDownloadError, match="non-HTTP"):
            self._redirect(newurl)

    def test_follows_a_redirect_to_https(self):
        redirected = self._redirect("https://mirror/a")
        assert redirected is not None
        assert redirected.full_url == "https://mirror/a"

    def test_urls_are_opened_with_the_http_only_handler(self):
        with patch("tinker_cookbook.weights._download.urllib.request.build_opener") as build_opener:
            _open_url("https://storage/a")

        build_opener.assert_called_once_with(_HttpOnlyRedirectHandler)
        build_opener.return_value.open.assert_called_once_with("https://storage/a", timeout=60)
