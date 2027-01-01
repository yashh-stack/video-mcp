import asyncio
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from starlette.testclient import TestClient

from video_mcp.errors import ErrorCode, MCPVideoError
from video_mcp.providers.elevenlabs import (
    ElevenLabsProvider,
    _is_rate_limit,
    _validate_voice_id,
    get_audio_duration,
)
from video_mcp.providers.kling import KlingProvider, _is_server_or_rate_limit_error
from video_mcp.server import create_http_app, validate_server_bind
from video_mcp.tools.character import _get_profile_path
from video_mcp.tools.edit import _escape_ffmpeg_filter_path, add_subtitles


class _FakeStreamResponse:
    """Minimal async streaming response context manager for unit tests."""

    def __init__(self, status_code: int, chunks: list[bytes]) -> None:
        self.status_code = status_code
        self._chunks = chunks

    async def __aenter__(self) -> "_FakeStreamResponse":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def aiter_bytes(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk


# ── Server Auth & Public Bind Tests ──────────────────────────────────────────


def test_bearer_auth_health_open_and_mcp_protected() -> None:
    app = create_http_app(api_key="super-secret-token")
    client = TestClient(app, raise_server_exceptions=False)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    missing = client.post("/mcp", json={})
    assert missing.status_code == 401
    assert missing.headers.get("www-authenticate") == "Bearer"

    wrong_scheme = client.post("/mcp", headers={"Authorization": "Basic abc"}, json={})
    assert wrong_scheme.status_code == 401

    wrong_token = client.post("/mcp", headers={"Authorization": "Bearer wrong-token"}, json={})
    assert wrong_token.status_code == 401

    authorized = client.post(
        "/mcp",
        headers={"Authorization": "Bearer super-secret-token"},
        json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
    )
    assert authorized.status_code != 401


@pytest.mark.asyncio
async def test_bearer_auth_non_ascii_header_returns_401() -> None:
    app = create_http_app(api_key="super-secret-token")
    messages: list[dict[str, object]] = []

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict[str, object]) -> None:
        messages.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/mcp",
        "raw_path": b"/mcp",
        "query_string": b"",
        "headers": [(b"authorization", b"Bearer \xe9")],
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
    }

    await app(scope, receive, send)
    start_msg = next(m for m in messages if m["type"] == "http.response.start")
    assert start_msg["status"] == 401


def test_validate_server_bind_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VIDEO_MCP_ENV", raising=False)
    for host in ("0.0.0.0", "::", " 0.0.0.0 ", " :: "):
        with pytest.raises(RuntimeError, match="VIDEO_MCP_API_KEY"):
            validate_server_bind(host, None)

    validate_server_bind("0.0.0.0", "valid-key")
    validate_server_bind("::", "valid-key")
    validate_server_bind("127.0.0.1", None)

    monkeypatch.setenv("VIDEO_MCP_ENV", "local")
    validate_server_bind("0.0.0.0", None)
    validate_server_bind("::", None)


# ── Kling Provider Tests ─────────────────────────────────────────────────────


def test_kling_retry_predicate_matches_retryable_mcp_errors() -> None:
    assert _is_server_or_rate_limit_error(
        MCPVideoError("rate limit", ErrorCode.QUOTA_EXCEEDED, status_code=429)
    )
    assert _is_server_or_rate_limit_error(
        MCPVideoError("server error", ErrorCode.PROVIDER_ERROR, status_code=503)
    )
    assert not _is_server_or_rate_limit_error(
        MCPVideoError("bad auth", ErrorCode.PROVIDER_ERROR, status_code=401)
    )
    assert not _is_server_or_rate_limit_error(
        MCPVideoError("bad request", ErrorCode.PROVIDER_ERROR, status_code=400)
    )
    assert _is_server_or_rate_limit_error(httpx.ConnectError("boom"))


@pytest.mark.asyncio
async def test_kling_request_retries_on_500() -> None:
    provider = KlingProvider(api_key="test-key")
    responses = [
        httpx.Response(500, text="temporary failure"),
        httpx.Response(200, json={"data": {"balance": 42}}),
    ]
    call_count = 0

    async def fake_request(*args: object, **kwargs: object) -> httpx.Response:
        nonlocal call_count
        resp = responses[call_count]
        call_count += 1
        return resp

    with (
        patch("video_mcp.providers.kling.httpx.AsyncClient.request", side_effect=fake_request),
        patch("asyncio.sleep", new_callable=AsyncMock),
    ):
        resp = await provider._request("GET", "/account/quota")

    assert resp.status_code == 200
    assert call_count == 2


@pytest.mark.asyncio
async def test_kling_poll_job_uses_asyncio_sleep_not_httpbin() -> None:
    provider = KlingProvider(api_key="test-key")
    responses = [
        httpx.Response(200, json={"data": {"task_status": "processing"}}),
        httpx.Response(200, json={"data": {"task_status": "succeed", "video_url": "https://x"}}),
    ]
    with (
        patch.object(provider, "_request", side_effect=responses),
        patch("video_mcp.providers.kling.asyncio.sleep", new_callable=AsyncMock) as mock_asleep,
        patch("video_mcp.providers.kling.httpx.AsyncClient") as mock_client,
    ):
        result = await provider.poll_job("job-1", timeout=10, interval=2)

    assert result["task_status"] == "succeed"
    mock_asleep.assert_awaited_once_with(2)
    mock_client.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_url",
    [
        "http://example.com/video.mp4",
        "file:///etc/passwd",
        "https:///no-host.mp4",
        "ftp://example.com/video.mp4",
    ],
)
async def test_kling_download_rejects_non_https_urls(bad_url: str, tmp_path: Path) -> None:
    provider = KlingProvider(api_key="test-key")
    with pytest.raises(MCPVideoError) as exc_info:
        await provider.download_video(bad_url, tmp_path / "out.mp4")
    assert exc_info.value.code == ErrorCode.INVALID_INPUT


@pytest.mark.asyncio
async def test_kling_download_enforces_max_size_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = KlingProvider(api_key="test-key")
    out_file = tmp_path / "too_big.mp4"
    oversized_chunk = b"ftyp" + b"\x00" * (2 * 1024 * 1024)

    fake_settings = MagicMock(max_file_size_mb=1)
    fake_client = MagicMock()
    fake_client.__aenter__ = AsyncMock(return_value=fake_client)
    fake_client.__aexit__ = AsyncMock(return_value=None)
    fake_client.stream = MagicMock(return_value=_FakeStreamResponse(200, [oversized_chunk]))

    with (
        patch("video_mcp.providers.kling.get_settings", return_value=fake_settings),
        patch("video_mcp.providers.kling.httpx.AsyncClient", return_value=fake_client),
        pytest.raises(MCPVideoError, match="exceeds max size limit"),
    ):
        await provider.download_video("https://cdn.example.com/big.mp4", out_file)

    assert not out_file.exists()


@pytest.mark.asyncio
async def test_kling_download_streams_valid_https_mp4(tmp_path: Path) -> None:
    provider = KlingProvider(api_key="test-key")
    out_file = tmp_path / "ok.mp4"
    valid_bytes = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 2048

    fake_settings = MagicMock(max_file_size_mb=5)
    fake_client = MagicMock()
    fake_client.__aenter__ = AsyncMock(return_value=fake_client)
    fake_client.__aexit__ = AsyncMock(return_value=None)
    fake_client.stream = MagicMock(
        return_value=_FakeStreamResponse(200, [valid_bytes[:512], valid_bytes[512:]])
    )

    with (
        patch("video_mcp.providers.kling.get_settings", return_value=fake_settings),
        patch("video_mcp.providers.kling.httpx.AsyncClient", return_value=fake_client),
    ):
        saved = await provider.download_video("https://cdn.example.com/ok.mp4", out_file)

    assert saved == out_file
    assert out_file.read_bytes() == valid_bytes


# ── ElevenLabs Provider Tests ────────────────────────────────────────────────


def test_elevenlabs_rate_limit_predicate() -> None:
    assert _is_rate_limit(MCPVideoError("429", ErrorCode.QUOTA_EXCEEDED, status_code=429))
    assert not _is_rate_limit(MCPVideoError("500", ErrorCode.PROVIDER_ERROR, status_code=500))
    assert not _is_rate_limit(MCPVideoError("401", ErrorCode.PROVIDER_ERROR, status_code=401))


@pytest.mark.asyncio
async def test_elevenlabs_request_retries_on_429() -> None:
    provider = ElevenLabsProvider(api_key="test-key")
    responses = [
        httpx.Response(429, text="rate limited"),
        httpx.Response(200, json={"voices": []}),
    ]
    call_count = 0

    async def fake_request(*args: object, **kwargs: object) -> httpx.Response:
        nonlocal call_count
        resp = responses[call_count]
        call_count += 1
        return resp

    with (
        patch(
            "video_mcp.providers.elevenlabs.httpx.AsyncClient.request",
            side_effect=fake_request,
        ),
        patch("asyncio.sleep", new_callable=AsyncMock),
    ):
        resp = await provider._request("GET", "/voices")

    assert resp.status_code == 200
    assert call_count == 2


@pytest.mark.parametrize("good_id", ["adam", "voice_123", "EXAVITQu4vr4xnSDxMaL", "a-b_c"])
def test_elevenlabs_validate_voice_id_accepts_valid(good_id: str) -> None:
    assert _validate_voice_id(good_id) == good_id


@pytest.mark.parametrize(
    "bad_id",
    ["../admin", "adam/../../voices", "adam?key=1", "adam#frag", "", "a" * 65, "adam smith"],
)
def test_elevenlabs_validate_voice_id_rejects_invalid(bad_id: str) -> None:
    with pytest.raises(MCPVideoError) as exc_info:
        _validate_voice_id(bad_id)
    assert exc_info.value.code == ErrorCode.INVALID_INPUT


def test_elevenlabs_get_audio_duration_sets_timeout(tmp_path: Path) -> None:
    audio_file = tmp_path / "voice.mp3"
    audio_file.write_bytes(b"\x00" * 100)
    with patch("video_mcp.providers.elevenlabs.subprocess.run") as mock_run:
        mock_run.return_value = subprocess.CompletedProcess(
            args=[], returncode=0, stdout="3.5\n", stderr=""
        )
        duration = get_audio_duration(audio_file)

    assert duration == 3.5
    assert mock_run.call_args.kwargs.get("timeout") == 30


# ── Path Traversal & FFmpeg Subtitle Escaping Tests ──────────────────────────


def test_character_profile_path_sanitizes_traversal(tmp_path: Path) -> None:
    fake_settings = MagicMock(work_dir=tmp_path)
    with patch("video_mcp.tools.character.get_settings", return_value=fake_settings):
        profile_path = _get_profile_path("../bob")
        char_dir = (tmp_path / "characters").resolve()
        assert profile_path.resolve().parent == char_dir
        assert profile_path.name == "bob.json"

        with pytest.raises(MCPVideoError) as exc_info:
            _get_profile_path("../../")
        assert exc_info.value.code == ErrorCode.INVALID_INPUT


def _sim_av_get_token(text: str, term: str = "[],;:") -> tuple[str, str]:
    """Minimal simulation of FFmpeg libavutil/avstring.c av_get_token()."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c == "\\":
            i += 1
            if i < n:
                out.append(text[i])
        elif c == "'":
            i += 1
            while i < n and text[i] != "'":
                out.append(text[i])
                i += 1
        elif c in term:
            return "".join(out), text[i:]
        else:
            out.append(c)
        i += 1
    return "".join(out), ""


def test_ffmpeg_filter_path_escapes_special_chars() -> None:
    tricky = Path(r"/tmp/sub:title's,file;[1].srt")
    escaped = _escape_ffmpeg_filter_path(tricky)
    assert r"\:" in escaped
    assert r"'\''" in escaped
    assert r"\," in escaped
    assert r"\;" in escaped
    assert r"\[" in escaped
    assert r"\]" in escaped

    # Verify FFmpeg av_get_token() keeps the entire quoted filename as one token
    token, remainder = _sim_av_get_token(f"'{escaped}':force_style='x'")
    assert remainder == ":force_style='x'"
    assert "'" in token


def test_ffmpeg_filter_path_blocks_quote_injection() -> None:
    payload = Path("/tmp/x':evil=1,drawtext=text='hi.srt")
    escaped = _escape_ffmpeg_filter_path(payload)
    # Every apostrophe in the input must be encoded as '\'' (close, \', reopen)
    assert escaped.count(r"'\''") == 2
    token, remainder = _sim_av_get_token(f"'{escaped}':force_style='FontSize=20'")
    assert remainder == ":force_style='FontSize=20'"
    assert "drawtext" in token
    assert "evil=1" in token


def test_add_subtitles_quotes_filename_and_sets_timeout(tmp_path: Path) -> None:
    vid = tmp_path / "in.mp4"
    srt = tmp_path / "cap's,1;2:[a].srt"
    out = tmp_path / "out.mp4"
    vid.write_bytes(b"v")
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nHi\n", encoding="utf-8")
    out.write_bytes(b"o")

    with (
        patch("video_mcp.tools.edit.validate_input_path", side_effect=[vid, srt]),
        patch("video_mcp.tools.edit.validate_output_path", return_value=out),
        patch(
            "video_mcp.tools.edit.get_video_properties",
            return_value={"width": 1080, "height": 1920, "fps": 30, "duration": 1.0},
        ),
        patch("video_mcp.tools.edit.subprocess.run") as mock_run,
    ):
        mock_run.return_value = subprocess.CompletedProcess(args=[], returncode=0)
        asyncio.run(add_subtitles(str(vid), str(srt), output_path=str(out)))

    cmd = mock_run.call_args.args[0]
    vf_idx = cmd.index("-vf")
    vf_value = cmd[vf_idx + 1]
    assert vf_value.startswith("subtitles=filename='")
    assert r"'\''" in vf_value
    assert r"\," in vf_value
    assert r"\;" in vf_value
    assert r"\:" in vf_value
    assert r"\[" in vf_value
    assert r"\]" in vf_value
    filename_part = vf_value.removeprefix("subtitles=filename=")
    _token, remainder = _sim_av_get_token(filename_part)
    assert remainder.startswith(":force_style='")
    assert mock_run.call_args.kwargs.get("timeout") == 300
