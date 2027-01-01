import hmac
import os
from collections.abc import Awaitable, Callable
from typing import Any

import structlog
import uvicorn
from fastmcp import FastMCP
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from video_mcp.config import get_settings
from video_mcp.models.results import (
    AnalysisResult,
    AudioResult,
    BatchResult,
    CharacterProfile,
    JobStatus,
    ReelResult,
    VideoResult,
)
from video_mcp.models.schemas import ClipSequence, SceneRequest
from video_mcp.tools.analyze import analyze_video as _analyze_video_impl
from video_mcp.tools.analyze import video_quality_check as _video_quality_check_impl
from video_mcp.tools.assemble import assemble_reel as _assemble_reel_impl
from video_mcp.tools.audio import normalize_audio as _normalize_audio_impl
from video_mcp.tools.character import create_character_profile as _create_character_profile_impl
from video_mcp.tools.character import (
    generate_scene_with_character as _generate_scene_with_character_impl,
)
from video_mcp.tools.discovery import search_tools as _search_tools_impl
from video_mcp.tools.edit import add_subtitles as _add_subtitles_impl
from video_mcp.tools.edit import resize_to_platform as _resize_to_platform_impl
from video_mcp.tools.edit import trim_clip as _trim_clip_impl
from video_mcp.tools.generate import batch_generate_scenes as _batch_generate_scenes_impl
from video_mcp.tools.generate import check_generation_job as _check_generation_job_impl
from video_mcp.tools.generate import create_reel_from_brief as _create_reel_from_brief_impl
from video_mcp.tools.generate import generate_video_from_image as _generate_video_from_image_impl
from video_mcp.tools.generate import generate_voiceover as _generate_voiceover_impl

logger = structlog.get_logger()

_LOCAL_ENVS = frozenset({"local", "dev", "development"})


class BearerAuthMiddleware(BaseHTTPMiddleware):
    """Enforce constant-time Bearer token auth on HTTP routes except GET /health."""

    def __init__(self, app: Any, api_key: str) -> None:
        super().__init__(app)
        self._api_key = api_key

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        if request.method == "GET" and request.url.path == "/health":
            return await call_next(request)

        auth_header = request.headers.get("authorization", "")
        scheme, _, token = auth_header.partition(" ")
        if scheme.lower() != "bearer" or not token:
            return JSONResponse(
                {"error": "Unauthorized", "detail": "Missing or invalid Bearer token."},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )

        if not hmac.compare_digest(token.encode("utf-8"), self._api_key.encode("utf-8")):
            return JSONResponse(
                {"error": "Unauthorized", "detail": "Invalid API key."},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )

        return await call_next(request)


def validate_server_bind(bind_host: str, api_key: str | None) -> None:
    """Fail closed when binding to a wildcard host without VIDEO_MCP_API_KEY outside local dev."""
    env = os.getenv("VIDEO_MCP_ENV", "").lower()
    is_local_dev = env in _LOCAL_ENVS
    normalized_host = bind_host.strip()
    if normalized_host in {"0.0.0.0", "::"} and not api_key and not is_local_dev:
        raise RuntimeError(
            f"Refusing to bind to {normalized_host} without VIDEO_MCP_API_KEY "
            "outside local development. Set VIDEO_MCP_API_KEY or run with VIDEO_MCP_ENV=local."
        )


# Initialize FastMCP Server
mcp = FastMCP(
    "video-mcp",
    version="0.1.0",
)


@mcp.custom_route("/health", methods=["GET"])
async def health_check(_request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "server": "video-mcp", "version": "0.1.0"})


# Startup hook
@mcp.resource("video-mcp://help")
def get_help() -> str:
    """Returns documentation and quick-start tips."""
    return (
        "Video-MCP is an AI-native video generation Model Context Protocol server.\n"
        "To get started, try calling create_reel_from_brief with a narrative script."
    )


@mcp.resource("video-mcp://providers")
def get_providers() -> str:
    """Returns configured video and audio providers status."""
    settings = get_settings()
    kling = "Configured" if settings.kling_api_key else "Missing"
    el = "Configured" if settings.elevenlabs_api_key else "Missing"
    hailuo = "Configured" if settings.hailuo_api_key else "Missing"
    veo = "Configured" if settings.veo_api_key else "Missing"
    return f"Kling: {kling}\nElevenLabs: {el}\nHailuo: {hailuo}\nVeo: {veo}"


@mcp.resource("video-mcp://credits")
def get_credits() -> str:
    """Returns estimated credits statement."""
    return "Check provider balances by initializing provider wrappers."


@mcp.prompt("create_reel_prompt")
def create_reel_prompt(
    topic: str,
    style: str = "pixar",
    duration: int = 60,
    platform: str = "instagram",
) -> str:
    """Prompt template to construct script briefs."""
    return (
        f"You are a viral reel script writer. Write a structured script about {topic} "
        f"suited for an {platform} reel. Total duration target is {duration} seconds. "
        f"Describe 6-8 visual scenes styled in {style} using [SCENE] or paragraph breaks."
    )


# 1. create_reel_from_brief
@mcp.tool()
async def create_reel_from_brief(  # noqa: PLR0917
    script: str,
    style: str = "pixar",
    platform: str = "instagram",
    provider: str = "kling",
    voice_id: str = "adam",
    character_name: str | None = None,
    output_path: str | None = None,
) -> ReelResult:
    """
    Generate a full captioned short-form video reel from a narration script.

    This is the flagship orchestrator tool that handles voiceover generation,
    scene decomposition, parallel clip creation, timeline stitching, and captions.
    """
    return await _create_reel_from_brief_impl(
        script=script,
        style=style,
        platform=platform,
        provider=provider,
        voice_id=voice_id,
        character_name=character_name,
        output_path=output_path,
    )


# 2. generate_video_from_image
@mcp.tool()
async def generate_video_from_image(  # noqa: PLR0917
    image_path: str,
    motion_prompt: str,
    duration: int = 5,
    aspect_ratio: str = "9:16",
    provider: str = "kling",
    model: str = "auto",
    audio_prompt: str | None = None,
) -> VideoResult:
    """Generate a short video clip from an input image using Kling, Hailuo, or Veo."""
    return await _generate_video_from_image_impl(
        image_path=image_path,
        motion_prompt=motion_prompt,
        duration=duration,
        aspect_ratio=aspect_ratio,
        provider=provider,
        model=model,
        audio_prompt=audio_prompt,
    )


# 3. generate_voiceover
@mcp.tool()
async def generate_voiceover(
    script: str,
    voice_id: str = "adam",
    speed: float = 0.95,
    output_path: str | None = None,
) -> AudioResult:
    """Generate professional Text-to-Speech audio voiceover using ElevenLabs."""
    return await _generate_voiceover_impl(
        script=script,
        voice_id=voice_id,
        speed=speed,
        output_path=output_path,
    )


# 4. batch_generate_scenes
@mcp.tool()
async def batch_generate_scenes(
    scenes: list[SceneRequest],
    provider: str = "kling",
    max_concurrent: int = 4,
) -> BatchResult:
    """Submit and process multiple scene generation requests concurrently with rate limits."""
    return await _batch_generate_scenes_impl(
        scenes=scenes,
        provider=provider,
        max_concurrent=max_concurrent,
    )


# 5. assemble_reel
@mcp.tool()
async def assemble_reel(  # noqa: PLR0917
    clips: list[ClipSequence],
    voiceover_path: str,
    bgm_path: str | None = None,
    bgm_volume: float = 0.12,
    output_path: str | None = None,
    aspect_ratio: str = "9:16",
    add_captions: bool = True,
) -> VideoResult:
    """Concatenate video clips, mix audio tracks, and burn-in subtitle captions."""
    return await _assemble_reel_impl(
        clips=clips,
        voiceover_path=voiceover_path,
        bgm_path=bgm_path,
        bgm_volume=bgm_volume,
        output_path=output_path,
        aspect_ratio=aspect_ratio,
        add_captions=add_captions,
    )


# 6. generate_scene_with_character
@mcp.tool()
async def generate_scene_with_character(  # noqa: PLR0917
    character_name: str,
    scene_description: str,
    camera: str = "medium close-up",
    expression: str = "neutral",
    provider: str = "kling",
    duration: int = 5,
    aspect_ratio: str = "9:16",
) -> VideoResult:
    """Create a video clip enforcing consistent facial features from a character profile."""
    return await _generate_scene_with_character_impl(
        character_name=character_name,
        scene_description=scene_description,
        camera=camera,
        expression=expression,
        provider=provider,
        duration=duration,
        aspect_ratio=aspect_ratio,
    )


# 7. create_character_profile
@mcp.tool()
async def create_character_profile(
    reference_images: list[str],
    character_name: str,
    style: str = "pixar",
) -> CharacterProfile:
    """Register character styling prompts and references for facial lock consistency."""
    return await _create_character_profile_impl(
        reference_images=reference_images,
        character_name=character_name,
        style=style,
    )


# 8. trim_clip
@mcp.tool()
async def trim_clip(
    input_path: str,
    start_time: float,
    duration: float | None = None,
    end_time: float | None = None,
    output_path: str | None = None,
) -> VideoResult:
    """Trim video timeline between start and duration specifications."""
    return await _trim_clip_impl(
        input_path=input_path,
        start_time=start_time,
        duration=duration,
        end_time=end_time,
        output_path=output_path,
    )


# 9. add_subtitles
@mcp.tool()
async def add_subtitles(
    video_path: str,
    srt_path: str,
    style: str = "bold_white",
    output_path: str | None = None,
) -> VideoResult:
    """Burn caption subtitles (.srt) directly into the video pixels (hardsub)."""
    return await _add_subtitles_impl(
        video_path=video_path,
        srt_path=srt_path,
        style=style,
        output_path=output_path,
    )


# 10. resize_to_platform
@mcp.tool()
async def resize_to_platform(
    input_path: str,
    platform: str = "instagram-reel",
    output_path: str | None = None,
) -> VideoResult:
    """Resize, center-crop, or pad a video container for Instagram, TikTok, or YouTube."""
    return await _resize_to_platform_impl(
        input_path=input_path,
        platform=platform,
        output_path=output_path,
    )


# 11. normalize_audio
@mcp.tool()
async def normalize_audio(
    input_path: str,
    target_lufs: float = -14.0,
    output_path: str | None = None,
) -> VideoResult:
    """Normalize video or audio loudness using loudnorm EBU standards (-14 LUFS)."""
    return await _normalize_audio_impl(
        input_path=input_path,
        target_lufs=target_lufs,
        output_path=output_path,
    )


# 12. video_quality_check
@mcp.tool()
async def video_quality_check(video_path: str) -> dict[str, Any]:
    """Validate video parameters against social upload recommendations (resolution, bitrate)."""
    return await _video_quality_check_impl(video_path=video_path)


# 13. analyze_video
@mcp.tool()
async def analyze_video(video_path: str) -> AnalysisResult:
    """Detect scene cuts, estimate storyboard keyframes, and output visual analysis."""
    return await _analyze_video_impl(video_path=video_path)


# 14. check_generation_job
@mcp.tool()
async def check_generation_job(job_id: str) -> JobStatus:
    """Get the current progress percent and state of a background job."""
    return await _check_generation_job_impl(job_id=job_id)


# 15. search_tools
@mcp.tool()
async def search_tools(query: str) -> dict[str, Any]:
    """Search for matching tools inside the video-mcp tool registry."""
    return await _search_tools_impl(query=query)


def create_http_app(api_key: str | None = None) -> Starlette:
    """Create the streamable-http Starlette app with Bearer auth when a key is configured."""
    resolved_key = api_key if api_key is not None else os.getenv("VIDEO_MCP_API_KEY")
    middleware: list[Middleware] = []
    if resolved_key:
        middleware.append(Middleware(BearerAuthMiddleware, api_key=resolved_key))
    return mcp.http_app(transport="streamable-http", middleware=middleware)


def main() -> None:
    settings = get_settings()
    bind_host = os.getenv("BIND_HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    api_key = os.getenv("VIDEO_MCP_API_KEY") or settings.video_mcp_api_key

    validate_server_bind(bind_host, api_key)

    logger.info(
        "mcp_server_starting",
        work_dir=str(settings.work_dir),
        host=bind_host,
        port=port,
        auth_enabled=bool(api_key),
    )
    app = create_http_app(api_key=api_key)
    uvicorn.run(app, host=bind_host, port=port)


if __name__ == "__main__":
    main()
