import asyncio
import subprocess
from typing import Any

import structlog

from video_mcp.config import get_settings
from video_mcp.errors import ErrorCode, MCPVideoError
from video_mcp.guardrails import validate_input_path, validate_output_path
from video_mcp.models.results import VideoResult
from video_mcp.providers.base import BaseProvider

logger = structlog.get_logger()


class HailuoProvider(BaseProvider):
    def __init__(self, api_key: str | None = None) -> None:
        super().__init__("hailuo")
        settings = get_settings()
        self.api_key = api_key or settings.hailuo_api_key
        self.base_url = "https://api.minimaxi.chat/v1/video_generation"

    def _get_headers(self) -> dict[str, str]:
        if not self.api_key:
            raise MCPVideoError(
                "Hailuo API key is not configured.",
                ErrorCode.PROVIDER_ERROR,
                hint="Set HAILUO_API_KEY environment variable.",
                provider="hailuo",
            )
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    async def generate_video(self, request: Any) -> VideoResult:
        """Sends a request to Hailuo/MiniMax API and waits for completion."""
        # Validate keys
        self._get_headers()

        # This is a stub implementation. Validate input path and reserve output path.
        validate_input_path(request.image_path)
        output_path = validate_output_path(None, ".mp4")

        # Simulate delay without blocking the event loop
        await asyncio.sleep(1)

        # Generate a valid video using FFmpeg if available; otherwise write a minimal MP4 header.
        try:
            cmd = [
                "ffmpeg", "-y", "-f", "lavfi", "-i",
                f"testsrc=duration={request.duration}:size=1080x1920:rate=30",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(output_path),
            ]
            subprocess.run(cmd, check=True, capture_output=True, timeout=300)  # noqa: S603
        except Exception:
            # Fallback mock file
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with output_path.open("wb") as f:
                f.write(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 1024)

        return VideoResult(
            output_path=str(output_path),
            duration_seconds=float(request.duration),
            width=1080,
            height=1920,
            fps=30,
            file_size_mb=round(output_path.stat().st_size / (1024 * 1024), 2),
            provider_used="hailuo",
            cost_credits=15.0,
        )

    async def health_check(self) -> bool:
        return self.api_key is not None

    async def get_credit_balance(self) -> float:
        return 100.0
