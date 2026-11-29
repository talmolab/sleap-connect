"""The `media.frame` method: one video/image frame as a small JPEG.

Security invariants (H5 remediation):
- Strictly jailed to shared folders + `runs_dir` via `JobPathPolicy` (never
  `data_dir`, `url_cache`, or sensitive dotdirs).
- Safe media extension allowlist (explicitly rejects `.m3u8`/`.m3u`/`.pls`
  playlist files and arbitrary non-media files).
- Single-image file size cap (`MAX_IMAGE_FILE_BYTES`) and pixel bound to
  prevent image decompression bombs / OOM.
"""

import asyncio
import base64
from pathlib import Path
from typing import Optional

from sleap_connect.protocol_v1.errors import (
    FS_FORBIDDEN,
    FS_NOT_FOUND,
    MEDIA_UNREADABLE,
    ProtocolError,
)
from sleap_connect.protocol_v1.server import Connection, ProtocolV1Server

DEFAULT_MAX_SIDE = 2048
MAX_MAX_SIDE = 4096
JPEG_QUALITY = 85

# Cap raw image file size read by cv2.imread to prevent OOM.
MAX_IMAGE_FILE_BYTES = 100 * 1024 * 1024  # 100 MiB
# Cap single-frame decoded pixel count (e.g., 16k x 16k max).
MAX_IMAGE_PIXELS = 256_000_000

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"})
VIDEO_SUFFIXES = frozenset(
    {
        ".mp4",
        ".avi",
        ".mov",
        ".mkv",
        ".webm",
        ".m4v",
        ".mpg",
        ".mpeg",
        ".wmv",
        ".flv",
        ".gif",
        ".ogv",
    }
)
ALLOWED_MEDIA_SUFFIXES = IMAGE_SUFFIXES | VIDEO_SUFFIXES


def read_frame_jpeg(
    path: str,
    frame_idx: int,
    max_side: int = DEFAULT_MAX_SIDE,
    *,
    path_policy: Optional[object] = None,
) -> dict:
    """Decode one frame of `path` and return it as a JPEG.

    Raises:
        ProtocolError: `FS_FORBIDDEN` if outside allowed folders or disallowed
            extension, `FS_NOT_FOUND` if missing, `MEDIA_UNREADABLE` on decode error.
    """
    import cv2

    try:
        target = Path(path).expanduser().resolve()
    except (OSError, ValueError):
        raise ProtocolError(FS_NOT_FOUND, f"Invalid path: {path}") from None

    if path_policy is not None and not path_policy.allows(str(target)):
        raise ProtocolError(
            FS_FORBIDDEN,
            "Access denied: media path is outside shared folders",
        )

    suffix = target.suffix.lower()
    if suffix not in ALLOWED_MEDIA_SUFFIXES:
        raise ProtocolError(
            FS_FORBIDDEN,
            f"Unsupported or disallowed media extension: {suffix or '(none)'}",
        )

    if not target.is_file():
        raise ProtocolError(FS_NOT_FOUND, f"No such file: {path}")

    if suffix in IMAGE_SUFFIXES:
        try:
            size = target.stat().st_size
        except OSError as e:
            raise ProtocolError(MEDIA_UNREADABLE, f"Couldn't stat image: {e}") from None
        if size > MAX_IMAGE_FILE_BYTES:
            raise ProtocolError(
                MEDIA_UNREADABLE,
                f"Image file exceeds maximum allowed size ({MAX_IMAGE_FILE_BYTES} bytes)",
            )
        frame = cv2.imread(str(target), cv2.IMREAD_COLOR)
        if frame is None:
            raise ProtocolError(MEDIA_UNREADABLE, f"Couldn't read image: {path}")
    else:
        frame = _read_video_frame(cv2, target, frame_idx)

    height, width = frame.shape[:2]
    if width <= 0 or height <= 0 or (width * height) > MAX_IMAGE_PIXELS:
        raise ProtocolError(
            MEDIA_UNREADABLE, "Decoded frame dimensions exceed safety limit"
        )

    scale = min(1.0, max_side / max(width, height))
    if scale < 1.0:
        frame = cv2.resize(
            frame,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise ProtocolError(MEDIA_UNREADABLE, f"Couldn't encode frame of {path}")

    scaled_height, scaled_width = frame.shape[:2]
    return {
        "content_base64": base64.b64encode(encoded.tobytes()).decode("ascii"),
        "mime": "image/jpeg",
        "width": width,
        "height": height,
        "scaled_width": scaled_width,
        "scaled_height": scaled_height,
    }


def _read_video_frame(cv2, path: Path, frame_idx: int):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ProtocolError(MEDIA_UNREADABLE, f"Couldn't open video: {path}")
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if count > 0 and frame_idx >= count:
            raise ProtocolError(
                MEDIA_UNREADABLE,
                f"Frame {frame_idx} is past the end of {path} ({count} frames)",
            )
        if frame_idx > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok or frame is None:
        raise ProtocolError(
            MEDIA_UNREADABLE, f"Couldn't decode frame {frame_idx} of {path}"
        )
    return frame


class MediaMethods:
    """Registers `media.frame` on a server."""

    def __init__(
        self,
        server: ProtocolV1Server,
        path_policy: Optional[object] = None,
    ):
        self._path_policy = path_policy
        server.register("media.frame", self.frame)

    async def frame(self, params: dict, conn: Connection) -> dict:
        """Handle `media.frame` — `{path, frame_idx?, max_side?}`."""
        path = params.get("path")
        if not isinstance(path, str) or not path:
            raise ProtocolError(MEDIA_UNREADABLE, "media.frame needs a 'path'")
        frame_idx = _int_param(params, "frame_idx", 0)
        max_side = min(_int_param(params, "max_side", DEFAULT_MAX_SIDE), MAX_MAX_SIDE)
        if frame_idx < 0 or max_side < 1:
            raise ProtocolError(
                MEDIA_UNREADABLE, "frame_idx must be >= 0 and max_side >= 1"
            )
        return await asyncio.to_thread(
            read_frame_jpeg,
            path,
            frame_idx,
            max_side,
            path_policy=self._path_policy,
        )


def _int_param(params: dict, name: str, default: int) -> int:
    value: Optional[object] = params.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProtocolError(MEDIA_UNREADABLE, f"'{name}' must be an integer")
    return value
