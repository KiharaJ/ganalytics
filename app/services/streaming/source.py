"""Resolve a camera's configured source into a URL OpenCV/FFmpeg can open.

Three source types:
  * ``rtsp``  — an IP camera; the URL is used directly (the existing path).
  * ``hls``   — a direct ``.m3u8`` playlist; used directly.
  * ``web``   — a web page or YouTube/embed URL; resolved to a live HLS playlist
                via yt-dlp (which handles YouTube and many embed hosts).

HLS playlists behind a token expire, so ``resolve()`` is called again on
reconnect to obtain a fresh URL — callers should not cache the returned URL.
"""
from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

_YT_EMBED_RE = re.compile(r"youtube(?:-nocookie)?\.com/embed/([A-Za-z0-9_-]{11})")
_YT_WATCH_RE = re.compile(r"(?:youtube\.com/watch\?v=|youtu\.be/)([A-Za-z0-9_-]{11})")


def yt_dlp_available() -> bool:
    try:
        import yt_dlp  # noqa: F401
        return True
    except ImportError:
        return False


def _resolve_youtube(video_url: str) -> str | None:
    """Return the live HLS manifest URL for a YouTube watch/embed URL."""
    import yt_dlp

    opts = {"quiet": True, "skip_download": True, "noplaylist": True,
            "format": "best[protocol^=m3u8]/best"}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(video_url, download=False)
    return info.get("url")


def _first_embedded_stream(page_url: str) -> str | None:
    """Scrape a web page for the live stream it embeds: the primary YouTube cam
    (resolved via yt-dlp) or a raw ``.m3u8``. Returns a playable URL or None.

    A page like explore.org lists several cams in a carousel, so the *first* embed
    is often a promoted OTHER cam. The page's own cam appears more than once (main
    player + share link), so pick the MOST FREQUENT id, not the first."""
    import urllib.request
    from collections import Counter

    req = urllib.request.Request(page_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=25) as resp:  # noqa: S310 (operator-supplied URL)
        html = resp.read().decode("utf-8", "ignore")

    ids = _YT_EMBED_RE.findall(html) + _YT_WATCH_RE.findall(html)
    if ids:
        # Most-frequent id wins (the page's own cam); ties keep first-seen order.
        ranked = Counter(ids).most_common()
        top = max(ranked, key=lambda kv: (kv[1], -ids.index(kv[0])))[0]
        return _resolve_youtube(f"https://www.youtube.com/watch?v={top}")
    m3u8 = re.search(r"https?://[^\"'\s]+\.m3u8[^\"'\s]*", html)
    return m3u8.group(0) if m3u8 else None


def resolve(source_type: str, stream_url: str | None, rtsp_url: str | None) -> str | None:
    """Resolve (source_type, stream_url, rtsp_url) → a playable URL, or None.

    Called at start AND on every reconnect (HLS tokens expire), so it must be
    cheap-ish and side-effect free."""
    st = (source_type or "rtsp").lower()
    if st == "rtsp":
        return rtsp_url or stream_url
    if not stream_url:
        return None
    if st == "hls":
        return stream_url
    if st == "web":
        if not yt_dlp_available():
            logger.warning("Web source needs yt-dlp — install it to use %s", stream_url)
            return None
        try:
            # A direct youtube/watch/embed URL resolves straight away; otherwise
            # treat it as a page and scrape the embedded stream.
            if _YT_WATCH_RE.search(stream_url) or _YT_EMBED_RE.search(stream_url):
                m = _YT_WATCH_RE.search(stream_url) or _YT_EMBED_RE.search(stream_url)
                return _resolve_youtube(f"https://www.youtube.com/watch?v={m.group(1)}")
            if stream_url.endswith(".m3u8"):
                return stream_url
            return _first_embedded_stream(stream_url)
        except Exception:
            logger.exception("Failed to resolve web source %s", stream_url)
            return None
    logger.warning("Unknown source_type %r", source_type)
    return rtsp_url or stream_url


def is_hls(url: str | None) -> bool:
    """True for an HTTP(S)/HLS URL (so the capture loop skips RTSP-only FFmpeg opts)."""
    return bool(url) and url.lower().startswith(("http://", "https://"))
