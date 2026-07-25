"""Fetch title, description, and top comments for a YouTube video using yt-dlp only (no API key)."""

import yt_dlp


class VideoInfo:
    def __init__(self, video_id: str, title: str, description: str, duration: float, comments: list[str]):
        self.video_id = video_id
        self.title = title
        self.description = description
        self.duration = duration
        self.comments = comments


def fetch_video_info(url: str, max_comments: int = 50) -> VideoInfo:
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "getcomments": True,
        "extractor_args": {
            "youtube": {"max_comments": [str(max_comments)]},
        },
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)

    comments_raw = info.get("comments") or []
    # Sort by like count so the most-upvoted (often the pinned tracklist) comments come first.
    comments_raw.sort(key=lambda c: c.get("like_count") or 0, reverse=True)
    comments = [c.get("text", "") for c in comments_raw if c.get("text")]

    return VideoInfo(
        video_id=info.get("id", ""),
        title=info.get("title", ""),
        description=info.get("description") or "",
        duration=float(info.get("duration") or 0),
        comments=comments,
    )
