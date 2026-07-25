"""Extract a timestamped tracklist from a video's description and comments."""

import json
import re

from anthropic import Anthropic

from backend.config import ANTHROPIC_API_KEY, ANTHROPIC_MODEL

# Matches lines like "01:23:45 - Artist - Title" or "12:34 Artist - Title" etc.
TIMESTAMP_LINE_RE = re.compile(
    r"^\s*\[?(?P<ts>(?:\d{1,2}:)?\d{1,2}:\d{2})\]?\s*[-–—.:]?\s*(?P<rest>.+)$"
)


class Track:
    def __init__(self, index: int, start_seconds: float, artist: str, title: str, raw: str):
        self.index = index
        self.start_seconds = start_seconds
        self.artist = artist
        self.title = title
        self.raw = raw

    def to_dict(self):
        return {
            "index": self.index,
            "start_seconds": self.start_seconds,
            "artist": self.artist,
            "title": self.title,
            "raw": self.raw,
        }


def _timestamp_to_seconds(ts: str) -> float:
    parts = [int(p) for p in ts.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, s = parts
    return h * 3600 + m * 60 + s


def _candidate_lines(text: str) -> list[str]:
    lines = []
    for line in text.splitlines():
        if TIMESTAMP_LINE_RE.match(line.strip()):
            lines.append(line.strip())
    return lines


def _gather_candidates(description: str, comments: list[str]) -> tuple[str, list[str]]:
    """Pick the best raw source for tracklist lines: description if it has enough
    timestamped lines, otherwise the first comment that looks like a tracklist."""
    desc_lines = _candidate_lines(description)
    if len(desc_lines) >= 3:
        return "description", desc_lines

    for comment in comments:
        comment_lines = _candidate_lines(comment)
        if len(comment_lines) >= 3:
            return "comment", comment_lines

    return "none", []


EXTRACTION_PROMPT = """You are extracting a DJ set tracklist from raw YouTube text.

Below are candidate lines that appear to pair a timestamp with a track description. \
Normalize them into a clean JSON tracklist. Rules:
- Parse the timestamp to total seconds from the start of the video.
- Split each entry into "artist" and "title" as best you can. If unclear, put your \
best guess for title and leave artist as "Unknown".
- Preserve the original order.
- Skip lines that are clearly not tracks (e.g. "00:00 Intro" with no artist/title info \
can still be included as an intro if that's all there is, but drop pure junk lines).
- Return ONLY a JSON array, no prose, no markdown fences. Each element:
  {{"start_seconds": <number>, "artist": "<string>", "title": "<string>", "raw": "<original line>"}}

Candidate lines:
{lines}
"""


def _extract_via_claude(lines: list[str]) -> list[Track]:
    client = Anthropic(api_key=ANTHROPIC_API_KEY)
    prompt = EXTRACTION_PROMPT.format(lines="\n".join(lines))

    response = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    )
    text = response.content[0].text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()

    try:
        raw_tracks = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"Claude did not return valid JSON tracklist: {e}\nRaw: {text[:500]}")

    tracks = []
    for i, rt in enumerate(raw_tracks):
        tracks.append(
            Track(
                index=i,
                start_seconds=float(rt.get("start_seconds", 0)),
                artist=rt.get("artist", "Unknown").strip(),
                title=rt.get("title", "").strip(),
                raw=rt.get("raw", ""),
            )
        )
    return tracks


def extract_tracklist(description: str, comments: list[str]) -> list[Track]:
    source, lines = _gather_candidates(description, comments)
    if source == "none":
        raise ValueError(
            "No timestamped tracklist found in the description or comments. "
            "This prototype relies on a human-posted tracklist and cannot identify "
            "tracks by audio fingerprinting."
        )
    return _extract_via_claude(lines)
