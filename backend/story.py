"""Generate a musical narrative of the set from the enriched timeline."""

from anthropic import Anthropic

from backend.config import ANTHROPIC_API_KEY, ANTHROPIC_MODEL

STORY_PROMPT = """You are a music theorist and DJ analyzing the musical journey of a DJ set.

Below is the timeline of tracks played, with available metadata (BPM, key, energy, \
danceability). Keys may be given as a musical key or Camelot notation when available; \
some fields may be missing if lookups failed — work with what's there and don't \
invent precise numbers you don't have.

Write a sequential narrative of the set's musical story grounded in real composition \
and DJ-mixing concepts:
- Key relationships between consecutive tracks (relative major/minor, fifths on the \
  Camelot wheel, harmonic clashes) where key data is available.
- Tempo/BPM flow and where it steps up, down, or holds.
- Energy arc across the set: build-ups, peaks, breakdowns, release.
- Danceability shifts and what they suggest about crowd engagement.
- Overall structure (e.g. warm-up, peak-time run, cooldown) if the arc suggests one.

Be specific and reference actual track names/timestamps as you go through the arc. \
Where metadata is missing for a track, note the gap briefly rather than guessing. \
Write in clear prose, organized into short sections by phase of the set (not a single \
wall of text).

Timeline:
{timeline}
"""


def _format_timeline(enriched_tracks: list[dict]) -> str:
    lines = []
    for t in enriched_tracks:
        m = t.get("metadata", {})
        mins = int(t["start_seconds"] // 60)
        secs = int(t["start_seconds"] % 60)
        lines.append(
            f"{mins:02d}:{secs:02d} — {t['artist']} - {t['title']} | "
            f"BPM: {m.get('bpm', 'unknown')} | Key: {m.get('key', 'unknown')} | "
            f"Camelot: {m.get('camelot', 'unknown')} | "
            f"Energy: {m.get('energy', 'unknown')} | "
            f"Danceability: {m.get('danceability', 'unknown')}"
        )
    return "\n".join(lines)


def generate_story(enriched_tracks: list[dict]) -> str:
    client = Anthropic(api_key=ANTHROPIC_API_KEY)
    prompt = STORY_PROMPT.format(timeline=_format_timeline(enriched_tracks))

    response = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text.strip()
