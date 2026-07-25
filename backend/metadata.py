"""Enrich tracks with musical metadata: key/BPM from GetSongBPM, energy/danceability
estimated from a short downloaded audio preview via librosa."""

import hashlib
import json

import httpx
import librosa
import numpy as np
import yt_dlp

from backend.config import AUDIO_CACHE_DIR, GETSONGBPM_API_KEY, METADATA_CACHE_FILE

GETSONGBPM_SEARCH_URL = "https://api.getsong.co/search/"

CAMELOT_MAP = {
    ("C", "major"): "8B", ("A", "minor"): "8A",
    ("G", "major"): "9B", ("E", "minor"): "9A",
    ("D", "major"): "10B", ("B", "minor"): "10A",
    ("A", "major"): "11B", ("F#", "minor"): "11A",
    ("E", "major"): "12B", ("C#", "minor"): "12A",
    ("B", "major"): "1B", ("G#", "minor"): "1A",
    ("F#", "major"): "2B", ("D#", "minor"): "2A",
    ("C#", "major"): "3B", ("A#", "minor"): "3A",
    ("G#", "major"): "4B", ("F", "minor"): "4A",
    ("D#", "major"): "5B", ("C", "minor"): "5A",
    ("A#", "major"): "6B", ("G", "minor"): "6A",
    ("F", "major"): "7B", ("D", "minor"): "7A",
}


def _cache_key(artist: str, title: str) -> str:
    return hashlib.sha1(f"{artist.lower()}|{title.lower()}".encode()).hexdigest()


def _load_cache() -> dict:
    if METADATA_CACHE_FILE.exists():
        return json.loads(METADATA_CACHE_FILE.read_text())
    return {}


def _save_cache(cache: dict) -> None:
    METADATA_CACHE_FILE.write_text(json.dumps(cache, indent=2))


def _lookup_getsongbpm(artist: str, title: str) -> dict | None:
    if not GETSONGBPM_API_KEY:
        return None
    try:
        resp = httpx.get(
            GETSONGBPM_SEARCH_URL,
            params={
                "api_key": GETSONGBPM_API_KEY,
                "type": "both",
                "lookup": f"song:{title} artist:{artist}",
            },
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        results = data.get("search")
        if not results or not isinstance(results, list):
            return None
        song = results[0]
        key_name = song.get("key_of")
        tempo = song.get("tempo")
        return {
            "bpm_source": float(tempo) if tempo else None,
            "key_source": key_name,
        }
    except (httpx.HTTPError, ValueError, KeyError):
        return None


def _download_preview(artist: str, title: str, cache_key: str) -> str | None:
    out_path = AUDIO_CACHE_DIR / f"{cache_key}.mp3"
    if out_path.exists():
        return str(out_path)

    query = f"ytsearch1:{artist} {title} audio"
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "format": "bestaudio/best",
        "outtmpl": str(AUDIO_CACHE_DIR / f"{cache_key}.%(ext)s"),
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "128",
            }
        ],
        "postprocessor_args": ["-t", "45"],
        "match_filter": yt_dlp.utils.match_filter_func("duration < 1800"),
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([query])
    except Exception:
        return None

    return str(out_path) if out_path.exists() else None


def _analyze_audio(path: str) -> dict:
    y, sr = librosa.load(path, sr=22050, duration=45, mono=True)

    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    tempo = float(tempo) if np.isscalar(tempo) else float(tempo[0])

    rms = librosa.feature.rms(y=y)[0]
    energy = float(np.clip(np.mean(rms) * 10, 0, 1))

    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    if len(onset_env) > 1 and np.mean(onset_env) > 0:
        pulse = librosa.beat.plp(onset_envelope=onset_env, sr=sr)
        danceability = float(np.clip(np.std(pulse) * 5, 0, 1))
    else:
        danceability = 0.5

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)
    pitch_classes = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    est_key = pitch_classes[int(np.argmax(chroma_mean))]

    major_profile = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor_profile = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    best_corr, best_mode = -1, "major"
    for shift in range(12):
        maj_corr = np.corrcoef(np.roll(chroma_mean, -shift), major_profile)[0, 1]
        min_corr = np.corrcoef(np.roll(chroma_mean, -shift), minor_profile)[0, 1]
        if maj_corr > best_corr:
            best_corr, best_mode = maj_corr, "major"
        if min_corr > best_corr:
            best_corr, best_mode = min_corr, "minor"

    return {
        "bpm_computed": round(tempo, 1),
        "energy": round(energy, 3),
        "danceability": round(danceability, 3),
        "key_computed": est_key,
        "mode_computed": best_mode,
        "camelot": CAMELOT_MAP.get((est_key, best_mode)),
    }


def enrich_track(artist: str, title: str) -> dict:
    cache = _load_cache()
    key = _cache_key(artist, title)
    if key in cache:
        return cache[key]

    result: dict = {"artist": artist, "title": title}

    bpm_key_info = _lookup_getsongbpm(artist, title)
    if bpm_key_info:
        result.update(bpm_key_info)

    audio_path = _download_preview(artist, title, key)
    if audio_path:
        try:
            analysis = _analyze_audio(audio_path)
            result.update(analysis)
        except Exception as e:
            result["analysis_error"] = str(e)
    else:
        result["analysis_error"] = "Could not locate/download an audio preview for this track."

    result.setdefault("bpm_source", None)
    result.setdefault("key_source", None)
    result["bpm"] = result.get("bpm_source") or result.get("bpm_computed")
    result["key"] = result.get("key_source") or (
        f"{result['key_computed']} {result['mode_computed']}" if result.get("key_computed") else None
    )

    cache[key] = result
    _save_cache(cache)
    return result


def enrich_tracklist(tracks: list) -> list[dict]:
    enriched = []
    for track in tracks:
        meta = enrich_track(track.artist, track.title)
        entry = track.to_dict()
        entry["metadata"] = meta
        enriched.append(entry)
    return enriched
