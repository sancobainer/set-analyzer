from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend import metadata, story, tracklist, youtube
from backend.config import ANTHROPIC_API_KEY

app = FastAPI(title="DJ Set Analyzer")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    url: str


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest):
    if not ANTHROPIC_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="ANTHROPIC_API_KEY is not set. Copy .env.example to .env and fill it in.",
        )

    try:
        video = youtube.fetch_video_info(req.url)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to fetch video info: {e}")

    try:
        tracks = tracklist.extract_tracklist(video.description, video.comments)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Tracklist extraction failed: {e}")

    if not tracks:
        raise HTTPException(status_code=422, detail="No tracks could be extracted from this video.")

    enriched = metadata.enrich_tracklist(tracks)

    try:
        narrative = story.generate_story(enriched)
    except Exception as e:
        narrative = f"(Story generation failed: {e})"

    return {
        "video": {
            "title": video.title,
            "video_id": video.video_id,
            "duration": video.duration,
        },
        "tracks": enriched,
        "story": narrative,
    }


app.mount("/", StaticFiles(directory="static", html=True), name="static")
