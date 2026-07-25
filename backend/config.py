import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
GETSONGBPM_API_KEY = os.environ.get("GETSONGBPM_API_KEY", "")

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
AUDIO_CACHE_DIR = CACHE_DIR / "audio"
METADATA_CACHE_FILE = CACHE_DIR / "metadata_cache.json"

CACHE_DIR.mkdir(exist_ok=True)
AUDIO_CACHE_DIR.mkdir(exist_ok=True)

ANTHROPIC_MODEL = "claude-sonnet-5"
