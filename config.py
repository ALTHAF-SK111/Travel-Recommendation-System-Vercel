"""Application configuration supporting SQLite local development and MySQL 8.0 production."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


class Config:
    """Central configuration for Travel Recommendation System."""

    SECRET_KEY: str = os.environ.get("SECRET_KEY", "dev-travel-companion-secret-change-in-prod")
    TEMPLATES_AUTO_RELOAD: bool = True
    DATABASE_URL: str = os.environ.get(
        "DATABASE_URL",
        f"sqlite:///{(BASE_DIR / 'database' / 'bharat_india_v2.db').as_posix()}",
    )

    UPLOAD_FOLDER: Path = BASE_DIR / "static" / "uploads"
    DESTINATION_IMAGES_FOLDER: Path = BASE_DIR / "static" / "images" / "destinations"
    MAX_CONTENT_LENGTH: int = 10 * 1024 * 1024  # 10 MB upload cap
    ALLOWED_EXTENSIONS: set[str] = {"jpg", "jpeg", "png", "webp"}

    # Gemini Vision AI recognition settings
    GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")
    GEMINI_MODEL: str = (
        os.environ.get("GEMINI_VISION_MODEL")
        or os.environ.get("GEMINI_MODEL")
        or "gemini-3-flash-preview"
    ).strip()
    GEMINI_TIMEOUT_SECONDS: float = float(os.environ.get("GEMINI_TIMEOUT_SECONDS", "25"))
    CONFIDENCE_THRESHOLD: float = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.42"))

    # Weighted Recommendation Formula: S = w1*I + w2*G + w3*P + w4*C
    REC_WEIGHTS: dict[str, float] = {
        "image": 0.35,
        "geo": 0.30,
        "preference": 0.20,
        "social": 0.15,
    }
    DEFAULT_CLUSTER_RADIUS_KM: float = 120.0

    # Optional environment-configured Administrator credentials (never hardcoded)
    ADMIN_USERNAME: str = os.environ.get("ADMIN_USERNAME", "").strip()
    ADMIN_EMAIL: str = os.environ.get("ADMIN_EMAIL", "").strip().lower()
    ADMIN_PASSWORD: str = os.environ.get("ADMIN_PASSWORD", "")
    ADMIN_PASSWORD_HASH: str = os.environ.get("ADMIN_PASSWORD_HASH", "").strip()
    ADMIN_SESSION_TIMEOUT_MINUTES: int = int(os.environ.get("ADMIN_SESSION_TIMEOUT_MINUTES", "30"))

    # Sarvam AI Multilingual Travel Assistant Chatbot & Speech-to-Text
    SARVAM_API_KEY: str = os.environ.get("SARVAM_API_KEY", "").strip()
    SARVAM_API_URL: str = os.environ.get(
        "SARVAM_API_URL", "https://api.sarvam.ai/v2/chat/completions"
    ).strip()
    SARVAM_MODEL: str = os.environ.get("SARVAM_MODEL", "sarvam-105b-conversations").strip()
    SARVAM_TIMEOUT_SECONDS: float = float(os.environ.get("SARVAM_TIMEOUT_SECONDS", "25"))
    SARVAM_TEMPERATURE: float = float(os.environ.get("SARVAM_TEMPERATURE", "0.6"))
    SARVAM_MAX_TOKENS: int = int(os.environ.get("SARVAM_MAX_TOKENS", "550"))
    SARVAM_STT_URL: str = os.environ.get(
        "SARVAM_STT_URL", "https://api.sarvam.ai/speech-to-text"
    ).strip()
    SARVAM_STT_MODEL: str = os.environ.get("SARVAM_STT_MODEL", "saaras:v4").strip()
    SARVAM_STT_MODE: str = os.environ.get("SARVAM_STT_MODE", "codemix").strip()
    SARVAM_STT_TIMEOUT_SECONDS: float = float(os.environ.get("SARVAM_STT_TIMEOUT_SECONDS", "25"))
    SARVAM_STT_MAX_BYTES: int = int(os.environ.get("SARVAM_STT_MAX_BYTES", str(5 * 1024 * 1024)))
    SARVAM_TTS_URL: str = os.environ.get(
        "SARVAM_TTS_URL", "https://api.sarvam.ai/text-to-speech"
    ).strip()
    SARVAM_TTS_MODEL: str = os.environ.get("SARVAM_TTS_MODEL", "bulbul:v3").strip()
    SARVAM_TTS_SPEAKER: str = os.environ.get("SARVAM_TTS_SPEAKER", "priya").strip()
    SARVAM_TTS_PACE: float = float(os.environ.get("SARVAM_TTS_PACE", "1.0"))
    SARVAM_TTS_TEMPERATURE: float = float(os.environ.get("SARVAM_TTS_TEMPERATURE", "0.6"))
    SARVAM_TTS_CODEC: str = os.environ.get("SARVAM_TTS_CODEC", "mp3").strip().lower()
    SARVAM_TTS_SAMPLE_RATE: int = int(os.environ.get("SARVAM_TTS_SAMPLE_RATE", "22050"))
    SARVAM_TTS_TIMEOUT_SECONDS: float = float(os.environ.get("SARVAM_TTS_TIMEOUT_SECONDS", "25"))
    SARVAM_TTS_MAX_CHARS: int = int(os.environ.get("SARVAM_TTS_MAX_CHARS", "1800"))
    CHATBOT_MAX_HISTORY_TURNS: int = int(os.environ.get("CHATBOT_MAX_HISTORY_TURNS", "6"))
    CHATBOT_MAX_INPUT_CHARS: int = int(os.environ.get("CHATBOT_MAX_INPUT_CHARS", "1000"))
    CHATBOT_RATE_LIMIT_PER_MIN: int = int(os.environ.get("CHATBOT_RATE_LIMIT_PER_MIN", "15"))