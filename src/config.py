"""Application configuration loaded from the project-local .env file."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

# Load only the project-local .env so other workspace projects cannot leak keys.
if ENV_PATH.is_file():
    load_dotenv(dotenv_path=ENV_PATH, override=False)

GROQ_MODEL: str = "openai/gpt-oss-120b"
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()

if not ENV_PATH.is_file() and not GROQ_API_KEY:
    raise FileNotFoundError(
        f"Missing .env file at '{ENV_PATH}'. "
        "Create it from .env.example and set GROQ_API_KEY=<your_key>."
    )

if not GROQ_API_KEY or GROQ_API_KEY == "your_key_here":
    raise ValueError(
        "GROQ_API_KEY is missing or still set to the placeholder value. "
        "Set GROQ_API_KEY=<your_key> in .env (see .env.example)."
    )
