
from pathlib import Path

from pydantic_settings import BaseSettings,SettingsConfigDict


class Settings(BaseSettings):

    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-2.5-flash"

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parent / ".env",
        env_file_encoding="utf-8"
    )

settings = Settings()