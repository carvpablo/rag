from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    GROQ_API_KEY: str
    GROQ_BASE_URL: str
    MODEL_NAME: str
    DATABASE_URL: str
    EMBEDDING_MODEL: str

    model_config = SettingsConfigDict(env_file=".env")


settings = Settings()
