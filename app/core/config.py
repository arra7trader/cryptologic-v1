from pydantic_settings import BaseSettings
from functools import lru_cache
import os

class Settings(BaseSettings):
    PROJECT_NAME: str = "Cryptologic by Arra7"
    VERSION: str = "1.0.1"
    
    # Database URL - uses environment variable or default for Docker
    # In Docker, 'cryptologic_db' is the service name
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL", 
        "postgresql+asyncpg://postgres:password@cryptologic_db:5432/cryptologic"
    )
    
    COINGECKO_API_URL: str = "https://api.coingecko.com/api/v3"
    
    class Config:
        case_sensitive = True
        env_file = ".env"

@lru_cache()
def get_settings():
    return Settings()

settings = get_settings()
