from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker, declarative_base
from app.core.config import settings
import logging

logger = logging.getLogger(__name__)

# Create Async Engine
# echo=True will log SQL queries (good for debugging, disable in prod)
engine = create_async_engine(
    settings.DATABASE_URL,
    echo=False,
    future=True
)

# Async Session Factory
AsyncSessionLocal = sessionmaker(
    engine, class_=AsyncSession, expire_on_commit=False
)

Base = declarative_base()

async def get_db():
    async with AsyncSessionLocal() as session:
        yield session

async def init_db():
    """
    Initializes the database tables with retry logic.
    """
    max_retries = 10
    retry_delay = 5  # seconds
    
    for attempt in range(max_retries):
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            logger.info("Database tables created successfully.")
            return
        except Exception as e:
            if attempt < max_retries - 1:
                logger.warning(f"DB Connection Attempt {attempt + 1} failed: {e}. Retrying in {retry_delay}s...")
                import asyncio
                await asyncio.sleep(retry_delay)
            else:
                logger.error("All DB connection attempts failed.")
                raise e
