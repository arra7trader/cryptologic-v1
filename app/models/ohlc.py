from sqlalchemy import Column, String, Float, DateTime, PrimaryKeyConstraint, text
from app.core.database import Base

class OHLC(Base):
    __tablename__ = "ohlc"

    time = Column(DateTime(timezone=True), primary_key=True)
    coin_id = Column(String, primary_key=True)
    open = Column(Float)
    high = Column(Float)
    low = Column(Float)
    close = Column(Float)
    
    # Composite PK is handled, but usually Timescale needs time to be part of it.
    # We define it explicitly if needed, but SA declarative handles simple PKs.
    # For Timescale, we usually want (time, coin_id) as key.
    
    __table_args__ = (
        PrimaryKeyConstraint('time', 'coin_id'),
    )

async def create_hypertable(session):
    """
    Converts the standard table to a TimescaleDB hypertable.
    Safe to run multiple times (if not exists logic handled by Timescale func or check).
    """
    try:
        # Check if hypertable exists logic is complex, so we just try/except or use 'if_not_exists' if supported
        # create_hypertable('table_name', 'time_column', if_not_exists => TRUE)
        await session.execute(text("SELECT create_hypertable('ohlc', 'time', if_not_exists => TRUE);"))
        await session.commit()
    except Exception as e:
        # Ignore error if it's just "already a hypertable"
        print(f"Hypertable creation info: {e}")
