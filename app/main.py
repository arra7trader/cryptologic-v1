from fastapi import FastAPI, HTTPException, BackgroundTasks, Request
from fastapi.templating import Jinja2Templates
from app.services.ingestor import CoinGeckoHarvester, HybridHarvester
from app.services.market_weather import SeasonalityAnalyzer
from app.services.forecaster import MonteCarloForecaster
from app.core.config import settings
import pandas as pd
import logging
import asyncio

from app.core.database import init_db, engine
from app.models.ohlc import OHLC, create_hypertable
from app.core.database import AsyncSessionLocal
from sqlalchemy import select

# Setup Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Cryptologic")

app = FastAPI(title=settings.PROJECT_NAME, version=settings.VERSION)
templates = Jinja2Templates(directory="app/templates")

# Cache for coin list
COIN_LIST_CACHE = []

# Real-time Ingestion Status
INGESTION_STATUS = {}

@app.on_event("startup")
async def startup_event():
    logger.info("Starting Cryptologic Engine...")
    
    # 1. Initialize DB
    await init_db()
    
    # 2. Setup Hypertable (TimescaleDB specific)
    async with AsyncSessionLocal() as session:
        await create_hypertable(session)
    
    # 3. Pre-fetch coin list
    try:
        harvester = CoinGeckoHarvester()
        global COIN_LIST_CACHE
        COIN_LIST_CACHE = harvester.fetch_coin_list()
        logger.info(f"Loaded {len(COIN_LIST_CACHE)} coins from CoinGecko.")
    except Exception as e:
        logger.error(f"Failed to load coin list: {e}")

@app.get("/")
def read_root():
    return {"message": "Welcome to Cryptologic by Arra7. Visit /dashboard/bitcoin to see insights."}

@app.get("/dashboard/{coin_id}")
async def dashboard(request: Request, coin_id: str):
    """
    Serves the Visualization Dashboard.
    """
    return templates.TemplateResponse("dashboard.html", {"request": request, "coin_id": coin_id})

@app.post("/update/{coin_id}")
async def update_coin_data(coin_id: str, background_tasks: BackgroundTasks):
    """
    Triggers ingestion for a specific coin.
    """
    harvester = HybridHarvester()
    
    async def process_ingestion(cid):
        logger.info(f"Starting ingestion for {cid}")
        
        # Helper Callback
        async def update_status(msg):
            INGESTION_STATUS[cid] = msg

        # Lookup Symbol from Cache
        symbol = "btc"  # Default
        for c in COIN_LIST_CACHE:
            if c['id'] == cid:
                symbol = c['symbol']
                break
        
        source, count = await harvester.fetch_and_save(cid, symbol, callback=update_status)
        
        if source:
            logger.info(f"Ingestion complete for {cid} via {source}. Rows: {count}")
        else:
            logger.error(f"Failed to fetch data for {cid} from all sources.")

    # Add to background tasks
    background_tasks.add_task(process_ingestion, coin_id)
    
    return {"status": "Ingestion started", "coin_id": coin_id}

@app.get("/coins/list")
def get_coin_list():
    """
    Returns the supported coin list for the Search Bar.
    """
    return COIN_LIST_CACHE

@app.get("/status/{coin_id}")
def get_ingestion_status(coin_id: str):
    """
    Returns the current ingestion status for a coin.
    """
    return {"status": INGESTION_STATUS.get(coin_id, "Idle")}

@app.get("/forecast/{coin_id}")
async def get_forecast(coin_id: str):
    """
    Returns the Computed Market Weather Report.
    """
    # 1. Fetch data from DB
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(OHLC).where(OHLC.coin_id == coin_id).order_by(OHLC.time.asc())
        )
        data = result.scalars().all()
        
    if not data:
         raise HTTPException(status_code=404, detail="Coin data not found - please run /update first")
    
    # Convert ORM objects to valid DataFrame for Pandas logic
    records = [{"timestamp": d.time, "open": d.open, "high": d.high, "low": d.low, "close": d.close} for d in data]
    df = pd.DataFrame(records)
    
    # 2. Analyze
    analyzer = SeasonalityAnalyzer(df)
    
    hourly = analyzer.calculate_hourly_heatmap()
    daily = analyzer.calculate_daily_heatmap()
    monthly = analyzer.calculate_monthly_heatmap()
    summary = analyzer.get_summary()
    
    return {
        "coin_id": coin_id,
        "data_points": len(data),
        "summary": summary,
        "seasonality": {
            "hourly": hourly,
            "daily": daily,
            "monthly": monthly
        }
    }

@app.get("/simulate/{coin_id}")
async def get_simulation(coin_id: str):
    """
    Returns the Monte Carlo Simulation (Cone of Uncertainty).
    """
    # 1. Fetch data from DB
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(OHLC).where(OHLC.coin_id == coin_id).order_by(OHLC.time.asc())
        )
        data = result.scalars().all()

    if not data:
        raise HTTPException(status_code=404, detail="Coin data not found - please run /update first")
    
    records = [{"timestamp": d.time, "open": d.open, "high": d.high, "low": d.low, "close": d.close} for d in data]
    df = pd.DataFrame(records)
    
    forecaster = MonteCarloForecaster(df)
    # Run 1000 simulations for 30 days
    simulation_data = forecaster.simulate(days=30, simulations=1000)
    
    return simulation_data

@app.get("/weather/{coin_id}")
async def get_weather_forecast(coin_id: str):
    """
    Returns 7-day trading forecast based on seasonality patterns.
    Like weather forecast but for crypto trading opportunities.
    """
    from app.services.forecast_engine import ForecastEngine
    
    # 1. Fetch data from DB
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(OHLC).where(OHLC.coin_id == coin_id).order_by(OHLC.time.asc())
        )
        data = result.scalars().all()

    if not data:
        raise HTTPException(status_code=404, detail="Coin data not found - please run /update first")
    
    # 2. Create DataFrame and analyze seasonality
    records = [{"timestamp": d.time, "open": d.open, "high": d.high, "low": d.low, "close": d.close} for d in data]
    df = pd.DataFrame(records)
    
    analyzer = SeasonalityAnalyzer(df)
    seasonality_data = {
        'hourly': analyzer.calculate_hourly_heatmap(),
        'daily': analyzer.calculate_daily_heatmap(),
        'monthly': analyzer.calculate_monthly_heatmap()
    }
    
    # 3. Generate forecast
    engine = ForecastEngine(seasonality_data)
    forecast = engine.generate_7day_forecast()
    
    return {
        "coin_id": coin_id,
        "data_points": len(data),
        **forecast
    }

# ============================================
# AI DEEP LEARNING ENDPOINTS
# ============================================

@app.post("/ai/train/{coin_id}")
async def train_ai_model(coin_id: str, background_tasks: BackgroundTasks):
    """
    Train LSTM model on historical data for a specific coin.
    Training happens in background - check /ai/status/{coin_id} for progress.
    """
    from app.services.ai_predictor import LSTMPredictor
    
    # Get data from DB
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(OHLC).where(OHLC.coin_id == coin_id).order_by(OHLC.time.asc())
        )
        data = result.scalars().all()

    if len(data) < 70:
        raise HTTPException(
            status_code=400, 
            detail=f"Not enough data for training. Need at least 70 candles, got {len(data)}. Run /update first."
        )
    
    records = [{"timestamp": d.time, "open": d.open, "high": d.high, "low": d.low, "close": d.close} for d in data]
    df = pd.DataFrame(records)
    
    # Train synchronously for now (can be made async for larger datasets)
    try:
        predictor = LSTMPredictor(coin_id)
        result = predictor.train(df, epochs=30, verbose=0)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")

@app.get("/ai/predict/{coin_id}")
async def get_ai_prediction(coin_id: str):
    """
    Get LSTM prediction for next candle.
    Model must be trained first using /ai/train/{coin_id}.
    """
    from app.services.ai_predictor import LSTMPredictor
    
    # Get ALL data from DB (need enough for technical indicators + sequence)
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(OHLC).where(OHLC.coin_id == coin_id).order_by(OHLC.time.asc())
        )
        data = result.scalars().all()

    if len(data) < 100:
        raise HTTPException(
            status_code=400, 
            detail=f"Not enough data for prediction. Need at least 100 candles, got {len(data)}. Run /update first."
        )
    
    # Data already in chronological order
    records = [{"timestamp": d.time, "open": d.open, "high": d.high, "low": d.low, "close": d.close} for d in data]
    df = pd.DataFrame(records)
    
    try:
        predictor = LSTMPredictor(coin_id)
        prediction = predictor.predict(df)
        return prediction
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.get("/ai/predict24h/{coin_id}")
async def get_ai_prediction_24h(coin_id: str):
    """
    Get LSTM predictions for next 24 hours.
    Uses recursive prediction which compounds uncertainty.
    """
    from app.services.ai_predictor import LSTMPredictor
    
    # Get ALL data from DB (need enough for technical indicators + sequence)
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(OHLC).where(OHLC.coin_id == coin_id).order_by(OHLC.time.asc())
        )
        data = result.scalars().all()

    if len(data) < 100:
        raise HTTPException(
            status_code=400, 
            detail=f"Not enough data. Need at least 100 candles, got {len(data)}. Run /update first."
        )
    
    # Data already in chronological order
    records = [{"timestamp": d.time, "open": d.open, "high": d.high, "low": d.low, "close": d.close} for d in data]
    df = pd.DataFrame(records)
    
    try:
        predictor = LSTMPredictor(coin_id)
        predictions = predictor.predict_multi_step(df, steps=24)
        
        current_price = float(df['close'].iloc[-1])
        
        return {
            "coin_id": coin_id,
            "current_price": round(current_price, 2),
            "predictions": predictions,
            "model_type": "LSTM",
            "disclaimer": "⚠️ AI predictions are based on pattern recognition and not financial advice."
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
