import asyncio
import time
import requests
import pandas as pd
import ccxt.async_support as ccxt
from typing import List, Dict, Any, Optional
import logging
import datetime
from sqlalchemy import text
from app.core.config import settings
from app.core.database import AsyncSessionLocal
from app.models.ohlc import OHLC

logger = logging.getLogger(__name__)

class MultiExchangeHarvester:
    """
    Fetches data from multiple exchanges using CCXT (Waterfall strategy).
    Uses SPOT markets explicitly to avoid futures/derivatives issues.
    """
    def __init__(self):
        # Initialize exchanges with rate limit enabled and SPOT mode
        self.exchanges = {}
        self._initialized = False

    async def _ensure_initialized(self):
        """Lazy initialization of exchanges with market loading."""
        if self._initialized:
            return
            
        # Create exchanges with explicit SPOT configuration
        exchange_configs = {
            'binance': {
                'enableRateLimit': True,
                'options': {'defaultType': 'spot', 'adjustForTimeDifference': True}
            },
            'bybit': {
                'enableRateLimit': True,
                'options': {'defaultType': 'spot'}
            },
            'okx': {
                'enableRateLimit': True,
                'options': {'defaultType': 'spot'}
            },
            'mexc': {
                'enableRateLimit': True,
                'options': {'defaultType': 'spot'}
            },
        }
        
        for name, config in exchange_configs.items():
            try:
                exchange_class = getattr(ccxt, name)
                exchange = exchange_class(config)
                # Load markets to ensure we have valid trading pairs
                await exchange.load_markets()
                self.exchanges[name] = exchange
                logger.info(f"Initialized {name} with {len(exchange.markets)} markets")
            except Exception as e:
                logger.warning(f"Failed to initialize {name}: {str(e)[:80]}")
        
        self._initialized = True

    async def fetch_ohlc(self, exchange_name: str, symbol: str) -> pd.DataFrame:
        """
        Generic fetcher for any CCXT exchange.
        """
        await self._ensure_initialized()
        
        exchange = self.exchanges.get(exchange_name)
        if not exchange:
            return pd.DataFrame()
            
        try:
            # Normalize symbol - try common quote currencies
            pair_candidates = [
                f"{symbol.upper()}/USDT",
                f"{symbol.upper()}/USD",
                f"{symbol.upper()}/BUSD",
            ]
            
            # Find a valid pair
            valid_pair = None
            for pair in pair_candidates:
                if pair in exchange.markets:
                    valid_pair = pair
                    break
            
            if not valid_pair:
                logger.info(f"{exchange_name}: No valid pair found for {symbol}")
                return pd.DataFrame()
            
            if not exchange.has['fetchOHLCV']:
                return pd.DataFrame()
            
            # Fetch Params
            timeframe = '1h'
            limit = 1000
            since = exchange.parse8601('2020-01-01T00:00:00Z')  # Start from 2020
            
            all_ohlcv = []
            
            # Smart Loop (Max 10 calls per exchange to avoid long waits)
            for _ in range(10):
                try:
                    ohlcv = await exchange.fetch_ohlcv(valid_pair, timeframe, since=since, limit=limit)
                    if not ohlcv:
                        break
                    
                    all_ohlcv.extend(ohlcv)
                    since = ohlcv[-1][0] + 1
                    
                    if len(ohlcv) < limit:
                        break
                        
                    # Small delay to respect rate limits
                    await asyncio.sleep(0.5)
                    
                except Exception as e:
                    logger.info(f"{exchange_name} fetch loop error: {str(e)[:50]}")
                    break
            
            if not all_ohlcv:
                return pd.DataFrame()

            df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms').dt.tz_localize('UTC')
            
            # Deduplicate just in case
            df = df.drop_duplicates(subset=['timestamp'])
            
            logger.info(f"{exchange_name}: Fetched {len(df)} candles for {valid_pair}")
            return df
            
        except Exception as e:
            logger.info(f"{exchange_name} fetch failed for {symbol}: {str(e)[:100]}")
            return pd.DataFrame()

    async def close_all(self):
        for name, exchange in self.exchanges.items():
            try:
                await exchange.close()
            except:
                pass

class HybridHarvester:
    """
    Orchestrates fetching from Multi-Exchanges first, then CoinGecko.
    Waterfall: Binance -> Bybit -> OKX -> MEXC -> CoinGecko
    """
    def __init__(self):
        self.cg = CoinGeckoHarvester()
        self.multi = MultiExchangeHarvester()
        self.priority_list = ['binance', 'bybit', 'okx', 'mexc']

    async def fetch_and_save(self, coin_id: str, symbol: str, callback=None):
        """
        Waterfall Fetching with Status Updates.
        """
        logger.info(f"HybridHarvester: Hunting data for {coin_id} ({symbol})")
        if callback: await callback(f"Starting Hunt: {symbol}...")
        
        fetched_df = pd.DataFrame()
        source_used = ""
        
        # 1. Try Exchanges (Waterfall)
        for exchange_name in self.priority_list:
            msg = f"Checking {exchange_name.capitalize()}..."
            logger.info(msg)
            if callback: await callback(msg)
            
            df = await self.multi.fetch_ohlc(exchange_name, symbol)
            
            if not df.empty and len(df) > 100:  # Ensure substantial data
                fetched_df = df
                source_used = exchange_name.capitalize()
                success_msg = f"FOUND! {exchange_name.capitalize()} ({len(df)} candles)"
                logger.info(success_msg)
                if callback: await callback(success_msg)
                break
        
        # 2. Fallback to CoinGecko
        if fetched_df.empty:
            msg = f"Exchanges unavailable. Fallback to CoinGecko..."
            logger.info(msg)
            if callback: await callback(msg)
            
            # Use '30' days to ensure 4-hour resolution (better than daily)
            # CoinGecko: days=30 gives ~180 candles at 4-hour intervals
            fetched_df = await self.cg.fetch_ohlc(coin_id, days="30")
            source_used = "CoinGecko (30d)"
            
        # 3. Save
        if not fetched_df.empty:
            if callback: await callback(f"Saving {len(fetched_df)} rows to DB...")
            await self.cg.save_to_db(coin_id, fetched_df)
            
            # Cleanup exchanges connections
            await self.multi.close_all()
            
            if callback: await callback("Done")
            return source_used, len(fetched_df)
        
        await self.multi.close_all()
        if callback: await callback("Failed: No Data Found")
        return None, 0

class CoinGeckoHarvester:
    """
    Robust fetcher for CoinGecko data with exponential backoff and rate limit handling.
    """
    
    def __init__(self, base_url: str = settings.COINGECKO_API_URL):
        self.base_url = base_url
        self.max_retries = 5

    def _request(self, endpoint: str, params: Dict[str, Any] = None) -> Optional[Any]:
        """
        Internal wrapper to handle rate limits (HTTP 429).
        """
        url = f"{self.base_url}/{endpoint}"
        retries = 0
        
        while retries < self.max_retries:
            try:
                response = requests.get(url, params=params, timeout=15)
                
                if response.status_code == 200:
                    return response.json()
                
                elif response.status_code == 429:
                    wait_time = 60  # Fixed 60s as requested
                    logger.warning(f"Rate limited (429). Sleeping for {wait_time}s...")
                    time.sleep(wait_time)
                    retries += 1
                    continue
                    
                else:
                    logger.error(f"Error {response.status_code}: {response.text[:100]}")
                    return None
                    
            except requests.RequestException as e:
                logger.error(f"Request failed: {e}")
                time.sleep(5)  # Short sleep on connection error
                retries += 1
        
        logger.error("Max retries exceeded.")
        return None

    async def fetch_ohlc(self, coin_id: str, days: str = "30") -> pd.DataFrame:
        """
        Fetches OHLC data and returns a cleaned DataFrame.
        Using days=30 as default for better resolution (4-hour candles).
        """
        # CoinGecko OHLC endpoint returns [time, open, high, low, close]
        data = self._request(f"coins/{coin_id}/ohlc", params={"vs_currency": "usd", "days": days})
        
        if not data:
            return pd.DataFrame()
            
        df = pd.DataFrame(data, columns=["timestamp", "open", "high", "low", "close"])
        
        # Convert timestamp (ms) to datetime and localize to UTC
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms").dt.tz_localize('UTC')
        
        logger.info(f"CoinGecko: Fetched {len(df)} candles for {coin_id}")
        return df

    async def save_to_db(self, coin_id: str, df: pd.DataFrame):
        """
        Saves the DataFrame to TimescaleDB.
        """
        if df.empty:
            return

        async with AsyncSessionLocal() as session:
            try:
                # Cleaning: Add coin_id
                df = df.copy()
                df['coin_id'] = coin_id
                
                # Convert to dictionaries
                records = df.to_dict('records')
                
                model_records = []
                for r in records:
                    model_records.append(OHLC(
                        time=r['timestamp'],
                        coin_id=coin_id,
                        open=r['open'],
                        high=r['high'],
                        low=r['low'],
                        close=r['close']
                    ))
                
                # Using merge for robustness (handles duplicates)
                for obj in model_records:
                   await session.merge(obj)
                   
                await session.commit()
                logger.info(f"Saved {len(model_records)} candles for {coin_id} to DB.")
                
            except Exception as e:
                logger.error(f"DB Save Error: {e}")
                await session.rollback()

    def fetch_coin_list(self) -> List[Dict[str, Any]]:
        """
        Fetches the complete list of coins from CoinGecko.
        """
        data = self._request("coins/list")
        if not data:
            return []
        return data
