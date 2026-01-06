import numpy as np
import pandas as pd
from typing import Dict, List, Any

class MonteCarloForecaster:
    """
    Forecasting Engine using Geometric Brownian Motion (GBM).
    Simulates thousands of potential price paths to determine confidence intervals.
    """

    def __init__(self, df: pd.DataFrame):
        # Ensure data is sorted
        self.df = df.sort_values("timestamp")
        self.close_prices = self.df['close'].values

    def simulate(self, days: int = 30, simulations: int = 1000) -> Dict[str, Any]:
        """
        Runs the GBM simulation.
        
        Formula: Price_t = Price_{t-1} * exp((drift - 0.5 * var) + stdev * Z)
        """
        if len(self.close_prices) < 2:
            return {"error": "Insufficient data for simulation"}

        # 1. Calculate Log Returns
        # log_returns = ln(P_t / P_{t-1})
        log_returns = np.log(self.close_prices[1:] / self.close_prices[:-1])

        # 2. Calculate Drift and Volatility based on historical data
        drift = np.mean(log_returns)
        variance = np.var(log_returns)
        stdev = np.std(log_returns)

        # 3. Setup Simulation
        last_price = float(self.close_prices[-1])
        
        # Z is a random normal matrix (days x simulations)
        # We simulate 'days' steps for 'simulations' paths
        Z = np.random.normal(0, 1, (days, simulations))
        
        # Calculate daily returns factor for all paths at once
        # daily_returns = exp((drift - 0.5 * var) + stdev * Z)
        daily_returns = np.exp((drift - 0.5 * variance) + stdev * Z)
        
        # 4. Generate Price Paths
        # We need cumulative product, but starting from last_price
        price_paths = np.zeros((days, simulations))
        
        # Initial step
        price_paths[0] = last_price * daily_returns[0]
        
        # Subsequent steps
        for t in range(1, days):
            price_paths[t] = price_paths[t-1] * daily_returns[t]

        # 5. Aggregate Data (Confidence Intervals)
        # We want P10 (Bearish), P50 (Median), P90 (Bullish) for each day
        p10 = np.percentile(price_paths, 10, axis=1)
        p50 = np.percentile(price_paths, 50, axis=1)
        p90 = np.percentile(price_paths, 90, axis=1)

        # 6. Format Output
        # Generate future dates and convert to ISO strings for JSON serialization
        last_date = self.df['timestamp'].iloc[-1]
        future_dates = [last_date + pd.Timedelta(days=i+1) for i in range(days)]
        
        # Convert dates to ISO format strings for proper JSON serialization
        date_strings = [d.isoformat() if hasattr(d, 'isoformat') else str(d) for d in future_dates]
        
        # Structure as list of coordinate points [date, price]
        result = {
            "p90": [{"date": d, "price": float(p)} for d, p in zip(date_strings, p90)],
            "p50": [{"date": d, "price": float(p)} for d, p in zip(date_strings, p50)],
            "p10": [{"date": d, "price": float(p)} for d, p in zip(date_strings, p10)],
            "last_price": last_price,
            "meta": {
                "drift": float(drift),
                "volatility": float(stdev),
                "simulations": simulations,
                "days": days
            }
        }

        return result
