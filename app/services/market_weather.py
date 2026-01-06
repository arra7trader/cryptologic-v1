import pandas as pd
import numpy as np
from typing import Dict, Any, List

class SeasonalityAnalyzer:
    """
    The Brain: Analyzes historical price data to find seasonality patterns.
    """
    
    def __init__(self, df: pd.DataFrame):
        """
        Initializes with a DataFrame containing at least 'timestamp', 'open', 'close'.
        Assumes 'timestamp' is already in datetime format.
        """
        self.df = df.copy()
        if not self.df.empty:
            # 1. Sort by time
            self.df = self.df.sort_values("timestamp")
            
            # 2. Validation: Drop rows with NaN prices
            self.df = self.df.dropna(subset=['open', 'close', 'high', 'low'])
            
            # 3. Filter weird zeros (flash crashes/glitches in data)
            self.df = self.df[self.df['open'] > 0]
            
            # Calculate % Change
            self.df['pct_change'] = ((self.df['close'] - self.df['open']) / self.df['open']) * 100
            
            # Determine if Green Candle (Close > Open)
            self.df['is_green'] = self.df['close'] > self.df['open']

    def _compute_stats(self, grouped_data) -> List[Dict[str, Any]]:
        """
        Helper to compute mean % change and win rate for grouped data.
        """
        results = []
        for name, group in grouped_data:
            mean_change = group['pct_change'].mean()
            win_rate = (group['is_green'].sum() / len(group)) * 100
            
            results.append({
                "time_unit": name,
                "mean_pct_change": mean_change,
                "win_rate": win_rate,
                "sample_size": len(group)
            })
        return results

    def calculate_hourly_heatmap(self) -> List[Dict[str, Any]]:
        """
        Groups data by Hour (0-23 UTC).
        """
        if self.df.empty:
            return []
            
        # Ensure UTC
        # If timestamp is naive, assume UTC. If TZ-aware, convert to UTC.
        if self.df['timestamp'].dt.tz is None:
             self.df['timestamp'] = self.df['timestamp'].dt.tz_localize('UTC')
        else:
             self.df['timestamp'] = self.df['timestamp'].dt.tz_convert('UTC')

        self.df['hour'] = self.df['timestamp'].dt.hour
        grouped = self.df.groupby('hour')
        return self._compute_stats(grouped)

    def calculate_daily_heatmap(self) -> List[Dict[str, Any]]:
        """
        Groups data by DayOfWeek (Mon=0, Sun=6).
        """
        if self.df.empty:
            return []
            
        self.df['day_of_week'] = self.df['timestamp'].dt.dayofweek
        grouped = self.df.groupby('day_of_week')
        
        # Map 0-6 to Mon-Sun names if desired, but returning int is safer for API
        return self._compute_stats(grouped)

    def calculate_monthly_heatmap(self) -> List[Dict[str, Any]]:
        """
        Groups data by Month (1-12).
        """
        if self.df.empty:
            return []
            
        self.df['month'] = self.df['timestamp'].dt.month
        grouped = self.df.groupby('month')
        return self._compute_stats(grouped)

    def get_summary(self) -> Dict[str, Any]:
        """
        Returns a high-level summary (Best Hour, Best Day).
        """
        hourly = self.calculate_hourly_heatmap()
        daily = self.calculate_daily_heatmap()
        
        if not hourly or not daily:
            return {}

        best_hour = max(hourly, key=lambda x: x['mean_pct_change'])
        best_day = max(daily, key=lambda x: x['mean_pct_change'])
        
        return {
            "best_hour_utc": best_hour['time_unit'],
            "best_day_index": best_day['time_unit'],
            "best_hour_stats": best_hour,
            "best_day_stats": best_day
        }
