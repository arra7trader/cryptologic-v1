"""
Crypto Weather Forecast Engine
Combines historical seasonality patterns to predict optimal trading windows.

Algorithm: Composite Probability Score (CPS)
- Combines hourly, daily, and monthly patterns
- Uses weighted scoring with recency bias
- Outputs 7-day forecast with confidence levels
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import logging

logger = logging.getLogger(__name__)

class ForecastEngine:
    """
    Generates trading forecasts based on historical seasonality patterns.
    
    The Composite Probability Score (CPS) algorithm:
    1. Hourly Score (40%): Based on historical performance at each hour
    2. Daily Score (35%): Based on day-of-week patterns  
    3. Monthly Score (25%): Based on monthly seasonality
    
    Final Score = (Hourly * 0.40) + (Daily * 0.35) + (Monthly * 0.25)
    """
    
    # Weights for each component
    WEIGHT_HOURLY = 0.40
    WEIGHT_DAILY = 0.35
    WEIGHT_MONTHLY = 0.25
    
    def __init__(self, seasonality_data: Dict[str, Any]):
        """
        Initialize with seasonality data from SeasonalityAnalyzer.
        
        Args:
            seasonality_data: Dict containing 'hourly', 'daily', 'monthly' lists
        """
        self.hourly_data = {d['time_unit']: d for d in seasonality_data.get('hourly', [])}
        self.daily_data = {d['time_unit']: d for d in seasonality_data.get('daily', [])}
        self.monthly_data = {d['time_unit']: d for d in seasonality_data.get('monthly', [])}
        
        # Pre-calculate normalized scores
        self._normalize_scores()
    
    def _normalize_scores(self):
        """
        Normalize all scores to 0-100 scale for consistent comparison.
        Uses Min-Max normalization with handling for edge cases.
        """
        def normalize_dict(data_dict: Dict, key: str = 'mean_pct_change') -> Dict:
            if not data_dict:
                return {}
            values = [d[key] for d in data_dict.values()]
            min_val, max_val = min(values), max(values)
            range_val = max_val - min_val if max_val != min_val else 1
            
            normalized = {}
            for time_unit, data in data_dict.items():
                # Normalize to 0-100, then shift to center around 50
                raw_score = ((data[key] - min_val) / range_val) * 100
                # Blend with win_rate for more robust score
                win_rate = data.get('win_rate', 50)
                # Combined score: 60% normalized return + 40% win rate
                normalized[time_unit] = {
                    **data,
                    'score': (raw_score * 0.6) + (win_rate * 0.4)
                }
            return normalized
        
        self.hourly_scores = normalize_dict(self.hourly_data)
        self.daily_scores = normalize_dict(self.daily_data)
        self.monthly_scores = normalize_dict(self.monthly_data)
    
    def get_composite_score(self, dt: datetime) -> Dict[str, Any]:
        """
        Calculate the Composite Probability Score for a specific datetime.
        
        Args:
            dt: The datetime to calculate score for
            
        Returns:
            Dict with score breakdown and final composite score
        """
        hour = dt.hour
        day_of_week = dt.weekday()  # 0=Monday, 6=Sunday
        month = dt.month
        
        # Get individual scores (default to 50 if not found)
        hourly_score = self.hourly_scores.get(hour, {}).get('score', 50)
        daily_score = self.daily_scores.get(day_of_week, {}).get('score', 50)
        monthly_score = self.monthly_scores.get(month, {}).get('score', 50)
        
        # Calculate weighted composite
        composite = (
            hourly_score * self.WEIGHT_HOURLY +
            daily_score * self.WEIGHT_DAILY +
            monthly_score * self.WEIGHT_MONTHLY
        )
        
        # Get raw stats for display
        hourly_stats = self.hourly_data.get(hour, {})
        daily_stats = self.daily_data.get(day_of_week, {})
        monthly_stats = self.monthly_data.get(month, {})
        
        return {
            'datetime': dt.isoformat(),
            'composite_score': round(composite, 1),
            'breakdown': {
                'hourly': {
                    'score': round(hourly_score, 1),
                    'weight': self.WEIGHT_HOURLY,
                    'mean_return': hourly_stats.get('mean_pct_change', 0),
                    'win_rate': hourly_stats.get('win_rate', 0)
                },
                'daily': {
                    'score': round(daily_score, 1),
                    'weight': self.WEIGHT_DAILY,
                    'mean_return': daily_stats.get('mean_pct_change', 0),
                    'win_rate': daily_stats.get('win_rate', 0)
                },
                'monthly': {
                    'score': round(monthly_score, 1),
                    'weight': self.WEIGHT_MONTHLY,
                    'mean_return': monthly_stats.get('mean_pct_change', 0),
                    'win_rate': monthly_stats.get('win_rate', 0)
                }
            },
            'confidence': self._score_to_confidence(composite)
        }
    
    def _score_to_confidence(self, score: float) -> str:
        """Convert numeric score to confidence level."""
        if score >= 75:
            return 'VERY_HIGH'
        elif score >= 65:
            return 'HIGH'
        elif score >= 55:
            return 'MODERATE'
        elif score >= 45:
            return 'LOW'
        else:
            return 'VERY_LOW'
    
    def _score_to_stars(self, score: float) -> int:
        """Convert score to 1-5 star rating."""
        if score >= 80:
            return 5
        elif score >= 65:
            return 4
        elif score >= 50:
            return 3
        elif score >= 35:
            return 2
        else:
            return 1
    
    def generate_7day_forecast(self, start_date: datetime = None) -> Dict[str, Any]:
        """
        Generate a 7-day trading forecast starting from given date.
        
        Returns:
            Dict with daily forecasts and best windows
        """
        if start_date is None:
            start_date = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
        
        daily_forecasts = []
        all_windows = []
        
        day_names_id = ['Senin', 'Selasa', 'Rabu', 'Kamis', 'Jumat', 'Sabtu', 'Minggu']
        
        for day_offset in range(7):
            current_date = start_date + timedelta(days=day_offset)
            day_name = day_names_id[current_date.weekday()]
            
            # Calculate scores for each hour of the day
            hourly_scores_for_day = []
            for hour in range(24):
                dt = current_date.replace(hour=hour)
                score_data = self.get_composite_score(dt)
                hourly_scores_for_day.append({
                    'hour': hour,
                    **score_data
                })
                all_windows.append({
                    'date': current_date.strftime('%Y-%m-%d'),
                    'hour': hour,
                    'datetime': dt,
                    **score_data
                })
            
            # Find best hour for this day
            best_hour = max(hourly_scores_for_day, key=lambda x: x['composite_score'])
            
            # Calculate day average score - convert to float for JSON
            avg_score = float(np.mean([h['composite_score'] for h in hourly_scores_for_day]))
            
            daily_forecasts.append({
                'date': current_date.strftime('%Y-%m-%d'),
                'day_name': day_name,
                'day_name_en': current_date.strftime('%a'),
                'avg_score': round(avg_score, 1),
                'stars': self._score_to_stars(avg_score),
                'confidence': self._score_to_confidence(avg_score),
                'best_window': {
                    'hour': int(best_hour['hour']),
                    'hour_formatted': f"{best_hour['hour']:02d}:00 UTC",
                    'score': float(best_hour['composite_score']),
                    'expected_return': float(best_hour['breakdown']['hourly']['mean_return'])
                },
                'is_hot': bool(avg_score >= 65)  # Explicit bool conversion for JSON
            })
        
        # Find overall best windows (top 5)
        top_windows = sorted(all_windows, key=lambda x: x['composite_score'], reverse=True)[:5]
        
        # Generate trading recommendation
        recommendation = self._generate_recommendation(daily_forecasts, top_windows)
        
        return {
            'generated_at': datetime.utcnow().isoformat(),
            'forecast_period': {
                'start': start_date.strftime('%Y-%m-%d'),
                'end': (start_date + timedelta(days=6)).strftime('%Y-%m-%d')
            },
            'daily_forecast': daily_forecasts,
            'top_windows': [
                {
                    'date': w['date'],
                    'hour': f"{w['hour']:02d}:00 UTC",
                    'score': w['composite_score'],
                    'confidence': w['confidence'],
                    'expected_return': f"{w['breakdown']['hourly']['mean_return']:.3f}%"
                }
                for w in top_windows
            ],
            'recommendation': recommendation,
            'disclaimer': "⚠️ Ini adalah prediksi berdasarkan pola historis, BUKAN jaminan. Selalu lakukan riset sendiri sebelum trading."
        }
    
    def _generate_recommendation(self, daily_forecasts: List, top_windows: List) -> Dict[str, Any]:
        """Generate AI trading recommendation."""
        
        # Find the best day
        best_day = max(daily_forecasts, key=lambda x: x['avg_score'])
        worst_day = min(daily_forecasts, key=lambda x: x['avg_score'])
        
        # Count hot days
        hot_days = [d for d in daily_forecasts if d['is_hot']]
        
        # Determine overall outlook - convert to float for JSON
        avg_week_score = float(np.mean([d['avg_score'] for d in daily_forecasts]))
        
        if avg_week_score >= 60:
            outlook = 'BULLISH'
            outlook_id = '📈 Minggu ini terlihat BULLISH'
            outlook_emoji = '🟢'
        elif avg_week_score <= 40:
            outlook = 'BEARISH'
            outlook_id = '📉 Minggu ini terlihat BEARISH'
            outlook_emoji = '🔴'
        else:
            outlook = 'NEUTRAL'
            outlook_id = '➡️ Minggu ini terlihat NETRAL'
            outlook_emoji = '🟡'
        
        # Build recommendation text
        if top_windows:
            best_window = top_windows[0]
            action_text = f"Waktu paling optimal: {best_window['date']} pukul {best_window['hour']:02d}:00 UTC"
        else:
            action_text = "Data tidak cukup untuk rekomendasi spesifik"
        
        return {
            'outlook': outlook,
            'outlook_text': outlook_id,
            'outlook_emoji': outlook_emoji,
            'week_score': round(avg_week_score, 1),
            'best_day': {
                'name': best_day['day_name'],
                'date': best_day['date'],
                'score': best_day['avg_score']
            },
            'worst_day': {
                'name': worst_day['day_name'],
                'date': worst_day['date'],
                'score': worst_day['avg_score']
            },
            'hot_days_count': int(len(hot_days)),
            'action': action_text,
            'tips': [
                f"💡 Hari terbaik minggu ini: {best_day['day_name']} ({best_day['date']})",
                f"⏰ Jam terbaik: {best_day['best_window']['hour_formatted']}",
                f"📊 Hindari: {worst_day['day_name']} - skor terendah minggu ini",
                "🎯 Gunakan informasi ini sebagai salah satu pertimbangan, bukan satu-satunya"
            ]
        }
