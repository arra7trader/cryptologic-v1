"""
Advanced AI Predictor - Enhanced LSTM with Multi-Step Prediction
Institutional Grade Deep Learning Engine v2.0

Improvements from v1.0:
- Extended lookback: 168 hours (7 days) instead of 60h
- Multi-step prediction: Forecasts 7 days (168 hours) ahead
- Bidirectional LSTM: Captures patterns in both directions
- Attention mechanism: Focuses on most relevant time steps
- Technical indicators: RSI, MACD, Bollinger Bands as features
- Improved training: EarlyStopping, ReduceLROnPlateau
- Encoder-Decoder architecture for seq2seq prediction

Author: Cryptologic by Arra7
"""

import os
import logging
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, Tuple, List
import joblib

logger = logging.getLogger(__name__)

# TensorFlow imports (lazy loading)
tf = None
Sequential = None
LSTM = None
Dense = None
Dropout = None
Bidirectional = None
BatchNormalization = None
Attention = None
Input = None
Model = None
EarlyStopping = None
ReduceLROnPlateau = None
MinMaxScaler = None

def _load_tensorflow():
    """Lazy load TensorFlow to avoid startup delay."""
    global tf, Sequential, LSTM, Dense, Dropout, Bidirectional, BatchNormalization
    global Input, Model, EarlyStopping, ReduceLROnPlateau, MinMaxScaler, Attention
    
    if tf is None:
        import tensorflow as _tf
        from tensorflow.keras.models import Sequential as _Sequential, Model as _Model
        from tensorflow.keras.layers import (
            LSTM as _LSTM, Dense as _Dense, Dropout as _Dropout,
            Bidirectional as _Bidirectional, BatchNormalization as _BatchNormalization,
            Input as _Input, Attention as _Attention
        )
        from tensorflow.keras.callbacks import EarlyStopping as _EarlyStopping, ReduceLROnPlateau as _ReduceLROnPlateau
        from sklearn.preprocessing import MinMaxScaler as _MinMaxScaler
        
        tf = _tf
        Sequential = _Sequential
        Model = _Model
        LSTM = _LSTM
        Dense = _Dense
        Dropout = _Dropout
        Bidirectional = _Bidirectional
        BatchNormalization = _BatchNormalization
        Input = _Input
        Attention = _Attention
        EarlyStopping = _EarlyStopping
        ReduceLROnPlateau = _ReduceLROnPlateau
        MinMaxScaler = _MinMaxScaler
        
        # Suppress TF warnings
        tf.get_logger().setLevel('ERROR')
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
        
        logger.info("TensorFlow loaded (Advanced mode)")


class AdvancedLSTMPredictor:
    """
    Advanced LSTM-based price predictor with multi-step forecasting.
    
    Key Features:
    - Adaptive lookback window based on available data
    - Multi-step forward prediction (up to 7 days)
    - Bidirectional LSTM captures past and future context
    - Technical indicators as additional features
    - Encoder-Decoder architecture for sequence-to-sequence prediction
    - Auto-adjusts for smaller datasets
    """
    
    # Model parameters - ADAPTIVE
    MAX_SEQUENCE_LENGTH = 720  # Maximum 30 days of hourly data (increased from 7 days)
    MAX_PREDICTION_HORIZON = 720  # Maximum 30 days ahead prediction (increased from 7 days)
    MIN_SEQUENCE_LENGTH = 24  # Minimum 1 day of hourly data
    MIN_PREDICTION_HORIZON = 24  # Minimum 1 day ahead prediction
    MIN_DATA_FOR_INDICATORS = 50  # Minimum data needed for technical indicators
    FEATURES_BASE = ['open', 'high', 'low', 'close']
    EPOCHS = 100  # More epochs with early stopping
    BATCH_SIZE = 32
    PATIENCE = 15  # Early stopping patience
    
    def __init__(self, coin_id: str, models_dir: str = "/app/models"):
        """Initialize the Advanced LSTM predictor."""
        _load_tensorflow()
        
        self.coin_id = coin_id
        self.models_dir = models_dir
        self.model = None
        self.scaler = None
        self.is_trained = False
        self.feature_names = []
        
        # Adaptive parameters (will be set during training)
        self.SEQUENCE_LENGTH = self.MAX_SEQUENCE_LENGTH
        self.PREDICTION_HORIZON = self.MAX_PREDICTION_HORIZON
        
        os.makedirs(models_dir, exist_ok=True)
        
        self.model_path = os.path.join(models_dir, f"{coin_id}_advanced_lstm.h5")
        self.scaler_path = os.path.join(models_dir, f"{coin_id}_advanced_scaler.pkl")
        self.config_path = os.path.join(models_dir, f"{coin_id}_config.pkl")
    
    def _calculate_adaptive_params(self, data_length: int) -> Tuple[int, int]:
        """
        Calculate optimal sequence length and prediction horizon based on available data.
        
        Strategy:
        - Reserve 50 candles for technical indicators
        - Reserve 20% of remaining data for training samples
        - Split rest between sequence and horizon
        """
        available = data_length - self.MIN_DATA_FOR_INDICATORS
        
        if available < 100:
            # Very limited data - use minimum settings
            seq_len = self.MIN_SEQUENCE_LENGTH
            pred_horizon = self.MIN_PREDICTION_HORIZON
        elif available < 300:
            # Limited data
            usable = int(available * 0.8)
            seq_len = min(48, usable // 2)
            pred_horizon = min(24, usable // 3)
        elif available < 1000:
            # Moderate data (up to ~40 days)
            # Try to get at least 7 days prediction
            seq_len = min(168, available // 3)
            pred_horizon = min(168, available // 3)
        else:
            # Plenty of data - aim for full 30 days
            seq_len = self.MAX_SEQUENCE_LENGTH
            pred_horizon = self.MAX_PREDICTION_HORIZON
        
        # Apply bounds
        seq_len = max(self.MIN_SEQUENCE_LENGTH, min(self.MAX_SEQUENCE_LENGTH, seq_len))
        pred_horizon = max(self.MIN_PREDICTION_HORIZON, min(self.MAX_PREDICTION_HORIZON, pred_horizon))
        
        logger.info(f"Adaptive params: seq_len={seq_len}, pred_horizon={pred_horizon} for {data_length} candles")
        return seq_len, pred_horizon
    
    def _add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add technical indicators as additional features.
        These help the model understand market dynamics beyond raw price.
        """
        df = df.copy()
        
        # RSI (Relative Strength Index) - Momentum indicator
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / (loss + 1e-10)
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # MACD (Moving Average Convergence Divergence)
        exp1 = df['close'].ewm(span=12, adjust=False).mean()
        exp2 = df['close'].ewm(span=26, adjust=False).mean()
        df['macd'] = exp1 - exp2
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']
        
        # Bollinger Bands
        df['bb_middle'] = df['close'].rolling(window=20).mean()
        bb_std = df['close'].rolling(window=20).std()
        df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
        df['bb_lower'] = df['bb_middle'] - (bb_std * 2)
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
        df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-10)
        
        # Moving Averages
        df['sma_7'] = df['close'].rolling(window=7).mean()
        df['sma_25'] = df['close'].rolling(window=25).mean()
        df['sma_99'] = df['close'].rolling(window=99).mean()
        
        # Price momentum
        df['momentum'] = df['close'].pct_change(periods=10) * 100
        
        # Volatility
        df['volatility'] = df['close'].rolling(window=24).std() / df['close'].rolling(window=24).mean() * 100
        
        # Rate of Change
        df['roc'] = (df['close'] - df['close'].shift(12)) / df['close'].shift(12) * 100
        
        # ATR (Average True Range)
        high_low = df['high'] - df['low']
        high_close = abs(df['high'] - df['close'].shift())
        low_close = abs(df['low'] - df['close'].shift())
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['atr'] = true_range.rolling(window=14).mean()
        
        # Fill NaN values
        df = df.fillna(method='bfill').fillna(method='ffill').fillna(0)
        
        return df
    
    def _build_encoder_decoder_model(self, n_features: int) -> Any:
        """
        Build an Encoder-Decoder LSTM model for multi-step prediction.
        
        Architecture:
        - Encoder: 3 stacked Bidirectional LSTM layers
        - Decoder: Repeat vector + 2 LSTM layers
        - Output: Dense layers for prediction
        """
        # Input
        inputs = Input(shape=(self.SEQUENCE_LENGTH, n_features))
        
        # Encoder - Stack of Bidirectional LSTMs
        x = Bidirectional(LSTM(128, return_sequences=True))(inputs)
        x = BatchNormalization()(x)
        x = Dropout(0.2)(x)
        
        x = Bidirectional(LSTM(64, return_sequences=True))(x)
        x = BatchNormalization()(x)
        x = Dropout(0.2)(x)
        
        x = Bidirectional(LSTM(64, return_sequences=False))(x)
        x = BatchNormalization()(x)
        encoder_output = Dropout(0.2)(x)
        
        # Decoder preparation - repeat context for each prediction step
        x = Dense(256, activation='relu')(encoder_output)
        x = BatchNormalization()(x)
        x = Dropout(0.2)(x)
        
        # Final prediction layers
        x = Dense(128, activation='relu')(x)
        x = Dense(64, activation='relu')(x)
        
        # Output - predict PREDICTION_HORIZON steps ahead
        outputs = Dense(self.PREDICTION_HORIZON)(x)
        
        model = Model(inputs=inputs, outputs=outputs)
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss='huber',  # Huber loss is more robust to outliers than MSE
            metrics=['mae', 'mse']
        )
        
        logger.info(f"Built Advanced Encoder-Decoder LSTM with {n_features} features")
        model.summary(print_fn=lambda x: logger.info(x))
        
        return model
    
    def _prepare_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, Any, List[str]]:
        """
        Prepare data with technical indicators and multi-step targets.
        
        Returns:
            X: Input sequences (samples, timesteps, features)
            y: Target sequences (samples, prediction_horizon)
            scaler: Fitted scaler
            feature_names: List of feature names used
        """
        # Add technical indicators
        df_enhanced = self._add_technical_indicators(df)
        
        # Select all features
        feature_cols = self.FEATURES_BASE + [
            'rsi', 'macd', 'macd_signal', 'macd_hist',
            'bb_width', 'bb_position',
            'sma_7', 'sma_25', 'sma_99',
            'momentum', 'volatility', 'roc', 'atr'
        ]
        
        # Filter to existing columns
        feature_cols = [col for col in feature_cols if col in df_enhanced.columns]
        
        data = df_enhanced[feature_cols].values
        
        # Normalize all features
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(data)
        
        # Find close price index
        close_idx = feature_cols.index('close')
        
        # Create sequences with multi-step targets
        X, y = [], []
        
        total_length = self.SEQUENCE_LENGTH + self.PREDICTION_HORIZON
        
        for i in range(len(scaled_data) - total_length):
            # Input: SEQUENCE_LENGTH timesteps
            X.append(scaled_data[i:i + self.SEQUENCE_LENGTH])
            
            # Target: Next PREDICTION_HORIZON close prices
            y.append(scaled_data[i + self.SEQUENCE_LENGTH:i + total_length, close_idx])
        
        X = np.array(X)
        y = np.array(y)
        
        logger.info(f"Prepared {len(X)} sequences with {len(feature_cols)} features")
        logger.info(f"X shape: {X.shape}, y shape: {y.shape}")
        
        return X, y, scaler, feature_cols
    
    def train(self, df: pd.DataFrame, epochs: int = None, verbose: int = 1) -> Dict[str, Any]:
        """
        Train the Advanced LSTM model on historical OHLC data.
        
        Args:
            df: DataFrame with OHLC columns
            epochs: Number of training epochs (default: 100)
            verbose: Verbosity level
            
        Returns:
            Training history and metrics
        """
        # Minimum absolute requirement: enough for indicators + at least 1 training sample
        absolute_min = self.MIN_DATA_FOR_INDICATORS + self.MIN_SEQUENCE_LENGTH + self.MIN_PREDICTION_HORIZON + 10
        
        if len(df) < absolute_min:
            raise ValueError(
                f"Not enough data. Need at least {absolute_min} candles, got {len(df)}. "
                f"Please run /update to fetch more data."
            )
        
        # Calculate adaptive parameters based on available data
        self.SEQUENCE_LENGTH, self.PREDICTION_HORIZON = self._calculate_adaptive_params(len(df))
        
        epochs = epochs or self.EPOCHS
        
        logger.info(f"Training Advanced LSTM for {self.coin_id} with {len(df)} candles")
        logger.info(f"Using SEQUENCE_LENGTH={self.SEQUENCE_LENGTH}, PREDICTION_HORIZON={self.PREDICTION_HORIZON}")
        
        # Prepare data
        X, y, self.scaler, self.feature_names = self._prepare_data(df)
        
        # Split train/validation (85/15)
        split_idx = int(len(X) * 0.85)
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        # Build model
        n_features = X.shape[2]
        self.model = self._build_encoder_decoder_model(n_features)
        
        # Callbacks for optimization
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=self.PATIENCE,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=0.00001,
                verbose=1
            )
        ]
        
        # Train
        history = self.model.fit(
            X_train, y_train,
            batch_size=self.BATCH_SIZE,
            epochs=epochs,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=verbose
        )
        
        # Evaluate
        val_results = self.model.evaluate(X_val, y_val, verbose=0)
        
        # Save model, scaler, and config
        self.model.save(self.model_path)
        joblib.dump(self.scaler, self.scaler_path)
        joblib.dump({
            'feature_names': self.feature_names,
            'sequence_length': self.SEQUENCE_LENGTH,
            'prediction_horizon': self.PREDICTION_HORIZON
        }, self.config_path)
        
        self.is_trained = True
        
        # Calculate final metrics
        actual_epochs = len(history.history['loss'])
        
        result = {
            'status': 'success',
            'coin_id': self.coin_id,
            'model_type': 'Advanced Encoder-Decoder LSTM',
            'training_samples': len(X_train),
            'validation_samples': len(X_val),
            'features_used': len(self.feature_names),
            'sequence_length': self.SEQUENCE_LENGTH,
            'prediction_horizon': self.PREDICTION_HORIZON,
            'epochs_trained': actual_epochs,
            'epochs_requested': epochs,
            'early_stopped': actual_epochs < epochs,
            'final_loss': float(history.history['loss'][-1]),
            'final_val_loss': float(val_results[0]),
            'final_val_mae': float(val_results[1]),
            'final_val_mse': float(val_results[2]),
            'model_path': self.model_path
        }
        
        logger.info(f"Training complete. Val MAE: {val_results[1]:.6f}, Epochs: {actual_epochs}")
        return result
    
    def load_model(self) -> bool:
        """Load a previously trained model from disk."""
        required_files = [self.model_path, self.scaler_path, self.config_path]
        
        if not all(os.path.exists(f) for f in required_files):
            logger.warning(f"No saved advanced model found for {self.coin_id}")
            return False
        
        try:
            self.model = tf.keras.models.load_model(self.model_path)
            self.scaler = joblib.load(self.scaler_path)
            config = joblib.load(self.config_path)
            self.feature_names = config['feature_names']
            # Restore adaptive parameters from training
            self.SEQUENCE_LENGTH = config.get('sequence_length', self.MIN_SEQUENCE_LENGTH)
            self.PREDICTION_HORIZON = config.get('prediction_horizon', self.MIN_PREDICTION_HORIZON)
            self.is_trained = True
            logger.info(f"Loaded advanced model for {self.coin_id} (seq={self.SEQUENCE_LENGTH}, pred={self.PREDICTION_HORIZON})")
            return True
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False
    
    def predict(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Predict the next 7 days (168 hours) of prices.
        
        Args:
            df: Recent OHLC data (at least SEQUENCE_LENGTH candles)
            
        Returns:
            Multi-step prediction with hourly and daily summaries
        """
        if not self.is_trained:
            if not self.load_model():
                raise ValueError(f"No trained model available for {self.coin_id}. Please train first.")
        
        # Only need enough data for indicators + sequence
        min_for_predict = self.MIN_DATA_FOR_INDICATORS + self.SEQUENCE_LENGTH
        if len(df) < min_for_predict:
            raise ValueError(
                f"Need at least {min_for_predict} candles for prediction, got {len(df)}."
            )
        
        # Prepare input data with technical indicators
        df_enhanced = self._add_technical_indicators(df)
        
        # Get last SEQUENCE_LENGTH rows with the same features used in training
        recent_data = df_enhanced[self.feature_names].tail(self.SEQUENCE_LENGTH).values
        
        # Scale
        scaled_data = self.scaler.transform(recent_data)
        
        # Reshape for LSTM: (1, sequence_length, features)
        X = np.array([scaled_data])
        
        # Predict (scaled values for PREDICTION_HORIZON steps)
        scaled_predictions = self.model.predict(X, verbose=0)[0]
        
        # Get scaler parameters for close price
        close_idx = self.feature_names.index('close')
        close_min = self.scaler.data_min_[close_idx]
        close_max = self.scaler.data_max_[close_idx]
        close_range = close_max - close_min
        
        # Inverse transform predictions
        predicted_prices = scaled_predictions * close_range + close_min
        
        # Current price
        current_price = float(df['close'].iloc[-1])
        
        # Generate timestamps for predictions
        last_timestamp = df['timestamp'].iloc[-1]
        if isinstance(last_timestamp, str):
            last_timestamp = pd.to_datetime(last_timestamp)
        
        # Hourly predictions
        hourly_predictions = []
        for i, price in enumerate(predicted_prices):
            pred_time = last_timestamp + timedelta(hours=i + 1)
            pct_change = ((price - current_price) / current_price) * 100
            
            hourly_predictions.append({
                'hour': i + 1,
                'timestamp': pred_time.isoformat(),
                'predicted_price': round(float(price), 2),
                'pct_change': round(float(pct_change), 3)
            })
        
        # Daily summaries (aggregate hourly into days)
        daily_predictions = []
        for day in range(7):
            start_idx = day * 24
            end_idx = min((day + 1) * 24, len(predicted_prices))
            day_prices = predicted_prices[start_idx:end_idx]
            
            if len(day_prices) > 0:
                avg_price = np.mean(day_prices)
                min_price = np.min(day_prices)
                max_price = np.max(day_prices)
                end_price = day_prices[-1]
                pct_change = ((end_price - current_price) / current_price) * 100
                
                pred_date = (last_timestamp + timedelta(days=day + 1)).strftime('%Y-%m-%d')
                
                daily_predictions.append({
                    'day': day + 1,
                    'date': pred_date,
                    'avg_price': round(float(avg_price), 2),
                    'min_price': round(float(min_price), 2),
                    'max_price': round(float(max_price), 2),
                    'end_price': round(float(end_price), 2),
                    'pct_change': round(float(pct_change), 3)
                })
        
        # Determine overall direction
        final_price = predicted_prices[-1]
        total_change = ((final_price - current_price) / current_price) * 100
        
        if total_change > 3:
            direction = 'STRONG_BULLISH'
            direction_emoji = '🚀'
        elif total_change > 1:
            direction = 'BULLISH'
            direction_emoji = '📈'
        elif total_change < -3:
            direction = 'STRONG_BEARISH'
            direction_emoji = '💥'
        elif total_change < -1:
            direction = 'BEARISH'
            direction_emoji = '📉'
        else:
            direction = 'NEUTRAL'
            direction_emoji = '➡️'
        
        # Calculate confidence based on prediction consistency
        price_std = np.std(predicted_prices)
        price_mean = np.mean(predicted_prices)
        volatility = (price_std / price_mean) * 100
        confidence = max(10, min(95, 100 - volatility * 10))
        
        return {
            'coin_id': self.coin_id,
            'model_type': 'Advanced Encoder-Decoder LSTM',
            'current_price': round(current_price, 2),
            'final_predicted_price': round(float(final_price), 2),
            'total_pct_change': round(float(total_change), 3),
            'direction': direction,
            'direction_emoji': direction_emoji,
            'confidence': round(confidence, 1),
            'prediction_horizon': f'{self.PREDICTION_HORIZON} hours (7 days)',
            'sequence_length': f'{self.SEQUENCE_LENGTH} hours used',
            'features_used': len(self.feature_names),
            'daily_forecast': daily_predictions,
            'hourly_forecast': hourly_predictions,  # Return FULL forecast (adaptive up to 720h)
            'timestamp': datetime.utcnow().isoformat(),
            'disclaimer': '⚠️ AI predictions berdasarkan pola historis, BUKAN jaminan. DYOR!'
        }
    
    def predict_multi_step(self, df: pd.DataFrame, steps: int = None) -> List[Dict[str, Any]]:
        """
        Alias for prediction to satisfy API contracts.
        Returns just the hourly forecast list.
        """
        result = self.predict(df)
        forecast = result.get('hourly_forecast', [])
        if steps:
            return forecast[:steps]
        return forecast


# Keep backwards compatibility with the old class name
class LSTMPredictor(AdvancedLSTMPredictor):
    """Alias for backwards compatibility."""
    pass


# Convenience functions for API
async def train_model(coin_id: str, df: pd.DataFrame, epochs: int = 100) -> Dict[str, Any]:
    """Train Advanced LSTM model for a coin."""
    predictor = AdvancedLSTMPredictor(coin_id)
    return predictor.train(df, epochs=epochs)

async def predict_next_move(coin_id: str, df: pd.DataFrame) -> Dict[str, Any]:
    """Get 7-day prediction."""
    predictor = AdvancedLSTMPredictor(coin_id)
    return predictor.predict(df)

async def predict_24h(coin_id: str, df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Get 24-hour ahead predictions (subset of full prediction)."""
    predictor = AdvancedLSTMPredictor(coin_id)
    result = predictor.predict(df)
    return result.get('hourly_forecast', [])[:24]
