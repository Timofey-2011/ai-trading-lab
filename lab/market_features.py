import numpy as np
import talib

INDICATOR_VERSION = 1
INDICATOR_COLUMNS = ("rsi_14", "adx_14", "atr_14_relative", "macd_hist_relative",
                     "bollinger_position", "bollinger_width", "vwap_20_distance", "obv_20_pressure")


def market_indicators(bars):
    """One contiguous segment of closed candles; all indicators end at the current close."""
    high, low, close, volume = np.asarray([
        [bar[key] for key in ("high", "low", "close", "volume")] for bar in bars
    ], dtype=np.float64).T
    upper, _, lower = talib.BBANDS(close, timeperiod=20, nbdevup=2, nbdevdn=2)
    _, _, histogram = talib.MACD(close, fastperiod=12, slowperiod=26, signalperiod=9)
    width = upper - lower
    typical = (high + low + close) / 3
    traded = talib.SUM(volume, timeperiod=20)
    vwap = np.divide(talib.SUM(typical * volume, timeperiod=20), traded,
                     out=close.copy(), where=traded > 0)
    obv = talib.OBV(close, volume)
    flow = np.full(len(close), np.nan)
    flow[20:] = np.divide(obv[20:] - obv[:-20], traded[20:],
                         out=np.zeros_like(close[20:]), where=traded[20:] > 0)
    return np.column_stack((
        talib.RSI(close, timeperiod=14) / 100,
        talib.ADX(high, low, close, timeperiod=14) / 100,
        talib.ATR(high, low, close, timeperiod=14) / close,
        histogram / close,
        np.divide(close - lower, width, out=np.full_like(close, .5), where=width > 0),
        width / close,
        close / vwap - 1,
        flow,
    ))
