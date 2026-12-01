import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (5, 30, "int"),        # periodo de la SMA corta de reversion a la media
    "atr_n": (5, 30, "int"),       # periodo del ATR (volatilidad, escala de entrada/stop)
    "k_entry": (0.5, 3.0, "float"),  # ATRs por debajo de la SMA corta para disparar entrada
    "flat_k": (0.05, 1.0, "float"),  # umbral de pendiente de la SMA larga (en ATRs) para exigir rango
    "stop_k": (0.5, 3.0, "float"),   # ATRs adicionales por debajo del precio de entrada para el stop
}

# Constantes estructurales fijas (no se optimizan): definen el "regimen" y el
# horizonte de la operacion, pero no forman parte del edge que se calibra.
_TREND_N = 100   # ventana de la SMA larga que define el regimen (rango vs tendencia)
_SLOPE_N = 20    # barras hacia atras para medir la pendiente de la SMA larga
_MAX_HOLD = 48   # barras maximas en posicion (~2 dias en 1h)


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _atr(df, atr_n):
    tr = _true_range(df)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, ma_n, atr_n, k_entry, flat_k, stop_k):
    close = df["close"]

    sma_ma = close.rolling(ma_n, min_periods=ma_n).mean()
    atr = _atr(df, atr_n)

    sma_trend = close.rolling(_TREND_N, min_periods=_TREND_N).mean()
    trend_slope = sma_trend - sma_trend.shift(_SLOPE_N)
    trend_slope_atr = trend_slope.abs() / atr

    dist_atr = (sma_ma - close) / atr
    entry_price_level = sma_ma - k_entry * atr

    out = pd.DataFrame(index=df.index)
    out["sma_ma"] = sma_ma
    out["atr"] = atr
    out["sma_trend"] = sma_trend
    out["trend_slope_atr"] = trend_slope_atr
    out["dist_atr"] = dist_atr
    out["entry_price_level"] = entry_price_level
    out["stop_k_ref"] = stop_k
    out["flat_k_ref"] = flat_k
    return out


def generate_signals(df, ma_n, atr_n, k_entry, flat_k, stop_k):
    ind = indicators(df, ma_n, atr_n, k_entry, flat_k, stop_k)
    close = df["close"]
    sma_ma = ind["sma_ma"]
    atr = ind["atr"]
    dist_atr = ind["dist_atr"]
    trend_slope_atr = ind["trend_slope_atr"]

    raw_entry = (dist_atr > k_entry) & (trend_slope_atr < flat_k)
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    bars_held = 0

    close_vals = close.to_numpy()
    sma_vals = sma_ma.to_numpy()
    atr_vals = atr.to_numpy()
    raw_vals = raw_entry.to_numpy()

    for i in range(n):
        if not in_position:
            if raw_vals[i] and not np.isnan(sma_vals[i]) and not np.isnan(atr_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                bars_held = 0
        else:
            bars_held += 1
            revert = close_vals[i] >= sma_vals[i]
            stop_hit = close_vals[i] <= entry_price - stop_k * atr_vals[i]
            timeout = bars_held >= _MAX_HOLD
            if revert or stop_hit or timeout:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                bars_held = 0

    return entries, exits