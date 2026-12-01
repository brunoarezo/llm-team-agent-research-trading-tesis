import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_rapida": (5, 30, "int"),
    "ma_lenta": (40, 120, "int"),
    "rsi_n": (5, 25, "int"),
    "rsi_umbral": (35.0, 45.0, "float"),
    "hold_max": (10, 60, "int"),
}


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def indicators(df, ma_rapida, ma_lenta, rsi_n, rsi_umbral, hold_max):
    close = df["close"]

    sma_rapida = close.rolling(ma_rapida).mean()
    sma_lenta = close.rolling(ma_lenta).mean()
    rsi = _rsi(close, rsi_n)

    uptrend = (close > sma_lenta) & (sma_rapida > sma_lenta)

    out = pd.DataFrame(index=df.index)
    out["sma_rapida"] = sma_rapida
    out["sma_lenta"] = sma_lenta
    out["rsi"] = rsi
    out["uptrend"] = uptrend.astype(float)
    return out


def generate_signals(df, ma_rapida, ma_lenta, rsi_n, rsi_umbral, hold_max):
    ind = indicators(df, ma_rapida, ma_lenta, rsi_n, rsi_umbral, hold_max)
    close = df["close"]

    uptrend = ind["uptrend"] > 0.5
    rsi = ind["rsi"]
    sma_lenta = ind["sma_lenta"]

    pullback = rsi < rsi_umbral
    raw_entry = uptrend & pullback & (close > sma_lenta)

    rsi_exit_level = rsi_umbral + 20.0  # ej. umbral 40 -> salida en 60, escalado con el propio umbral

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    sma_lenta_vals = sma_lenta.values
    rsi_vals = rsi.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            valid_data = not (np.isnan(rsi_vals[i]) or np.isnan(sma_lenta_vals[i]))
            exit_now = False
            if valid_data:
                if rsi_vals[i] > rsi_exit_level:
                    exit_now = True
                elif close_vals[i] < sma_lenta_vals[i]:
                    exit_now = True
            if bars_in_trade >= hold_max:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits