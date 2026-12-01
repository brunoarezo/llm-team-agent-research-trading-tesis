import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (60, 240, "int"),
    "ma_corto": (10, 40, "int"),
    "rsi_len": (7, 21, "int"),
    "rsi_umbral": (35.0, 50.0, "float"),
    "hold_max": (20, 120, "int"),
}


def _rsi(close, length):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    avg_loss = loss.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def indicators(df, ma_largo, ma_corto, rsi_len, rsi_umbral, hold_max):
    close = df["close"]

    sma_largo = close.rolling(ma_largo, min_periods=ma_largo).mean()
    sma_corto = close.rolling(ma_corto, min_periods=ma_corto).mean()
    rsi = _rsi(close, rsi_len)

    desplazamiento = max(1, ma_largo // 4)
    sma_largo_prev = sma_largo.shift(desplazamiento)

    uptrend = (close > sma_largo) & (sma_largo > sma_largo_prev)
    pullback = (close < sma_corto) | (rsi < rsi_umbral)

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_corto"] = sma_corto
    out["sma_largo_prev"] = sma_largo_prev
    out["rsi"] = rsi
    out["uptrend"] = uptrend.astype(float)
    out["pullback"] = pullback.astype(float)
    return out


def generate_signals(df, ma_largo, ma_corto, rsi_len, rsi_umbral, hold_max):
    close = df["close"]
    ind = indicators(df, ma_largo, ma_corto, rsi_len, rsi_umbral, hold_max)

    sma_largo = ind["sma_largo"]
    sma_corto = ind["sma_corto"]
    rsi = ind["rsi"]
    uptrend = ind["uptrend"] > 0.5
    pullback = ind["pullback"] > 0.5

    valid = sma_largo.notna() & sma_corto.notna() & rsi.notna()

    raw_entry = (uptrend & pullback & valid).fillna(False)

    exit_signal_cond = (close > sma_corto) & (rsi > 55.0)
    trend_invalid = close < sma_largo
    raw_exit_cond = (exit_signal_cond | trend_invalid).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    raw_entry_arr = raw_entry.to_numpy()
    raw_exit_arr = raw_exit_cond.to_numpy()

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if raw_exit_arr[i] or bars_in_trade >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits