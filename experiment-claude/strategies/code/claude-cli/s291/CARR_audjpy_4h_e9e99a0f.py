import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_larga": (50, 150, "int"),
    "pendiente_n": (5, 25, "int"),
    "rsi_n": (7, 25, "int"),
    "rsi_umbral": (25.0, 45.0, "float"),
    "hold_max": (10, 60, "int"),
}


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def indicators(df, ma_larga, pendiente_n, rsi_n, rsi_umbral, hold_max):
    close = df["close"]

    sma_larga = close.rolling(window=ma_larga, min_periods=ma_larga).mean()
    sma_larga_prev = sma_larga.shift(pendiente_n)
    pendiente = sma_larga - sma_larga_prev

    rsi = _rsi(close, rsi_n)

    deriva_activa = (close > sma_larga) & (pendiente > 0.0)

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["sma_larga_prev"] = sma_larga_prev
    out["pendiente"] = pendiente
    out["rsi"] = rsi
    out["deriva_activa"] = deriva_activa.astype(float)
    return out


def generate_signals(df, ma_larga, pendiente_n, rsi_n, rsi_umbral, hold_max):
    ind = indicators(df, ma_larga, pendiente_n, rsi_n, rsi_umbral, hold_max)
    close = df["close"]

    deriva_activa = ind["deriva_activa"] > 0.5
    rsi = ind["rsi"]
    sma_larga = ind["sma_larga"]

    valid = deriva_activa & rsi.notna() & sma_larga.notna()

    entry_signal = valid & (rsi < rsi_umbral)
    exit_rsi = rsi > 55.0
    exit_break = close < sma_larga

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_arr = entry_signal.to_numpy()
    exit_rsi_arr = exit_rsi.fillna(False).to_numpy()
    exit_break_arr = exit_break.fillna(False).to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_rsi_arr[i] or exit_break_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits