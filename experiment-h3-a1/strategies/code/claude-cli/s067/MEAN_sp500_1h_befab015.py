import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_larga": (100, 400, "int"),
    "rsi_n": (5, 21, "int"),
    "rsi_umbral": (20.0, 45.0, "float"),
    "rsi_salida": (50.0, 70.0, "float"),
    "hold_max": (10, 80, "int"),
}


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def indicators(df, ma_larga, rsi_n, rsi_umbral, rsi_salida, hold_max):
    close = df["close"]
    sma_larga = close.rolling(window=ma_larga, min_periods=ma_larga).mean()
    rsi = _rsi(close, rsi_n)

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["rsi"] = rsi
    out["close_above_sma"] = (close > sma_larga).astype(float)
    return out


def generate_signals(df, ma_larga, rsi_n, rsi_umbral, rsi_salida, hold_max):
    close = df["close"]
    sma_larga = close.rolling(window=ma_larga, min_periods=ma_larga).mean()
    rsi = _rsi(close, rsi_n)

    tendencia_alcista = close > sma_larga
    retroceso = rsi < rsi_umbral

    entries = (tendencia_alcista & retroceso).fillna(False)

    cruce_bajista = close < sma_larga
    salida_rsi = rsi > rsi_salida

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entries_vals = entries.to_numpy()
    salida_rsi_vals = salida_rsi.fillna(False).to_numpy()
    cruce_bajista_vals = cruce_bajista.fillna(False).to_numpy()
    exits_vals = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if salida_rsi_vals[i] or cruce_bajista_vals[i] or bars_in_trade >= hold_max:
                exits_vals[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if not in_position and entries_vals[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits