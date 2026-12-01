import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (100, 300, "int"),
    "rsi_n": (7, 28, "int"),
    "rsi_umbral": (25.0, 45.0, "float"),
    "rsi_salida": (50.0, 65.0, "float"),
    "hold_max": (20, 90, "int"),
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


def indicators(df, ma_largo, rsi_n, rsi_umbral, rsi_salida, hold_max):
    close = df["close"]

    sma_largo = close.rolling(ma_largo, min_periods=ma_largo).mean()
    rsi = _rsi(close, rsi_n)

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["rsi"] = rsi
    out["regimen_alcista"] = close > sma_largo
    out["retroceso"] = rsi < rsi_umbral
    out["rsi_recupera"] = rsi > rsi_salida
    return out


def generate_signals(df, ma_largo, rsi_n, rsi_umbral, rsi_salida, hold_max):
    ind = indicators(df, ma_largo, rsi_n, rsi_umbral, rsi_salida, hold_max)

    regimen_alcista = ind["regimen_alcista"].fillna(False)
    retroceso = ind["retroceso"].fillna(False)
    rsi_recupera = ind["rsi_recupera"].fillna(False)

    entries_raw = regimen_alcista & retroceso

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            if entries_raw.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            salida_rsi = rsi_recupera.iloc[i]
            salida_regimen = not regimen_alcista.iloc[i]
            salida_tiempo = bars_in_pos >= hold_max
            if salida_rsi or salida_regimen or salida_tiempo:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0

    return entries, exits