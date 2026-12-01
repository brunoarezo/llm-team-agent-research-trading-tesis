import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_largo": (100, 200, "int"),
    "sma_corto": (10, 35, "int"),
    "rsi_n": (2, 8, "int"),
    "rsi_umbral": (15.0, 35.0, "float"),
    "hold_max": (15, 45, "int"),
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


def indicators(df, sma_largo, sma_corto, rsi_n, rsi_umbral, hold_max):
    close = df["close"]

    sma_l = close.rolling(sma_largo, min_periods=sma_largo).mean()
    sma_c = close.rolling(sma_corto, min_periods=sma_corto).mean()
    rsi = _rsi(close, rsi_n)

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_l
    out["sma_corto"] = sma_c
    out["rsi"] = rsi
    out["tendencia_alcista"] = close > sma_l
    out["retroceso"] = rsi < rsi_umbral
    return out


def generate_signals(df, sma_largo, sma_corto, rsi_n, rsi_umbral, hold_max):
    close = df["close"]

    ind = indicators(df, sma_largo, sma_corto, rsi_n, rsi_umbral, hold_max)

    tendencia_alcista = ind["tendencia_alcista"]
    retroceso = ind["retroceso"]
    sma_c = ind["sma_corto"]

    entries_raw = (tendencia_alcista & retroceso).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entries_vals = entries_raw.to_numpy()
    close_vals = close.to_numpy()
    sma_c_vals = sma_c.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                entries_out[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            resolved = (not np.isnan(sma_c_vals[i])) and (close_vals[i] > sma_c_vals[i])
            timed_out = bars_in_pos >= hold_max
            if resolved or timed_out:
                exits_out[i] = True
                in_position = False
                bars_in_pos = 0

    entries[:] = entries_out
    exits[:] = exits_out

    return entries, exits