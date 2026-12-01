import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (100, 300, "int"),
    "ma_corto": (10, 60, "int"),
    "rsi_n": (5, 30, "int"),
    "umbral_rsi": (20.0, 45.0, "float"),
    "hold_max": (10, 80, "int"),
}


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.fillna(50.0)
    return rsi


def indicators(df, ma_largo, ma_corto, rsi_n, umbral_rsi, hold_max):
    close = df["close"]

    sma_largo = close.rolling(ma_largo, min_periods=ma_largo).mean()
    sma_corto = close.rolling(ma_corto, min_periods=ma_corto).mean()
    rsi = _rsi(close, rsi_n)

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_corto"] = sma_corto
    out["rsi"] = rsi
    out["trend_up"] = close > sma_largo
    out["pullback_ma"] = close < sma_corto
    out["pullback_rsi"] = rsi < umbral_rsi
    return out


def generate_signals(df, ma_largo, ma_corto, rsi_n, umbral_rsi, hold_max):
    close = df["close"]

    sma_largo = close.rolling(ma_largo, min_periods=ma_largo).mean()
    sma_corto = close.rolling(ma_corto, min_periods=ma_corto).mean()
    rsi = _rsi(close, rsi_n)

    trend_up = close > sma_largo
    pullback = (close < sma_corto) | (rsi < umbral_rsi)

    entries = trend_up & pullback
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    sma_corto_arr = sma_corto.to_numpy()
    sma_largo_arr = sma_largo.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            cierre = close_arr[i]
            corto = sma_corto_arr[i]
            largo = sma_largo_arr[i]

            recupero = (not np.isnan(corto)) and (cierre > corto)
            rota = (not np.isnan(largo)) and (cierre < largo)
            agotado = bars_in_pos >= hold_max

            if recupero or rota or agotado:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits