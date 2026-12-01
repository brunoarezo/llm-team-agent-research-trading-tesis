import pandas as pd
import numpy as np

PARAM_SPACE = {
    "l_regimen": (20, 100, "int"),
    "k_retroceso": (3, 20, "int"),
    "p_rsi": (5, 30, "int"),
    "rsi_umbral": (20.0, 45.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, l_regimen, k_retroceso, p_rsi, rsi_umbral, hold_max):
    close = df["close"]
    high = df["high"]

    sma_l = close.rolling(l_regimen).mean()
    sma_l_prev = sma_l.shift(l_regimen)

    low_min_k = df["low"].rolling(k_retroceso).min().shift(1)
    high_mean_k = high.rolling(k_retroceso).mean()

    delta = close.diff()
    ganancia = delta.clip(lower=0)
    perdida = -delta.clip(upper=0)
    avg_gain = ganancia.ewm(alpha=1.0 / p_rsi, min_periods=p_rsi, adjust=False).mean()
    avg_loss = perdida.ewm(alpha=1.0 / p_rsi, min_periods=p_rsi, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.fillna(50.0)

    out = pd.DataFrame(index=df.index)
    out["sma_l"] = sma_l
    out["sma_l_prev"] = sma_l_prev
    out["low_min_k"] = low_min_k
    out["high_mean_k"] = high_mean_k
    out["rsi"] = rsi
    return out


def generate_signals(df, l_regimen, k_retroceso, p_rsi, rsi_umbral, hold_max):
    close = df["close"]
    ind = indicators(df, l_regimen, k_retroceso, p_rsi, rsi_umbral, hold_max)

    regimen = (ind["sma_l"] > ind["sma_l_prev"]) & (close > ind["sma_l"])

    retroceso_precio = close < ind["low_min_k"]
    retroceso_rsi = ind["rsi"] < rsi_umbral
    senal_retroceso = retroceso_precio | retroceso_rsi

    entries = (regimen & senal_retroceso).fillna(False)

    recuperacion = close > ind["high_mean_k"]
    ruptura_regimen = close < ind["sma_l"]

    valid = entries.copy()
    n = len(df)
    entries_arr = entries.to_numpy()
    recuperacion_arr = recuperacion.fillna(False).to_numpy()
    ruptura_arr = ruptura_regimen.fillna(False).to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    in_pos = False
    bars_in_pos = 0

    for i in range(n):
        if not in_pos:
            if entries_arr[i]:
                in_pos = True
                bars_in_pos = 0
            continue

        bars_in_pos += 1
        if recuperacion_arr[i] or ruptura_arr[i] or bars_in_pos >= hold_max:
            exits_arr[i] = True
            in_pos = False
            bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits