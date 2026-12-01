import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_n": (3, 15, "int"),
    "comp_k": (0.4, 1.2, "float"),
    "ma_n": (10, 60, "int"),
    "close_pos_th": (0.15, 0.45, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, comp_n, comp_k, ma_n, close_pos_th, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = (high - low)

    # Posicion del cierre dentro del rango de la propia barra
    denom = rng.replace(0.0, np.nan)
    close_pos = (close - low) / denom

    # Rango medio corto vs rango medio largo (compresion de volatilidad)
    short_n = max(int(comp_n), 1)
    long_n = max(int(comp_n) * 4, short_n + 1)

    avg_range_short = rng.rolling(short_n, min_periods=short_n).mean()
    avg_range_long = rng.rolling(long_n, min_periods=long_n).mean()

    compression_ratio = avg_range_short / avg_range_long.replace(0.0, np.nan)

    ma_close = close.rolling(int(ma_n), min_periods=int(ma_n)).mean()

    out = pd.DataFrame(index=df.index)
    out["close_pos"] = close_pos
    out["avg_range_short"] = avg_range_short
    out["avg_range_long"] = avg_range_long
    out["compression_ratio"] = compression_ratio
    out["ma_close"] = ma_close
    return out


def generate_signals(df, comp_n, comp_k, ma_n, close_pos_th, hold_max):
    ind = indicators(df, comp_n, comp_k, ma_n, close_pos_th, hold_max)

    close_pos = ind["close_pos"]
    compression_ratio = ind["compression_ratio"]
    ma_close = ind["ma_close"]
    close = df["close"]
    high = df["high"]

    valid = close_pos.notna() & compression_ratio.notna() & ma_close.notna()

    entries = (
        valid
        & (close_pos < close_pos_th)
        & (compression_ratio < comp_k)
        & (close < ma_close)
    )
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_price_high = np.nan
    bars_in_trade = 0
    in_position = False

    entries_arr = entries.to_numpy()
    high_arr = high.to_numpy()
    close_arr = close.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if close_arr[i] > entry_price_high or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                entry_price_high = np.nan
                bars_in_trade = 0
            # si la misma barra dispara nueva entrada, se ignora mientras
            # seguimos en posicion (no se reabre hasta cerrar)
            continue

        if entries_arr[i]:
            in_position = True
            entry_price_high = high_arr[i]
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits