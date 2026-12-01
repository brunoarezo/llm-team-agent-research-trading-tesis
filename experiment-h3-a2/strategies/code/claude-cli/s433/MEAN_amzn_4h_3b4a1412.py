import numpy as np
import pandas as pd

PARAM_SPACE = {
    "down_closes": (2, 5, "int"),
    "range_pos": (0.1, 0.45, "float"),
    "dev_atr": (0.5, 3.0, "float"),
    "atr_window": (10, 60, "int"),
    "max_hold": (1, 8, "int"),
}


def indicators(df, down_closes, range_pos, dev_atr, atr_window, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # True range y ATR (solo con datos pasados: usa cierre anterior, no futuro)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_window, min_periods=atr_window).mean()

    # Media móvil de precio de atr_window barras
    sma = close.rolling(atr_window, min_periods=atr_window).mean()

    # Cuántas de las últimas down_closes barras cerraron por debajo del cierre anterior
    down_close_flag = (close < prev_close).astype(float)
    down_close_count = down_close_flag.rolling(down_closes, min_periods=down_closes).sum()

    # Posición del cierre dentro del rango de la propia barra
    bar_range = (high - low).replace(0, np.nan)
    close_range_pos = (close - low) / bar_range

    # Desviación del cierre respecto de la media, en unidades de ATR
    dev_in_atr = (sma - close) / atr.replace(0, np.nan)

    # Media de volumen de atr_window barras y ratio actual vs media
    vol_sma = volume.rolling(atr_window, min_periods=atr_window).mean()
    vol_ratio = volume / vol_sma.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "atr": atr,
            "sma": sma,
            "down_close_count": down_close_count,
            "close_range_pos": close_range_pos,
            "dev_in_atr": dev_in_atr,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, down_closes, range_pos, dev_atr, atr_window, max_hold):
    close = df["close"]
    high = df["high"]

    ind = indicators(df, down_closes, range_pos, dev_atr, atr_window, max_hold)

    cond_down = ind["down_close_count"] >= down_closes
    cond_range = ind["close_range_pos"] < range_pos
    cond_dev = ind["dev_in_atr"] >= dev_atr
    cond_vol = ind["vol_ratio"] > 1.0

    entries = cond_down & cond_range & cond_dev & cond_vol
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_high = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    high_arr = high.to_numpy()
    sma_arr = ind["sma"].to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            sma_val = sma_arr[i]
            take_profit = (close_arr[i] > entry_high) or (
                not np.isnan(sma_val) and close_arr[i] > sma_val
            )
            time_stop = bars_held >= max_hold
            if take_profit or time_stop:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_high = high_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits