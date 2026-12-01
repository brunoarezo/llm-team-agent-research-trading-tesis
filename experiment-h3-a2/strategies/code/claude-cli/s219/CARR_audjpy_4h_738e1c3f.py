import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_periodo": (10, 60, "int"),
    "atr_periodo": (5, 30, "int"),
    "atr_mult": (1.0, 4.0, "float"),
    "hold_max": (6, 30, "int"),
    "dow_entrada": (0, 1, "int"),
}


def indicators(df, sma_periodo, atr_periodo, atr_mult, hold_max, dow_entrada):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=sma_periodo, min_periods=sma_periodo).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_periodo, min_periods=atr_periodo).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["dow"] = dow
    out["above_sma"] = (close > sma).astype(float)
    return out


def generate_signals(df, sma_periodo, atr_periodo, atr_mult, hold_max, dow_entrada):
    close = df["close"]
    ind = indicators(df, sma_periodo, atr_periodo, atr_mult, hold_max, dow_entrada)
    sma = ind["sma"]
    atr = ind["atr"]
    dow = ind["dow"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # día de entrada: 0=lunes por defecto, 1=martes según param dow_entrada
    entrada_dow = 0 if dow_entrada == 0 else 1
    # día de salida: jueves (3)
    salida_dow = 3

    valid = sma.notna() & atr.notna()

    close_arr = close.to_numpy()
    sma_arr = sma.to_numpy()
    atr_arr = atr.to_numpy()
    dow_arr = dow.to_numpy()
    valid_arr = valid.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            if (
                valid_arr[i]
                and dow_arr[i] == entrada_dow
                and close_arr[i] > sma_arr[i]
            ):
                entries_arr[i] = True
                in_position = True
                entry_price = close_arr[i]
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            stop_level = entry_price - atr_mult * atr_arr[i] if not np.isnan(atr_arr[i]) else -np.inf
            hit_stop = close_arr[i] < stop_level
            hit_schedule = dow_arr[i] == salida_dow
            hit_maxhold = bars_in_pos >= hold_max

            if hit_stop or hit_schedule or hit_maxhold:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits