import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "media_len": (10, 60, "int"),
    "atr_len": (5, 30, "int"),
    "vol_max": (1.0, 3.0, "float"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, dia_entrada, media_len, atr_len, vol_max, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(media_len, min_periods=media_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    atr_avg100 = atr.rolling(100, min_periods=100).mean()

    weekday = pd.Series(df.index.dayofweek, index=df.index)
    is_target_day = weekday == dia_entrada

    # marca la primera barra de cada día (cambio de fecha calendario)
    day_change = weekday != weekday.shift(1)
    first_bar_of_day = day_change.fillna(False)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["atr_avg100"] = atr_avg100
    out["weekday"] = weekday
    out["is_target_day_first_bar"] = is_target_day & first_bar_of_day
    out["close_above_sma"] = close > sma
    out["vol_ok"] = atr < (vol_max * atr_avg100)

    return out


def generate_signals(df, dia_entrada, media_len, atr_len, vol_max, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(media_len, min_periods=media_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    atr_avg100 = atr.rolling(100, min_periods=100).mean()

    weekday = pd.Series(df.index.dayofweek, index=df.index)
    day_change = weekday != weekday.shift(1)
    first_bar_of_day = day_change.fillna(False)

    is_entry_day_first_bar = (weekday == dia_entrada) & first_bar_of_day
    close_above_sma = close > sma
    vol_ok = atr < (vol_max * atr_avg100)

    entries_raw = is_entry_day_first_bar & close_above_sma & vol_ok
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    entries_arr = entries_raw.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = sma.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            below_sma = (
                not np.isnan(sma_arr[i]) and close_arr[i] < sma_arr[i]
            )
            time_exit = bars_since_entry >= hold_bars
            if below_sma or time_exit:
                exits_out[i] = True
                in_position = False
                bars_since_entry = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits