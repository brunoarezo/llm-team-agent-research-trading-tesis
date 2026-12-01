import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "ma_len": (10, 250, "int"),
    "hold_bars": (2, 24, "int"),
}


def indicators(df, dia_entrada, ma_len, hold_bars):
    close = df["close"]
    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()
    dow = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["close_above_ma"] = (close > ma).astype(float)
    out["dow"] = dow.astype(float)
    out["is_entry_day"] = (dow == dia_entrada).astype(float)
    return out


def generate_signals(df, dia_entrada, ma_len, hold_bars):
    close = df["close"]
    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()
    dow = pd.Series(df.index.dayofweek, index=df.index)

    above_ma = close > ma

    is_entry_day = dow == dia_entrada
    # Primera barra del día de la semana: el día cambia respecto a la barra anterior
    day_changed = dow != dow.shift(1)
    day_changed.iloc[0] = True

    first_bar_of_day = is_entry_day & day_changed

    raw_entry = first_bar_of_day & above_ma
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    above_ma_arr = above_ma.to_numpy()
    raw_entry_arr = raw_entry.to_numpy()

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            ma_broken = not bool(above_ma_arr[i]) if not pd.isna(close.iloc[i]) and not pd.isna(ma.iloc[i]) else False
            if bars_in_trade >= hold_bars or ma_broken:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
            continue

        if raw_entry_arr[i]:
            entries[i] = True
            in_position = True
            bars_in_trade = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s