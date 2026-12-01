import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_win": (1, 2, "int"),
    "stop_atr": (2.0, 6.0, "float"),
    "atr_n": (7, 40, "int"),
}


def indicators(df, n_win, stop_atr, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    low_prev = low.shift(1)
    close_minus_lowprev = close - low_prev

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["low_prev"] = low_prev
    out["close_minus_lowprev"] = close_minus_lowprev
    out["hour"] = df.index.hour
    return out


def generate_signals(df, n_win, stop_atr, atr_n):
    ind = indicators(df, n_win, stop_atr, atr_n)
    close = df["close"]
    low = df["low"]
    low_prev = ind["low_prev"]
    atr = ind["atr"]
    hours = ind["hour"]
    dates = df.index.normalize()

    close_below = close < low_prev

    eligible_hours = {14} if n_win == 1 else {12, 14}

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    stop_price = np.nan
    entry_day = None

    for i in range(n):
        h = hours.iloc[i]
        d = dates[i]

        # hour=0 nunca se usa para abrir ni para cerrar
        if h == 0:
            continue

        if in_position:
            low_i = low.iloc[i]
            # stop de cola: stop_atr*ATR por debajo del precio de entrada
            if low_i <= stop_price:
                exits.iloc[i] = True
                in_position = False
                stop_price = np.nan
                entry_day = None
                continue
            # salida programada: cierre de la barra hour=20 del mismo dia de broker
            if h == 20 and d == entry_day:
                exits.iloc[i] = True
                in_position = False
                stop_price = np.nan
                entry_day = None
                continue
            continue
        else:
            if h in eligible_hours:
                cond = bool(close_below.iloc[i]) if not pd.isna(close_below.iloc[i]) else False
                atr_ok = not pd.isna(atr.iloc[i])
                if cond and atr_ok:
                    entries.iloc[i] = True
                    in_position = True
                    stop_price = close.iloc[i] - stop_atr * atr.iloc[i]
                    entry_day = d

    return entries, exits