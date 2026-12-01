import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_entrada": (6, 10, "int"),
    "hora_salida": (11, 14, "int"),
    "ma_n": (10, 60, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, hora_entrada, hora_salida, ma_n, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["hour"] = hour
    out["trend_up"] = close > sma
    out["is_entry_hour"] = hour == hora_entrada
    out["is_exit_hour"] = hour == hora_salida
    return out


def generate_signals(df, hora_entrada, hora_salida, ma_n, stop_atr):
    close = df["close"].values
    low = df["low"].values
    high = df["high"].values
    idx = df.index

    sma = df["close"].rolling(window=ma_n, min_periods=ma_n).mean().values

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (df["high"] - df["low"]),
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean().values

    hour = idx.hour
    day = idx.date

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    stop_price = -np.inf
    entry_day = None

    for i in range(n):
        if in_pos:
            # cierre forzado si cambia la sesion (sin arrastre entre dias)
            if day[i] != entry_day:
                exits[i] = True
                in_pos = False
                stop_price = -np.inf
                entry_day = None
                continue

            # stop de proteccion intradia (minimo de entrada - stop_atr * ATR14)
            if low[i] < stop_price:
                exits[i] = True
                in_pos = False
                stop_price = -np.inf
                entry_day = None
                continue

            # salida programada antes del solape con EE.UU.
            if hour[i] == hora_salida:
                exits[i] = True
                in_pos = False
                stop_price = -np.inf
                entry_day = None
                continue
        else:
            if hour[i] == hora_entrada and not np.isnan(sma[i]) and not np.isnan(atr[i]):
                if close[i] > sma[i]:
                    entries[i] = True
                    in_pos = True
                    stop_price = low[i] - stop_atr * atr[i]
                    entry_day = day[i]

    entries = pd.Series(entries, index=idx)
    exits = pd.Series(exits, index=idx)
    return entries, exits