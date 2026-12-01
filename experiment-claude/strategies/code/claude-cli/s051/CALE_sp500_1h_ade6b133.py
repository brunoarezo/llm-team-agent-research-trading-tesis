import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_viernes": (14, 20, "int"),
    "salida_barras": (2, 30, "int"),
    "stop_atr": (1.0, 6.0, "float"),
    "atr_period": (7, 28, "int"),
}


def indicators(df, hora_viernes, salida_barras, stop_atr, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    dow = df.index.dayofweek.to_series(index=df.index)
    hour = df.index.hour.to_series(index=df.index)

    is_friday_hour = ((dow == 4) & (hour == hora_viernes)).astype(int)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["is_friday_hour"] = is_friday_hour
    out["dow"] = dow
    out["hour"] = hour
    return out


def generate_signals(df, hora_viernes, salida_barras, stop_atr, atr_period):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, hora_viernes, salida_barras, stop_atr, atr_period)
    atr = ind["atr"]
    is_friday_hour = ind["is_friday_hour"].astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_price = np.nan
    stop_level = np.nan
    in_position = False
    bars_since_entry = 0

    idx = df.index

    for i in range(n):
        if in_position:
            bars_since_entry += 1

            # Stop de proteccion: se dispara si el minimo de la barra
            # perfora el nivel de stop (calculado con el ATR conocido
            # en el momento de la entrada, no informacion futura).
            hit_stop = (not math.isnan(stop_level)) and (low.iloc[i] <= stop_level)

            hit_time_exit = bars_since_entry >= salida_barras

            if hit_stop or hit_time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                stop_level = np.nan
                bars_since_entry = 0
            continue

        if is_friday_hour.iloc[i]:
            current_atr = atr.iloc[i]
            if math.isnan(current_atr):
                continue
            entries.iloc[i] = True
            in_position = True
            bars_since_entry = 0
            entry_price = close.iloc[i]
            stop_level = entry_price - stop_atr * current_atr

    return entries, exits