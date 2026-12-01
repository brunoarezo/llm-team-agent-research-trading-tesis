import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (10, 100, "int"),
    "thr_day": (0.5, 3.0, "float"),
    "hold_max": (2, 20, "int"),
    "exit_band": (0.1, 1.0, "float"),
}


def indicators(df, atr_n, thr_day, hold_max, exit_band):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    hour = df.index.hour
    days = df.index.floor("D")
    open_h1 = open_.where(hour == 1)
    o_dia = open_h1.groupby(days).ffill()

    caida = (o_dia - close) / atr

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "o_dia": o_dia,
            "caida": caida,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, thr_day, hold_max, exit_band):
    ind = indicators(df, atr_n, thr_day, hold_max, exit_band)
    atr = ind["atr"]
    o_dia = ind["o_dia"]
    caida = ind["caida"]

    hour = df.index.hour
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    window_hours = (21, 22, 23)

    in_position = False
    entry_o_dia = np.nan
    entry_atr = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            c = close.iloc[i]
            target = entry_o_dia + exit_band * entry_atr
            if (c >= target) or (bars_held >= hold_max):
                exits.iloc[i] = True
                in_position = False
                entry_o_dia = np.nan
                entry_atr = np.nan
                bars_held = 0
        else:
            h = hour[i]
            c_val = caida.iloc[i]
            a_val = atr.iloc[i]
            od_val = o_dia.iloc[i]
            if (
                h in window_hours
                and not np.isnan(c_val)
                and not np.isnan(a_val)
                and a_val > 0
                and not np.isnan(od_val)
                and c_val >= thr_day
            ):
                entries.iloc[i] = True
                in_position = True
                entry_o_dia = od_val
                entry_atr = a_val
                bars_held = 0

    return entries, exits