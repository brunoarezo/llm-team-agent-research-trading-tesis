import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (0.5, 3.0, "float"),
    "hold_bars": (2, 20, "int"),
    "hora_min": (10, 13, "int"),
    "hora_max": (13, 15, "int"),
}


def indicators(df, k, hold_bars, hora_min, hora_max):
    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
    volume = df["volume"].clip(lower=0)

    day = df.index.normalize()

    pv = typical_price * volume
    cum_pv = pv.groupby(day).cumsum()
    cum_vol = volume.groupby(day).cumsum()
    vwap_dia = cum_pv / cum_vol.replace(0, np.nan)

    dev = typical_price - vwap_dia
    dev_sq = dev ** 2
    cum_dev_sq = dev_sq.groupby(day).cumsum()
    cum_count = dev_sq.groupby(day).cumcount() + 1
    sigma_v = np.sqrt(cum_dev_sq / cum_count)

    hora = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["typical_price"] = typical_price
    out["vwap_dia"] = vwap_dia
    out["sigma_v"] = sigma_v
    out["banda_inferior"] = vwap_dia - k * sigma_v
    out["hora"] = hora
    out["day"] = day
    return out


def generate_signals(df, k, hold_bars, hora_min, hora_max):
    ind = indicators(df, k, hold_bars, hora_min, hora_max)

    vwap_dia = ind["vwap_dia"]
    banda_inferior = ind["banda_inferior"]
    hora = ind["hora"]
    day = ind["day"]

    en_ventana = (hora >= hora_min) & (hora < hora_max)
    rechazo_confirmado = df["close"] > df["low"]
    condicion_precio = df["close"] < banda_inferior

    entries_raw = condicion_precio & en_ventana & rechazo_confirmado & vwap_dia.notna() & banda_inferior.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    day_arr = day.values
    close_arr = df["close"].values
    vwap_arr = vwap_dia.values
    entries_raw_arr = entries_raw.values

    in_position = False
    bars_in_trade = 0
    current_day = None

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            is_last_bar_of_day = (i == n - 1) or (day_arr[i + 1] != current_day)
            reach_vwap = (not np.isnan(vwap_arr[i])) and (close_arr[i] >= vwap_arr[i])
            time_exit = bars_in_trade >= hold_bars

            if reach_vwap or time_exit or is_last_bar_of_day:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                current_day = None
                continue

        if (not in_position) and entries_raw_arr[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_trade = 0
            current_day = day_arr[i]

    return entries, exits