import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_window": (50, 150, "int"),
    "k": (1.2, 3.2, "float"),
    "ma_window": (10, 40, "int"),
    "hold_max": (10, 48, "int"),
}


def indicators(df, vol_window, k, ma_window, hold_max):
    close = df["close"]
    ret = close / close.shift(1) - 1.0

    # Desviacion estandar movil del retorno de barra, calculada solo con
    # informacion pasada (min_periods evita usar datos futuros al arrancar).
    std_ret = ret.rolling(window=vol_window, min_periods=vol_window).std()

    threshold = -k * std_ret

    ma = close.rolling(window=ma_window, min_periods=ma_window).mean()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["std_ret"] = std_ret
    out["threshold"] = threshold
    out["ma"] = ma
    out["below_ma"] = close < ma
    out["extreme_drop"] = ret < threshold
    return out


def generate_signals(df, vol_window, k, ma_window, hold_max):
    close = df["close"]
    ind = indicators(df, vol_window, k, ma_window, hold_max)

    raw_entry = (ind["extreme_drop"] & ind["below_ma"]).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    ma_vals = ind["ma"].values
    raw_entry_vals = raw_entry.values

    for i in range(len(df)):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            ma_i = ma_vals[i]
            cross_up = (not math.isnan(ma_i)) and (close_vals[i] > ma_i)
            timed_out = bars_in_trade >= hold_max
            if cross_up or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits