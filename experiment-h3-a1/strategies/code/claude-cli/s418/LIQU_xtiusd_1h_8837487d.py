import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (30, 300, "int"),
    "ret_pct": (1.0, 15.0, "float"),
    "tick_mult": (1.3, 3.5, "float"),
    "hold_max": (2, 15, "int"),
}


def indicators(df, lookback, ret_pct, tick_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()

    # percentil del retorno de la barra actual frente a su propia historia (sin usar futuro)
    ret_rank = ret.rolling(lookback, min_periods=lookback).rank(pct=True) * 100.0

    vol_median = volume.rolling(lookback, min_periods=lookback).median()
    vol_ratio = volume / vol_median

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range  # 0 = cierre en el minimo, 1 = cierre en el maximo

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_rank"] = ret_rank
    out["vol_median"] = vol_median
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    return out


def generate_signals(df, lookback, ret_pct, tick_mult, hold_max):
    ind = indicators(df, lookback, ret_pct, tick_mult, hold_max)

    close = df["close"]
    high = df["high"]

    ret = ind["ret"]
    ret_rank = ind["ret_rank"]
    vol_ratio = ind["vol_ratio"]
    close_pos = ind["close_pos"]

    # condiciones evaluadas sobre la barra anterior ya cerrada
    cond_ret_neg = ret < 0
    cond_ret_low = ret_rank <= ret_pct
    cond_tick_high = vol_ratio >= tick_mult
    cond_close_low = close_pos <= (1.0 / 3.0)

    signal_bar = cond_ret_neg & cond_ret_low & cond_tick_high & cond_close_low
    signal_bar = signal_bar.fillna(False)

    # la entrada se produce al cierre de la barra en que se cumple la condicion
    entries = signal_bar.copy()
    entries.iloc[0] = False

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_high = np.nan
    bars_in_trade = 0
    in_position = False

    entries_arr = entries.to_numpy()
    high_arr = high.to_numpy()
    close_arr = close.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if close_arr[i] > entry_high or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                entry_high = np.nan
                bars_in_trade = 0

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_high = high_arr[i]
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits