import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_bars": (2, 12, "int"),
    "drop_thr": (0.005, 0.04, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "frac_low": (0.15, 0.5, "float"),
    "hold_max": (3, 30, "int"),
}

_VOL_WINDOW = 50  # ventana fija para la media móvil de volumen


def indicators(df, drop_bars, drop_thr, vol_mult, frac_low, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret_n = close / close.shift(drop_bars) - 1.0

    vol_ma = volume.rolling(_VOL_WINDOW, min_periods=_VOL_WINDOW).mean()
    vol_rel = volume / vol_ma

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range  # 0 = cierre en el low, 1 = cierre en el high

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["vol_ma"] = vol_ma
    out["vol_rel"] = vol_rel
    out["close_pos"] = close_pos
    out["bar_range"] = high - low
    return out


def generate_signals(df, drop_bars, drop_thr, vol_mult, frac_low, hold_max):
    ind = indicators(df, drop_bars, drop_thr, vol_mult, frac_low, hold_max)
    high = df["high"]
    close = df["close"]

    raw_entry = (
        (ind["ret_n"] < -drop_thr)
        & (ind["vol_rel"] > vol_mult)
        & (ind["close_pos"] < frac_low)
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    raw_vals = raw_entry.values
    high_vals = high.values
    close_vals = close.values

    in_position = False
    entry_high = np.nan
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_high = high_vals[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if close_vals[i] > entry_high or bars_in_trade >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_high = np.nan
                bars_in_trade = 0

    return entries, exits