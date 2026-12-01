import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_win": (10, 80, "int"),
    "vol_win": (24, 300, "int"),
    "thin_mult": (0.4, 1.5, "float"),
    "hold_bars": (4, 30, "int"),
}


def indicators(df, range_win, vol_win, thin_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Máximo de los `range_win` cierres anteriores, excluyendo la barra actual.
    hh = close.shift(1).rolling(window=range_win, min_periods=range_win).max()

    # Mediana del volumen de las últimas `vol_win` barras (incluye la actual,
    # datos ya conocidos al cierre de la barra).
    vmed = volume.rolling(window=vol_win, min_periods=vol_win).median()

    # Rango de la barra actual y rango medio de las últimas `range_win` barras
    # (excluyendo la barra actual, para no contaminar el promedio con el propio quiebre).
    bar_range = high - low
    avg_range = bar_range.shift(1).rolling(window=range_win, min_periods=range_win).mean()

    thin_threshold = thin_mult * vmed

    out = pd.DataFrame(index=df.index)
    out["hh"] = hh
    out["vmed"] = vmed
    out["thin_threshold"] = thin_threshold
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["volume"] = volume
    out["close"] = close
    return out


def generate_signals(df, range_win, vol_win, thin_mult, hold_bars):
    ind = indicators(df, range_win, vol_win, thin_mult, hold_bars)

    close = df["close"]
    hh = ind["hh"]
    volume = ind["volume"]
    thin_threshold = ind["thin_threshold"]
    bar_range = ind["bar_range"]
    avg_range = ind["avg_range"]

    valid = hh.notna() & thin_threshold.notna() & avg_range.notna()

    breakout_up = close > hh
    thin_tape = volume < thin_threshold
    range_expansion = bar_range > avg_range

    raw_entry = valid & breakout_up & thin_tape & range_expansion

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    entry_idx = -1

    raw_entry_arr = raw_entry.to_numpy()
    close_arr = close.to_numpy()
    hh_arr = hh.to_numpy()

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            back_in_range = not np.isnan(hh_arr[i]) and close_arr[i] < hh_arr[i]
            horizon_hit = bars_in_trade >= hold_bars
            if back_in_range or horizon_hit:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                entry_idx = -1
            continue

        if raw_entry_arr[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_trade = 0
            entry_idx = i

    return entries, exits