import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_larga": (120, 280, "int"),
    "n_corta": (10, 40, "int"),
    "slope_lookback_frac": (3, 6, "int"),
    "hold_max": (15, 60, "int"),
}


def indicators(df, n_larga, n_corta, slope_lookback_frac, hold_max):
    close = df["close"]

    ma_larga = close.rolling(n_larga).mean()
    ma_corta = close.rolling(n_corta).mean()

    slope_lb = max(int(n_larga // slope_lookback_frac), 1)
    ma_larga_prev = ma_larga.shift(slope_lb)
    ma_larga_slope = ma_larga - ma_larga_prev

    out = pd.DataFrame(index=df.index)
    out["ma_larga"] = ma_larga
    out["ma_corta"] = ma_corta
    out["ma_larga_slope"] = ma_larga_slope
    out["close"] = close
    return out


def generate_signals(df, n_larga, n_corta, slope_lookback_frac, hold_max):
    ind = indicators(df, n_larga, n_corta, slope_lookback_frac, hold_max)

    close = df["close"]
    ma_larga = ind["ma_larga"]
    ma_corta = ind["ma_corta"]
    ma_larga_slope = ind["ma_larga_slope"]

    uptrend = (close > ma_larga) & (ma_larga_slope > 0)
    pullback = close < ma_corta

    raw_entry = uptrend & pullback
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    close_vals = close.values
    ma_corta_vals = ma_corta.values
    ma_larga_vals = ma_larga.values
    raw_entry_vals = raw_entry.values

    n = len(df)
    for i in range(n):
        if in_position:
            bars_held += 1
            c = close_vals[i]
            mc = ma_corta_vals[i]
            ml = ma_larga_vals[i]

            back_above_short = (not np.isnan(mc)) and c > mc
            below_long = (not np.isnan(ml)) and c < ml
            time_exit = bars_held >= hold_max

            if back_above_short or below_long or time_exit:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if i > 0 and raw_entry_vals[i - 1]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits