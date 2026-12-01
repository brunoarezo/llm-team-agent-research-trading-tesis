import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (20, 150, "int"),
    "mom_lookback": (5, 60, "int"),
    "dd_salida": (1.5, 7.0, "float"),
    "vol_lookback": (40, 220, "int"),
}


def indicators(df, ma_largo, mom_lookback, dd_salida, vol_lookback):
    close = df["close"]

    ma_larga = close.rolling(ma_largo, min_periods=ma_largo).mean()
    momentum = close - close.shift(mom_lookback)

    ret = close.pct_change()
    vol = ret.rolling(vol_lookback, min_periods=vol_lookback).std()

    above_ma = close > ma_larga
    was_below = above_ma.shift(1) == False

    out = pd.DataFrame(index=df.index)
    out["ma_larga"] = ma_larga
    out["momentum"] = momentum
    out["vol"] = vol
    out["above_ma"] = above_ma
    out["cross_up"] = above_ma & was_below
    return out


def generate_signals(df, ma_largo, mom_lookback, dd_salida, vol_lookback):
    close = df["close"]
    ind = indicators(df, ma_largo, mom_lookback, dd_salida, vol_lookback)

    ma_larga = ind["ma_larga"]
    vol = ind["vol"]

    cross_up = ind["cross_up"]
    mom_positive = close > close.shift(mom_lookback)

    entries = (cross_up & mom_positive).fillna(False)

    below_ma = (close < ma_larga).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    peak_close = np.nan
    close_vals = close.values
    below_vals = below_ma.values
    vol_vals = vol.values
    entries_vals = entries.values

    for i in range(n):
        if in_pos:
            c = close_vals[i]
            if np.isnan(peak_close) or c > peak_close:
                peak_close = c

            dd_stop = False
            v = vol_vals[i]
            if not np.isnan(v) and not np.isnan(peak_close) and peak_close > 0:
                drawdown = (peak_close - c) / peak_close
                dd_stop = drawdown > dd_salida * v

            ma_stop = bool(below_vals[i])

            if ma_stop or dd_stop:
                exits.iloc[i] = True
                in_pos = False
                peak_close = np.nan
        else:
            if entries_vals[i]:
                in_pos = True
                peak_close = close_vals[i]

    return entries, exits