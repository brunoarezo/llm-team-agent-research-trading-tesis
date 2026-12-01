import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_in": (1.0, 4.0, "float"),
    "ma_largo": (50, 300, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "stop_atr": (0.5, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, z_in, ma_largo, vol_mult, stop_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    vol_n = 20  # ventana fija de normalización de volatilidad intradía

    ret = close.pct_change()
    vol_std = ret.rolling(vol_n, min_periods=vol_n).std()
    z = ret / vol_std

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range  # 0 = cerró en el mínimo, 1 = en el máximo

    sma_largo = close.rolling(ma_largo, min_periods=ma_largo).mean()

    vol_ma50 = volume.rolling(50, min_periods=50).mean()
    vol_ratio = volume / vol_ma50

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["z"] = z
    out["close_pos"] = close_pos
    out["sma_largo"] = sma_largo
    out["vol_ratio"] = vol_ratio
    out["atr14"] = atr14
    return out


def generate_signals(df, z_in, ma_largo, vol_mult, stop_atr, hold_max):
    ind = indicators(df, z_in, ma_largo, vol_mult, stop_atr, hold_max)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    cond_z = ind["z"] < -z_in
    cond_pos = ind["close_pos"] < 0.25
    cond_trend = close > ind["sma_largo"]
    cond_vol = ind["vol_ratio"] > vol_mult

    raw_entry = (cond_z & cond_pos & cond_trend & cond_vol).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    atr_vals = ind["atr14"].values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_high = np.nan
    entry_low = np.nan
    entry_atr = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False

            if close_vals[i] > entry_high:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True
            elif not np.isnan(entry_atr) and close_vals[i] < (entry_low - stop_atr * entry_atr):
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_high = high_vals[i]
                entry_low = low_vals[i]
                entry_atr = atr_vals[i]
                bars_held = 0

    return entries, exits