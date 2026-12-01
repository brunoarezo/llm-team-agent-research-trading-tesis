import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "slope_n": (5, 30, "int"),
    "pull_n": (2, 10, "int"),
    "vol_mult": (0.3, 1.3, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_n, slope_n, pull_n, vol_mult, hold_max):
    close = df["close"]
    low = df["low"]
    high = df["high"]
    volume = df["volume"]

    # Media móvil de tendencia y su pendiente (comparada slope_n barras atrás)
    ma = close.rolling(ma_n).mean()
    ma_prev = ma.shift(slope_n)
    ma_slope = ma - ma_prev

    # Referencias del retroceso: media de las pull_n barras (incluye la actual)
    # y mínimo/máximo de las pull_n barras ANTERIORES (excluye la actual, causal)
    pull_mean = close.rolling(pull_n).mean()
    pull_low_prev = low.shift(1).rolling(pull_n).min()
    pull_high_prev = high.shift(1).rolling(pull_n).max()

    # Actividad: volumen medio del retroceso vs volumen medio de las últimas 50 barras
    vol_avg_pull = volume.rolling(pull_n).mean()
    vol_avg_50 = volume.rolling(50).mean()
    vol_ratio = vol_avg_pull / vol_avg_50

    trend_up = (close > ma) & (ma_slope > 0)
    pullback = (close < pull_mean) | (close < pull_low_prev)
    vol_filter = vol_avg_pull < (vol_mult * vol_avg_50)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ma_slope"] = ma_slope
    out["pull_mean"] = pull_mean
    out["pull_low_prev"] = pull_low_prev
    out["pull_high_prev"] = pull_high_prev
    out["vol_avg_pull"] = vol_avg_pull
    out["vol_avg_50"] = vol_avg_50
    out["vol_ratio"] = vol_ratio
    out["trend_up"] = trend_up
    out["pullback"] = pullback
    out["vol_filter"] = vol_filter
    return out


def generate_signals(df, ma_n, slope_n, pull_n, vol_mult, hold_max):
    ind = indicators(df, ma_n, slope_n, pull_n, vol_mult, hold_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    trend_up = ind["trend_up"].to_numpy()
    pullback = ind["pullback"].to_numpy()
    vol_filter = ind["vol_filter"].to_numpy()
    ma_vals = ind["ma"].to_numpy()
    target_vals = ind["pull_high_prev"].to_numpy()  # máximo previo al retroceso, fijado en la entrada
    close_vals = df["close"].to_numpy()

    entries_arr = entries.to_numpy(copy=True)
    exits_arr = exits.to_numpy(copy=True)

    in_position = False
    entry_bar = -1
    target_level = np.nan

    for i in range(n):
        if not in_position:
            if trend_up[i] and pullback[i] and vol_filter[i]:
                entries_arr[i] = True
                in_position = True
                entry_bar = i
                target_level = target_vals[i]
        else:
            bars_held = i - entry_bar
            cond_target = (not np.isnan(target_level)) and close_vals[i] > target_level
            cond_hold = bars_held >= hold_max
            cond_invalid = (not np.isnan(ma_vals[i])) and close_vals[i] < ma_vals[i]
            if cond_target or cond_hold or cond_invalid:
                exits_arr[i] = True
                in_position = False
                entry_bar = -1
                target_level = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits