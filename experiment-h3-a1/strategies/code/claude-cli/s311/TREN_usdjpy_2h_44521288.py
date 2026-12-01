import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (30, 120, "int"),
    "pullback_n": (5, 25, "int"),
    "atr_n": (7, 30, "int"),
    "pullback_atr_mult": (0.2, 1.2, "float"),
    "tick_mult": (0.4, 1.0, "float"),
}


def indicators(df, ma_largo, pullback_n, atr_n, pullback_atr_mult, tick_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ma = close.rolling(ma_largo, min_periods=ma_largo).mean()

    ma_lookback = max(int(ma_largo / 4), 1)
    ma_prev = ma.shift(ma_lookback)
    ma_slope = ma - ma_prev

    prev_close = close.shift(1)
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Máximo de las pullback_n barras cerradas ANTERIORES a la actual
    rolling_max_prev = close.shift(1).rolling(pullback_n, min_periods=pullback_n).max()

    pullback_depth = rolling_max_prev - close

    avg_volume = volume.rolling(atr_n, min_periods=atr_n).mean()
    last_volume = volume

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ma_slope"] = ma_slope
    out["atr"] = atr
    out["rolling_max_prev"] = rolling_max_prev
    out["pullback_depth"] = pullback_depth
    out["pullback_threshold"] = pullback_atr_mult * atr
    out["avg_volume"] = avg_volume
    out["last_volume"] = last_volume
    out["volume_threshold"] = tick_mult * avg_volume
    return out


def generate_signals(df, ma_largo, pullback_n, atr_n, pullback_atr_mult, tick_mult):
    ind = indicators(df, ma_largo, pullback_n, atr_n, pullback_atr_mult, tick_mult)
    close = df["close"]

    trend_up = (close > ind["ma"]) & (ind["ma_slope"] > 0)
    pullback_ok = ind["pullback_depth"] >= ind["pullback_threshold"]
    low_activity = ind["last_volume"] < ind["volume_threshold"]

    valid = ind["ma"].notna() & ind["rolling_max_prev"].notna() & ind["atr"].notna() & ind["avg_volume"].notna()

    entries = trend_up & pullback_ok & low_activity & valid
    entries = entries.fillna(False)

    # Salida: ruptura del máximo de referencia previo a la entrada, o stop ATR, o hold_max barras
    stop_mult = 2.0
    hold_max = pullback_n * 3

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    atr_vals = ind["atr"].values
    ref_max_vals = ind["rolling_max_prev"].values
    entries_vals = entries.values

    in_position = False
    entry_idx = -1
    entry_close = np.nan
    ref_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            stop_level = entry_close - stop_mult * atr_vals[entry_idx] if not np.isnan(atr_vals[entry_idx]) else -np.inf
            hit_target = (not np.isnan(ref_level)) and (close_vals[i] > ref_level)
            hit_stop = close_vals[i] < stop_level
            hit_time = bars_held >= hold_max
            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_close = np.nan
                ref_level = np.nan
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_idx = i
            entry_close = close_vals[i]
            ref_level = ref_max_vals[i]

    return entries, exits