import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_atr": (3, 12, "int"),
    "slow_atr": (15, 60, "int"),
    "expansion_mult": (1.1, 2.5, "float"),
    "breakout_bars": (5, 40, "int"),
    "vol_mult": (1.0, 3.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, fast_atr, slow_atr, expansion_mult, breakout_bars, vol_mult):
    tr = _true_range(df)
    fast_range = tr.rolling(fast_atr, min_periods=fast_atr).mean()
    slow_range = tr.rolling(slow_atr, min_periods=slow_atr).mean()
    expansion_ratio = fast_range / slow_range

    fast_return = df["close"].pct_change(fast_atr)

    # close cerrado previo (para comparar solo contra barras ya cerradas)
    prev_close = df["close"].shift(1)
    rolling_high_prev = prev_close.rolling(breakout_bars, min_periods=breakout_bars).max()
    rolling_low_prev = prev_close.rolling(breakout_bars, min_periods=breakout_bars).min()
    is_new_high = df["close"] >= rolling_high_prev

    prev_volume = df["volume"].shift(1)
    median_volume_prev = prev_volume.rolling(slow_atr, min_periods=slow_atr).median()
    volume_ratio = df["volume"] / median_volume_prev

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["fast_range"] = fast_range
    out["slow_range"] = slow_range
    out["expansion_ratio"] = expansion_ratio
    out["fast_return"] = fast_return
    out["rolling_high_prev"] = rolling_high_prev
    out["rolling_low_prev"] = rolling_low_prev
    out["is_new_high"] = is_new_high
    out["volume_ratio"] = volume_ratio
    return out


def generate_signals(df, fast_atr, slow_atr, expansion_mult, breakout_bars, vol_mult):
    ind = indicators(df, fast_atr, slow_atr, expansion_mult, breakout_bars, vol_mult)

    expansion_ok = ind["expansion_ratio"] > expansion_mult
    momentum_ok = ind["fast_return"] > 0
    breakout_ok = ind["is_new_high"]
    volume_ok = ind["volume_ratio"] > vol_mult

    entries = (expansion_ok & momentum_ok & breakout_ok & volume_ok).fillna(False)

    # Salida: close por debajo del minimo de las ultimas breakout_bars barras
    # desde la entrada, o transcurridas 3*breakout_bars barras desde la entrada.
    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"].values
    rolling_low_prev = ind["rolling_low_prev"].values
    entries_arr = entries.values
    max_hold = 3 * breakout_bars

    in_position = False
    entry_idx = -1
    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            low_break = (not np.isnan(rolling_low_prev[i])) and close[i] < rolling_low_prev[i]
            time_stop = bars_held >= max_hold
            if low_break or time_stop:
                exits.iloc[i] = True
                in_position = False
        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i

    return entries, exits