import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (50, 400, "int"),
    "look_len": (5, 40, "int"),
    "dip_atr": (0.5, 3.5, "float"),
    "max_hold": (5, 60, "int"),
}


def _atr(df, length):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(length, min_periods=length).mean()


def indicators(df, trend_len, look_len, dip_atr, max_hold):
    close = df["close"]

    trend_ma = close.rolling(trend_len, min_periods=trend_len).mean()
    atr14 = _atr(df, 14)

    # Máximo de cierres de las look_len barras previas, sin incluir la actual.
    rolling_high_close = close.shift(1).rolling(look_len, min_periods=look_len).max()

    dip_depth = rolling_high_close - close
    dip_threshold = dip_atr * atr14

    above_trend = close > trend_ma
    deep_enough = dip_depth >= dip_threshold
    bar_up = close > df["open"]

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["atr14"] = atr14
    out["rolling_high_close"] = rolling_high_close
    out["dip_depth"] = dip_depth
    out["dip_threshold"] = dip_threshold
    out["above_trend"] = above_trend.astype(float)
    out["deep_enough"] = deep_enough.astype(float)
    out["bar_up"] = bar_up.astype(float)
    return out


def generate_signals(df, trend_len, look_len, dip_atr, max_hold):
    close = df["close"]
    ind = indicators(df, trend_len, look_len, dip_atr, max_hold)

    above_trend = ind["above_trend"] > 0.5
    deep_enough = ind["deep_enough"] > 0.5
    bar_up = ind["bar_up"] > 0.5

    entries = above_trend & deep_enough & bar_up
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    target_level = np.nan

    entries_vals = entries.values
    close_vals = close.values
    trend_ma_vals = ind["trend_ma"].values
    rolling_high_vals = ind["rolling_high_close"].values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            held = i - entry_idx
            recovered = (not np.isnan(target_level)) and (close_vals[i] >= target_level)
            timed_out = held >= max_hold
            trend_broken = (not np.isnan(trend_ma_vals[i])) and (close_vals[i] < trend_ma_vals[i])

            if recovered or timed_out or trend_broken:
                exits_vals[i] = True
                in_position = False
                entry_idx = -1
                target_level = np.nan
                # No permitir reentrar en la misma barra de salida.
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_idx = i
            target_level = rolling_high_vals[i]

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits