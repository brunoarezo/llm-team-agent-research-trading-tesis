import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (20, 80, "int"),
    "atr_mult": (1.3, 3.0, "float"),
    "close_pos": (0.55, 0.9, "float"),
    "trend_period": (50, 200, "int"),
    "trail_lookback": (3, 12, "int"),
}


def indicators(df, atr_period, atr_mult, close_pos, trend_period, trail_lookback):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    rng = (high - low).replace(0, np.nan)
    close_position_in_range = (close - low) / rng

    trend_ma = close.rolling(trend_period, min_periods=trend_period).mean()

    trail_stop = low.rolling(trail_lookback, min_periods=trail_lookback).min()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["tr_over_atr"] = tr / atr
    out["close_position_in_range"] = close_position_in_range
    out["trend_ma"] = trend_ma
    out["trail_stop"] = trail_stop
    return out


def generate_signals(df, atr_period, atr_mult, close_pos, trend_period, trail_lookback):
    ind = indicators(df, atr_period, atr_mult, close_pos, trend_period, trail_lookback)
    close = df["close"]

    expanded_range = ind["true_range"] > (atr_mult * ind["atr"])
    close_near_high = ind["close_position_in_range"] >= close_pos
    above_trend = close > ind["trend_ma"]

    valid = ind["atr"].notna() & ind["trend_ma"].notna() & ind["close_position_in_range"].notna()

    entries = expanded_range & close_near_high & above_trend & valid
    entries = entries.fillna(False)

    # Salida: trailing stop en el mínimo de las últimas N barras, revisado en
    # cada cierre, más salida forzosa a las 20 barras si no se activó antes.
    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    entry_idx = -1

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    trail_arr = ind["trail_stop"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            stop_level = trail_arr[i]
            triggered = (not np.isnan(stop_level)) and (close_arr[i] <= stop_level)
            timed_out = bars_in_trade >= 20
            if triggered or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                entry_idx = -1
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_in_trade = 0
            entry_idx = i

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits