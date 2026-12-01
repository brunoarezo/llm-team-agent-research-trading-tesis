import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_ma": (5, 30, "int"),
    "slow_ma": (30, 120, "int"),
    "dip_bars": (2, 10, "int"),
    "stop_atr": (2.0, 6.0, "float"),
    "hold_max": (20, 90, "int"),
}


def indicators(df, fast_ma, slow_ma, dip_bars, stop_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    fast = close.rolling(fast_ma).mean()
    slow = close.rolling(slow_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    below_fast = close < fast
    dipped_recently = below_fast.rolling(dip_bars).max().astype(bool)

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast
    out["slow_ma"] = slow
    out["atr14"] = atr
    out["below_fast"] = below_fast
    out["dipped_recently"] = dipped_recently
    return out


def generate_signals(df, fast_ma, slow_ma, dip_bars, stop_atr, hold_max):
    close = df["close"]
    ind = indicators(df, fast_ma, slow_ma, dip_bars, stop_atr, hold_max)

    fast = ind["fast_ma"]
    slow = ind["slow_ma"]
    atr = ind["atr14"]
    dipped_recently = ind["dipped_recently"]

    close_above_fast = close > fast
    # "habiendo cerrado por debajo en alguna de las últimas dip_bars barras"
    # se evalúa sobre las barras previas al cierre actual, para no incluir
    # el propio cierre que confirma la reentrada.
    dip_prev = dipped_recently.shift(1).fillna(False).astype(bool)

    trend_up = fast > slow
    price_above_slow = close > slow

    entries = close_above_fast & dip_prev & trend_up & price_above_slow
    entries = entries.fillna(False)

    exit_trend = (close < slow).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    running_max = np.nan

    close_vals = close.values
    atr_vals = atr.values
    exit_trend_vals = exit_trend.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            running_max = max(running_max, close_vals[i])
            atr_i = atr_vals[i]
            trailing_stop_hit = (
                not np.isnan(atr_i)
                and close_vals[i] < running_max - stop_atr * atr_i
            )
            hold_exceeded = (i - entry_idx) >= hold_max
            if exit_trend_vals[i] or trailing_stop_hit or hold_exceeded:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                running_max = np.nan
                continue

        if not in_position and entries_vals[i]:
            in_position = True
            entry_idx = i
            running_max = close_vals[i]

    return entries, exits