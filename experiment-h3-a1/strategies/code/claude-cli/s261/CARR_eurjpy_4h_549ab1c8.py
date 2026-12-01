import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (20, 120, "int"),
    "mom_n": (5, 40, "int"),
    "atr_n": (7, 30, "int"),
    "hold_bars": (6, 42, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, sma_n, mom_n, atr_n, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    mom_ret = close.pct_change(mom_n)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    above_sma = close > sma

    out = pd.DataFrame(
        {
            "sma": sma,
            "mom_ret": mom_ret,
            "atr": atr,
            "above_sma": above_sma.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, sma_n, mom_n, atr_n, hold_bars, stop_atr):
    close = df["close"]
    ind = indicators(df, sma_n, mom_n, atr_n, hold_bars, stop_atr)

    sma_prev = ind["sma"].shift(1)
    mom_prev = ind["mom_ret"].shift(1)
    atr_prev = ind["atr"].shift(1)
    close_prev = close.shift(1)

    trend_ok = close_prev > sma_prev
    mom_ok = mom_prev >= 0

    raw_entry = (trend_ok & mom_ok).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    bars_in_trade = 0
    entry_price = np.nan
    entry_atr = np.nan

    close_vals = close.values
    sma_prev_vals = sma_prev.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_pos:
            if raw_entry_vals[i]:
                entries[i] = True
                in_pos = True
                bars_in_trade = 0
                entry_price = close_vals[i]
                entry_atr = atr_prev.values[i] if i < len(atr_prev) else np.nan
        else:
            bars_in_trade += 1

            structure_break = False
            if not np.isnan(sma_prev_vals[i]):
                structure_break = close_vals[i] < sma_prev_vals[i]

            stop_hit = False
            if not np.isnan(entry_atr) and entry_price != 0 and not np.isnan(entry_price):
                cum_ret = (close_vals[i] - entry_price) / entry_price
                stop_level = -stop_atr * (entry_atr / entry_price)
                stop_hit = cum_ret < stop_level

            time_exit = bars_in_trade >= hold_bars

            if structure_break or stop_hit or time_exit:
                exits[i] = True
                in_pos = False
                bars_in_trade = 0
                entry_price = np.nan
                entry_atr = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits