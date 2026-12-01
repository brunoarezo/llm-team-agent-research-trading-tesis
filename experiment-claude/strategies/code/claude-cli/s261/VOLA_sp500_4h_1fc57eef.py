import pandas as pd
import numpy as np

PARAM_SPACE = {
    "short_n": (5, 20, "int"),
    "long_n": (25, 80, "int"),
    "comp_ratio": (0.5, 0.95, "float"),
    "hold_bars": (3, 20, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, short_n, long_n, comp_ratio, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    tr_short_avg = tr.rolling(short_n).mean()
    tr_long_avg = tr.rolling(long_n).mean()

    compression = tr_short_avg < (comp_ratio * tr_long_avg)

    expansion_thresh = 1.5 * tr_short_avg
    rolling_close_max = close.shift(1).rolling(short_n).max()

    atr14 = tr.rolling(14).mean()
    ema_exit = close.ewm(span=short_n * 2, adjust=False).mean()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["tr_short_avg"] = tr_short_avg
    out["tr_long_avg"] = tr_long_avg
    out["compression"] = compression
    out["expansion_thresh"] = expansion_thresh
    out["rolling_close_max"] = rolling_close_max
    out["atr14"] = atr14
    out["ema_exit"] = ema_exit

    return out


def generate_signals(df, short_n, long_n, comp_ratio, hold_bars, stop_atr):
    ind = indicators(df, short_n, long_n, comp_ratio, hold_bars, stop_atr)

    open_ = df["open"]
    close = df["close"]

    compression_prev = ind["compression"].shift(1).fillna(False).astype(bool)

    breakout_condition = (
        (ind["tr"] > ind["expansion_thresh"])
        & (close > open_)
        & (close > ind["rolling_close_max"])
    )

    entries = (compression_prev & breakout_condition).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_price = np.nan
    bars_in_trade = 0
    in_position = False

    close_vals = close.values
    ema_vals = ind["ema_exit"].values
    atr_vals = ind["atr14"].values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            stop_level = entry_price - stop_atr * atr_vals[i] if not np.isnan(atr_vals[i]) else np.nan
            time_exit = bars_in_trade >= hold_bars
            ema_exit_cond = (not np.isnan(ema_vals[i])) and (close_vals[i] < ema_vals[i])
            stop_exit_cond = (not np.isnan(stop_level)) and (close_vals[i] < stop_level)

            if time_exit or ema_exit_cond or stop_exit_cond:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0
        else:
            if entries_vals[i]:
                in_position = True
                entry_price = close_vals[i]
                bars_in_trade = 0

    return entries, exits