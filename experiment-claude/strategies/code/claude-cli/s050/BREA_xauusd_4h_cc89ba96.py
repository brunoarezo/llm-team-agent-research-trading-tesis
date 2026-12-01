import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_n": (10, 40, "int"),
    "exit_n": (5, 20, "int"),
    "atr_n": (7, 30, "int"),
    "vol_median_n": (50, 150, "int"),
    "stop_atr": (1.5, 5.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, entry_n, exit_n, atr_n, vol_median_n, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high_entry = high.shift(1).rolling(entry_n).max()
    donchian_low_exit = low.shift(1).rolling(exit_n).min()

    tr = _true_range(df)
    atr = tr.rolling(atr_n).mean()
    atr_median = atr.rolling(vol_median_n).median()

    running_max_close = close.cummax()

    out = pd.DataFrame(index=df.index)
    out["donchian_high_entry"] = donchian_high_entry
    out["donchian_low_exit"] = donchian_low_exit
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["running_max_close"] = running_max_close
    return out


def generate_signals(df, entry_n, exit_n, atr_n, vol_median_n, stop_atr):
    ind = indicators(df, entry_n, exit_n, atr_n, vol_median_n, stop_atr)
    close = df["close"]

    breakout = close > ind["donchian_high_entry"]
    active_market = ind["atr"] > ind["atr_median"]
    entries = (breakout & active_market).fillna(False)

    exit_channel = close < ind["donchian_low_exit"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    peak_close = np.nan
    atr_vals = ind["atr"].values
    close_vals = close.values
    exit_channel_vals = exit_channel.values
    entries_vals = entries.values

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                peak_close = close_vals[i]
        else:
            if close_vals[i] > peak_close:
                peak_close = close_vals[i]

            atr_i = atr_vals[i]
            trailing_stop_hit = (
                not np.isnan(atr_i) and (peak_close - close_vals[i]) >= stop_atr * atr_i
            )
            channel_exit_hit = bool(exit_channel_vals[i])

            if trailing_stop_hit or channel_exit_hit:
                exits.iloc[i] = True
                in_position = False
                peak_close = np.nan

    return entries, exits