import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "contr_ratio": (0.4, 0.95, "float"),
    "trend_n": (10, 60, "int"),
    "hold_max": (3, 40, "int"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n).mean()


def indicators(df, atr_n, contr_ratio, trend_n, hold_max):
    atr = _atr(df, atr_n)
    atr_ref = atr.shift(atr_n)
    sma_trend = df["close"].rolling(trend_n).mean()
    hl_range = df["high"] - df["low"]
    hl_median = hl_range.rolling(atr_n).median()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_ref"] = atr_ref
    out["atr_contraction_ratio"] = atr / atr_ref
    out["sma_trend"] = sma_trend
    out["hl_range"] = hl_range
    out["hl_median"] = hl_median
    return out


def generate_signals(df, atr_n, contr_ratio, trend_n, hold_max):
    ind = indicators(df, atr_n, contr_ratio, trend_n, hold_max)

    atr = ind["atr"]
    atr_ref = ind["atr_ref"]
    sma_trend = ind["sma_trend"]
    hl_range = ind["hl_range"]
    hl_median = ind["hl_median"]

    cond_contraction = atr < (contr_ratio * atr_ref)
    cond_uptrend = df["close"] > sma_trend
    cond_narrow_bar = hl_range < hl_median

    entries_raw = cond_contraction & cond_uptrend & cond_narrow_bar
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    atr_at_entry = np.nan

    atr_vals = atr.values
    close_vals = df["close"].values
    sma_vals = sma_trend.values
    entries_raw_vals = entries_raw.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                in_position = True
                bars_in_trade = 0
                atr_at_entry = atr_vals[i]
                entries_arr[i] = True
        else:
            bars_in_trade += 1
            cur_atr = atr_vals[i]
            cur_close = close_vals[i]
            cur_sma = sma_vals[i]

            expansion_restored = (
                not np.isnan(cur_atr)
                and not np.isnan(atr_at_entry)
                and cur_atr > atr_at_entry
            )
            trend_broken = (
                not np.isnan(cur_close)
                and not np.isnan(cur_sma)
                and cur_close < cur_sma
            )
            time_exit = bars_in_trade >= hold_max

            if expansion_restored or trend_broken or time_exit:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                atr_at_entry = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits