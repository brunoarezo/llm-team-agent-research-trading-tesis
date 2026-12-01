import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "look_win": (30, 150, "int"),
    "pct_low": (0.05, 0.40, "float"),
    "trend_n": (20, 100, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, atr_n, look_win, pct_low, trend_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1.0 / atr_n, min_periods=atr_n, adjust=False).mean()
    atr_rel = atr / close

    look_win_i = int(look_win)
    min_p = max(2, look_win_i // 2)

    roll_rank = atr_rel.rolling(look_win_i, min_periods=min_p).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )
    roll_median = atr_rel.rolling(look_win_i, min_periods=min_p).median()

    sma_trend = close.rolling(int(trend_n), min_periods=int(trend_n)).mean()

    out = pd.DataFrame(index=df.index)
    out["atr_rel"] = atr_rel
    out["atr_rel_pct_rank"] = roll_rank
    out["atr_rel_median"] = roll_median
    out["sma_trend"] = sma_trend
    out["low_vol_flag"] = (roll_rank <= pct_low).astype(float)
    return out


def generate_signals(df, atr_n, look_win, pct_low, trend_n, hold_max):
    ind = indicators(df, atr_n, look_win, pct_low, trend_n, hold_max)
    close = df["close"]

    low_vol = ind["low_vol_flag"] > 0.5
    low_vol_sustained = low_vol & low_vol.shift(1).fillna(False)

    above_trend = close > ind["sma_trend"]

    entries_raw = (low_vol_sustained & above_trend).fillna(False)

    expansion = (ind["atr_rel"] > ind["atr_rel_median"]).fillna(False)
    below_trend = (~above_trend).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    bars_in_pos = 0
    hold_max_i = int(hold_max)

    entries_arr = entries_raw.to_numpy()
    expansion_arr = expansion.to_numpy()
    below_trend_arr = below_trend.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_pos:
            if entries_arr[i]:
                entries_out[i] = True
                in_pos = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_cond = expansion_arr[i] or below_trend_arr[i] or (bars_in_pos >= hold_max_i)
            if exit_cond:
                exits_out[i] = True
                in_pos = False
                bars_in_pos = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits