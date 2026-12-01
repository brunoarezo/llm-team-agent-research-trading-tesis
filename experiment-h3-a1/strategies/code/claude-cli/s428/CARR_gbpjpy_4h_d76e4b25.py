import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_len": (12, 60, "int"),
    "vol_pct": (0.5, 0.8, "float"),
    "lookback_pct": (250, 1000, "int"),
    "hold_bars": (6, 30, "int"),
}


def indicators(df, vol_len, vol_pct, lookback_pct, hold_bars):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(window=vol_len, min_periods=vol_len).std()

    def rolling_rank_last(x):
        n = len(x)
        if n < 2 or np.isnan(x[-1]):
            return np.nan
        last = x[-1]
        return float(np.sum(x <= last)) / n

    vol_rank = vol.rolling(window=lookback_pct, min_periods=max(2, vol_len)).apply(
        rolling_rank_last, raw=True
    )

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol"] = vol
    out["vol_percentile"] = vol_rank
    return out


def generate_signals(df, vol_len, vol_pct, lookback_pct, hold_bars):
    ind = indicators(df, vol_len, vol_pct, lookback_pct, hold_bars)
    vol_percentile = ind["vol_percentile"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    favorable = (vol_percentile <= vol_pct).to_numpy()
    valid = (~vol_percentile.isna()).to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            if valid[i] and favorable[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            unfavorable = valid[i] and not favorable[i]
            timed_out = bars_in_pos >= hold_bars
            if unfavorable or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits