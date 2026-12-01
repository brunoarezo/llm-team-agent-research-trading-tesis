import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "exit_n": (3, 25, "int"),
    "slow_ma": (30, 150, "int"),
    "slope_lookback": (5, 40, "int"),
    "atr_mult": (1.0, 5.0, "float"),
}


def indicators(df, donchian_n, exit_n, slow_ma, slope_lookback, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_high = high.shift(1)
    prev_low = low.shift(1)

    donchian_high = prev_high.rolling(window=donchian_n, min_periods=donchian_n).max()
    donchian_low_exit = prev_low.rolling(window=exit_n, min_periods=exit_n).min()

    sma_slow = close.rolling(window=slow_ma, min_periods=slow_ma).mean()
    sma_slow_ref = sma_slow.shift(slope_lookback)
    slope = sma_slow - sma_slow_ref

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["sma_slow"] = sma_slow
    out["slope"] = slope
    out["atr"] = atr
    return out


def generate_signals(df, donchian_n, exit_n, slow_ma, slope_lookback, atr_mult):
    ind = indicators(df, donchian_n, exit_n, slow_ma, slope_lookback, atr_mult)
    close = df["close"]

    breakout_up = close > ind["donchian_high"]
    positive_slope = ind["slope"] > 0

    entries = (breakout_up & positive_slope).fillna(False)

    breakdown = close < ind["donchian_low_exit"]

    atr = ind["atr"]
    n = len(df)
    entry_price = np.full(n, np.nan)
    stop_hit = np.zeros(n, dtype=bool)
    in_position = False
    current_entry = np.nan
    current_stop = np.nan

    entries_arr = entries.to_numpy()
    breakdown_arr = breakdown.fillna(False).to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            if not np.isnan(current_stop) and close_arr[i] < current_stop:
                exits_arr[i] = True
                in_position = False
                current_entry = np.nan
                current_stop = np.nan
            elif breakdown_arr[i]:
                exits_arr[i] = True
                in_position = False
                current_entry = np.nan
                current_stop = np.nan

        if (not in_position) and entries_arr[i]:
            if not np.isnan(atr_arr[i]):
                in_position = True
                current_entry = close_arr[i]
                current_stop = current_entry - atr_mult * atr_arr[i]
            else:
                entries_arr[i] = False

    entries_final = pd.Series(entries_arr, index=df.index)
    exits_final = pd.Series(exits_arr, index=df.index)

    return entries_final, exits_final