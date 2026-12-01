import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_ratio": (0.40, 1.00, "float"),
    "breakout_bars": (10, 40, "int"),
    "trend_ma": (50, 200, "int"),
    "hold_bars": (6, 24, "int"),
    "atr_stop": (1.0, 2.5, "float"),
}


def _atr(df, period):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def indicators(df, comp_ratio, breakout_bars, trend_ma, hold_bars, atr_stop):
    atr_fast = _atr(df, 20)
    atr_slow = _atr(df, 100)

    comp_ratio_series = atr_fast / atr_slow

    prior_high = df["high"].shift(1).rolling(window=breakout_bars, min_periods=breakout_bars).max()

    trend_ma_series = df["close"].rolling(window=trend_ma, min_periods=trend_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["atr_fast"] = atr_fast
    out["atr_slow"] = atr_slow
    out["comp_ratio"] = comp_ratio_series
    out["prior_high"] = prior_high
    out["trend_ma"] = trend_ma_series
    out["compressed"] = comp_ratio_series < comp_ratio
    out["expansion"] = df["close"] > prior_high
    out["uptrend"] = df["close"] > trend_ma_series
    return out


def generate_signals(df, comp_ratio, breakout_bars, trend_ma, hold_bars, atr_stop):
    ind = indicators(df, comp_ratio, breakout_bars, trend_ma, hold_bars, atr_stop)

    long_setup = ind["compressed"] & ind["expansion"] & ind["uptrend"]
    long_setup = long_setup.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    atr_fast = ind["atr_fast"]

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    close = df["close"].values
    setup_arr = long_setup.values
    atr_arr = atr_fast.values
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            stop_price = entry_price - atr_stop * entry_atr
            hit_stop = close[i] < stop_price
            time_exit = bars_in_trade >= hold_bars
            if hit_stop or time_exit:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
        else:
            if setup_arr[i] and not np.isnan(atr_arr[i]):
                entries_arr[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr_arr[i]
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits