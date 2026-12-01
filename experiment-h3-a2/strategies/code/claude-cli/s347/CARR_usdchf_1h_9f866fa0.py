import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slow_ma": (80, 240, "int"),
    "fast_ma": (10, 40, "int"),
    "slope_lookback": (10, 60, "int"),
    "pullback_z": (0.5, 2.5, "float"),
    "hold_max": (10, 80, "int"),
}


def _atr(df, period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, slow_ma, fast_ma, slope_lookback, pullback_z, hold_max):
    close = df["close"]

    slow_mean = close.rolling(slow_ma, min_periods=slow_ma).mean()
    fast_mean = close.rolling(fast_ma, min_periods=fast_ma).mean()
    slow_mean_past = slow_mean.shift(slope_lookback)
    slope_up = slow_mean > slow_mean_past

    atr14 = _atr(df, 14)
    z = (close - fast_mean) / atr14

    carry_on = (close > slow_mean) & slope_up

    out = pd.DataFrame(index=df.index)
    out["slow_mean"] = slow_mean
    out["fast_mean"] = fast_mean
    out["slow_mean_past"] = slow_mean_past
    out["slope_up"] = slope_up
    out["atr14"] = atr14
    out["z_disp"] = z
    out["carry_on"] = carry_on
    return out


def generate_signals(df, slow_ma, fast_ma, slope_lookback, pullback_z, hold_max):
    ind = indicators(df, slow_ma, fast_ma, slope_lookback, pullback_z, hold_max)
    close = df["close"]

    carry_on = ind["carry_on"].fillna(False).to_numpy(copy=True)
    below_fast = (close < ind["fast_mean"]).fillna(False).to_numpy(copy=True)
    z_cond = (ind["z_disp"] < -pullback_z).fillna(False).to_numpy(copy=True)
    recover_fast = (close > ind["fast_mean"]).fillna(False).to_numpy(copy=True)
    break_slow = (close < ind["slow_mean"]).fillna(False).to_numpy(copy=True)

    entry_cond = carry_on & below_fast & z_cond

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if recover_fast[i] or break_slow[i] or bars_in_trade >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
            continue

        if entry_cond[i]:
            entries[i] = True
            in_position = True
            bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits