import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (10, 40, "int"),
    "shock_mult": (1.5, 3.5, "float"),
    "close_loc_max": (0.1, 0.45, "float"),
    "exit_bars": (2, 15, "int"),
    "trend_ma": (50, 250, "int"),
}


def indicators(df, atr_len, shock_mult, close_loc_max, exit_bars, trend_ma):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    atr_prev = atr.shift(1)

    bar_range = (high - low).replace(0, np.nan)
    close_loc = (close - low) / bar_range

    trend_mean = close.rolling(trend_ma, min_periods=trend_ma).mean()

    is_shock = (tr > shock_mult * atr_prev) & (close_loc <= close_loc_max) & (close > trend_mean)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["close_loc"] = close_loc
    out["trend_mean"] = trend_mean
    out["is_shock"] = is_shock.astype(float)
    out["shock_high"] = high.where(is_shock)

    return out


def generate_signals(df, atr_len, shock_mult, close_loc_max, exit_bars, trend_ma):
    ind = indicators(df, atr_len, shock_mult, close_loc_max, exit_bars, trend_ma)

    is_shock = ind["is_shock"].astype(bool)
    entries = is_shock.shift(1).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    high = df["high"]
    tr = ind["tr"]
    atr = ind["atr"]

    in_position = False
    entry_idx = -1
    shock_high_level = np.nan

    pos_idx = df.index

    for i in range(n):
        if not in_position:
            if entries.iloc[i]:
                in_position = True
                entry_idx = i
                # the shock bar is the one right before entry
                shock_high_level = high.iloc[i - 1] if i - 1 >= 0 else np.nan
            continue

        bars_held = i - entry_idx
        reprice = (not np.isnan(shock_high_level)) and (df["close"].iloc[i] > shock_high_level)
        normalized = (not np.isnan(atr.iloc[i])) and (tr.iloc[i] < atr.iloc[i])
        timed_out = bars_held >= exit_bars

        if reprice or normalized or timed_out:
            exits.iloc[i] = True
            in_position = False
            entry_idx = -1
            shock_high_level = np.nan

    entries = entries & ~entries.index.duplicated()
    return entries.astype(bool), exits.astype(bool)