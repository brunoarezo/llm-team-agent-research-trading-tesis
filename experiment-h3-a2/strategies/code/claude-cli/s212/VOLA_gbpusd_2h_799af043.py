import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 30, "int"),
    "exp_mult": (1.2, 2.5, "float"),
    "ma_slow": (50, 250, "int"),
    "hold_bars": (2, 12, "int"),
    "lower_third": (0.2, 0.45, "float"),
}


def indicators(df, atr_n, exp_mult, ma_slow, hold_bars, lower_third):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado hasta la barra anterior (sin incluir la actual)
    atr = tr.rolling(atr_n).mean().shift(1)

    bar_range = high - low
    range_pos = (close - low) / bar_range.replace(0, np.nan)

    ma = close.rolling(ma_slow).mean()

    expansion_ratio = bar_range / atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["expansion_ratio"] = expansion_ratio
    out["range_pos"] = range_pos
    out["ma_slow"] = ma
    out["bearish_bar"] = close < open_
    return out


def generate_signals(df, atr_n, exp_mult, ma_slow, hold_bars, lower_third):
    ind = indicators(df, atr_n, exp_mult, ma_slow, hold_bars, lower_third)
    close = df["close"]
    high = df["high"]

    is_expansion = ind["expansion_ratio"] > exp_mult
    is_bearish = ind["bearish_bar"]
    is_lower_third = ind["range_pos"] <= lower_third
    trend_intact = close > ind["ma_slow"]

    entries = (
        is_expansion
        & is_bearish
        & is_lower_third
        & trend_intact
        & ind["atr"].notna()
        & ind["ma_slow"].notna()
    ).fillna(False)

    n = len(df)
    entry_idx = np.where(entries.to_numpy())[0]
    exits = pd.Series(False, index=df.index)

    high_arr = high.to_numpy()
    close_arr = close.to_numpy()

    for i in entry_idx:
        entry_high = high_arr[i]
        target_idx = min(i + hold_bars, n - 1)
        exit_pos = target_idx
        for j in range(i + 1, target_idx + 1):
            if close_arr[j] > entry_high:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits