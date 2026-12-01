import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_bars": (8, 90, "int"),
    "atr_bars": (10, 120, "int"),
    "comp_mult": (1.5, 9.0, "float"),
    "fail_frac": (0.1, 0.9, "float"),
    "atr_mult": (1.0, 4.0, "float"),
}


def _atr(df, atr_bars):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_bars, min_periods=atr_bars).mean()


def indicators(df, range_bars, atr_bars, comp_mult, fail_frac, atr_mult):
    atr = _atr(df, atr_bars)

    prior_high = df["high"].shift(1).rolling(range_bars, min_periods=range_bars).max()
    prior_low = df["low"].shift(1).rolling(range_bars, min_periods=range_bars).min()
    rng = prior_high - prior_low

    comp_ratio = rng / atr
    breakout_level = prior_high

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rng"] = rng
    out["comp_ratio"] = comp_ratio
    out["breakout_level"] = breakout_level
    out["compressed"] = comp_ratio <= comp_mult
    out["trigger"] = df["close"] > breakout_level
    return out


def generate_signals(df, range_bars, atr_bars, comp_mult, fail_frac, atr_mult):
    ind = indicators(df, range_bars, atr_bars, comp_mult, fail_frac, atr_mult)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    atr_vals = ind["atr"].values
    compressed = ind["compressed"].values
    trigger = ind["trigger"].values
    breakout_level = ind["breakout_level"].values
    rng_vals = ind["rng"].values

    in_position = False
    entry_level = np.nan
    entry_rng = np.nan
    running_max_close = -np.inf

    for i in range(n):
        if not in_position:
            if i > 0 and compressed[i - 1] and trigger[i - 1]:
                valid = (
                    not np.isnan(breakout_level[i - 1])
                    and not np.isnan(rng_vals[i - 1])
                    and not np.isnan(atr_vals[i - 1])
                )
                if valid:
                    entries.iloc[i] = True
                    in_position = True
                    entry_level = breakout_level[i - 1]
                    entry_rng = rng_vals[i - 1]
                    running_max_close = close[i]
                    entry_bar = i
        else:
            running_max_close = max(running_max_close, close[i])

            atr_now = atr_vals[i]
            exit_now = False

            if not np.isnan(entry_level) and not np.isnan(entry_rng):
                if close[i] < entry_level - fail_frac * entry_rng:
                    exit_now = True

            if not exit_now and not np.isnan(atr_now):
                if close[i] < running_max_close - atr_mult * atr_now:
                    exit_now = True

            if not exit_now and (i - entry_bar) >= 60:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_level = np.nan
                entry_rng = np.nan
                running_max_close = -np.inf

    return entries, exits